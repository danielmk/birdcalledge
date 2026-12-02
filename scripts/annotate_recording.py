# -*- coding: utf-8 -*-
"""
Mark every kingfisher call in a whole recording, by ear.

This is the tool that produces the continuous evaluation set: recordings held
out of training entirely, gone through end to end, with every Ruddy Kingfisher
call marked and -- just as important -- a note of whether the file was finished.
A recording with no marks means nothing unless somebody says they went through
it. See birdcalledge.annotation for the file format.

Most calls are a visible sweep between 1200 and 2500 Hz and can be marked by
eye with a double-click, which is far quicker than listening; playback is there
for the ones that are ambiguous. So nothing is inferred from what was played.
Tick the done box (or press d) when you are satisfied with a file, and that is
what counts it towards the evaluation hours.

It opens a matplotlib window. Nothing else is needed: no Jupyter, no browser,
no extra packages beyond what the birdcalledge environment already has. Work
is saved to one JSON per recording and resumes where it stopped.

BirdNET's detections for the recording are drawn underneath the spectrogram as
candidates. They make confirming cheap, but they are not the answer -- half
the value of this exercise is the calls BirdNET missed, so the recording still
has to be listened to between the candidates.

Keys
----
  d          done with this file / not done (the box top right does the same)
  space      play the current page / stop
  enter      play the selected event, or the candidate at the cursor
  f          band-limited playback on/off (1200-2500 Hz, cuts the cicadas)
  x          playback speed 1x / 2x
  . ,        next / previous page
  n b        next / previous BirdNET candidate
  m          jump to the next stretch not yet marked (part-finished files)
  a          accept the candidate nearest the cursor, snapped onto the call
  s          snap the selected event's edges onto the call band envelope
  c u o      label the selected event call / uncertain / other
  delete     delete the selected event
  z          undo
  e          mark everything up to here as gone through
  r R        mark / unmark the current page
  + -        longer / shorter page
  up down    spectrogram contrast
  v          colour scale: each frequency against its own noise floor
             (the default) / one scale for the whole page
  tab        save and open the next recording in the queue
  w          save now
  h          print this help again
  q          save and quit

Mouse
-----
  double click on a call         mark it, snapped onto the call band envelope
  left drag on the spectrogram   mark an event with exact edges
  right click                    move the cursor, select the event under it

Examples
--------
    python scripts/annotate_recording.py --recording YONAFR_20210731_070000.flac

    python scripts/annotate_recording.py --queue data/annotation_queue.csv

@author: Daniel
"""

import argparse
import copy
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from matplotlib.widgets import CheckButtons, SpanSelector
from scipy.signal import butter, resample_poly, sosfiltfilt, spectrogram

sys.path.insert(0, str(Path(__file__).parent.parent))

import birdcalledge
from birdcalledge import annotation as ann

try:
    import sounddevice as sd
except Exception as err:                                  # pragma: no cover
    sd = None
    _SD_ERROR = err

RESULTS_DIR = Path(__file__).parent.parent / 'data'
DEFAULT_OUT = RESULTS_DIR / 'annotations'

PAGE_SECONDS = 20.0
F_MAX = 8000.0            # calls sit at 1200-2500 Hz; above 8 kHz is insects
NPERSEG = 1024
NOVERLAP = 768

LABEL_COLOR = {'call': '#C70019', 'uncertain': '#EE9A20', 'other': '#6389A5'}


# --------------------------------------------------------------------------

def load_audio(path):
    """Mono audio and its sample rate. The chip has one microphone."""
    x, sr = sf.read(str(path), dtype='float32', always_2d=True)

    return x.mean(axis=1), sr


def bandpass(x, sr, low, high, order=4):
    sos = butter(order, [low, high], btype='band', fs=sr, output='sos')

    return sosfiltfilt(sos, x).astype(np.float32)


def downsample(env, rate, n=3000):
    """The envelope thinned to n points for the overview, peaks preserved.

    A mean would flatten the calls, which last a few hundred milliseconds in a
    strip covering ten minutes; the maximum of each bin keeps them visible.
    """
    step = max(1, len(env) // n)
    trimmed = env[:len(env) // step * step].reshape(-1, step)

    return np.arange(len(trimmed)) * step / rate, trimmed.max(axis=1)


# --------------------------------------------------------------------------

class Annotator:
    """The window, the state it draws, and the keys that change it."""

    def __init__(self, filename, out_dir, detections=None, queue=None,
                 annotator=None, page=PAGE_SECONDS):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.detections = detections
        self.queue = list(queue or [])
        self.annotator_name = annotator
        self.page = float(page)

        self.filtered = True
        self.speed = 1.0
        self.clim_lo, self.clim_hi = 55.0, 99.8
        # Scale each frequency row against its own median over the page. With
        # one scale for the whole page, loud insects above 5 kHz and rumble
        # below 300 Hz set the colour limits, and a recording that is quiet in
        # the call band draws its calls entirely below the floor: in
        # KEMINFR_20180709_053000 the call band's 99th percentile sits 6 dB
        # under the page's 55th, so audible calls were black.
        self.whiten = True
        self.undo_stack = []

        self._play_span = None
        self._play_t0 = None
        self._timer = None

        self.fig = plt.figure(figsize=(15, 8.5))
        gs = self.fig.add_gridspec(3, 1, height_ratios=[1, 7, 1.6], hspace=0.28,
                                   left=0.06, right=0.99, top=0.93, bottom=0.11)
        self.ax_over = self.fig.add_subplot(gs[0])
        self.ax_spec = self.fig.add_subplot(gs[1])
        self.ax_cand = self.fig.add_subplot(gs[2], sharex=self.ax_spec)

        self.hint = self.fig.text(
            0.5, 0.015,
            'dbl-click mark   d done   space play   f filter   . , page   '
            'n b candidate   a accept   s snap   c u o label   del delete   '
            'z undo   v scale   tab next file   w save   h help   q quit',
            ha='center', va='bottom', fontsize=8.5, color='0.35')

        # The one thing that decides whether a recording counts towards the
        # evaluation hours, so it gets a control of its own rather than a key
        # the annotator has to remember.
        self.ax_check = self.fig.add_axes((0.886, 0.952, 0.105, 0.042))
        self.ax_check.set_facecolor('#f4f4f4')
        self.check = CheckButtons(self.ax_check, ['done with this file'], [False])
        self.check.on_clicked(self._on_check)
        self._syncing_check = False
        for lab in self.check.labels:
            lab.set_fontsize(8.5)

        self.span = SpanSelector(
            self.ax_spec, self._on_span, 'horizontal', useblit=True, button=1,
            minspan=0.03, props=dict(facecolor='#C70019', alpha=0.25))

        self.fig.canvas.mpl_connect('key_press_event', self._on_key)
        self.fig.canvas.mpl_connect('button_press_event', self._on_click)
        self.fig.canvas.mpl_connect('close_event', lambda evt: self.save())

        self.open(filename)

    # -- loading ---------------------------------------------------------

    def open(self, filename):
        """Load a recording, its annotation so far, and its candidates."""
        self.stop()
        path = ann.recording_path(filename)
        print(f'\nloading {path} ...', flush=True)
        t0 = time.time()
        self.audio, self.sr = load_audio(path)
        self.duration = len(self.audio) / self.sr
        print(f'  {self.duration / 60:.1f} min at {self.sr} Hz '
              f'({time.time() - t0:.1f} s)', flush=True)

        self.filename = Path(str(filename)).name
        self.ann = ann.Annotation.load_or_new(
            self.filename, self.out_dir, duration=self.duration,
            annotator=self.annotator_name, sr=self.sr)

        self.candidates = (ann.candidates(self.detections, self.filename)
                           if self.detections is not None else [])
        self.target_candidates = [c for c in self.candidates
                                  if c['species'] == ann.TARGET_SPECIES]

        t_env = time.time()
        self.envelope = ann.CallEnvelope(self.audio, self.sr)
        self.over_t, self.over_e = downsample(self.envelope.env, self.envelope.rate)
        print(f'  call-band envelope in {time.time() - t_env:.1f} s, '
              f'{len(self.envelope.runs())} sounds above threshold', flush=True)
        self.t0 = 0.0
        self.cursor = 0.0
        self.selected = None
        self.undo_stack = []

        print(f'  {len(self.target_candidates)} BirdNET kingfisher candidates, '
              f'{len(self.candidates)} in all')
        print(f'  annotation so far: {self.ann.count("call")} calls, '
              f'{"done" if self.ann.complete else f"{self.ann.examined_seconds:.0f} s marked"}',
              flush=True)

        self._sync_check()
        self.draw_overview()
        self.draw()

    # -- the done box ----------------------------------------------------

    def _sync_check(self):
        """Put the box in step with the annotation without firing its callback."""
        if self.check.get_status()[0] != self.ann.complete:
            self._syncing_check = True
            self.check.set_active(0)
            self._syncing_check = False

    def _on_check(self, _label):
        if self._syncing_check:
            return

        self.checkpoint()
        self.ann.set_complete(self.check.get_status()[0])
        self.autosave()
        self.draw()

    def toggle_complete(self):
        self.checkpoint()
        self.ann.set_complete(not self.ann.complete)
        self._sync_check()
        self.autosave()
        self.draw()

    # -- drawing ---------------------------------------------------------

    def draw_overview(self):
        ax = self.ax_over
        ax.clear()
        ax.plot(self.over_t, self.over_e, lw=0.5, color='0.45')
        # what the snapping sees: anything above this line can be marked by
        # double-clicking it, anything below cannot
        ax.axhline(self.envelope.threshold(), color='#0D6B9A', lw=0.7, ls=':')
        ax.set_xlim(0, self.duration)
        ax.set_yticks([])
        ax.set_ylabel('call band', fontsize=8)
        ax.tick_params(labelsize=8)
        self.over_patch = ax.axvspan(self.t0, self.t0 + self.page,
                                     color='#0D6B9A', alpha=0.25)
        self._over_marks = []

    def _refresh_overview(self):
        for art in self._over_marks:
            art.remove()
        self._over_marks = []

        top = self.ax_over.get_ylim()[1]
        marked = [(0.0, self.duration)] if self.ann.complete else self.ann.reviewed
        for a, b in marked:
            self._over_marks.append(
                self.ax_over.axvspan(a, b, color='#4daf4a', alpha=0.13, zorder=0))
        for e in self.ann.events:
            self._over_marks.append(
                self.ax_over.vlines(e['t_start'], 0, top,
                                    color=LABEL_COLOR[e['label']], lw=0.8))

        self.over_patch.set_x(self.t0)
        self.over_patch.set_width(self.page)

    def draw(self):
        t0, t1 = self.t0, min(self.t0 + self.page, self.duration)
        i0, i1 = int(t0 * self.sr), int(t1 * self.sr)
        page = self.audio[i0:i1]

        ax = self.ax_spec
        ax.clear()
        if len(page) > NPERSEG:
            f, t, S = spectrogram(page, fs=self.sr, nperseg=NPERSEG,
                                  noverlap=NOVERLAP)
            sel = f <= F_MAX
            db = 10 * np.log10(S[sel] + 1e-12)
            if self.whiten:
                db = db - np.median(db, axis=1, keepdims=True)
            ax.imshow(db, origin='lower', aspect='auto', cmap='magma',
                      extent=(t0, t0 + t[-1], 0, f[sel][-1]),
                      vmin=np.percentile(db, self.clim_lo),
                      vmax=np.percentile(db, self.clim_hi))

        for y in ann.CALL_BAND:
            ax.axhline(y, color='#67a9cf', lw=0.7, ls='--', alpha=0.8)

        # A filled span at any useful opacity hides the call it marks, so an
        # event is drawn as a bar above the spectrogram and two edge lines.
        for e in self.ann.events_between(t0, t1):
            colour = LABEL_COLOR[e['label']]
            sel = e is self.selected
            ax.axvspan(e['t_start'], e['t_stop'], facecolor=colour,
                       alpha=0.16 if sel else 0.07, lw=0)
            ax.axhspan(F_MAX * 0.955, F_MAX,
                       xmin=max(0, (e['t_start'] - t0) / self.page),
                       xmax=min(1, (e['t_stop'] - t0) / self.page),
                       color=colour, alpha=1.0 if sel else 0.75)
            for x in (e['t_start'], e['t_stop']):
                ax.axvline(x, color=colour, lw=1.6 if sel else 0.9,
                           alpha=0.95 if sel else 0.6)

        marked = [(0.0, self.duration)] if self.ann.complete else self.ann.reviewed
        for a, b in marked:
            if b > t0 and a < t1:
                ax.axhspan(0, F_MAX * 0.012, xmin=max(0, (a - t0) / self.page),
                           xmax=min(1, (b - t0) / self.page),
                           color='#4daf4a', alpha=0.55)

        self.cursor_line = ax.axvline(self.cursor, color='w', lw=1.0, alpha=0.8)
        ax.set_xlim(t0, t0 + self.page)
        ax.set_ylim(0, F_MAX)
        ax.set_ylabel('Hz')
        ax.tick_params(labelsize=9)

        self._draw_candidates(t0, t1)
        self._refresh_overview()
        self._title()
        self.fig.canvas.draw_idle()

    def _draw_candidates(self, t0, t1):
        ax = self.ax_cand
        ax.clear()
        here = [c for c in self.candidates if c['t_stop'] > t0 and c['t_start'] < t1]
        for i, c in enumerate(here):
            target = c['species'] == ann.TARGET_SPECIES
            y = 0.62 if target else 0.22
            ax.plot([c['t_start'], c['t_stop']], [y, y], lw=6,
                    solid_capstyle='butt',
                    color='#C70019' if target else '#6389A5',
                    alpha=0.85 if target else 0.45)
            # consecutive detections abut, so their labels would too
            name = 'RK' if target else c['species']
            ax.text(max(c['t_start'], t0) + 0.05, y + 0.10 + 0.11 * (i % 2),
                    f"{name} {c['confidence']:.2f}", fontsize=7, clip_on=True,
                    color='0.2' if target else '0.45')

        ax.set_ylim(0, 1)
        ax.set_yticks([0.22, 0.62])
        ax.set_yticklabels(['other', 'kingfisher'], fontsize=8)
        ax.set_xlabel('time in recording (s)')
        ax.tick_params(labelsize=9)
        ax.grid(axis='x', alpha=0.25, lw=0.5)

    def _title(self):
        mode = f"{'band' if self.filtered else 'full'} {self.speed:g}x"
        left = len(self.queue)
        state = ('DONE' if self.ann.complete else
                 f'{100 * self.ann.fraction_examined:.0f}% marked')
        self.ax_over.set_title(
            f"{self.filename}   |   {self.ann.count('call')} calls, "
            f"{self.ann.count('uncertain')} uncertain   |   {state}"
            f"   |   page {self.t0:.0f}-{self.t0 + self.page:.0f} s   |   {mode}"
            f"{f'   |   {left} more queued' if left else ''}",
            fontsize=10.5, loc='left',
            color='#2a7a33' if self.ann.complete else '0.15')

    # -- audio -----------------------------------------------------------

    def play(self, t0, t1):
        if sd is None:
            print(f'sounddevice unavailable: {_SD_ERROR}', flush=True)
            return

        self.stop()
        t0, t1 = max(0.0, t0), min(self.duration, t1)
        if t1 <= t0:
            return

        chunk = self.audio[int(t0 * self.sr):int(t1 * self.sr)]
        if self.filtered:
            chunk = bandpass(chunk, self.sr, *ann.CALL_BAND)
            peak = np.abs(chunk).max()
            if peak > 0:
                chunk = chunk * (0.9 / peak)      # the band alone is quiet

        # Resampling rather than raising the device rate: 88.2 kHz is not a
        # rate every sound card will take, and resample_poly lowpasses so the
        # faster pass does not alias insects down into the call band.
        if self.speed != 1.0:
            chunk = resample_poly(chunk, 1, int(self.speed)).astype(np.float32)

        sd.play(chunk, int(self.sr))
        self._play_span = (t0, t1)
        self._play_t0 = time.time()
        self._start_timer()

    def stop(self):
        """Stop playback. What was played is not recorded anywhere: coverage
        is what the annotator declares, not what the speakers emitted."""
        if sd is not None:
            sd.stop()
        self._play_span = None
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    def _start_timer(self):
        self._timer = self.fig.canvas.new_timer(interval=100)
        self._timer.add_callback(self._tick)
        self._timer.start()

    def _tick(self):
        if self._play_span is None:
            return

        t0, t1 = self._play_span
        at = t0 + (time.time() - self._play_t0) * self.speed
        if at >= t1:
            self.stop()
            self.draw()
            return

        self.cursor = at
        self.cursor_line.set_xdata([at, at])
        self.fig.canvas.draw_idle()

    # -- editing ---------------------------------------------------------

    def checkpoint(self):
        self.undo_stack.append((copy.deepcopy(self.ann.events),
                                list(self.ann.reviewed), self.ann.complete))
        del self.undo_stack[:-50]

    def undo(self):
        if not self.undo_stack:
            print('nothing to undo', flush=True)
            return

        self.ann.events, self.ann.reviewed, self.ann.complete = self.undo_stack.pop()
        self.ann.dirty = True
        self.selected = None
        self._sync_check()
        self.autosave()
        self.draw()

    def _on_span(self, a, b):
        if b - a < 0.03:
            return

        self.checkpoint()
        self.selected = self.ann.add_event(a, b, 'call')
        self.autosave()
        self.draw()

    def _on_click(self, event):
        if event.inaxes not in (self.ax_spec, self.ax_cand) or event.xdata is None:
            return

        if event.button == 3:
            self.cursor = float(event.xdata)
            self.selected = self.ann.event_at(self.cursor, tolerance=0.05)
            self.draw()
            return

        # A double click is how a visible call gets marked: no dragging, the
        # edges come from the envelope so they match the drag-free convention
        # used everywhere else.
        if event.dblclick and event.button == 1:
            t = float(event.xdata)
            self.cursor = t
            existing = self.ann.event_at(t, tolerance=0.02)
            if existing is not None:
                self.selected = existing
                self.draw()
                return

            self.checkpoint()
            a, b = self.envelope.refine(t - 0.1, t + 0.1)
            self.selected = self.ann.add_event(a, b, 'call')
            self.autosave()
            self.draw()

    def nearest_candidate(self, t, targets_only=True):
        pool = self.target_candidates if targets_only else self.candidates
        if not pool:
            return None

        return min(pool, key=lambda c: abs(0.5 * (c['t_start'] + c['t_stop']) - t))

    # -- navigation ------------------------------------------------------

    def goto(self, t, centre=False):
        t = float(np.clip(t, 0, max(0.0, self.duration - 0.01)))
        self.t0 = max(0.0, (t - self.page / 2) if centre else t)
        self.t0 = min(self.t0, max(0.0, self.duration - self.page))
        self.cursor = t
        self.draw()

    def step_candidate(self, forward=True):
        if not self.target_candidates:
            print('no kingfisher candidates in this recording', flush=True)
            return

        times = [c['t_start'] for c in self.target_candidates]
        later = [t for t in times if t > self.cursor + 0.01] if forward else \
                [t for t in times if t < self.cursor - 0.01]
        if not later:
            print('no further candidate that way', flush=True)
            return

        self.goto(min(later) if forward else max(later), centre=True)

    # -- persistence -----------------------------------------------------

    def save(self):
        self.stop()
        path = self.ann.save(ann.annotation_path(self.filename, self.out_dir))
        state = 'done' if self.ann.complete else \
            f'{self.ann.examined_seconds:.0f} s marked, NOT done'
        print(f'saved {path}  ({self.ann.count("call")} calls, {state})', flush=True)

    def autosave(self):
        self.ann.save(ann.annotation_path(self.filename, self.out_dir))

    def next_in_queue(self):
        if not self.queue:
            print('queue is empty', flush=True)
            return

        if not self.ann.complete:
            # not refused: a recording can be left half done on purpose. But
            # only the finished ones count, so say so before it scrolls away.
            print(f'note: {self.filename} is not ticked done, so it will not '
                  f'count towards the evaluation hours', flush=True)
        self.save()
        self.open(self.queue.pop(0))

    # -- keys ------------------------------------------------------------

    def _on_key(self, event):
        k = event.key
        if k == 'd':
            self.toggle_complete()
        elif k == 'e':
            self.checkpoint()
            self.ann.mark_reviewed(0.0, max(self.cursor, self.t0 + self.page))
            self.autosave()
            self.draw()
        elif k == ' ':
            if self._play_span is not None:
                self.stop()
                self.draw()
            else:
                self.play(self.t0, self.t0 + self.page)
        elif k == 'enter':
            if self.selected is not None:
                self.play(self.selected['t_start'] - 0.3,
                          self.selected['t_stop'] + 0.3)
            else:
                c = self.nearest_candidate(self.cursor)
                if c is not None:
                    self.play(c['t_start'] - 0.3, c['t_stop'] + 0.3)
        elif k == 'f':
            self.filtered = not self.filtered
            self._title()
            self.fig.canvas.draw_idle()
        elif k == 'x':
            self.speed = 1.0 if self.speed != 1.0 else 2.0
            self._title()
            self.fig.canvas.draw_idle()
        elif k in ('.', 'right'):
            self.goto(self.t0 + self.page * 0.9)
        elif k in (',', 'left'):
            self.goto(self.t0 - self.page * 0.9)
        elif k == 'n':
            self.step_candidate(True)
        elif k == 'b':
            self.step_candidate(False)
        elif k == 'm':
            nxt = self.ann.next_unreviewed(self.t0 + 0.01)
            if nxt is None:
                print('nothing left unmarked in this recording', flush=True)
            else:
                self.goto(nxt)
        elif k == 'a':
            c = self.nearest_candidate(self.cursor)
            if c is not None:
                self.checkpoint()
                a, b = self.envelope.refine(c['t_start'], c['t_stop'])
                self.selected = self.ann.add_event(a, b, 'call')
                self.autosave()
                self.draw()
        elif k == 's' and self.selected is not None:
            self.checkpoint()
            a, b = self.envelope.refine(self.selected['t_start'],
                                        self.selected['t_stop'])
            self.selected['t_start'], self.selected['t_stop'] = a, b
            self.ann.events.sort(key=lambda e: e['t_start'])
            self.ann.dirty = True
            self.autosave()
            self.draw()
        elif k in ('c', 'u', 'o') and self.selected is not None:
            self.checkpoint()
            self.selected['label'] = {'c': 'call', 'u': 'uncertain',
                                      'o': 'other'}[k]
            self.ann.dirty = True
            self.autosave()
            self.draw()
        elif k in ('delete', 'backspace') and self.selected is not None:
            self.checkpoint()
            self.ann.remove_event(self.selected)
            self.selected = None
            self.autosave()
            self.draw()
        elif k == 'z':
            self.undo()
        elif k == 'r':
            self.checkpoint()
            self.ann.mark_reviewed(self.t0, min(self.t0 + self.page, self.duration))
            self.autosave()
            self.draw()
        elif k == 'R':
            self.checkpoint()
            self.ann.unmark_reviewed(self.t0, min(self.t0 + self.page, self.duration))
            self.autosave()
            self.draw()
        elif k in ('+', '='):
            self.page = min(120.0, self.page * 1.5)
            self.draw()
        elif k == '-':
            self.page = max(2.0, self.page / 1.5)
            self.draw()
        elif k == 'up':
            self.clim_lo = min(95.0, self.clim_lo + 3)
            self.draw()
        elif k == 'down':
            self.clim_lo = max(1.0, self.clim_lo - 3)
            self.draw()
        elif k == 'v':
            self.whiten = not self.whiten
            print('colour scale: ' + ('each frequency against its own noise floor'
                                      if self.whiten else 'one scale for the page'),
                  flush=True)
            self.draw()
        elif k == 'tab':
            self.next_in_queue()
        elif k == 'w':
            self.save()
        elif k == 'h':
            print(__doc__)
        elif k == 'q':
            self.save()
            plt.close(self.fig)


# --------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--recording', help='SITE_YYYYMMDD_HHMMSS.flac')
    p.add_argument('--queue', type=Path,
                   help='CSV with a filename column, as written by '
                        'choose_annotation_recordings.py')
    p.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    p.add_argument('--detections', type=Path, default=None,
                   help='default: the merged BirdNET survey on the bucket')
    p.add_argument('--no-candidates', action='store_true',
                   help='do not load BirdNET at all, for a blind pass')
    p.add_argument('--annotator', default=None, help='recorded in the JSON')
    p.add_argument('--page', type=float, default=PAGE_SECONDS)
    p.add_argument('--include-done', action='store_true',
                   help='keep recordings already ticked done in the queue. By '
                        'default they are skipped, since a session resumed the '
                        'next day should open the next unfinished recording '
                        'rather than make you tab past the finished ones')
    args = p.parse_args()

    queue = []
    if args.queue is not None:
        queue = list(pd.read_csv(args.queue)['filename'])

        if not args.include_done:
            done = []
            for name in list(queue):
                path = ann.annotation_path(name, args.out_dir)
                if path.exists() and ann.Annotation.load(path).complete:
                    done.append(name)
                    queue.remove(name)
            if done:
                print(f'skipping {len(done)} recording(s) already done, '
                      f'{len(queue)} left', flush=True)
        if not queue:
            print('every recording in the queue is done.')
            print(ann.coverage_table(args.out_dir).to_string(index=False))
            return

    if args.recording:
        queue.insert(0, args.recording)
    if not queue:
        p.error('give --recording or --queue')

    detections = None
    if not args.no_candidates:
        print('loading the BirdNET survey ...', flush=True)
        detections = ann.load_detections(args.detections)
        print(f'  {len(detections)} detections', flush=True)

    first, rest = queue[0], queue[1:]
    app = Annotator(first, args.out_dir, detections=detections, queue=rest,
                    annotator=args.annotator, page=args.page)
    print(__doc__)
    plt.show()

    done = ann.coverage_table(args.out_dir)
    if len(done):
        print('\n--- annotated so far ---')
        print(done[['filename', 'complete', 'examined_s', 'calls',
                    'uncertain']].to_string(index=False))
        tot = ann.evaluation_hours(args.out_dir)
        print(f"\nfinished recordings: {tot['recordings']}, {tot['hours']:.2f} h, "
              f"{tot['calls']} calls ({tot['uncertain']} uncertain)")
        unfinished = int((~done['complete']).sum())
        if unfinished:
            print(f"{unfinished} recording(s) not ticked done and not counted")


if __name__ == '__main__':
    main()
