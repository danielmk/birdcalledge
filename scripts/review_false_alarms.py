# -*- coding: utf-8 -*-
"""
Listen to a network's false alarms on the annotated recordings and say what
each one is.

evaluate_annotated.py counts the alarms that start near no marked call; this
puts each in front of you, ten seconds of spectrogram around it with the
readout underneath, and plays it. You name the sound. The names are written as
you go to data/evaluation/false_alarm_review.csv, so the work survives a quit
and resumes where it stopped.

The alarms come in a fixed random order (--seed), not in time order. A partial
review is then a random sample, and the share of each kind of sound in it is
an estimate for the whole set rather than for the first minutes of one file.

Naming
------
  1 - 9      one of the names listed at the bottom; the next alarm opens
  typing     click the box, type a new name, press enter; it joins the list
The list starts with two names that matter beyond this review:
  'kingfisher (missed)' a call the annotation does not have: the annotation
                        should get it, and the alarm is not false
  'nothing audible'     no sound you can pick out

Keys
----
  space      play again
  f          band-limited playback (1200-2500 Hz) / full band
  right left next / previous alarm without naming
  backspace  remove the name from this alarm
  q          quit (everything is already saved)

Usage
-----
    python scripts/review_false_alarms.py --site KEMINFR

It reads the readout traces evaluate_annotated.py saved, so run that first for
the checkpoint you want to review.
"""

import argparse
import sys
import time
import types
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.widgets import TextBox
from scipy.signal import spectrogram

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from birdcalledge import annotation as ann
import annotate_recording as ar
import evaluate_annotated as ev

REVIEW = ev.out_dir / 'false_alarm_review.csv'
STARTING_NAMES = ['kingfisher (missed)', 'nothing audible']
HALF = 5.0          # seconds shown either side of the alarm
PLAY = (2.0, 2.5)   # seconds played before and after the alarm onset


def false_alarms(checkpoint, threshold, sites, args):
    """Every false alarm of this checkpoint at this threshold, at these sites."""
    saved = np.load(ev.out_dir / f'annotated_{Path(checkpoint).stem}_trace.npz')
    dt = float(saved['dt'])
    rows = []
    for a in ann.load_all(args.annotations):
        site, _ = ann.parse_filename(a.filename)
        if not a.complete or (sites and site not in sites):
            continue
        trace = saved[a.filename]
        runs, _, _, false = ev.classify(a, trace, dt, threshold, args)
        for t0, t1 in runs[false]:
            i0, i1 = int(t0 / dt), max(int(t1 / dt), int(t0 / dt) + 1)
            rows.append({'filename': a.filename, 'site': site,
                         't_start': round(float(t0), 3), 't_stop': round(float(t1), 3),
                         'peak': float(trace[i0:i1].max())})

    return pd.DataFrame(rows), saved, dt


class Reviewer:
    def __init__(self, alarms, traces, dt, checkpoint, threshold, reviewer):
        self.alarms = alarms.reset_index(drop=True)
        self.traces, self.dt = traces, dt
        self.checkpoint, self.threshold, self.reviewer = checkpoint, threshold, reviewer
        self.done = (pd.read_csv(REVIEW) if REVIEW.exists() else
                     pd.DataFrame(columns=['filename', 't_start', 't_stop', 'peak',
                                           'checkpoint', 'threshold', 'name',
                                           'reviewer', 'when']))
        used = [n for n in self.done['name'].dropna().unique() if n not in STARTING_NAMES]
        self.names = STARTING_NAMES + sorted(used)
        self.filtered = True
        self.audio = {}

        for k in [k for k in plt.rcParams if k.startswith('keymap.')]:
            plt.rcParams[k] = []
        self.fig = plt.figure(figsize=(14, 8))
        gs = self.fig.add_gridspec(2, 1, height_ratios=[5, 1.4], hspace=0.12,
                                   left=0.06, right=0.99, top=0.94, bottom=0.25)
        self.ax_spec = self.fig.add_subplot(gs[0])
        self.ax_trace = self.fig.add_subplot(gs[1], sharex=self.ax_spec)
        self.box = TextBox(self.fig.add_axes((0.18, 0.025, 0.5, 0.045)),
                           'new name  ', initial='')
        self.box.on_submit(self._typed)
        self.names_text = self.fig.text(0.06, 0.085, '', fontsize=9.5, va='bottom',
                                        family='monospace')
        self.fig.text(0.70, 0.03, 'space play   f band/full   <- -> move   '
                      'backspace unname   q quit', fontsize=8.5, color='0.35')
        self.fig.canvas.mpl_connect('key_press_event', self._on_key)

        self.i = self._first_unnamed()
        self.show()

    # -- state -----------------------------------------------------------

    def _key(self, row):
        return (row['filename'], round(float(row['t_start']), 3))

    def _name_of(self, row):
        hit = self.done[(self.done['filename'] == row['filename']) &
                        (np.isclose(self.done['t_start'].astype(float), row['t_start']))]
        return hit['name'].iloc[-1] if len(hit) else None

    def _first_unnamed(self):
        for i, row in self.alarms.iterrows():
            if self._name_of(row) is None:
                return i
        return len(self.alarms) - 1

    def _set_name(self, name):
        row = self.alarms.iloc[self.i]
        keep = ~((self.done['filename'] == row['filename']) &
                 (np.isclose(self.done['t_start'].astype(float), row['t_start'])))
        self.done = self.done[keep]
        if name is not None:
            self.done = pd.concat([self.done, pd.DataFrame([{
                **row[['filename', 't_start', 't_stop', 'peak']].to_dict(),
                'checkpoint': self.checkpoint, 'threshold': self.threshold,
                'name': name, 'reviewer': self.reviewer,
                'when': time.strftime('%Y-%m-%dT%H:%M:%S')}])], ignore_index=True)
            if name not in self.names:
                self.names.append(name)
        self.done.to_csv(REVIEW, index=False)

    # -- drawing ---------------------------------------------------------

    def _audio(self, filename):
        if filename not in self.audio:
            self.audio = {filename: ar.load_audio(ev.field_continuous.recording_path(filename))}
        return self.audio[filename]

    def show(self):
        row = self.alarms.iloc[self.i]
        x, sr = self._audio(row['filename'])
        t_on = float(row['t_start'])
        t0 = max(0.0, t_on - HALF)
        t1 = min(len(x) / sr, t_on + HALF)

        ax = self.ax_spec
        ax.clear()
        f, t, S = spectrogram(x[int(t0 * sr):int(t1 * sr)], fs=sr,
                              nperseg=ar.NPERSEG, noverlap=ar.NOVERLAP)
        sel = f <= ar.F_MAX
        db = 10 * np.log10(S[sel] + 1e-12)
        db = db - np.median(db, axis=1, keepdims=True)
        ax.imshow(db, origin='lower', aspect='auto', cmap='magma',
                  extent=(t0, t0 + t[-1], 0, f[sel][-1]),
                  vmin=np.percentile(db, 55), vmax=np.percentile(db, 99.8))
        for y in ann.CALL_BAND:
            ax.axhline(y, color='#67a9cf', lw=0.7, ls='--', alpha=0.8)
        ax.axvspan(t_on, float(row['t_stop']), color='w', alpha=0.12, lw=0)
        ax.axvline(t_on, color='w', lw=1.2)
        a = ann.Annotation.load(ann.annotation_path(row['filename'], ev.data_dir / 'annotations'))
        for e in a.events_between(t0, t1):
            for xe in (e['t_start'], e['t_stop']):
                ax.axvline(xe, color=ar.LABEL_COLOR[e['label']], lw=1.0)
        ax.set_xlim(t0, t1)
        ax.set_ylabel('Hz')

        name = self._name_of(row)
        n_named = len(self.done[self.done['filename'].isin(self.alarms['filename'])])
        ax.set_title(f"alarm {self.i + 1} of {len(self.alarms)}   |   {row['filename']}  "
                     f"{t_on:.1f} s   |   peak {row['peak']:.2f}   |   "
                     f"{'band' if self.filtered else 'full'}   |   "
                     f"{n_named} named   |   this one: {name or '-'}",
                     loc='left', fontsize=10.5,
                     color='#2a7a33' if name else '0.15')

        tr = self.traces[row['filename']]
        i0, i1 = int(t0 / self.dt), int(t1 / self.dt)
        axt = self.ax_trace
        axt.clear()
        axt.plot(np.arange(i0, i1) * self.dt, tr[i0:i1], color='0.2', lw=0.9)
        axt.axhline(self.threshold, color='#C70019', lw=0.8, ls='--')
        axt.axvline(t_on, color='0.5', lw=0.8)
        axt.set_ylabel('readout')
        axt.set_xlabel('time in recording (s)')

        self.names_text.set_text('   '.join(f'{k + 1} {n}' for k, n in enumerate(self.names[:9])))
        self.fig.canvas.draw_idle()
        self.play()

    def play(self):
        if ar.sd is None:
            print('sounddevice unavailable', flush=True)
            return
        row = self.alarms.iloc[self.i]
        x, sr = self._audio(row['filename'])
        t = float(row['t_start'])
        chunk = x[int(max(0, t - PLAY[0]) * sr):int((t + PLAY[1]) * sr)]
        if self.filtered:
            chunk = ar.bandpass(chunk, sr, *ann.CALL_BAND)
            peak = np.abs(chunk).max()
            if peak > 0:
                chunk = chunk * (0.9 / peak)
        ar.sd.stop()
        ar.sd.play(chunk, int(sr))

    # -- input -----------------------------------------------------------

    def move(self, step):
        self.i = int(np.clip(self.i + step, 0, len(self.alarms) - 1))
        self.show()

    def _typed(self, text):
        text = text.strip()
        if not text:
            return
        self.box.set_val('')
        self._set_name(text)
        print(f"  {self.alarms.iloc[self.i]['filename']} "
              f"{self.alarms.iloc[self.i]['t_start']:.1f} s: {text}", flush=True)
        self.move(1)

    def _on_key(self, event):
        if self.box.capturekeystrokes:
            return
        k = event.key
        if k == ' ':
            self.play()
        elif k == 'f':
            self.filtered = not self.filtered
            self.show()
        elif k in ('right', 'n'):
            self.move(1)
        elif k in ('left', 'b'):
            self.move(-1)
        elif k == 'backspace':
            self._set_name(None)
            self.show()
        elif k is not None and k.isdigit() and 1 <= int(k) <= min(9, len(self.names)):
            name = self.names[int(k) - 1]
            self._set_name(name)
            print(f"  {self.alarms.iloc[self.i]['filename']} "
                  f"{self.alarms.iloc[self.i]['t_start']:.1f} s: {name}", flush=True)
            self.move(1)
        elif k == 'q':
            ar.sd is not None and ar.sd.stop()
            plt.close(self.fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', default='synnetqatv14_wide4_epoch_2500.pt')
    ap.add_argument('--threshold', type=float, default=1.0)
    ap.add_argument('--site', action='append', default=None,
                    help='only these sites; repeatable (default all)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--reviewer', default=None)
    ap.add_argument('--merge', type=float, default=0.5)
    ap.add_argument('--early', type=float, default=0.25)
    ap.add_argument('--late', type=float, default=1.0)
    ap.add_argument('--annotations', default=str(ev.data_dir / 'annotations'))
    args = ap.parse_args()

    alarms, traces, dt = false_alarms(args.checkpoint, args.threshold, args.site, args)
    if alarms.empty:
        raise SystemExit('no false alarms to review')
    alarms = alarms.sample(frac=1.0, random_state=args.seed)
    print(f"{len(alarms)} false alarms of {args.checkpoint} at threshold "
          f"{args.threshold}{' at ' + ', '.join(args.site) if args.site else ''}; "
          f"names go to {REVIEW}", flush=True)
    print(alarms.groupby('filename').size().to_string(), flush=True)

    Reviewer(alarms, traces, dt, args.checkpoint, args.threshold, args.reviewer)
    plt.show()

    done = pd.read_csv(REVIEW) if REVIEW.exists() else pd.DataFrame()
    if len(done):
        mine = done.merge(alarms[['filename', 't_start']], on=['filename', 't_start'])
        print(f"\nnamed {len(mine)} of {len(alarms)}:")
        print(mine['name'].value_counts().to_string())


if __name__ == '__main__':
    main()
