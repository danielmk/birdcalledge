# -*- coding: utf-8 -*-
"""
Hand annotation of whole recordings, for the continuous evaluation.

Every other dataset in this project is a pile of 2.5 s windows, each one
scored on its own. That can say how often a window containing a call makes the
readout fire, and it is useless for the question an ecologist actually asks:
if I leave this device running for an hour, how many times does it tell me
something, and how many of those are kingfishers. Answering that needs audio
annotated end to end -- every call marked, and, just as importantly, a record
of which stretches were listened to at all.

That second part is what this module is built around. A file holding no events
is ambiguous on its own: it could be ten quiet minutes, or ten minutes nobody
ever opened. So an annotation stores two things, events and how much of the
recording was examined, and only the examined time counts towards the
denominator of a false-positives-per-hour figure.

Examined time is something the annotator states, not something the tool infers.
Most calls are obvious in the spectrogram and get marked by eye in a fraction
of the time listening would take, so "played to the end" would badly understate
the work and make the honest denominator the slow one. An annotation is
therefore either complete -- the annotator is done with the whole file -- or
carries the intervals they explicitly marked, for a recording left half
finished. examined_seconds is the quantity analysis should use; it reads the
flag first and falls back to the intervals.

Candidates from the BirdNET survey seed the work so that confirming is cheap,
but they are a starting point and not the ground truth -- the point of the
exercise is to catch what BirdNET missed as well as what it invented.

The interactive front end is scripts/annotate_recording.py. This module holds
the data model, the file format and the recording selection, so that analysis
code can read annotations without importing anything that draws.
"""
import datetime
import json
import os
import platform
import re
import warnings

import numpy as np
import pandas as pd

from . import config
from . import folds

#: what a marked event can be called. 'call' is a Ruddy Kingfisher call the
#: annotator is sure of; 'uncertain' is one they are not, and is reported
#: separately rather than silently counted either way; 'other' marks a sound
#: worth remembering (a confusable species, a chainsaw) without claiming it is
#: the target.
LABELS = ('call', 'uncertain', 'other')

TARGET_SPECIES = 'Ruddy Kingfisher'

#: the call band, used for the band-limited playback that makes a faint call
#: audible over cicadas, and drawn on the spectrogram as a guide
CALL_BAND = (1200.0, 2500.0)

FILENAME_RE = re.compile(r'([A-Za-z0-9]+)_(\d{8})_(\d{6})')

#: The site-grouped folds, re-exported so that the annotation scripts can keep
#: asking this module for them. They are defined in birdcalledge.folds, which
#: the dataset builder uses too.
SITE_FOLDS = folds.SITE_FOLDS
CONTINUOUS_FOLD = folds.CONTINUOUS_FOLD
fold_sites = folds.fold_sites
site_fold = folds.site_fold

#: bumped when the JSON gains or changes a field, so an older reader can say
#: so rather than quietly ignoring what it does not understand
FORMAT_VERSION = 1


# --------------------------------------------------------------------------
# where things are
# --------------------------------------------------------------------------

def parse_filename(filename):
    """('YONAFR', datetime) from 'YONAFR_20210731_070000.flac'."""
    base = os.path.basename(str(filename).replace('\\', '/'))
    m = FILENAME_RE.match(base)
    if m is None:
        raise ValueError(f"{base!r} is not SITE_YYYYMMDD_HHMMSS")

    site, date, tod = m.groups()

    return site, datetime.datetime.strptime(date + tod, '%Y%m%d%H%M%S')


def recording_path(filename, raw_root=None):
    """Where a recording lives, from its name alone.

    Without raw_root: a local copy in data/raw_audio (config.raw_audio_dir),
    flat or as SITE/YEAR/name, if there is one; otherwise the archive on the
    bucket. The archive is SITE/YEAR/SITE_YYYYMMDD_HHMMSS.flac, so the name
    carries everything needed and no directory listing is required.
    """
    site, when = parse_filename(filename)
    base = os.path.basename(str(filename))
    if raw_root is None:
        for local in (config.raw_audio_dir / base,
                      config.raw_audio_dir / site / str(when.year) / base):
            if local.exists():
                return local
        raw_root = config.okeon_bucket

    return raw_root / site / str(when.year) / base


def annotation_path(filename, out_dir):
    """The annotation file for a recording: one JSON per recording."""
    base = os.path.basename(str(filename))
    stem = base.rsplit('.', 1)[0]

    return out_dir / f'{stem}.json'


# --------------------------------------------------------------------------
# BirdNET candidates
# --------------------------------------------------------------------------

def load_detections(path=None, species=None):
    """The merged BirdNET survey, optionally narrowed to one species.

    32 MB of CSV, so it is worth loading once and passing the frame around
    rather than reading it per recording.
    """
    path = (config.birdnet_bucket / 'all_detections.csv') if path is None else path
    det = pd.read_csv(path)
    if species is not None:
        det = det[det['Species_Name'] == species]

    return det.reset_index(drop=True)


def candidates(detections, filename, species=None):
    """The detections for one recording, as a list of dicts sorted by time.

    These seed the annotation. A "candidate" is a claim by BirdNET that
    something is at this time; the annotator decides what it really was.
    """
    base = os.path.basename(str(filename))
    sel = detections[detections['Filename'] == base]
    if species is not None:
        sel = sel[sel['Species_Name'] == species]

    out = [
        {
            't_start': float(r['Time_start']),
            't_stop': float(r['Time_End']),
            'species': str(r['Species_Name']),
            'confidence': float(r['Confidence']),
        }
        for _, r in sel.iterrows()
    ]

    return sorted(out, key=lambda c: c['t_start'])


# --------------------------------------------------------------------------
# the annotation itself
# --------------------------------------------------------------------------

class CallEnvelope:
    """The call-band envelope of a whole recording, and its noise floor.

    Marked events get their edges from where this envelope rises above the
    noise, which is the rule the training windows were cut with
    (process_sample_extraction.py): bandpass to the call band, rectify, smooth,
    and keep what stands k robust standard deviations above the median.

    The noise floor is measured once over the whole recording, and that is not
    a detail. Measuring it instead over a window around the event drags the
    median and the MAD up with the call whenever the call fills much of that
    window, so the threshold lands near the call's own peak and only its
    loudest moment survives. The same call then comes out 0.08 s wide when
    marked with a double click and 0.5 s wide when accepted from a 3 s BirdNET
    box. A noise floor belongs to the recording, so it is estimated from the
    recording, and the answer depends on the call rather than on how the
    question was asked.

    The envelope is built on audio decimated to about 5.5 kHz: the band tops
    out at 2500 Hz, so nothing is lost, and ten minutes becomes a few megabytes
    that can be refined against instantly.
    """

    def __init__(self, audio, sr, band=CALL_BAND, smooth_ms=50, headroom=2.5):
        from scipy.ndimage import uniform_filter1d
        from scipy.signal import butter, resample_poly, sosfiltfilt

        audio = np.asarray(audio, dtype=np.float32)
        decimate = max(1, int(sr // (headroom * band[1])))
        if decimate > 1:
            audio = resample_poly(audio, 1, decimate)
            sr = sr / decimate

        self.rate = float(sr)
        self._runs = {}
        sos = butter(4, list(band), btype='band', fs=self.rate, output='sos')
        env = np.abs(sosfiltfilt(sos, audio))
        self.env = uniform_filter1d(
            env, max(1, int(smooth_ms * 1e-3 * self.rate))).astype(np.float32)

        self.median = float(np.median(self.env))
        self.mad = float(np.median(np.abs(self.env - self.median)) * 1.4826)

    def threshold(self, k=4.0):
        return self.median + k * self.mad

    def snr(self, t_start, t_stop):
        """How far the sound in [t_start, t_stop) stands above the noise, in dB.

        The point of marking every call however faint is that difficulty
        becomes a measured covariate rather than a judgement, so detection can
        be reported against it. That only works if every mark carries this
        number, and it has to be the same number for every annotator, which is
        why it is read off the recording's own noise floor rather than asked
        of the person marking.
        """
        i0 = int(float(t_start) * self.rate)
        i1 = max(int(float(t_stop) * self.rate), i0 + 2)
        chunk = self.env[max(0, i0):min(len(self.env), i1)]
        if not len(chunk) or not self.median > 0:
            return float('nan')

        return float(20 * np.log10(chunk.max() / self.median))

    def runs(self, k=4.0, bridge=0.08):
        """(start, stop) of every stretch standing above the threshold.

        Runs closer together than bridge seconds are joined. A kingfisher call
        is one sound, but its envelope dips: the amplitude wavers enough
        part-way through that it drops under the threshold for a few tens of
        milliseconds and the call arrives here as two runs with a notch
        between them. A click landing in that notch would then snap to
        whichever half is nearer rather than to the call. Bridging treats a
        brief dip as part of the sound, which is what it is.

        Scanning the whole recording costs more than a keystroke should, and
        the threshold does not move while a file is open, so the answer is
        kept. Starts are held separately as an array, to find the runs near a
        time by bisection instead of by filtering the list.
        """
        key = (k, bridge)
        if key in self._runs:
            return self._runs[key]

        above = self.env > self.threshold(k)
        out = []
        if above.any():
            edges = np.flatnonzero(np.diff(above.astype(np.int8)))
            starts = np.r_[0, edges + 1][np.r_[above[0], above[edges + 1]]]
            stops = np.r_[edges + 1, len(above)][np.r_[above[edges], above[-1]]]
            out = merge_intervals(
                [(a / self.rate, b / self.rate) for a, b in zip(starts, stops)],
                gap=bridge)

        self._runs[key] = out
        self._starts = {**getattr(self, '_starts', {}),
                        key: np.array([a for a, _ in out])}

        return out

    def refine(self, t_start, t_stop, k=4.0, max_gap=1.0, search=4.0,
               min_duration=0.08, bridge=0.08, fallback_duration=0.35):
        """Tighten a coarse interval onto the sound it points at.

        Returns the interval unchanged when nothing within max_gap of it
        clears the threshold, which is the honest answer for a BirdNET
        candidate that is only noise.

        When the nearest run is shorter than min_duration the envelope has not
        found the call, and a window of fallback_duration is placed on the
        caller's own interval instead. A faint call need not clear a threshold
        set four robust deviations above the noise: the first annotated
        recording holds one at 307.0 s that a person saw plainly in the
        spectrogram and whose envelope pokes over the line for four
        milliseconds, at 1.01 times the threshold. Snapping to that gives a
        sliver, and widening the sliver only gives a shorter sliver. Marking
        roughly where the person clicked, at about the width of a real call,
        is both more useful and more honest -- the edges are then admittedly
        nominal rather than measured, and the annotator can drag them.
        """
        t_start, t_stop = float(t_start), float(t_stop)
        mid = 0.5 * (t_start + t_stop)

        runs = self.runs(k, bridge)
        starts = self._starts[(k, bridge)]
        lo = int(np.searchsorted(starts, mid - search))
        hi = int(np.searchsorted(starts, mid + search))
        near = [(a, b) for a, b in runs[max(0, lo - 1):hi + 1]
                if b > mid - search and a < mid + search]
        if not near:
            return t_start, t_stop

        # the run the caller meant: the one the interval overlaps, or failing
        # that the nearest, so a click a little off the call still lands on it
        overlap = [min(b, t_stop) - max(a, t_start) for a, b in near]
        if max(overlap) > 0:
            a, b = near[int(np.argmax(overlap))]
        else:
            gap = [max(a - mid, mid - b) for a, b in near]
            if min(gap) > max_gap:
                return t_start, t_stop
            a, b = near[int(np.argmin(gap))]

        if b - a < min_duration:
            a = mid - fallback_duration / 2
            b = mid + fallback_duration / 2

        return float(a), float(b)

    def __repr__(self):
        return (f"<CallEnvelope {len(self.env) / self.rate:.0f} s at "
                f"{self.rate:.0f} Hz, threshold {self.threshold():.2e}>")


def merge_intervals(intervals, gap=0.0):
    """Overlapping or touching intervals merged into the fewest that cover them.

    Reviewed time accumulates out of order as the annotator jumps around, so
    it has to be normalised before it can be summed.
    """
    iv = sorted((float(a), float(b)) for a, b in intervals if float(b) > float(a))
    if not iv:
        return []

    out = [list(iv[0])]
    for a, b in iv[1:]:
        if a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])

    return [tuple(x) for x in out]


class Annotation:
    """Events and reviewed intervals for one recording, saved as JSON.

    Nothing here knows about audio or about drawing; it is the state that
    survives the session. Every mutation marks the object dirty so the front
    end can autosave without having to track changes itself.
    """

    def __init__(self, filename, duration=None, annotator=None, sr=None):
        self.filename = os.path.basename(str(filename))
        self.duration = duration
        self.sr = sr
        self.annotator = annotator or os.environ.get('USERNAME') or 'unknown'
        self.events = []            # dicts: t_start, t_stop, label, note
        self.reviewed = []          # (t_start, t_stop), explicitly marked
        self.complete = False       # the annotator is done with the whole file
        self.created = _now()
        self.modified = self.created
        self.dirty = False

    # -- events ----------------------------------------------------------

    def add_event(self, t_start, t_stop, label='call', note=''):
        if label not in LABELS:
            raise ValueError(f"label must be one of {LABELS}, not {label!r}")

        t_start, t_stop = sorted((float(t_start), float(t_stop)))
        ev = {'t_start': t_start, 't_stop': t_stop, 'label': label, 'note': note}
        self.events.append(ev)
        self.events.sort(key=lambda e: e['t_start'])
        self._touch()

        return ev

    def remove_event(self, ev):
        if ev in self.events:
            self.events.remove(ev)
            self._touch()

    def event_at(self, t, tolerance=0.0):
        """The event covering time t, the nearest one within tolerance, or None."""
        inside = [e for e in self.events
                  if e['t_start'] - tolerance <= t <= e['t_stop'] + tolerance]
        if not inside:
            return None

        return min(inside, key=lambda e: abs(0.5 * (e['t_start'] + e['t_stop']) - t))

    def events_between(self, t0, t1):
        return [e for e in self.events if e['t_stop'] > t0 and e['t_start'] < t1]

    def count(self, label='call'):
        return sum(1 for e in self.events if e['label'] == label)

    def overlapping(self, labels=('call',)):
        """The marks that overlap at least one other mark.

        How often two Ruddy Kingfishers call over each other is worth knowing
        in its own right: a detector with a single readout reports that a
        kingfisher is calling, not how many, so every such pair is a call the
        system cannot be asked to find. Counting them is what turns that from
        a hand-wave into a stated limitation.
        """
        ev = sorted((e for e in self.events if e['label'] in labels),
                    key=lambda e: e['t_start'])
        hit = set()
        for i, a in enumerate(ev):
            for b in ev[i + 1:]:
                if b['t_start'] >= a['t_stop']:
                    break
                hit.add(id(a))
                hit.add(id(b))

        return [e for e in ev if id(e) in hit]

    def call_periods(self, labels=('call',), gap=0.0):
        """The marked calls merged into stretches, for scoring a detector.

        Two Ruddy Kingfishers answering each other overlap, and the marks
        record that because it is what happened. A detector with one readout
        cannot: it says "a kingfisher is calling now", not how many. Recall
        therefore has to be counted against these merged stretches, or two
        birds calling at once would be scored as one hit and one miss however
        well the network did.

        The marks stay the biological record -- call counts, call rates, how
        many birds are present. This is only the denominator for detection.
        """
        return merge_intervals([(e['t_start'], e['t_stop']) for e in self.events
                                if e['label'] in labels], gap=gap)

    # -- coverage --------------------------------------------------------

    def set_complete(self, complete=True):
        """Say whether the whole recording has been gone through.

        This is the normal way a recording is signed off: the annotator looks
        through it, marks what is there, and ticks it done. The interval
        machinery below exists for the recording that gets abandoned halfway.
        """
        self.complete = bool(complete)
        self._touch()

        return self.complete

    def mark_reviewed(self, t_start, t_stop):
        """Record that a stretch was gone through, for a part-finished file."""
        if t_stop <= t_start:
            return

        self.reviewed = merge_intervals(self.reviewed + [(t_start, t_stop)], gap=0.05)
        self._touch()

    def unmark_reviewed(self, t_start, t_stop):
        """Take a stretch back out of the examined time."""
        out = []
        for a, b in self.reviewed:
            if b <= t_start or a >= t_stop:
                out.append((a, b))
                continue
            if a < t_start:
                out.append((a, t_start))
            if b > t_stop:
                out.append((t_stop, b))

        self.reviewed = merge_intervals(out)
        self._touch()

    @property
    def reviewed_seconds(self):
        """The explicitly marked intervals only, ignoring the complete flag."""
        return sum(b - a for a, b in self.reviewed)

    @property
    def examined_seconds(self):
        """Seconds of audio this recording contributes to a per-hour rate.

        The whole duration once the annotator has ticked the file done,
        otherwise whatever they marked by hand.
        """
        if self.complete and self.duration:
            return float(self.duration)

        return self.reviewed_seconds

    @property
    def fraction_examined(self):
        if not self.duration:
            return float('nan')

        return self.examined_seconds / self.duration

    def is_reviewed(self, t0, t1):
        """True if the whole of [t0, t1) has been examined."""
        if self.complete:
            return True

        remaining = [(t0, t1)]
        for a, b in self.reviewed:
            nxt = []
            for x, y in remaining:
                if b <= x or a >= y:
                    nxt.append((x, y))
                    continue
                if x < a:
                    nxt.append((x, a))
                if y > b:
                    nxt.append((b, y))
            remaining = nxt

        return not any(y - x > 1e-6 for x, y in remaining)

    def next_unreviewed(self, t):
        """The start of the first unexamined moment at or after t, or None."""
        if self.duration is None or self.complete:
            return None

        cur = max(0.0, float(t))
        for a, b in self.reviewed:
            if b <= cur:
                continue
            if a > cur:
                return cur
            cur = b

        return cur if cur < self.duration else None

    # -- persistence -----------------------------------------------------

    def _touch(self):
        self.dirty = True
        self.modified = _now()

    def to_dict(self):
        return {
            'format_version': FORMAT_VERSION,
            'filename': self.filename,
            'duration': self.duration,
            'sr': self.sr,
            'annotator': self.annotator,
            'created': self.created,
            'modified': self.modified,
            'target_species': TARGET_SPECIES,
            'events': self.events,
            'complete': self.complete,
            'reviewed': [list(x) for x in self.reviewed],
            'examined_seconds': self.examined_seconds,
        }

    def save(self, path):
        """Write the JSON, via a temporary file so a crash cannot truncate it."""
        path = _as_path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + '.tmp')
        with open(tmp, 'w', encoding='utf-8') as handle:
            json.dump(self.to_dict(), handle, indent=1, ensure_ascii=False)
        os.replace(tmp, path)
        self.dirty = False

        return path

    @classmethod
    def load(cls, path):
        path = _as_path(path)
        with open(path, encoding='utf-8') as handle:
            d = json.load(handle)

        if d.get('format_version', 1) > FORMAT_VERSION:
            warnings.warn(f"{path.name} was written by a newer format "
                          f"(v{d['format_version']} > v{FORMAT_VERSION})")

        a = cls(d['filename'], duration=d.get('duration'),
                annotator=d.get('annotator'), sr=d.get('sr'))
        a.events = list(d.get('events', []))
        a.reviewed = merge_intervals(d.get('reviewed', []))
        a.complete = bool(d.get('complete', False))
        a.created = d.get('created', a.created)
        a.modified = d.get('modified', a.modified)
        a.dirty = False

        return a

    @classmethod
    def load_or_new(cls, filename, out_dir, duration=None, annotator=None, sr=None):
        """Pick up where the last session left off, or start a fresh one."""
        path = annotation_path(filename, _as_path(out_dir))
        if path.exists():
            a = cls.load(path)
            if duration is not None:
                a.duration = a.duration or duration
            if sr is not None:
                a.sr = a.sr or sr
            if annotator:
                a.annotator = annotator
            return a

        return cls(filename, duration=duration, annotator=annotator, sr=sr)

    def __repr__(self):
        state = 'done' if self.complete else f'{self.examined_seconds:.0f} s examined'

        return f"<Annotation {self.filename}: {self.count('call')} calls, {state}>"


# --------------------------------------------------------------------------
# reading a whole directory of them back
# --------------------------------------------------------------------------

def load_all(out_dir):
    """Every annotation in a directory, as a list."""
    out_dir = _as_path(out_dir)

    return [Annotation.load(p) for p in sorted(out_dir.glob('*.json'))]


def events_table(out_dir, with_snr=False, raw_root=None):
    """One row per marked event, with the site and time of the recording.

    with_snr opens each recording and measures how far every mark stands above
    that recording's noise floor. It is off by default because it reads the
    audio -- about a second per ten-minute file -- and most callers only want
    the times. It is not stored in the annotation files: it is derived from
    the audio and the envelope code, and a stored copy would quietly go stale
    if either changed.
    """
    rows = []
    for a in load_all(out_dir):
        site, when = parse_filename(a.filename)
        env = None
        if with_snr and a.events:
            import soundfile as sf

            x, sr = sf.read(str(recording_path(a.filename, raw_root)),
                            dtype='float32', always_2d=True)
            env = CallEnvelope(x.mean(axis=1), sr)
        for e in a.events:
            row = {'filename': a.filename, 'site': site, 'datetime': when,
                   'annotator': a.annotator, **e}
            if env is not None:
                row['snr_db'] = env.snr(e['t_start'], e['t_stop'])
            rows.append(row)

    cols = ['filename', 'site', 'datetime', 'annotator',
            't_start', 't_stop', 'label', 'note']

    return pd.DataFrame(rows, columns=cols + (['snr_db'] if with_snr else []))


def coverage_table(out_dir):
    """One row per recording: how much of it was examined, and what was found.

    This is the denominator for a per-hour rate. Summing 'examined_s' over the
    held-out recordings gives the hours of evidence behind the number. A
    part-finished recording contributes what was marked; use complete_only to
    drop it rather than trusting a partial sweep.
    """
    rows = []
    for a in load_all(out_dir):
        site, when = parse_filename(a.filename)
        rows.append({
            'filename': a.filename, 'site': site, 'datetime': when,
            'annotator': a.annotator, 'complete': a.complete,
            'duration_s': a.duration, 'examined_s': a.examined_seconds,
            'fraction_examined': a.fraction_examined,
            'calls': a.count('call'), 'uncertain': a.count('uncertain'),
            'other': a.count('other'),
            # what a single-readout detector can be scored against, and how
            # many calls are lost to another call happening at the same time
            'periods': len(a.call_periods()),
            'overlapping': len(a.overlapping()),
        })

    return pd.DataFrame(rows)


def evaluation_hours(out_dir, complete_only=True):
    """Hours of annotated audio and the calls in them, for a per-hour rate.

    complete_only is the default because a half-finished recording is the one
    case where the marked intervals and the events can disagree: a call may
    have been marked in a stretch that was never signed off.
    """
    cov = coverage_table(out_dir)
    if complete_only:
        cov = cov[cov['complete']]

    return {
        'recordings': len(cov),
        'hours': float(cov['examined_s'].sum()) / 3600.0,
        'calls': int(cov['calls'].sum()) if len(cov) else 0,
        'uncertain': int(cov['uncertain'].sum()) if len(cov) else 0,
    }


def export_audacity(annotation, path):
    """Audacity / Raven label track, for checking the work in another tool."""
    path = _as_path(path)
    with open(path, 'w', encoding='utf-8') as handle:
        for e in annotation.events:
            handle.write(f"{e['t_start']:.4f}\t{e['t_stop']:.4f}\t{e['label']}\n")

    return path


# --------------------------------------------------------------------------
# which recordings to annotate
# --------------------------------------------------------------------------

def used_recordings(dataset_path=None):
    """Recordings that contributed a window to the extracted dataset.

    A recording that trained the network cannot also measure it, so these are
    excluded from the continuous evaluation set.
    """
    import tables

    dataset_path = ((config.okeon_bucket / 'dataset.h5')
                    if dataset_path is None else dataset_path)
    with tables.open_file(str(dataset_path), mode='r') as f:
        fn = f.root.train.samples.col('filename')

    return {os.path.basename(s.decode() if isinstance(s, bytes) else s) for s in fn}


def archive_recordings(sites, raw_root=None):
    """Every recording the archive holds for these sites, by name.

    The detections table is not a substitute. A recording in which BirdNET
    found nothing at all never appears in it, and those are exactly the quiet
    stretches a false-alarm rate most needs to cover -- outside the calling
    season and away from dawn they are the majority. Drawing from the table
    instead would silently restrict the evaluation to audio something was
    already singing in.
    """
    raw_root = config.okeon_bucket if raw_root is None else raw_root
    out = []
    for site in sites:
        out += [p.name for p in (raw_root / site).glob('*/*.flac')]

    return sorted(out)


def choose_recordings(detections, sites, n_per_site=4, exclude=(), seed=0,
                      months=(4, 5, 6, 7, 8), hours=(5, 6, 7, 8),
                      activity='mixed', species=TARGET_SPECIES, pool=None):
    """Pick recordings for the continuous evaluation, spread over time.

    Picking the recordings with the most kingfisher detections would measure
    the detector on a dawn chorus and nothing else, and the false-positive
    rate that matters most is the one on the long quiet stretches. So
    'activity' chooses what the selection is for:

      'mixed'  -- half with detections, half without, which is what a day of
                  deployment mostly looks like,
      'calls'  -- only recordings BirdNET found the target in, for measuring
                  recall at a sensible cost per annotated hour,
      'quiet'  -- only recordings it did not, for measuring false alarms.

    Recordings are drawn at random within each site rather than chosen, so the
    selection carries no judgement about which ones look promising.
    """
    rng = np.random.default_rng(seed)
    exclude = set(exclude)

    det = detections[detections['Site'].isin(list(sites))]
    with_target = set(det.loc[det['Species_Name'] == species, 'Filename'])

    # The pool is every recording there is, not every recording BirdNET spoke
    # about; the table is only used to tell the two activity classes apart.
    names = archive_recordings(sites) if pool is None else list(pool)
    stamped = [(f, parse_filename(f)[1]) for f in names]
    all_files = {f for f, w in stamped
                 if w.month in set(months) and w.hour in set(hours)}

    # At most one recording per site and day. Consecutive hours of the same
    # morning at the same site are the same bird in the same weather, so they
    # are not two independent samples of anything, and counting them as two
    # would overstate how much the evaluation covers.
    by_day = {}
    for f in sorted(all_files - exclude):
        site, when_f = parse_filename(f)
        by_day.setdefault((site, when_f.date()), []).append(f)
    all_files = {fs[rng.integers(len(fs))] if len(fs) > 1 else fs[0]
                 for fs in by_day.values()}

    picked = []
    for site in sites:
        here = {f for f in all_files if f.startswith(site + '_')} - exclude
        calls = sorted(here & with_target)
        quiet = sorted(here - with_target)

        if activity == 'calls':
            pools = [(calls, n_per_site)]
        elif activity == 'quiet':
            pools = [(quiet, n_per_site)]
        else:
            half = n_per_site // 2
            pools = [(calls, n_per_site - half), (quiet, half)]

        for pool, k in pools:
            if not pool:
                continue
            take = rng.choice(pool, size=min(k, len(pool)), replace=False)
            for f in take:
                n_target = int(((det['Filename'] == f)
                                & (det['Species_Name'] == species)).sum())
                picked.append({'filename': str(f), 'site': site,
                               'datetime': parse_filename(f)[1],
                               'birdnet_target_detections': n_target})

    return pd.DataFrame(picked).sort_values(['site', 'datetime']).reset_index(drop=True)


# --------------------------------------------------------------------------

def _now():
    return datetime.datetime.now().replace(microsecond=0).isoformat()


def _as_path(p):
    import pathlib

    return p if isinstance(p, pathlib.Path) else pathlib.Path(str(p))
