# -*- coding: utf-8 -*-
"""
Build the site-split dataset: train, tune and test, grouped by site.

This replaces the random 90/10 split of windows. That split put 52% of the
test positives in recordings that also fed training, and left every site on
both sides, so a model could score well by recognising the place rather than
the call. Worse, the positives and the negatives had been collected from
different places and times altogether -- the calls from 20 sites in April to
September at dawn, the background windows from 3 sites with half of them in
winter and a third at night. A random forest given nothing but the site, month
and hour parsed out of the filename scores 0.935 balanced accuracy on that
test set, against the network's 0.960. Almost all of the task was solvable
without listening.

Three things change here.

  * Everything is grouped by site (birdcalledge.folds). Training, tuning and
    test sites are disjoint, so the test fold is a set of places the network
    has never heard.

  * The old 'None' background windows are dropped. They are the confounded
    ones, and under site grouping they are also unusable: they come from three
    sites, which fall in two folds, so three of the five folds would hold none
    at all. The context negatives replace them and are better -- a window from
    the same recording as a call, minutes away from it, has the same site, day,
    hour, weather and insects, and differs only in whether a kingfisher called.

  * Positives are kept by whether they are a correctly aligned call, not by how
    loud they are, and carry a measured signal-to-noise ratio instead
    (birdcalledge.data.call_snr_db). Quality 0 stays out, because those are
    the samples where there is no call or it is in the wrong place. Quality 1,
    2 and 3 all go in. The training threshold then becomes an explicit number
    that can be stated and varied, and detection can be reported against
    difficulty rather than as one accuracy on a subset judged easy by hand.

Species negatives are restricted to taxa that occur in Okinawa
(birdcalledge.okinawa). The audio behind an off-range label is real local sound
and makes a fine negative, but 41% of the negatives carried such a label and
their per-species rates are statements about birds that have never been to
Japan. Sites holding no usable call contribute nothing at all, in either
direction: a site that appeared only as a negative would reintroduce the
confound this split exists to remove.

Nothing is re-extracted. Every window, its audio and its spikes already exist
in the source files; this selects, measures and regroups them.

    python scripts/process_build_dataset.py
    python scripts/process_build_dataset.py --dry-run

@author: Daniel
"""

import argparse
import collections
import sys
import time
from pathlib import Path

import numpy as np
import tables

sys.path.insert(0, str(Path(__file__).parent.parent))

import birdcalledge
from birdcalledge import annotation as ann, data as bdata, folds, okinawa

RESULTS_DIR = Path(__file__).parent.parent / 'data'

POSITIVES = birdcalledge.config.okeon_bucket / 'dataset.h5'
CONTEXT = RESULTS_DIR / 'dataset_split_context.h5'
SPECIES = RESULTS_DIR / 'dataset_validation.h5'
OUT = RESULTS_DIR / 'dataset_folds.h5'

TARGET = 'Ruddy Kingfisher'
CONTEXT_SPECIES = 'Context noise'
NOISE_SPECIES = 'None'

#: quality ratings that mean "a correctly aligned Ruddy Kingfisher is here".
#: 0 means no call, or a call in the wrong place; the unrated are unknown.
GOOD_QUALITY = (1.0, 2.0, 3.0)

CHUNK = 64


def decode(col):
    return np.array([s.decode() if isinstance(s, bytes) else s for s in col])


def read_meta(path, group):
    with tables.open_file(str(path), mode='r') as f:
        g = f.root._f_get_child(group)
        sp = decode(g.samples.col('species'))
        fn = decode(g.samples.col('filename'))
        q = (g.quality_rating[:] if 'quality_rating' in g._v_children
             else np.full(len(sp), np.nan, dtype=np.float32))
        t0 = g.samples.col('t_start')
        t1 = g.samples.col('t_stop')

    return sp, fn, q, t0, t1


def splits_of(filenames):
    """'train' / 'tune' / 'test' / None for each filename, by its site."""
    return np.array([folds.site_split(ann.parse_filename(f)[0]) for f in filenames],
                    dtype=object)


def kingfisher_windows(detections):
    """{filename: array of (t_start, t_stop)} for every target detection."""
    sel = detections[detections['Species_Name'] == TARGET]
    out = {}
    for fn, a, b in zip(sel['Filename'], sel['Time_start'], sel['Time_End']):
        out.setdefault(fn, []).append((a, b))

    return {k: np.array(v) for k, v in out.items()}


def overlaps_target(fn, t0, t1, windows):
    w = windows.get(fn)
    if w is None:
        return False

    return bool(np.any((w[:, 0] < t1) & (w[:, 1] > t0)))


# --------------------------------------------------------------------------

def choose():
    """Which rows of which source go to which split, and why.

    Sources are taken in priority order and a window is only ever taken once.
    The same 2.5 s of audio can reach two of them: the context extraction cut
    its "sound" windows at non-target BirdNET detections, which is exactly
    where the species extraction cut too, and a window can carry two species
    above 0.8. Keeping both copies would train on the audio twice and count
    the clip twice in a false-positive rate. The more specific label wins, so
    a window BirdNET named a species for is a species negative rather than
    anonymous context.
    """
    plan = {s: [] for s in folds.SPLITS}
    report = []
    seen = set()

    def take(fn, t0, idx):
        """Rows whose window no earlier source has already claimed."""
        out = []
        for i in idx:
            key = (fn[i], round(float(t0[i]), 3))
            if key in seen:
                continue
            seen.add(key)
            out.append(i)

        return np.array(out, dtype=int)

    # -- positives -------------------------------------------------------
    sp, fn, q, t0, _ = read_meta(POSITIVES, 'train')
    split = splits_of(fn)
    keep = (sp == TARGET) & np.isin(q, GOOD_QUALITY)
    report.append(('positives, quality 1-3', int(keep.sum())))
    report.append(('  dropped, quality 0 (no call / misaligned)',
                   int(((sp == TARGET) & (q == 0)).sum())))
    report.append(('  dropped, never rated',
                   int(((sp == TARGET) & ~np.isfinite(q)).sum())))
    report.append(('  dropped, site in no fold',
                   int((keep & (split == None)).sum())))
    for s in folds.SPLITS:
        plan[s].append((POSITIVES, 'train',
                        take(fn, t0, np.flatnonzero(keep & (split == s)))))

    # -- species negatives, Okinawa taxa only -----------------------------
    print('loading the BirdNET survey, to drop negatives that hold a '
          'kingfisher ...', flush=True)
    windows = kingfisher_windows(ann.load_detections())

    sp, fn, _, t0, t1 = read_meta(SPECIES, 'validation')
    split = splits_of(fn)
    other = ~np.isin(sp, (TARGET, CONTEXT_SPECIES, NOISE_SPECIES))
    local = okinawa.okinawa_mask(sp, keep_nonspecies=False)
    contaminated = np.array([overlaps_target(f, a, b, windows)
                             for f, a, b in zip(fn, t0, t1)])
    keep = other & local & ~contaminated

    report.append(('species negatives, Okinawa taxa', int(keep.sum())))
    report.append(('  dropped, off-range label', int((other & ~local).sum())))
    report.append(('  dropped, a kingfisher calls in the window',
                   int((other & local & contaminated).sum())))
    report.append(('  dropped, site in no fold',
                   int((other & local & ~contaminated & (split == None)).sum())))
    taken = 0
    for s in folds.SPLITS:
        idx = take(fn, t0, np.flatnonzero(keep & (split == s)))
        taken += len(idx)
        plan[s].append((SPECIES, 'validation', idx))
    report.append(('  dropped, two species in one window',
                   int(keep.sum()) - taken
                   - int((keep & (split == None)).sum())))

    # -- context negatives, last, so a named window keeps its name --------
    per_split = collections.Counter()
    with tables.open_file(str(CONTEXT), mode='r') as f:
        groups = list(f.root._v_children)
    claimed = 0
    for grp in groups:
        sp, fn, _, t0, _ = read_meta(CONTEXT, grp)
        split = splits_of(fn)
        here = sp == CONTEXT_SPECIES
        claimed += int(here.sum())
        for s in folds.SPLITS:
            idx = take(fn, t0, np.flatnonzero(here & (split == s)))
            if len(idx):
                plan[s].append((CONTEXT, grp, idx))
                per_split[s] += len(idx)
    report.append(('context negatives', sum(per_split.values())))
    report.append(('  dropped, the same window under another label',
                   claimed - sum(per_split.values())))

    return plan, report


# --------------------------------------------------------------------------

def copy_rows(src_path, src_group, idx, out_group, out, snr=True):
    """Move rows across, measuring the call band on the way."""
    with tables.open_file(str(src_path), mode='r') as f:
        g = f.root._f_get_child(src_group)
        src_q = (g.quality_rating if 'quality_rating' in g._v_children else None)
        rows = g.samples
        sr = float(rows.col('sr')[0]) if rows.nrows else 44100.0
        dur = rows.col('call_duration')
        pre = rows.col('time_pre')
        fn = decode(rows.col('filename'))

        idx = np.sort(np.asarray(idx))
        for start in range(0, len(idx), CHUNK):
            block = idx[start:start + CHUNK]
            audio = np.stack([g.audio[i] for i in block])
            out_group.audio.append(audio)
            for j, i in enumerate(block):
                out_group.spike_times.append(g.spike_times[i])
                out_group.spike_channels.append(g.spike_channels[i])
                out_group.samples.append([tuple(rows[i])])
                out_group.quality_rating.append(
                    [src_q[i] if src_q is not None else np.nan])
                out_group.snr_db.append(
                    [bdata.call_snr_db(audio[j], sr, dur[i], float(pre[i]))
                     if snr else np.nan])
                out_group.fold.append(
                    [folds.site_fold(ann.parse_filename(fn[i])[0])])
            out_group.samples.flush()


def make_group(out, name, description, n_expected):
    g = out.create_group('/', name)
    out.create_earray(g, 'audio', tables.Float32Atom(), shape=(0, 110250),
                      expectedrows=n_expected)
    out.create_vlarray(g, 'spike_times', tables.Float64Atom())
    out.create_vlarray(g, 'spike_channels', tables.Int16Atom())
    out.create_table(g, 'samples', description, expectedrows=n_expected)
    for arr, atom in (('quality_rating', tables.Float32Atom()),
                      ('snr_db', tables.Float32Atom()),
                      ('fold', tables.Int8Atom())):
        out.create_earray(g, arr, atom, shape=(0,), expectedrows=n_expected)

    return g


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--dry-run', action='store_true',
                   help='report what would be written and stop')
    args = p.parse_args()

    print('site split\n' + folds.summarise() + '\n', flush=True)

    plan, report = choose()
    print('\n--- selection ---')
    for name, n in report:
        print('  %-44s %6d' % (name, n))

    kind = {POSITIVES: 'positives', CONTEXT: 'context', SPECIES: 'species'}
    print('\n--- per split ---')
    print('  %-6s %9s %9s %9s %9s' % ('', 'positives', 'context', 'species', 'total'))
    total = 0
    for s in folds.SPLITS:
        per = collections.Counter()
        for src, _, idx in plan[s]:
            per[kind[src]] += len(idx)
        n = sum(per.values())
        total += n
        print('  %-6s %9d %9d %9d %9d'
              % (s, per['positives'], per['context'], per['species'], n))
    print('  %-6s %9s %9s %9s %9d, about %.1f GB of audio'
          % ('total', '', '', '', total, total * 110250 * 4 / 1e9))

    if args.dry_run:
        return

    with tables.open_file(str(POSITIVES), mode='r') as f:
        description = f.root.train.samples.description

    tmp = args.out.with_suffix('.building.h5')
    t0 = time.time()
    with tables.open_file(str(tmp), mode='w') as out:
        for s in folds.SPLITS:
            n = sum(len(i) for _, _, i in plan[s])
            g = make_group(out, s, description, n)
            done = 0
            for src, grp, idx in plan[s]:
                if not len(idx):
                    continue
                copy_rows(src, grp, idx, g, out)
                done += len(idx)
                print('  %-6s %6d/%6d  (%s)  %.0f s'
                      % (s, done, n, Path(src).name, time.time() - t0), flush=True)
            out.flush()

    tmp.replace(args.out)
    print(f'\nwrote {args.out} in {time.time() - t0:.0f} s '
          f'({args.out.stat().st_size / 1e9:.1f} GB)')


if __name__ == '__main__':
    main()
