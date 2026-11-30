# -*- coding: utf-8 -*-
"""
Choose the recordings that will be annotated by hand and never trained on.

The continuous evaluation only means something if the recordings behind it
were picked before anyone listened to them, and picked for coverage rather
than for looking promising. So this writes the queue once, from a seed, and
the queue is what gets annotated -- including the recordings that turn out to
hold nothing, which are the ones the false-alarm rate rests on.

Two things are excluded by construction: recordings that contributed a window
to dataset.h5, since a recording that trained the network cannot also measure
it, and anything already in the queue file being extended.

The site list should be the held-out sites of the split, so that the
continuous evaluation and the windowed evaluation are held out the same way.

Examples
--------
    python scripts/choose_annotation_recordings.py --fold 2 --n-per-site 6

    python scripts/choose_annotation_recordings.py --fold 2 --n-per-site 2 \\
        --activity quiet --months 9 10 11 12 1 2 3 --hours 0 3 6 9 12 15 18 21 \\
        --out data/annotation_queue_offpeak.csv

@author: Daniel
"""

import argparse
from pathlib import Path

import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from birdcalledge import annotation as ann

RESULTS_DIR = Path(__file__).parent.parent / 'data'


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sites', nargs='+',
                   help='site names. Use --fold instead to take the held-out '
                        'group straight from birdcalledge.annotation')
    p.add_argument('--fold', type=int, default=None,
                   help=f'annotate the sites of this fold of '
                        f'annotation.SITE_FOLDS (0..{len(ann.SITE_FOLDS) - 1}). '
                        f'The continuous evaluation fold is '
                        f'{ann.CONTINUOUS_FOLD}')
    p.add_argument('--n-per-site', type=int, default=4)
    p.add_argument('--activity', choices=('mixed', 'calls', 'quiet'),
                   default='mixed',
                   help='mixed: half with BirdNET kingfisher detections and half '
                        'without (default). calls: only recordings it found the '
                        'target in, for recall. quiet: only ones it did not, for '
                        'the false-alarm rate')
    p.add_argument('--months', type=int, nargs='+', default=[4, 5, 6, 7, 8])
    p.add_argument('--hours', type=int, nargs='+', default=[5, 6, 7, 8],
                   help='hour of the recording start, 0-23')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=Path, default=RESULTS_DIR / 'annotation_queue.csv')
    p.add_argument('--detections', type=Path, default=None)
    p.add_argument('--dataset', type=Path, default=None,
                   help='default: dataset.h5 on the bucket, for the exclusions')
    p.add_argument('--keep-trained-on', action='store_true',
                   help='do not exclude recordings that fed the dataset. Only '
                        'for looking around -- never for an evaluation set')
    args = p.parse_args()

    if (args.sites is None) == (args.fold is None):
        p.error('give either --sites or --fold')
    if args.fold is not None:
        args.sites = ann.fold_sites(args.fold)
        print(f'fold {args.fold}: {" ".join(args.sites)}', flush=True)

    print('loading the BirdNET survey ...', flush=True)
    det = ann.load_detections(args.detections)
    print(f'  {len(det)} detections over {det["Filename"].nunique()} recordings',
          flush=True)

    exclude = set()
    if not args.keep_trained_on:
        print('reading which recordings the dataset already used ...', flush=True)
        exclude = ann.used_recordings(args.dataset)
        print(f'  excluding {len(exclude)} recordings', flush=True)

    if args.out.exists():
        already = set(pd.read_csv(args.out)['filename'])
        print(f'  excluding {len(already)} already in {args.out.name}', flush=True)
        exclude |= already

    print('listing the archive ...', flush=True)
    pool = ann.archive_recordings(args.sites)
    print(f'  {len(pool)} recordings on disk for these sites', flush=True)

    picked = ann.choose_recordings(
        det, args.sites, n_per_site=args.n_per_site, exclude=exclude,
        seed=args.seed, months=tuple(args.months), hours=tuple(args.hours),
        activity=args.activity, pool=pool)

    if not len(picked):
        raise SystemExit('nothing matched. Widen --months/--hours or the sites.')

    if args.out.exists():
        picked = pd.concat([pd.read_csv(args.out), picked], ignore_index=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    picked.to_csv(args.out, index=False)

    print(f'\n{len(picked)} recordings, {10 * len(picked) / 60:.1f} h of audio')
    print(picked.to_string(index=False))
    print(f'\nwrote {args.out}')
    print(f'\nnext:\n    python scripts/annotate_recording.py --queue {args.out}')


if __name__ == '__main__':
    main()
