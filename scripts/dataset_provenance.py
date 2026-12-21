"""
The numbers behind the training-data paragraph of the methods.

From the BirdNET candidate table to the clips the network trained on:

  1. 2sp_detect_forDaniel.csv: Ruddy Kingfisher detections at confidence >= 0.8
     (BirdNET over the first minute of each recording; made by a co-author).
  2. dataset.h5: the onset-aligned 2.5 s clips process_sample_extraction.py cut
     from them, and the hand quality ratings (0-3) given to a random subset in
     process_quality_check_gui.ipynb (NaN = never rated).
  3. dataset_folds.h5: the site-grouped dataset the network trained on
     (process_build_dataset.py), per fold and kind of clip.

Also counts the OKEON sites: in the candidate table, and in the folds.

Both source files live on the bucket (here mapped as Y:\\danielmk\\okeon); pass
--okeon if it is elsewhere. Nothing is written; the output is the record.

Written with Claude (Anthropic, Claude Opus 5.5); reviewed by the author.

Usage:
    python scripts/dataset_provenance.py --okeon Y:/danielmk/okeon
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tables

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from birdcalledge import config, folds

TARGET = 'Ruddy Kingfisher'


def kind(species):
    return np.where(species == TARGET, 'kingfisher',
                    np.where(species == 'Context noise', 'context', 'species'))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--okeon', type=Path, default=Path('Y:/danielmk/okeon'))
    p.add_argument('--folds', type=Path,
                   default=config.raw_audio_dir.parent / 'dataset_folds.h5')
    args = p.parse_args()

    det = pd.read_csv(args.okeon / '2sp_detect_forDaniel.csv',
                      usecols=['Filename', 'Species_Name', 'Confidence', 'Time_End'])
    k = det[(det.Species_Name == TARGET) & (det.Confidence >= 0.8)]
    sites = det.Filename.str.split('_').str[0]
    print(f"candidate table: {len(det)} detections of {det.Species_Name.nunique()} species, "
          f"latest end {det.Time_End.max()} s, {sites.nunique()} sites")
    print(f"  {TARGET} >= 0.8: {len(k)} detections in {k.Filename.nunique()} recordings "
          f"at {k.Filename.str.split('_').str[0].nunique()} sites")

    with tables.open_file(str(args.okeon / 'dataset.h5'), 'r') as f:
        t = f.root.train.samples
        d = pd.DataFrame({'species': t.col('species'), 'filename': t.col('filename')})
        d['rating'] = f.root.train.quality_rating[:]
    for c in ('species', 'filename'):
        d[c] = d[c].str.decode('utf8')
    kf = d[d.species == TARGET]
    rated = kf[kf.rating.notna()]
    kept = rated[rated.rating >= 1]
    print(f"\ndataset.h5: {len(kf)} onset-aligned clips from {kf.filename.nunique()} recordings")
    print(f"  rated {len(rated)} from {rated.filename.nunique()} recordings: "
          + ', '.join(f"{int(r)}: {n}" for r, n in rated.rating.value_counts().sort_index().items()))
    print(f"  kept (rating 1-3): {len(kept)} from {kept.filename.nunique()} recordings")

    rows = []
    with tables.open_file(str(args.folds), 'r') as f:
        for g in ('train', 'tune', 'test'):
            t = f.get_node(f'/{g}/samples')
            x = pd.DataFrame({'species': t.col('species'), 'filename': t.col('filename')})
            x = x.apply(lambda s: s.str.decode('utf8'))
            x['group'] = g
            rows.append(x)
    x = pd.concat(rows)
    x['kind'] = kind(x.species.to_numpy())
    x['site'] = x.filename.str.split('_').str[0]
    print(f"\n{args.folds.name}:")
    print(x.groupby(['group', 'kind']).agg(clips=('filename', 'size'),
                                            recordings=('filename', 'nunique')).to_string())
    for g in ('train', 'tune', 'test'):
        s = x[x.group == g]
        print(f"  {g}: {len(s)} clips, {s.filename.nunique()} recordings, {s.site.nunique()} sites")
    print(f"  kingfisher clips over all folds: {(x.kind == 'kingfisher').sum()} from "
          f"{x[x.kind == 'kingfisher'].filename.nunique()} recordings")
    used = {s for fold in folds.SITE_FOLDS for s in fold}
    print(f"\nsites: {sites.nunique()} in the candidate table, {len(used)} in the folds; "
          f"not used: {sorted(set(sites) - used)}")


if __name__ == '__main__':
    main()
