# -*- coding: utf-8 -*-
"""
Table 1. The site folds: which sites train, tune and test the network, and how
many clips and annotated recordings each holds.

Sites are kept whole within a fold, because a site recorded across years is
plausibly the same territorial bird (birdcalledge/folds.py). One row per site,
grouped by fold, with a total row per fold:

  kingfisher clips     2.5 s clips of a Ruddy Kingfisher call, BirdNET >= 0.8
                       candidates each checked by hand for an aligned call
  species negatives    2.5 s clips of other species that occur in Okinawa
  context negatives    2.5 s clips from the same recordings as a call, away
                       from it
  annotated recordings test sites only: recordings annotated end to end for
                       figure 3 (number, hours, calls)

The test fold's clips are not used by the network at all; its sites are
evaluated only on the annotated recordings.

Reads:
  data/dataset_folds.h5            clips per split (fold, samples.filename, samples.species)
  data/evaluation/annotated_<v18>.csv  annotated recordings per site (one threshold's rows)
  birdcalledge/folds.py            the folds and their roles

Writes data/figures/table_1_folds.{csv,md,tex}.

    python scripts/table_1_folds.py

Written with Claude (Anthropic, Claude Opus 5.5), an LLM coding assistant; reviewed by the author.
"""

import numpy as np
import pandas as pd

import figstyle as fs
from birdcalledge import folds

ROLE = {f: 'train' for f in folds.TRAIN_FOLDS} | {folds.TUNE_FOLD: 'tune',
                                                  folds.TEST_FOLD: 'test'}
USE = {'train': 'weights', 'tune': 'held-out curves (Fig. 2)',
       'test': 'annotated recordings (Fig. 3); clips unused'}
#: rows in the order a reader meets the folds: training, tuning, test
ORDER = list(folds.TRAIN_FOLDS) + [folds.TUNE_FOLD, folds.TEST_FOLD]
COUNTS = ['kingfisher clips', 'species negatives', 'context negatives']


def clips():
    import tables
    parts = []
    with tables.open_file(str(fs.DATA / 'dataset_folds.h5')) as h:
        for split in folds.SPLITS:
            g = h.root[split]
            parts.append(pd.DataFrame({
                'filename': g.samples.col('filename').astype(str),
                'species': g.samples.col('species').astype(str),
                'fold': g.fold[:].astype(int)}))
    d = pd.concat(parts, ignore_index=True)
    d['site'] = d.filename.str.split('_').str[0]
    d['kind'] = np.select([d.species == 'Ruddy Kingfisher', d.species == 'Context noise'],
                          ['kingfisher clips', 'context negatives'], 'species negatives')
    bad = d[[folds.site_fold(s) != f for s, f in zip(d.site, d.fold)]]
    if len(bad):
        raise SystemExit(f'{len(bad)} clips sit in a fold their site does not belong to')
    return d.groupby(['site', 'kind']).size().unstack(fill_value=0)[COUNTS]


def annotated():
    d = pd.read_csv(fs.ANNOTATED)
    d = d[(d.checkpoint == fs.NET) & np.isclose(d.threshold, fs.THRESHOLD)]
    return d.groupby('site').agg(recordings=('filename', 'nunique'),
                                 hours=('examined_s', lambda s: s.sum() / 3600),
                                 calls=('calls', 'sum'))


def build():
    c, a = clips(), annotated()
    rows = []
    for f in ORDER:
        sites, role = folds.SITE_FOLDS[f], ROLE[f]
        for site in sites:
            r = {'fold': f, 'role': role, 'site': site, **c.loc[site].to_dict()}
            if site in a.index:
                r.update(a.loc[site].to_dict())
            rows.append(r)
        tot = {'fold': f, 'role': role, 'site': 'all',
               **c.loc[list(sites)].sum().to_dict()}
        if set(sites) & set(a.index):
            tot.update(a.loc[[s for s in sites if s in a.index]].sum().to_dict())
        rows.append(tot)
        if f == folds.TRAIN_FOLDS[-1]:
            train = [s_ for f_ in folds.TRAIN_FOLDS for s_ in folds.SITE_FOLDS[f_]]
            rows.append({'fold': '+'.join(map(str, folds.TRAIN_FOLDS)), 'role': 'train',
                         'site': 'all training', **c.loc[train].sum().to_dict()})
    t = pd.DataFrame(rows)
    for k in COUNTS + ['recordings', 'calls']:
        t[k] = t[k].astype('Int64')
    t['used for'] = t.role.map(USE)
    return t[['fold', 'role', 'site'] + COUNTS + ['recordings', 'hours', 'calls', 'used for']]


def cell(v, k):
    if pd.isna(v):
        return ''
    return f'{v:.2f}' if k == 'hours' else str(v)


def is_total(r):
    return r.site in ('all', 'all training')


def total_name(r):
    return 'fold total' if r.site == 'all' else 'all training folds'


def markdown(t):
    head = ['Fold', 'Role', 'Site', 'Kingfisher clips', 'Species negatives',
            'Context negatives', 'Annotated recordings', 'Hours', 'Calls', 'Used for']
    keys = ['fold', 'role', 'site'] + COUNTS + ['recordings', 'hours', 'calls', 'used for']
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    last = None
    for _, r in t.iterrows():
        vals = [cell(r[k], k) for k in keys]
        if is_total(r):
            vals[0] = vals[1] = vals[-1] = ''
            vals[2] = total_name(r)
            vals = [f'**{v}**' if v else v for v in vals]
        elif r.fold == last:
            vals[0] = vals[1] = vals[-1] = ''
        last = r.fold
        lines.append('| ' + ' | '.join(vals) + ' |')
    return '\n'.join(lines) + '\n'


def latex(t):
    keys = ['site'] + COUNTS + ['recordings', 'hours', 'calls']
    end = r' \\'
    out = [r'\begin{tabular}{llrrrrrr}', r'\toprule',
           r'Fold & Site & Kingfisher & Species & Context & Annotated & Hours & Calls' + end,
           r' & & clips & negatives & negatives & recordings & &' + end, r'\midrule']
    last = None
    for _, r in t.iterrows():
        vals = [cell(r[k], k) for k in keys]
        if is_total(r):
            vals[0] = total_name(r)
            vals = [r'\textbf{' + v + '}' if v else v for v in vals]
            out.append(' & '.join([''] + vals) + end)
            out.append(r'\midrule')
        else:
            first = f'{r.fold} ({r.role})' if r.fold != last else ''
            out.append(' & '.join([first] + vals) + end)
        last = r.fold
    out[-1] = r'\bottomrule'
    out.append(r'\end{tabular}')
    return '\n'.join(out) + '\n'


def main():
    t = build()
    fs.OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(fs.OUT / 'table_1_folds.csv', index=False)
    (fs.OUT / 'table_1_folds.md').write_text(markdown(t), encoding='utf-8')
    (fs.OUT / 'table_1_folds.tex').write_text(latex(t), encoding='utf-8')
    tot = t[t.site == 'all']
    print(tot[['fold', 'role'] + COUNTS + ['recordings', 'hours', 'calls']].to_string(index=False))
    print(f'written {fs.OUT / "table_1_folds"}.csv/.md/.tex')


if __name__ == '__main__':
    main()
