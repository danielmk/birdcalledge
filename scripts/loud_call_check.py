"""
Which calls make up the loud end of the field evaluation, and whether v18
misses loud calls in general or one bout.

Figure 3b (pooled) and figure 4's audible-call curve suggested that v18 at its
operating threshold misses most calls above 24 dB SNR while v16 found them.
This script scores every annotated call for v16 at 1.0 and v18 at 1.0 and
1.126 (evaluate_annotated.classify; merge 0.5 s, -0.25/+1.0 s), and reports:

  * share found per SNR bin, for each model and threshold,
  * the calls at >= 21 dB SNR by recording, and the share found with and
    without the one recording that holds most of them (MANABIFR_20170629),
  * the readout peak during each loud call, which shows whether a miss is the
    threshold or the readout never getting there.

Result (2026-12-20): 31 of the 51 calls at >= 21 dB, and 19 of the 24 above
24 dB, are one bout in MANABIFR_20170629 (307-418 s). v16 found 21 of that
recording's 87 calls (readout peaks 1.04-1.40), v18 none (0.56-0.97). Without
it, the 20 audible calls are found 18 / 18 / 16 times. This is why figures 3b
and 4 count each recording once.

Reads data/evaluation/annotated_<model>_trace.npz and annotated_call_snr.csv.
Writes data/evaluation/loud_call_check.csv (one row per call and model).

Written with Claude (Anthropic, Claude Opus 5.5) from the scratch analysis of
2026-12-20; reviewed by the author.

Usage:
    python scripts/loud_call_check.py
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_annotated as ev

RUNS = (('v16', 'synnetqatv16_stitch4_epoch_2500', 1.0),
        ('v18', 'synnetqatv18_stitch4_epoch_2500', 1.0),
        ('v18', 'synnetqatv18_stitch4_epoch_2500', 1.126))
AUDIBLE_DB = 21.0
BOUT_FILE = 'MANABIFR_20170629_053000.flac'


def main():
    anns = ev.recordings(ev.data_dir / 'annotations')
    snr = pd.read_csv(ev.out_dir / 'annotated_call_snr.csv')
    rule = SimpleNamespace(merge=0.5, early=0.25, late=1.0)
    rows = []
    for model, stem, th in RUNS:
        tr = np.load(ev.out_dir / f'annotated_{stem}_trace.npz')
        dt = float(tr['dt'])
        for a in anns:
            y = tr[a.filename]
            runs, hit, _, _ = ev.classify(a, y, dt, th, rule)
            calls = np.array(a.call_periods()).reshape(-1, 2)
            s = snr.loc[snr.file == a.filename, 'snr_db'].to_numpy()
            for c, (c0, c1) in enumerate(calls):
                seg = y[int(c0 / dt):int(c1 / dt) + 1]
                rows.append({'model': model, 'threshold': th, 'file': a.filename,
                             't_start': c0, 'snr_db': s[c],
                             'found': bool(hit[:, c].any()) if len(runs) else False,
                             'peak_readout': float(seg.max()) if len(seg) else np.nan})
    d = pd.DataFrame(rows)
    d.to_csv(ev.out_dir / 'loud_call_check.csv', index=False)

    d['bin'] = pd.cut(d.snr_db, [-50, 8, 16, 20, 24, 60])
    print('share found per SNR bin (dB):')
    print(d.groupby(['bin', 'model', 'threshold'], observed=True).found.mean()
          .unstack([1, 2]).round(2).to_string())
    loud = d[(d.snr_db >= AUDIBLE_DB) & (d.model == 'v16')]
    print(f'\ncalls at >= {AUDIBLE_DB:g} dB per recording:')
    print(loud.groupby('file').size().to_string())
    for label, sel in (('all', d.snr_db >= AUDIBLE_DB),
                       (f'without {BOUT_FILE}', (d.snr_db >= AUDIBLE_DB) & (d.file != BOUT_FILE)),
                       (f'{BOUT_FILE}, all calls', d.file == BOUT_FILE)):
        g = d[sel].groupby(['model', 'threshold']).found.agg(['sum', 'size'])
        print(f'\n{label}:\n{g.to_string()}')


if __name__ == '__main__':
    main()
