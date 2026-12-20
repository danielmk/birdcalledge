# -*- coding: utf-8 -*-
"""
Figure 4. BirdNET and the final model (v18) on the same 24 hand-annotated
field recordings (2.80 h, 712 calls; the test fold).

BirdNET 3.0 scores 3 s windows at a 1 s hop, which is how it was run. To
compare like with like, v18 is scored on the same windows (its peak readout in
each); its own 5 ms resolution is drawn dashed. Each curve sweeps the
detector's threshold.

  a  share of all calls found against false alarms per hour
  b  the same for audible calls only (call SNR >= 21 dB)
  c  the same for calling bouts (calls less than 60 s apart)

Open circles mark BirdNET's usual cutoff 0.8 and v18's operating threshold
1.126; the dotted line is 10 false alarms per hour.

Reads only saved results:
  data/evaluation/compare_birdnet3.0_hop1_vs_<v18>.csv   (compare_birdnet_annotated.py)

    python scripts/fig_4_birdnet.py
    python scripts/fig_4_birdnet.py --hop 3     # BirdNET's default 3 s hop, for the methods
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import figstyle as fs
from figstyle import C


def panel_birdnet(axes, curves):
    cols = [('recall', 'all calls'),
            ('recall_audible', f'audible calls (≥ {fs.AUDIBLE_DB:g} dB)'),
            ('recall_bouts', 'calling bouts (gap < 60 s)')]
    specs = [('BirdNET', 'BirdNET 3.0, 3 s windows', C['birdnet'], '-'),
             (fs.NAME, f'{fs.NAME}, same 3 s windows', C['net'], '-'),
             (f'{fs.NAME} native', f'{fs.NAME}, 5 ms resolution', C['net'], (0, (2.5, 1.5)))]
    marks = {'BirdNET': 0.8, fs.NAME: fs.THRESHOLD}
    for ax, (col, title) in zip(axes, cols):
        for det, name, colour, ls in specs:
            cv = curves[(curves.detector == det) & (curves.stratum == 'all')]
            cv = cv.sort_values('threshold')
            ax.plot(cv.false_alarms_per_h, cv[col], color=colour, ls=ls,
                    lw=1.4 if det != f'{fs.NAME} native' else 1.1, label=name)
            if det in marks:
                pt = cv[np.isclose(cv.threshold, marks[det])].iloc[0]
                ax.plot(pt.false_alarms_per_h, pt[col], 'o', ms=4, mfc='white',
                        mec=colour, mew=1.2, zorder=4)
        ax.axvline(10, color=C['line'], lw=0.6, ls=':')
        fs.fa_axis(ax, top=300)
        ax.set_ylim(0, 1.02)
        ax.set_title(title, color=C['text'])
    axes[0].set_ylabel('share found')
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    # the empty lower right of c: in a the legend would sit on BirdNET's curve
    axes[2].legend(loc='lower right', handlelength=2.0, frameon=True, facecolor='white',
                   edgecolor='none', framealpha=1.0)
    axes[2].text(10, 0.75, ' 10/h', fontsize=fs.FONT - 2, color=C['muted'])
    axes[1].text(0.98, 0.03, f'open circles: BirdNET 0.8, {fs.NAME} {fs.THRESHOLD:g}',
                 transform=axes[1].transAxes, ha='right', fontsize=fs.FONT - 2,
                 color=C['muted'])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--hop', type=int, default=1, choices=(1, 3),
                   help='BirdNET window hop of the comparison table')
    args = p.parse_args()
    fs.setup()
    import matplotlib.pyplot as plt

    curves = pd.read_csv(fs.EVAL / f'compare_birdnet3.0_hop{args.hop}_vs_{Path(fs.NET).stem}.csv')

    fig, axes = plt.subplots(1, 3, figsize=(fs.DOUBLE, 2.5))
    plt.subplots_adjust(wspace=0.08)
    panel_birdnet(axes, curves)
    for ax, letter, x in zip(axes, 'abc', (-0.12, -0.03, -0.03)):
        fs.label(ax, letter, x=x)

    for det, t in (('BirdNET', 0.8), (fs.NAME, fs.THRESHOLD)):
        r = curves[(curves.detector == det) & (curves.stratum == 'all')
                   & np.isclose(curves.threshold, t)].iloc[0]
        print(f'{det} at {t}: {r.recall:.1%} of calls, {r.recall_audible:.1%} audible, '
              f'{r.recall_bouts:.1%} bouts, {r.false_alarms_per_h:.1f} false alarms/h')
    fs.save(fig, 'fig_4_birdnet' + ('' if args.hop == 1 else f'_hop{args.hop}'))


if __name__ == '__main__':
    main()
