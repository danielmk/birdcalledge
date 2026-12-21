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

Each recording counts once: the share found is the mean over the recordings
that have calls of the panel's kind, with a 95 % band from a bootstrap over
those recordings; false alarms per hour are pooled over all 24. Pooled over
calls instead, one bout of loud calls in MANABIFR_20170629 is most of the
audible calls; --pooled draws that version (fig_4_birdnet_pooled).

Open circles mark BirdNET's usual cutoff 0.8 and v18's operating threshold
1.126; the dotted line is 10 false alarms per hour.

Reads only saved results:
  data/evaluation/compare_birdnet3.0_hop1_vs_<v18>.csv   (compare_birdnet_annotated.py)
  data/evaluation/compare_birdnet3.0_hop1_vs_<v18>_by_recording.csv

    python scripts/fig_4_birdnet.py
    python scripts/fig_4_birdnet.py --hop 3     # BirdNET's default 3 s hop, for the methods
    python scripts/fig_4_birdnet.py --pooled    # recall pooled over calls

Written with Claude (Anthropic, Claude Opus 5.5), an LLM coding assistant; reviewed by the author.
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


#: per panel: the recall column of the pooled table, and the per-recording
#: counts (numerator, denominator) of the by-recording table
STRATA = [('recall', 'all calls', 'found', 'calls'),
          ('recall_audible', f'audible calls (≥ {fs.AUDIBLE_DB:g} dB)', 'audible_found',
           'audible'),
          ('recall_bouts', 'calling bouts (gap < 60 s)', 'bouts_found', 'bouts')]


def by_recording_curves(rec):
    """Per detector, stratum and threshold: false alarms per hour pooled over
    all recordings, and recall as the mean over the recordings that have any
    calls of the stratum (each counted once), with a 95 % bootstrap interval
    over those recordings."""
    rows = []
    for det, d in rec.groupby('detector'):
        g = d.groupby('threshold')[['false_alarms', 'hours']].sum()
        fa = g.false_alarms / g.hours
        for col, _, num, den in STRATA:
            w = d[d[den] > 0].pivot(index='file', columns='threshold', values=num) / \
                d[d[den] > 0].pivot(index='file', columns='threshold', values=den)
            mean, lo, hi = fs.recording_mean(w.to_numpy())
            rows.append(pd.DataFrame({'detector': det, 'stratum': col, 'threshold': w.columns,
                                      'false_alarms_per_h': fa.loc[w.columns].to_numpy(),
                                      'recall': mean, 'lo': lo, 'hi': hi,
                                      'recordings': len(w)}))
    return pd.concat(rows, ignore_index=True)


def panel_birdnet_by_recording(axes, cv):
    specs = [('BirdNET', 'BirdNET 3.0, 3 s windows', C['birdnet'], '-'),
             (fs.NAME, f'{fs.NAME}, same 3 s windows', C['net'], '-'),
             (f'{fs.NAME} native', f'{fs.NAME}, 5 ms resolution', C['net'], (0, (2.5, 1.5)))]
    marks = {'BirdNET': 0.8, fs.NAME: fs.THRESHOLD}
    for ax, (col, title, _, _) in zip(axes, STRATA):
        for det, name, colour, ls in specs:
            c = cv[(cv.detector == det) & (cv.stratum == col)].sort_values('threshold')
            if det != f'{fs.NAME} native':
                ax.fill_between(c.false_alarms_per_h, c.lo, c.hi, color=colour, alpha=0.15,
                                lw=0, step=None)
            ax.plot(c.false_alarms_per_h, c.recall, color=colour, ls=ls,
                    lw=1.4 if det != f'{fs.NAME} native' else 1.1, label=name)
            if det in marks:
                pt = c[np.isclose(c.threshold, marks[det])].iloc[0]
                ax.plot(pt.false_alarms_per_h, pt.recall, 'o', ms=4, mfc='white',
                        mec=colour, mew=1.2, zorder=4)
        n = int(cv[cv.stratum == col].recordings.iloc[0])
        ax.axvline(10, color=C['line'], lw=0.6, ls=':')
        fs.fa_axis(ax, top=300)
        ax.set_ylim(0, 1.02)
        ax.set_title(f'{title}, {n} recordings', color=C['text'])
    axes[0].set_ylabel('share found, mean over recordings')
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    axes[2].legend(loc='lower right', handlelength=2.0, frameon=True, facecolor='white',
                   edgecolor='none', framealpha=1.0)
    axes[2].text(10, 0.75, ' 10/h', fontsize=fs.FONT - 2, color=C['muted'])
    axes[1].text(0.98, 0.03, f'open circles: BirdNET 0.8, {fs.NAME} {fs.THRESHOLD:g}\n'
                 'bands: 95 % bootstrap over recordings', transform=axes[1].transAxes,
                 ha='right', fontsize=fs.FONT - 2, color=C['muted'])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--hop', type=int, default=1, choices=(1, 3),
                   help='BirdNET window hop of the comparison table')
    p.add_argument('--pooled', action='store_true',
                   help='recall pooled over calls, as before (fig_4_birdnet_pooled)')
    args = p.parse_args()
    fs.setup()
    import matplotlib.pyplot as plt

    tag = f'compare_birdnet3.0_hop{args.hop}_vs_{Path(fs.NET).stem}'
    curves = pd.read_csv(fs.EVAL / f'{tag}.csv')
    rec = pd.read_csv(fs.EVAL / f'{tag}_by_recording.csv')

    fig, axes = plt.subplots(1, 3, figsize=(fs.DOUBLE, 2.5))
    plt.subplots_adjust(wspace=0.08)
    if args.pooled:
        panel_birdnet(axes, curves)
    else:
        cv = by_recording_curves(rec)
        panel_birdnet_by_recording(axes, cv)
    for ax, letter, x in zip(axes, 'abc', (-0.12, -0.03, -0.03)):
        fs.label(ax, letter, x=x)

    for det, t in (('BirdNET', 0.8), (fs.NAME, fs.THRESHOLD)):
        r = curves[(curves.detector == det) & (curves.stratum == 'all')
                   & np.isclose(curves.threshold, t)].iloc[0]
        print(f'{det} at {t}: {r.recall:.1%} of calls, {r.recall_audible:.1%} audible, '
              f'{r.recall_bouts:.1%} bouts, {r.false_alarms_per_h:.1f} false alarms/h')
    if not args.pooled:
        for det, t in (('BirdNET', 0.8), (fs.NAME, fs.THRESHOLD)):
            r = cv[(cv.detector == det) & np.isclose(cv.threshold, t)].set_index('stratum')
            print(f'{det} at {t}, mean over recordings: ' + ', '.join(
                f"{c} {r.loc[c, 'recall']:.1%} [{r.loc[c, 'lo']:.1%}, {r.loc[c, 'hi']:.1%}]"
                f" ({int(r.loc[c, 'recordings'])} rec.)" for c, *_ in STRATA))
        for c, *_ in STRATA:
            for rate in (10, 40):
                best = {det: cv[(cv.detector == det) & (cv.stratum == c)
                                & (cv.false_alarms_per_h <= rate)].recall.max()
                        for det in ('BirdNET', fs.NAME)}
                print(f'  {c} <= {rate}/h: ' + ', '.join(f'{k} {v:.2f}' for k, v in best.items()))
        aud = rec[(rec.audible > 0) & (((rec.detector == 'BirdNET') & np.isclose(rec.threshold, 0.8))
                  | ((rec.detector == fs.NAME) & np.isclose(rec.threshold, fs.THRESHOLD)))]
        print(aud.pivot(index='file', columns='detector', values='audible_found')
              .join(aud.groupby('file').audible.first()).to_string())
    fs.save(fig, 'fig_4_birdnet' + ('' if args.hop == 1 else f'_hop{args.hop}')
            + ('_pooled' if args.pooled else ''))


if __name__ == '__main__':
    main()
