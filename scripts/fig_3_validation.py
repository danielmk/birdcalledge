# -*- coding: utf-8 -*-
"""
Figure 3. The final model on the 24 hand-annotated field recordings
(2.80 h, 712 calls, sites GESASHIOP, KEMINFR, MANABIFR and YACHOOP, none used
in training or tuning), and against BirdNET on the same recordings.

  a  calls found against false alarms per hour as the readout threshold is
     swept, at the network's own 5 ms resolution; the trained
     threshold 1.0 (operating point) and the tune-fold threshold 1.058 marked
  b  share of calls found by how far each call stands above the noise, with the
     dB range of each human quality rating in the labelled clips (all
     five folds) on the same axis
  c  per site, at threshold 1.0: calls found and false alarms per hour
  d-f  BirdNET and v15 scored on the same 3 s windows (1 s hop): all calls,
     audible calls, calling bouts; v15 at 5 ms resolution dashed

Reads only saved results:
  data/evaluation/annotated_v15.csv                              (evaluate_annotated.py)
  data/evaluation/annotated_<v15>_trace.npz                     (evaluate_annotated.py)
  data/evaluation/annotated_v14_2500_call_snr.csv  per-call SNR (snr_ds; a property of
                                                   the call, not of v14)
  data/evaluation/compare_birdnet3.0_hop1_vs_<v15>.csv          (compare_birdnet_annotated.py)
  data/dataset_folds.h5  quality_rating and snr_db of the training clips
  data/annotations/      the hand annotations

    python scripts/fig_3_validation.py
"""

import argparse
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import figstyle as fs
from figstyle import C

warnings.filterwarnings('ignore')


def sweep_curve(csv, ckpt):
    """Recall and false alarms per hour per threshold, all recordings pooled."""
    d = pd.read_csv(csv)
    d = d[d.checkpoint == ckpt]
    g = d.groupby('threshold').sum(numeric_only=True)
    return pd.DataFrame({'recall': g.found / g.calls,
                         'fa_h': g.false_alarms / (g.examined_s / 3600),
                         'found': g.found, 'calls': g.calls}).reset_index()


def per_call_found(threshold):
    """Whether v15 finds each call at this threshold, with its SNR and site."""
    import evaluate_annotated as ev
    from birdcalledge import annotation

    anns = ev.recordings(fs.DATA / 'annotations')
    tr = np.load(fs.EVAL / f'annotated_{Path(fs.V15).stem}_trace.npz')
    dt = float(tr['dt'])
    snr = pd.read_csv(fs.EVAL / 'annotated_v14_2500_call_snr.csv')
    rule = SimpleNamespace(merge=fs.MERGE, early=fs.EARLY, late=fs.LATE)
    rows = []
    for a in anns:
        _, hit, _, _ = ev.classify(a, tr[a.filename], dt, threshold, rule)
        found = hit.any(axis=0)
        s = snr.loc[snr.file == a.filename, 'snr_ds'].to_numpy()
        if len(s) != len(found):
            raise SystemExit(f'{a.filename}: {len(s)} SNR rows for {len(found)} calls')
        site, _ = annotation.parse_filename(a.filename)
        rows += [{'file': a.filename, 'site': site, 'snr': x, 'found': f}
                 for x, f in zip(s, found)]

    return pd.DataFrame(rows)


def quality_ranges():
    """Quartiles and median of the dataset SNR per quality rating, positives only."""
    import tables
    q, s, sp = [], [], []
    with tables.open_file(str(fs.DATA / 'dataset_folds.h5')) as f:
        for g in ('train', 'tune', 'test'):
            node = f.get_node('/' + g)
            q.append(node.quality_rating[:])
            s.append(node.snr_db[:])
            sp.append(node.samples.col('species'))
    q, s, sp = np.concatenate(q), np.concatenate(s), np.concatenate(sp)
    pos = (sp == b'Ruddy Kingfisher') & np.isfinite(s)
    return {int(k): np.percentile(s[pos & (q == k)], [25, 50, 75])
            for k in (1, 2, 3)} | {'n': {int(k): int((pos & (q == k)).sum())
                                        for k in (1, 2, 3)}}


def panel_sweep(ax, v15):
    cv = v15.sort_values('threshold')
    ax.plot(cv.fa_h, cv.recall, color=C['v15'], lw=1.4, marker='o', ms=2.2, zorder=3)
    tp = v15[np.isclose(v15.threshold, fs.TUNE_THRESHOLD)].iloc[0]
    ax.plot(tp.fa_h, tp.recall, 'D', ms=3.5, mfc='white', mec=C['v15'], mew=1.0, zorder=4)
    ax.annotate(f'tune-fold {fs.TUNE_THRESHOLD:g}', (tp.fa_h, tp.recall), xytext=(-5, 0),
                textcoords='offset points', ha='right', va='center',
                fontsize=fs.FONT - 2, color=C['muted'])
    pt = v15[np.isclose(v15.threshold, fs.THRESHOLD)].iloc[0]
    ax.plot(pt.fa_h, pt.recall, 'o', ms=6, mfc='white', mec=C['v15'], mew=1.4, zorder=4)
    ax.annotate(f'threshold {fs.THRESHOLD:.1f} (as trained):\n'
                f'{pt.recall:.1%} found, {pt.fa_h:.0f} false alarms/h',
                (pt.fa_h, pt.recall), xytext=(0.58, 0.04), textcoords='axes fraction',
                ha='left', va='bottom', fontsize=fs.FONT - 1, color=C['text'],
                arrowprops=dict(arrowstyle='-', color=C['muted'], lw=0.5))
    fs.fa_axis(ax, top=1000)
    ax.set_ylim(0, 0.75)
    ax.set_ylabel('share of calls found')
    ax.set_title('readout threshold swept, 5 ms resolution', color=C['muted'],
                 fontsize=fs.FONT - 1)


def panel_snr(ax, axq, calls, quality):
    bins = np.arange(0, 33, 4)
    c = calls[np.isfinite(calls.snr)]
    idx = np.digitize(c.snr, bins) - 1
    centres, k, n = [], [], []
    for i in range(len(bins) - 1):
        sel = idx == i
        if sel.sum() >= 5:
            centres.append((bins[i] + bins[i + 1]) / 2)
            k.append(c.found[sel].sum())
            n.append(sel.sum())
    centres, k, n = map(np.array, (centres, k, n))
    lo, hi = fs.wilson(k, n)
    p = k / n
    ax.errorbar(centres, p, yerr=[p - lo, hi - p], fmt='o-', color=C['v15'], ms=3,
                lw=1.2, elinewidth=0.7, capsize=0)
    for x, m in zip(centres, n):
        ax.text(x, 1.11, f'{m}', ha='center', va='top', fontsize=fs.FONT - 2,
                color=C['muted'], rotation=90)
    ax.text(47, 1.11, 'calls\nper bin', ha='right', va='top', fontsize=fs.FONT - 2,
            color=C['muted'])
    ax.axvline(fs.AUDIBLE_DB, color=C['line'], lw=0.6, ls=':')
    ax.text(fs.AUDIBLE_DB + 0.7, 0.03, f'audible\n≥ {fs.AUDIBLE_DB:g} dB', va='bottom',
            fontsize=fs.FONT - 2, color=C['muted'])
    ax.set_ylim(0, 1.13)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel('share of calls found')
    ax.tick_params(labelbottom=False)
    ax.set_title(f'field calls by loudness, v15 at {fs.THRESHOLD:.1f}',
                 color=C['muted'], fontsize=fs.FONT - 1)

    # quality ratings of the training clips, on the same dB axis
    for row, k_ in enumerate((1, 2, 3)):
        q25, q50, q75 = quality[k_]
        y = 3 - row
        axq.plot([q25, q75], [y, y], color=C['muted'], lw=3, solid_capstyle='butt')
        axq.plot([q50], [y], '|', color=C['text'], ms=6, mew=1.2)
        axq.text(q75 + 0.8, y, f'q{k_}', va='center',
                 fontsize=fs.FONT - 2, color=C['text'])
    axq.set_ylim(0.4, 3.6)
    axq.set_yticks([])
    axq.spines['left'].set_visible(False)
    axq.set_xlabel('call SNR (dB)')
    axq.text(0.5, 1.6, 'quality rating\nof labelled clips\n(median, IQR)',
             fontsize=fs.FONT - 2, color=C['muted'], va='center')
    ax.set_xlim(0, 48)
    axq.set_xlim(0, 48)


def panel_sites(ax_r, ax_f, v15_csv):
    d = pd.read_csv(v15_csv)
    d = d[(d.checkpoint == fs.V15) & np.isclose(d.threshold, fs.THRESHOLD)]
    d['recall'] = d.found / d.calls.clip(lower=1)
    d['fa_h'] = d.false_alarms / (d.examined_s / 3600)
    g = d.groupby('site').sum(numeric_only=True)
    g['recall'] = g.found / g.calls
    g['fa_h'] = g.false_alarms / (g.examined_s / 3600)
    sites = g.sort_values('recall').index.tolist()
    rng = np.random.default_rng(0)
    for y, s in enumerate(sites):
        r = d[d.site == s]
        jit = rng.uniform(-0.18, 0.18, len(r))
        for ax, col in ((ax_r, 'recall'), (ax_f, 'fa_h')):
            ax.barh(y, g.loc[s, col], height=0.62, color=C['v15'], lw=0)
            ax.scatter(r[col], y + jit, s=4, color=C['text'], lw=0, alpha=0.8, zorder=3)
    ax_r.set_yticks(range(len(sites)))
    ax_r.set_yticklabels([f'{s}\n{int(g.loc[s, "found"])}/{int(g.loc[s, "calls"])} calls'
                          for s in sites])
    ax_f.set_yticks(range(len(sites)))
    ax_f.set_yticklabels([])
    ax_r.set_xlim(0, 1)
    ax_r.set_xlabel('share found')
    fs.fa_axis(ax_f, top=1000)
    ax_f.set_xlabel('false alarms/h')
    ax_f.set_xticks([0, 10, 1000])
    ax_f.set_xticklabels(['0', '10', '1000'])
    ax_r.set_xticks([0, 0.5, 1])
    ax_r.set_xticklabels(['0', '0.5', '1'])
    ax_r.set_title(f'per site, v15 at {fs.THRESHOLD:.1f} (dots: recordings)',
                   color=C['muted'], fontsize=fs.FONT - 1)


def panel_birdnet(axes, curves):
    cols = [('recall', 'all calls'),
            ('recall_audible', f'audible calls (≥ {fs.AUDIBLE_DB:g} dB)'),
            ('recall_bouts', 'calling bouts (gap < 60 s)')]
    specs = [('BirdNET', 'BirdNET 3.0, 3 s windows', C['birdnet'], '-'),
             ('v15', 'v15, same 3 s windows', C['v15'], '-'),
             ('v15 native', 'v15, 5 ms resolution', C['v15'], (0, (2.5, 1.5)))]
    marks = {'BirdNET': 0.8, 'v15': fs.THRESHOLD}
    for ax, (col, title) in zip(axes, cols):
        for det, name, colour, ls in specs:
            cv = curves[(curves.detector == det) & (curves.stratum == 'all')]
            cv = cv.sort_values('threshold')
            ax.plot(cv.false_alarms_per_h, cv[col], color=colour, ls=ls,
                    lw=1.4 if det != 'v15 native' else 1.1, label=name)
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
    axes[0].legend(loc='upper left', handlelength=2.0)
    axes[2].text(10, 0.03, ' 10/h', fontsize=fs.FONT - 2, color=C['muted'])
    axes[1].text(0.98, 0.03, f'open circles: BirdNET 0.8, v15 {fs.THRESHOLD:.1f}',
                 transform=axes[1].transAxes, ha='right', fontsize=fs.FONT - 2,
                 color=C['muted'])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--hop', type=int, default=1, choices=(1, 3),
                   help="BirdNET window hop of the comparison table")
    args = p.parse_args()
    fs.setup()
    import matplotlib.pyplot as plt

    v15 = sweep_curve(fs.EVAL / 'annotated_v15.csv', fs.V15)
    calls = per_call_found(fs.THRESHOLD)
    quality = quality_ranges()
    curves = pd.read_csv(fs.EVAL / f'compare_birdnet3.0_hop{args.hop}_vs_{Path(fs.V15).stem}.csv')

    fig = plt.figure(figsize=(fs.DOUBLE, 5.4))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.15, 1], hspace=0.55)
    top = outer[0].subgridspec(1, 3, width_ratios=[1, 1, 1.15], wspace=0.55)
    ax_a = fig.add_subplot(top[0])
    gb = top[1].subgridspec(2, 1, height_ratios=[3, 1.1], hspace=0.08)
    ax_b, ax_bq = fig.add_subplot(gb[0]), fig.add_subplot(gb[1])
    gc = top[2].subgridspec(1, 2, width_ratios=[1, 1], wspace=0.12)
    ax_c1, ax_c2 = fig.add_subplot(gc[0]), fig.add_subplot(gc[1])
    bot = outer[1].subgridspec(1, 3, wspace=0.08)
    axes_d = [fig.add_subplot(bot[i]) for i in range(3)]

    panel_sweep(ax_a, v15)
    panel_snr(ax_b, ax_bq, calls, quality)
    panel_sites(ax_c1, ax_c2, fs.EVAL / 'annotated_v15.csv')
    panel_birdnet(axes_d, curves)

    fs.label(ax_a, 'a', x=-0.2)
    fs.label(ax_b, 'b', x=-0.2)
    fs.label(ax_c1, 'c', x=-0.9)
    fs.label(axes_d[0], 'd', x=-0.12)
    fs.label(axes_d[1], 'e', x=-0.03)
    fs.label(axes_d[2], 'f', x=-0.03)

    n_found = int(calls.found.sum())
    print(f'v15 at {fs.THRESHOLD}: {n_found}/{len(calls)} calls found '
          f'({calls.snr.isna().sum()} without an SNR left out of b)')
    fs.save(fig, 'fig_3_validation' + ('' if args.hop == 1 else f'_hop{args.hop}'))


if __name__ == '__main__':
    main()
