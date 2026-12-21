# -*- coding: utf-8 -*-
"""
Figure 3. The final model on the 24 hand-annotated field recordings
(2.80 h, 712 calls, sites GESASHIOP, KEMINFR, MANABIFR and YACHOOP, none used
in training or tuning). BirdNET on the same recordings is figure 4.

  a  calls found against false alarms per hour as the readout threshold is
     swept, at the network's own 5 ms resolution; the operating threshold
     1.126 (the tune fold's best) and the trained threshold 1.0 marked
  b  share of calls found by how far each call stands above the noise, each
     recording counted once: a dot per recording, the line the mean over the
     recordings with calls in the bin, 95 % intervals from a bootstrap over
     recordings. Pooled over calls, one calling bout of 19 loud calls in
     MANABIFR_20170629 (all missed) made up most of the top bin; --pooled
     draws that version (fig_3_validation_pooled) for comparison
  c  per site, at threshold 1.126: calls found and false alarms per hour
  d  detection latency at threshold 1.126: for each call found, the start of
     the first alarm that finds it minus the call's hand-marked start, with
     the length of the same calls for comparison. An alarm only counts up to
     1 s after the call ends (the matching rule), so later alarms are misses,
     not long latencies; this is network time and leaves out any delay the
     chip adds (figure 5)

Reads only saved results:
  data/evaluation/annotated_<v18>.csv                            (evaluate_annotated.py)
  data/evaluation/annotated_<v18>_trace.npz                     (evaluate_annotated.py)
  data/evaluation/annotated_call_snr.csv  per-call SNR, snr_db (annotated_call_snr.py)
  data/annotations/      the hand annotations

    python scripts/fig_3_validation.py
    python scripts/fig_3_validation.py --pooled   # b pooled over calls

Written with Claude (Anthropic, Claude Opus 5.5), an LLM coding assistant; reviewed by the author.
"""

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
    """Whether v18 finds each call at this threshold, with its SNR, site, length
    and, if found, its latency (first finding alarm's start minus call start)."""
    import evaluate_annotated as ev
    from birdcalledge import annotation

    anns = ev.recordings(fs.DATA / 'annotations')
    tr = np.load(fs.EVAL / f'annotated_{Path(fs.NET).stem}_trace.npz')
    dt = float(tr['dt'])
    snr = pd.read_csv(fs.EVAL / 'annotated_call_snr.csv')
    rule = SimpleNamespace(merge=fs.MERGE, early=fs.EARLY, late=fs.LATE)
    rows = []
    for a in anns:
        runs, hit, _, _ = ev.classify(a, tr[a.filename], dt, threshold, rule)
        found = hit.any(axis=0)
        calls = np.array(a.call_periods()).reshape(-1, 2)
        lat = [runs[hit[:, c], 0].min() - calls[c, 0] if f else np.nan
               for c, f in enumerate(found)]
        s = snr.loc[snr.file == a.filename].sort_values('call').snr_db.to_numpy()
        if len(s) != len(found):
            raise SystemExit(f'{a.filename}: {len(s)} SNR rows for {len(found)} calls')
        site, _ = annotation.parse_filename(a.filename)
        rows += [{'file': a.filename, 'site': site, 'snr': x, 'found': f, 'latency': l,
                  'length': b - a_} for x, f, l, (a_, b) in zip(s, found, lat, calls)]

    return pd.DataFrame(rows)


def panel_sweep(ax, net):
    cv = net.sort_values('threshold')
    ax.plot(cv.fa_h, cv.recall, color=C['net'], lw=1.4, marker='o', ms=2.2, zorder=3)
    tp = net[np.isclose(net.threshold, fs.TRAINED_THRESHOLD)].iloc[0]
    ax.plot(tp.fa_h, tp.recall, 'D', ms=3.5, mfc='white', mec=C['net'], mew=1.0, zorder=4)
    ax.annotate(f'{fs.TRAINED_THRESHOLD:.1f} (trained)', (tp.fa_h, tp.recall), xytext=(-5, 0),
                textcoords='offset points', ha='right', va='center',
                fontsize=fs.FONT - 2, color=C['muted'])
    pt = net[np.isclose(net.threshold, fs.THRESHOLD)].iloc[0]
    ax.plot(pt.fa_h, pt.recall, 'o', ms=6, mfc='white', mec=C['net'], mew=1.4, zorder=4)
    ax.annotate(f'threshold {fs.THRESHOLD:g} (operating):\n'
                f'{pt.recall:.1%} found, {pt.fa_h:.0f} false alarms/h',
                (pt.fa_h, pt.recall), xytext=(0.58, 0.04), textcoords='axes fraction',
                ha='left', va='bottom', fontsize=fs.FONT - 1, color=C['text'],
                arrowprops=dict(arrowstyle='-', color=C['muted'], lw=0.5))
    fs.fa_axis(ax, top=1000)
    ax.set_ylim(0, 0.75)
    ax.set_ylabel('share of calls found')
    ax.set_title('readout threshold swept, 5 ms resolution', color=C['muted'],
                 fontsize=fs.FONT - 1)


def panel_snr(ax, calls):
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
    ax.errorbar(centres, p, yerr=[p - lo, hi - p], fmt='o-', color=C['net'], ms=3,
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
    ax.set_title(f'field calls by loudness, {fs.NAME} at {fs.THRESHOLD:g}',
                 color=C['muted'], fontsize=fs.FONT - 1)

    ax.set_xlabel('call SNR (dB)')
    ax.set_xlim(0, 48)


def panel_snr_by_recording(ax, calls):
    """Share of calls found by SNR bin, each recording counted once: a dot per
    recording with calls in the bin (area ~ its calls there), the line the mean
    over those recordings, intervals from a bootstrap over recordings."""
    bins = np.arange(0, 33, 4)
    c = calls[np.isfinite(calls.snr)].copy()
    c['bin'] = np.digitize(c.snr, bins) - 1
    rng = np.random.default_rng(1)
    xs, means, los, his = [], [], [], []
    for i in range(len(bins) - 1):
        b = c[c.bin == i]
        if len(b) < 5:
            continue
        per = b.groupby('file').found.agg(['mean', 'size'])
        m, lo, hi = fs.recording_mean(per['mean'].to_numpy())
        x = (bins[i] + bins[i + 1]) / 2
        ax.scatter(x + rng.uniform(-1.1, 1.1, len(per)), per['mean'],
                   s=3 + 2.5 * np.sqrt(per['size']), color=C['line'], alpha=0.55, lw=0,
                   zorder=2)
        ax.text(x, 1.36, f'{len(per)}/{len(b)}', ha='center', va='top',
                fontsize=fs.FONT - 2, color=C['muted'], rotation=90)
        xs.append(x)
        means.append(m)
        los.append(lo)
        his.append(hi)
    means, los, his = map(np.array, (means, los, his))
    ax.errorbar(xs, means, yerr=[means - los, his - means], fmt='o-', color=C['net'], ms=3,
                lw=1.2, elinewidth=0.7, capsize=0, zorder=3)
    ax.text(47, 1.36, 'recordings/\ncalls per bin', ha='right', va='top',
            fontsize=fs.FONT - 2, color=C['muted'])
    # the empty right of the panel: no call is louder than 28 dB
    ax.text(47, 0.75, 'line: mean over recordings,\n95 % bootstrap over recordings\n'
            'dots: recordings, area ~ calls\n'
            f'dotted: audible (≥ {fs.AUDIBLE_DB:g} dB)', ha='right', va='top',
            fontsize=fs.FONT - 2, color=C['muted'], linespacing=1.25)
    ax.axvline(fs.AUDIBLE_DB, color=C['line'], lw=0.6, ls=':')
    ax.set_ylim(-0.03, 1.38)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel('share of calls found')
    ax.set_title(f'field calls by loudness, {fs.NAME} at {fs.THRESHOLD:g}, by recording',
                 color=C['muted'], fontsize=fs.FONT - 1)
    ax.set_xlabel('call SNR (dB)')
    ax.set_xlim(0, 48)
    return pd.DataFrame({'snr_bin': xs, 'mean': means, 'lo': los, 'hi': his})


def panel_sites(ax_r, ax_f, csv):
    d = pd.read_csv(csv)
    d = d[(d.checkpoint == fs.NET) & np.isclose(d.threshold, fs.THRESHOLD)]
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
            ax.barh(y, g.loc[s, col], height=0.62, color=C['net'], lw=0)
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
    ax_r.set_title(f'per site, {fs.NAME} at {fs.THRESHOLD:g} (dots: recordings)',
                   color=C['muted'], fontsize=fs.FONT - 1)


def panel_latency(ax, calls):
    f = calls[calls.found]
    lat, length = f.latency.to_numpy(), f.length.to_numpy()
    bins = np.arange(0, 1.2001, 0.04)
    ax.hist(lat, bins=bins, color=C['net'], lw=0, label='alarm start after call start')
    ax.hist(length, bins=bins, histtype='step', color=C['text'], lw=0.8,
            label='call length (call end)')
    med = np.median(lat)
    ax.axvline(med, color=C['text'], lw=0.6, ls=':')
    before = np.mean(lat < length)
    # to the right of the tallest bars, which reach the top near the median
    ax.text(0.47, 0.97, f'dotted: median {med * 1000:.0f} ms\n'
            f'{before:.0%} before the call ends', transform=ax.get_xaxis_transform(),
            va='top', fontsize=fs.FONT - 2, color=C['text'])
    ax.set_xlim(0, 1.2)
    ax.set_xlabel('time after call start (s)')
    ax.set_ylabel(f'calls found (n = {len(lat)})')
    ax.legend(loc='center right', bbox_to_anchor=(1.0, 0.55), handlelength=1.4)
    ax.set_title(f'detection latency, {fs.NAME} at {fs.THRESHOLD:g}', color=C['muted'],
                 fontsize=fs.FONT - 1)
    return med, before


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pooled', action='store_true',
                   help='b pooled over calls (Wilson intervals), as before; writes '
                        'fig_3_validation_pooled')
    args = p.parse_args()
    fs.setup()
    import matplotlib.pyplot as plt

    net = sweep_curve(fs.ANNOTATED, fs.NET)
    calls = per_call_found(fs.THRESHOLD)

    fig = plt.figure(figsize=(fs.DOUBLE, 4.6))
    outer = fig.add_gridspec(2, 2, width_ratios=[1, 1], height_ratios=[1, 1],
                             hspace=0.6, wspace=0.45)
    ax_a = fig.add_subplot(outer[0, 0])
    ax_b = fig.add_subplot(outer[0, 1])
    gc = outer[1, 0].subgridspec(1, 2, wspace=0.12)
    ax_c1, ax_c2 = fig.add_subplot(gc[0]), fig.add_subplot(gc[1])
    ax_d = fig.add_subplot(outer[1, 1])

    panel_sweep(ax_a, net)
    if args.pooled:
        panel_snr(ax_b, calls)
    else:
        print(panel_snr_by_recording(ax_b, calls).round(3).to_string(index=False))
    panel_sites(ax_c1, ax_c2, fs.ANNOTATED)
    med, before = panel_latency(ax_d, calls)

    fs.label(ax_a, 'a', x=-0.14)
    fs.label(ax_b, 'b', x=-0.14)
    fs.label(ax_c1, 'c', x=-0.95)
    fs.label(ax_d, 'd', x=-0.14)

    n_found = int(calls.found.sum())
    print(f'{fs.NAME} at {fs.THRESHOLD}: {n_found}/{len(calls)} calls found '
          f'({calls.snr.isna().sum()} without an SNR left out of b); latency median '
          f'{med * 1000:.0f} ms, {before:.1%} before the call ends')
    fs.save(fig, 'fig_3_validation' + ('_pooled' if args.pooled else ''))


if __name__ == '__main__':
    main()
