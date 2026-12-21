# -*- coding: utf-8 -*-
"""
BirdNET and the network on the hand-annotated recordings, scored by one rule.

Both detectors are scored on the same 3 s windows: BirdNET by its target
score in each window, the network by its peak readout in that window. The
threshold is swept over each one's whole range, so BirdNET's confidence and the
network's readout each trace a curve of calls found against false alarms per
hour.

Why the same windows. Scored at its own 5 ms resolution the network is judged
more strictly than a 3 s window detector: a window merges every crossing inside
it into one alarm and stretches the tolerance around each call by up to 3 s. A
fake BirdNET built from the network's own window peaks beat the network at its
native resolution by 2x at matched false-alarm rates -- a difference of
bookkeeping, not of detection. On shared windows that fake reproduces the
network exactly. The network at its native resolution ('<name> native') is still
reported; it is the field number for what the device would log.

The rule (both detectors):

  found        a call is found when a stretch above threshold overlaps it,
               widened by --early before and --late after. Stretches are
               taken unmerged here: BirdNET's windows overlap at a 1 s hop, and
               merging first would let one long alarm over a calling bout
               claim every call in it.
  false alarm  the stretches that overlap no widened call and no widened
               'uncertain' mark, merged where they are less than --merge
               apart; each merged piece is one false alarm. (Merging before
               excusing would let a detector that is always on raise one
               alarm per recording, touching a call, and never a false one.)
               A network run is one contiguous stretch however long, so at
               low thresholds a long run touching a call hides what it covers;
               at the operating points that matter its runs are short.

This is not quite evaluate_annotated.py's rule, which places a network alarm at
its onset; the network's numbers under that rule are printed alongside so the
difference is visible.

Reported per detector and threshold: recall over all calls, over audible calls
(dataset SNR >= --audible dB), over calling bouts (calls less than --bout-gap
apart), and false alarms per hour -- for all recordings and separately for the
two halves of the selection (recordings the BirdNET survey did and did not
flag at >= 0.8, which is how they were chosen). Then recall at matched
false-alarm rates, and which calls each detector finds that the other misses.

The same counts per recording (calls, audible calls and bouts, found, false
alarms, hours) go to compare_<tag>_by_recording.csv, so recall can be averaged
over recordings rather than pooled over calls: one long bout in one recording
then counts once (fig_4_birdnet.py).

Inputs: data/evaluation/birdnet_<version>_annotated.npz (birdnet_annotated.py),
the network's saved traces (evaluate_annotated.py), and the per-call SNR table.

    python scripts/compare_birdnet_annotated.py
    python scripts/compare_birdnet_annotated.py --hop 3      # BirdNET's default windows
    python scripts/compare_birdnet_annotated.py --threshold 1.126   # with v18's operating point

Written with Claude (Anthropic, Claude Opus 5.5), an LLM coding assistant; reviewed by the author.
"""

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

warnings.filterwarnings('ignore', message='.*ported to the v2 API.*')
import evaluate_annotated as ev

out_dir = ev.out_dir


def merge(intervals, gap):
    """Intervals joined where they overlap or are less than gap apart."""
    out = []
    for a, b in sorted(map(tuple, intervals)):
        if out and a - out[-1][1] < gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])

    return np.array(out).reshape(-1, 2)


def overlaps(x, windows):
    """[len(x) x len(windows)] whether each interval overlaps each window."""
    if len(x) == 0 or len(windows) == 0:
        return np.zeros((len(x), len(windows)), bool)
    return (x[:, None, 0] <= windows[None, :, 1]) & (x[:, None, 1] >= windows[None, :, 0])


def score(stretches, calls, unsure, args):
    """Calls found (per call) and false alarms, for one recording."""
    widen = lambda w: np.c_[w[:, 0] - args.early, w[:, 1] + args.late] if len(w) else w
    found = overlaps(stretches, widen(calls)).any(axis=0)
    # stretches near a call or an uncertain mark are excused one by one, before
    # merging: merged first, a detector that is on all the time would make one
    # alarm per recording that touches a call and is never false
    near = overlaps(stretches, widen(np.r_[calls, unsure])).any(axis=1)
    false = merge(stretches[~near], args.merge)

    return found, len(false), len(merge(stretches, args.merge))


def birdnet_stretches(starts, scores, th, segment):
    s = starts[scores >= th]
    return np.c_[s, s + segment]


def net_stretches(trace, dt, th):
    return ev.alarms(trace, dt, th, merge=0.0)


def window_peaks(trace, dt, starts, segment):
    """The network's peak readout in each of BirdNET's windows."""
    n = int(round(segment / dt))
    idx = np.round(starts / dt).astype(int)
    return np.array([trace[i:i + n].max() for i in idx])


def bouts(calls, gap):
    """Bout index of each call: calls less than gap apart share a bout."""
    idx, last, b = [], -np.inf, -1
    for a, e in calls:
        if a - last >= gap:
            b += 1
        idx.append(b)
        last = e

    return np.array(idx, int)


def sweep(name, stretches_of, thresholds, recs, args):
    """Per threshold: recall (all, audible, bouts) and false alarms, by stratum,
    and the counts behind them per recording."""
    rows, found_at, by_rec = [], {}, []
    for th in thresholds:
        per = []
        for r in recs:
            f, fa, n = score(stretches_of(r, th), r['calls'], r['unsure'], args)
            per.append((r, f, fa, n))
            aud = r['snr'] >= args.audible
            bf = pd.Series(f).groupby(r['bout']).any() if len(f) else pd.Series(dtype=bool)
            by_rec.append({'detector': name, 'threshold': th, 'file': r['file'],
                           'flagged': r['flagged'], 'hours': r['hours'],
                           'calls': len(f), 'found': int(f.sum()),
                           'audible': int(aud.sum()), 'audible_found': int(f[aud].sum()),
                           'bouts': len(bf), 'bouts_found': int(bf.sum()),
                           'false_alarms': fa, 'alarms': n})
        found_at[th] = np.concatenate([f for _, f, _, _ in per])
        for stratum in ('all', 'flagged', 'not flagged'):
            sel = [(r, f, fa, n) for r, f, fa, n in per
                   if stratum == 'all' or (stratum == 'flagged') == r['flagged']]
            if not sel:
                continue
            f = np.concatenate([x[1] for x in sel])
            snr = np.concatenate([x[0]['snr'] for x in sel])
            bout_found = [pd.Series(x[1]).groupby(x[0]['bout']).any().to_numpy()
                          for x in sel if len(x[1])]
            bout_found = np.concatenate(bout_found) if bout_found else np.array([])
            hours = sum(x[0]['hours'] for x in sel)
            rows.append({'detector': name, 'threshold': th, 'stratum': stratum,
                         'recall': f.mean() if len(f) else np.nan,
                         'recall_audible': f[snr >= args.audible].mean()
                         if (snr >= args.audible).any() else np.nan,
                         'recall_bouts': bout_found.mean() if len(bout_found) else np.nan,
                         'false_alarms_per_h': sum(x[2] for x in sel) / hours,
                         'alarms_per_h': sum(x[3] for x in sel) / hours,
                         'calls': len(f), 'audible': int((snr >= args.audible).sum()),
                         'bouts': len(bout_found), 'hours': hours})

    return pd.DataFrame(rows), found_at, pd.DataFrame(by_rec)


def at_rate(curve, rate, col):
    """Best recall among thresholds whose false-alarm rate is within rate."""
    ok = curve[curve['false_alarms_per_h'] <= rate]
    if ok.empty:
        return np.nan, np.nan
    best = ok.loc[ok[col].idxmax()]
    return best[col], best['threshold']


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--birdnet', type=Path, default=out_dir / 'birdnet_3.0_annotated.npz')
    p.add_argument('--checkpoint', default='synnetqatv18_stitch4_epoch_2500.pt')
    p.add_argument('--name', help='the network\'s label; default the vNN in the checkpoint name')
    p.add_argument('--hop', type=float, default=1.0,
                   help='BirdNET window hop to use: 1 (as run) or 3 (its default)')
    p.add_argument('--early', type=float, default=0.25)
    p.add_argument('--late', type=float, default=1.0)
    p.add_argument('--merge', type=float, default=0.5)
    p.add_argument('--audible', type=float, default=21.0, help='dataset SNR, dB')
    p.add_argument('--bout-gap', type=float, default=60.0)
    p.add_argument('--threshold', type=float, action='append', default=[],
                   help='a network threshold to add to the sweep, such as the operating '
                        'threshold (xylo_deploy.THRESHOLD); repeatable')
    p.add_argument('--snr', type=Path, default=out_dir / 'annotated_call_snr.csv',
                   help='per-call SNR, annotated_call_snr.py')
    p.add_argument('--queue', type=Path, default=ev.data_dir / 'annotation_queue.csv')
    p.add_argument('--annotations', default=str(ev.data_dir / 'annotations'))
    p.add_argument('--tag', default=None)
    p.add_argument('--out-dir', type=Path, default=out_dir, help='where the table and plot go')
    p.add_argument('--plot', action='store_true')
    args = p.parse_args()
    if args.name is None:
        m = re.search(r'v\d+', Path(args.checkpoint).stem)
        args.name = m.group(0) if m else Path(args.checkpoint).stem
    name, native = args.name, f'{args.name} native'

    bn = np.load(args.birdnet)
    meta = json.loads(str(bn['meta']))
    segment = meta['segment_s']
    if args.hop % meta['hop_s'] > 1e-9:
        raise SystemExit(f"BirdNET was run at a {meta['hop_s']} s hop; --hop must be a multiple")
    net = np.load(out_dir / f"annotated_{Path(args.checkpoint).stem}_trace.npz")
    dt = float(net['dt'])

    snr = pd.read_csv(args.snr)
    flagged = pd.read_csv(args.queue).set_index('filename')['birdnet_target_detections'] > 0
    anns = ev.recordings(args.annotations)
    recs = []
    for a in anns:
        calls = np.array(a.call_periods()).reshape(-1, 2)
        s = snr.loc[snr['file'] == a.filename].sort_values('call')['snr_db'].to_numpy()
        if len(s) != len(calls):
            raise SystemExit(f"{a.filename}: {len(s)} SNR rows for {len(calls)} calls")
        starts, scores = bn[f'{a.filename}/start'], bn[f'{a.filename}/score']
        keep = np.isclose(np.mod(starts + 1e-9, args.hop), 0, atol=1e-6)
        recs.append({'file': a.filename, 'calls': calls, 'snr': s,
                     'unsure': np.array(a.call_periods(labels=('uncertain',))).reshape(-1, 2),
                     'bout': bouts(calls, args.bout_gap), 'hours': a.examined_seconds / 3600,
                     'flagged': bool(flagged.get(a.filename, False)),
                     'starts': starts[keep], 'scores': scores[keep], 'trace': net[a.filename],
                     'peaks': window_peaks(net[a.filename], dt, starts[keep], segment)})

    n_calls = sum(len(r['calls']) for r in recs)
    print(f"{len(recs)} recordings, {sum(r['hours'] for r in recs):.2f} h, {n_calls} calls; "
          f"BirdNET {meta['model']} ({meta['label']}), 3 s windows at a {args.hop:g} s hop")

    bn_th = np.unique(np.r_[np.arange(0.01, 1.0, 0.01), 0.5, 0.8])
    net_th = np.unique(np.r_[np.round(np.arange(0.5, 3.01, 0.02), 2), args.threshold])
    c_bn, f_bn, r_bn = sweep('BirdNET', lambda r, th: birdnet_stretches(r['starts'], r['scores'],
                                                                  th, segment),
                       bn_th, recs, args)
    c_net, f_net, r_net = sweep(name, lambda r, th: birdnet_stretches(r['starts'], r['peaks'],
                                                                th, segment),
                         net_th, recs, args)
    c_fine, _, r_fine = sweep(native, lambda r, th: net_stretches(r['trace'], dt, th),
                      net_th, recs, args)
    curves = pd.concat([c_bn, c_net, c_fine], ignore_index=True)
    tag = args.tag or f"birdnet{meta['model']}_hop{args.hop:g}_vs_{Path(args.checkpoint).stem}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    curves.to_csv(args.out_dir / f"compare_{tag}.csv", index=False)
    pd.concat([r_bn, r_net, r_fine], ignore_index=True).to_csv(
        args.out_dir / f"compare_{tag}_by_recording.csv", index=False)

    pd.set_option('display.width', 170)
    show = curves[(curves['stratum'] == 'all') &
                  (((curves.detector == 'BirdNET') & curves.threshold.isin([0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9])) |
                   (curves.detector.str.startswith(name) & curves.threshold.isin([0.8, 0.9, 1.0, 1.1, 1.2, 1.4])))]
    print("\nselected thresholds, all recordings:")
    print(show[['detector', 'threshold', 'recall', 'recall_audible', 'recall_bouts',
                'false_alarms_per_h', 'alarms_per_h']].round(3).to_string(index=False))

    print("\nrecall at matched false-alarm rates (best threshold within the rate):")
    rows = []
    for stratum in ('all', 'flagged', 'not flagged'):
        for rate in (5, 10, 20, 40, 80):
            row = {'stratum': stratum, 'fa_per_h<=': rate}
            for det in ('BirdNET', name, native):
                cv = curves[(curves.detector == det) & (curves.stratum == stratum)]
                for col, short in (('recall', 'calls'), ('recall_audible', 'audible'),
                                   ('recall_bouts', 'bouts')):
                    row[f'{det} {short}'], _ = at_rate(cv, rate, col)
            rows.append(row)
    print(pd.DataFrame(rows).round(2).to_string(index=False))

    print("\nwho finds which call, at matched rates (all recordings):")
    snr_all = np.concatenate([r['snr'] for r in recs])
    for rate in (10, 40):
        _, tb = at_rate(c_bn[c_bn.stratum == 'all'], rate, 'recall')
        _, tn = at_rate(c_net[c_net.stratum == 'all'], rate, 'recall')
        if np.isnan(tb) or np.isnan(tn):
            continue
        b, n = f_bn[tb], f_net[tn]
        aud = snr_all >= args.audible
        print(f"  <= {rate}/h (BirdNET {tb:.2f}, {name} {tn:.2f}): both {np.sum(b & n)}, "
              f"BirdNET only {np.sum(b & ~n)}, {name} only {np.sum(~b & n)}, "
              f"neither {np.sum(~b & ~n)}  |  audible: both {np.sum(b & n & aud)}, "
              f"BirdNET only {np.sum(b & ~n & aud)}, {name} only {np.sum(~b & n & aud)}, "
              f"neither {np.sum(~b & ~n & aud)}")

    from types import SimpleNamespace
    onset = SimpleNamespace(merge=args.merge, early=args.early, late=args.late)
    print(f"\n{name} under evaluate_annotated.py's onset rule, for reference:")
    for th in (0.9, 1.0, 1.1, 1.2):
        s = [ev.score(a, r['trace'], dt, th, onset) for a, r in zip(anns, recs)]
        hours = sum(r['hours'] for r in recs)
        print(f"  {th}: recall {sum(x['found'] for x in s) / n_calls:.3f}, "
              f"{sum(x['false_alarms'] for x in s) / hours:.1f} false alarms/h")

    print(f"\nwritten {args.out_dir / f'compare_{tag}.csv'}")
    if args.plot:
        plot(curves, args.out_dir / f"compare_{tag}.png", args)


def plot(curves, path, args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    name, native = args.name, f'{args.name} native'
    colours = {'BirdNET': '#1b6ca8', name: '#d95f02', native: '#d95f02'}
    styles = {'BirdNET': '-', name: '-', native: ':'}
    marks = {'BirdNET': (0.5, 0.8), name: (1.0,), native: (1.0,)}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, (col, title) in zip(axes, [('recall', 'all calls'),
                                       ('recall_audible', f'audible calls (>= {args.audible:g} dB)'),
                                       ('recall_bouts', f'calling bouts (gap < {args.bout_gap:g} s)')]):
        for det, c in colours.items():
            cv = curves[(curves.detector == det) & (curves.stratum == 'all')].sort_values('threshold')
            ax.plot(cv['false_alarms_per_h'], cv[col], color=c, lw=1.8, ls=styles[det],
                    label=det if det != native else f'{name}, 5 ms resolution')
            for th in marks[det]:
                pt = cv[np.isclose(cv.threshold, th)]
                ax.plot(pt['false_alarms_per_h'], pt[col], 'o', color=c, ms=6)
                ax.annotate(f'{th:g}', (pt['false_alarms_per_h'].iloc[0], pt[col].iloc[0]),
                            textcoords='offset points', xytext=(5, -10), fontsize=8, color=c)
        ax.set_xscale('symlog', linthresh=1)
        ax.set_xlim(0, 300)
        ax.set_title(title)
        ax.set_xlabel('false alarms per hour')
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('fraction found')
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"plot: {path}")


if __name__ == '__main__':
    main()
