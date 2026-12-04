# -*- coding: utf-8 -*-
"""
Score checkpoints against the hand-annotated recordings, run as the chip
would run them: each recording one unbroken stream from rest, no windows and
no resets.

This is the field measurement the clip benchmarks stand in for. The clip
numbers say how well the network separates a call from a non-call it is
shown; these say how many of the Ruddy Kingfisher calls in a real recording
it finds, and how often it raises an alarm when none is calling, per hour of
real audio. The annotations mark every kingfisher call however faint, so a
missed call here is a real miss, and an alarm away from every mark is a real
false alarm, not a disagreement with BirdNET.

Only recordings ticked complete are used, and none of them contributed a clip
to training (checked below; the script refuses if one did).

What counts
-----------
Readout: the potential of the readout neuron, integrated without reset (the
'vmem' network; see nets.load_trained). An alarm is a stretch where it is at or
above the threshold; stretches less than --merge apart are one alarm, and an
alarm is placed at its first crossing. Peak potential at or above 1.0 gives the
same decision as the spiking readout with reset (checked on all 3456 tune
clips), so threshold 1.0 is the chip at its trained threshold.

Calls: the marked 'call' events merged where they overlap
(Annotation.call_periods): one readout says a kingfisher is calling, not how
many, so two birds over each other are one thing to find.

A call is found when an alarm starts between --early before its onset and
--late after its end. An alarm that starts inside no call's window is a false
alarm, unless it falls in the window of a mark labelled 'uncertain', which
counts neither way. Calls are about 0.5 s long and their onsets about 5 s
apart (5th percentile 2.3 s), so the windows almost never touch.

Outputs, in data/evaluation/:
    annotated_<run>.csv        per checkpoint, recording and threshold
    annotated_<run>_trace.npz  the readout traces, so a different threshold or
                               matching rule needs no new run (--from-traces)

Usage
-----
    python scripts/evaluate_annotated.py --checkpoint synnetqatv14_wide4_epoch_2500.pt

Several checkpoints, each at its tune-fold threshold as well as at 1.0:

    python scripts/evaluate_annotated.py \\
        --checkpoint synnetqatv14_wide4_epoch_2500.pt \\
        --checkpoint synnetqatv15_stitch4_epoch_2500.pt --tune-threshold

A trace file written elsewhere -- the chip's readout from xylo_accelerated.py,
say -- scored the same way, next to the simulation:

    python scripts/evaluate_annotated.py         --checkpoint synnetqatv15_stitch4_epoch_2500.pt --from-traces         --traces data/xylo/accelerated_chip_synnetqatv15_stitch4_epoch_2500/annotated_trace.npz
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import birdcalledge
from birdcalledge import annotation
import field_continuous

data_dir = Path(__file__).parent.parent / 'data'
ckpt_dir = data_dir / 'checkpoints'
out_dir = data_dir / 'evaluation'

SWEEP = np.round(np.arange(0.5, 3.01, 0.1), 2)


def recordings(ann_dir):
    """The complete annotations, refusing any recording that trained a network."""
    anns = [a for a in annotation.load_all(ann_dir) if a.complete]
    if not anns:
        raise SystemExit(f"no complete annotations in {ann_dir}")
    try:
        used = annotation.used_recordings()
    except Exception as err:               # the bucket may be unreachable
        warnings.warn(f"could not check against the training recordings: {err}")
        used = set()
    clash = [a.filename for a in anns if a.filename in used]
    if clash:
        raise SystemExit(f"these trained a network and cannot measure one: {clash}")

    return anns


def readout_traces(net, rasters, rows):
    """The readout potential over each raster, every recording from rest.

    Rockpool carries only batch row 0's state from one forward call into the
    next, so a recording is never split across calls: each call takes whole
    recordings, zero-padded to the longest in the call, and the state is reset
    before it. Recordings are grouped by length so the padding stays small.
    """
    order = np.argsort([len(r) for r in rasters])
    out = [None] * len(rasters)
    with torch.no_grad():
        for i in range(0, len(order), rows):
            idx = order[i:i + rows]
            n_t = max(len(rasters[j]) for j in idx)
            x = np.zeros((len(idx), n_t, rasters[idx[0]].shape[1]), np.float32)
            for k, j in enumerate(idx):
                x[k, :len(rasters[j])] = rasters[j]
            net.reset_state()
            t0 = time.time()
            y = net(torch.from_numpy(x), record=False)[0][..., 0].numpy()
            for k, j in enumerate(idx):
                out[j] = y[k, :len(rasters[j])].copy()
            print(f"    {len(idx)} recordings x {n_t * net.dt:.0f} s "
                  f"in {time.time() - t0:.0f} s", flush=True)
    net.reset_state()

    return out


def alarms(trace, dt, threshold, merge):
    """Onsets and ends of the stretches at or above threshold, merged."""
    above = np.concatenate([[False], trace >= threshold, [False]])
    edges = np.flatnonzero(np.diff(above.astype(np.int8)))
    runs = []
    for a, b in zip(edges[::2] * dt, edges[1::2] * dt):
        if runs and a - runs[-1][1] < merge:
            runs[-1][1] = b
        else:
            runs.append([a, b])

    return np.array(runs).reshape(-1, 2)


def classify(ann, trace, dt, threshold, args):
    """The alarms, which calls each one finds, which sit near an uncertain
    mark, and which are false: (runs, hit [alarms x calls], near_unsure, false)."""
    runs = alarms(trace, dt, threshold, args.merge)
    onsets = runs[:, 0]
    calls = np.array(ann.call_periods()).reshape(-1, 2)
    unsure = np.array(ann.call_periods(labels=('uncertain',))).reshape(-1, 2)

    def inside(t, windows):
        return ((t[:, None] >= windows[None, :, 0] - args.early) &
                (t[:, None] <= windows[None, :, 1] + args.late))

    hit = inside(onsets, calls)
    near_unsure = inside(onsets, unsure).any(axis=1)
    false = ~hit.any(axis=1) & ~near_unsure

    return runs, hit, near_unsure, false


def score(ann, trace, dt, threshold, args):
    """Calls found, false alarms and latency for one recording at one threshold."""
    runs, hit, near_unsure, false = classify(ann, trace, dt, threshold, args)
    onsets = runs[:, 0]
    calls = np.array(ann.call_periods()).reshape(-1, 2)
    found = hit.any(axis=0)

    latency = [onsets[hit[:, c]].min() - calls[c, 0] for c in np.flatnonzero(found)]

    return {
        'calls': len(calls), 'found': int(found.sum()),
        'alarms': len(onsets), 'false_alarms': int(false.sum()),
        'near_uncertain': int(near_unsure.sum()),
        'alarm_s': float((runs[:, 1] - runs[:, 0]).sum()),
        'latency_sum': float(np.sum(latency)), 'latency_n': len(latency),
    }


def tune_threshold(ckpt):
    """The tune-fold stream threshold with the best balanced accuracy at this
    checkpoint's step, from the run's history, if it recorded one."""
    ck = torch.load(ckpt_dir / ckpt, map_location='cpu')
    cfg = ck.get('config') or {}
    cfg = cfg if isinstance(cfg, dict) else vars(cfg)
    hist = data_dir / 'loss' / f"{cfg.get('run_name')}_history.json"
    if not hist.exists():
        return None
    for e in json.loads(hist.read_text())['held_out']:
        if e['epoch'] == ck.get('epoch') and 'stream' in e:
            return round(float(e['stream']['best_threshold']), 3)

    return None


def summarise(df):
    g = df.groupby(['checkpoint', 'threshold'], sort=False).sum(numeric_only=True)
    hours = g['examined_s'] / 3600
    return pd.DataFrame({
        'recall': g['found'] / g['calls'],
        'false_alarms_per_h': g['false_alarms'] / hours,
        'alarms_per_h': g['alarms'] / hours,
        'alarm_time_pct': 100 * g['alarm_s'] / g['examined_s'],
        'mean_latency_s': g['latency_sum'] / g['latency_n'].clip(lower=1),
        'found': g['found'], 'calls': g['calls'], 'false_alarms': g['false_alarms'],
    })


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', action='append', default=[],
                    help='filename in data/checkpoints; repeat to compare')
    ap.add_argument('--traces', action='append', default=[], type=Path,
                    help='a saved trace file (dt plus one trace per recording) to '
                         'score as it is, labelled by its directory; repeatable')
    ap.add_argument('--threshold', type=float, action='append', default=None,
                    help='readout thresholds to report (default 1.0); repeatable')
    ap.add_argument('--tune-threshold', action='store_true',
                    help="also report each checkpoint at its tune-fold stream "
                         "threshold from the run's history")
    ap.add_argument('--merge', type=float, default=0.5,
                    help='alarms closer together than this are one alarm (s)')
    ap.add_argument('--early', type=float, default=0.25,
                    help='an alarm may start this long before a call (s)')
    ap.add_argument('--late', type=float, default=1.0,
                    help='and this long after the call ends (s)')
    ap.add_argument('--rows', type=int, default=8,
                    help='recordings per forward call')
    ap.add_argument('--annotations', default=str(data_dir / 'annotations'))
    ap.add_argument('--from-traces', action='store_true',
                    help='reuse saved traces instead of running the networks')
    ap.add_argument('--tag', default=None, help='output name; default the first checkpoint')

    return ap.parse_args()


def main():
    args = parse_args()
    if not args.checkpoint and not args.traces:
        raise SystemExit("give --checkpoint or --traces")
    thresholds = args.threshold or [1.0]
    anns = recordings(args.annotations)
    hours = sum(a.examined_seconds for a in anns) / 3600
    n_calls = sum(len(a.call_periods()) for a in anns)
    print(f"{len(anns)} complete recordings, {hours:.2f} h, {n_calls} calls to find "
          f"(overlapping marks merged)", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    labels = list(args.checkpoint) + [f'{t.parent.name}/{t.stem}' for t in args.traces]
    tag = args.tag or Path(labels[0]).stem
    rasters = None
    rows, reported = [], []
    for ckpt, given in [(c, None) for c in args.checkpoint] + list(zip(labels[len(args.checkpoint):], args.traces)):
        trace_file = given or out_dir / f'annotated_{Path(ckpt).stem}_trace.npz'
        if given is not None or (args.from_traces and trace_file.exists()):
            saved = np.load(trace_file)
            dt = float(saved['dt'])
            missing = [a.filename for a in anns if a.filename not in saved.files]
            if missing:
                raise SystemExit(f"{trace_file} has no trace for {missing}")
            traces = [saved[a.filename] for a in anns]
            print(f"\n{ckpt}: traces from {trace_file.name}", flush=True)
        else:
            net = birdcalledge.nets.load_trained(ckpt_dir / ckpt, output='vmem')
            dt = net.dt
            if rasters is None:
                print("encoding the recordings (cached after the first time)", flush=True)
                rasters = [field_continuous.encode(a.filename, a.duration, dt) for a in anns]
            print(f"\n{ckpt}: QAT {net.qat_state()}", flush=True)
            traces = readout_traces(net, rasters, args.rows)
            np.savez_compressed(trace_file, dt=dt,
                                **{a.filename: t for a, t in zip(anns, traces)})

        ths = list(thresholds)
        if args.tune_threshold and given is None:
            t = tune_threshold(ckpt)
            print(f"  tune-fold threshold: {t}")
            if t is not None and t not in ths:
                ths.append(t)

        reported += [(ckpt, th) for th in ths]
        for th in sorted(set(ths) | set(SWEEP.tolist())):
            for a, tr in zip(anns, traces):
                site, _ = annotation.parse_filename(a.filename)
                rows.append({'checkpoint': ckpt, 'threshold': th, 'filename': a.filename,
                             'site': site, 'examined_s': a.examined_seconds,
                             **score(a, tr, dt, th, args)})

    every = pd.DataFrame(rows)
    every.to_csv(out_dir / f'annotated_{tag}.csv', index=False)
    key = list(zip(every['checkpoint'], every['threshold']))
    df = every[[k in reported for k in key]]
    sweep = every[every['threshold'].isin(SWEEP)]

    pd.set_option('display.width', 160)
    print(f"\n=== {hours:.2f} h, {n_calls} calls ===")
    print(summarise(df).round(3).to_string())

    print("\nper site:")
    site = df.groupby(['checkpoint', 'threshold', 'site']).sum(numeric_only=True)
    print(pd.DataFrame({
        'hours': site['examined_s'] / 3600,
        'recall': site['found'] / site['calls'],
        'found': site['found'], 'calls': site['calls'],
        'false_alarms': site['false_alarms'],
        'fa_per_h': site['false_alarms'] / (site['examined_s'] / 3600),
    }).round(3).to_string())

    print("\nsweep (recall / false alarms per hour):")
    s = summarise(sweep)
    tab = pd.DataFrame({ck: [f"{r:.2f} / {f:5.1f}" for r, f in zip(
        s.loc[ck, 'recall'], s.loc[ck, 'false_alarms_per_h'])]
        for ck in labels}, index=s.loc[labels[0]].index)
    print(tab.to_string())
    print(f"\nwritten {out_dir / f'annotated_{tag}.csv'}")


if __name__ == '__main__':
    main()
