"""
Timing checks on the real-time dev-kit sessions, and recall by call level.

For every session of a real-time run (xylo_realtime_all.sh):

  * clock: the chip's steps per wall-clock second over the session (1.0 = the
    5 ms step holds), and how far step-counted time has drifted from the wall
    clock by the end;
  * offset: each chip alarm paired with the nearest simulated alarm within 3 s;
    the median offset and its trend over the session (s per 600 s). A constant
    offset is the playback start latency, which xylo_realtime.py --report fits
    out per session; a trend would be drift.

Then, over all sessions, the share of calls found by the chip and by the
simulation in bins of call level at the microphone (dB SPL), from each
session's report (xylo_realtime.report, which aligns, scores and computes the
calibrated level of every call).

Writes <run>/realtime_checks_sessions.csv and <run>/realtime_checks_levels.csv.

Written with Claude (Anthropic, Claude Opus 5.5) from the scratch analysis of
2026-12-20; reviewed by the author.

Usage:
    python scripts/xylo_realtime_checks.py data/xylo/realtime_chip_50percent_volume
"""

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_annotated as ev
import xylo_realtime as xr

LEVEL_BINS = [30, 40, 45, 50, 55, 60, 65, 80]


def clock_and_offset(path, sim_all, merge=0.5):
    d = np.load(path, allow_pickle=True)
    m = json.loads(str(d['meta']))
    dt, events, play = m['dt'], m['events'], m['play']
    clock = d['clock']
    rate = np.polyfit(clock[:, 0], clock[:, 1], 1)[0] * dt
    wall_of_step = np.interp(d['step'], clock[:, 1], clock[:, 0])
    rec_t = wall_of_step - events['play_start'] + play['start_s']
    by_steps = (d['step'] - d['step'][0]) * dt - events['play_start'] + play['start_s']
    sim_on = ev.alarms(sim_all[play['file']], dt, m['threshold'], merge)[:, 0]
    t_spk = rec_t[d['spike'] > 0]
    on = np.array([t for i, t in enumerate(t_spk) if i == 0 or t - t_spk[i - 1] >= merge])
    pairs = []
    for t in on:
        if len(sim_on):
            j = np.argmin(abs(sim_on - t))
            if abs(sim_on[j] - t) < 3:
                pairs.append((t, sim_on[j] - t))
    pairs = np.array(pairs).reshape(-1, 2)
    row = {'session': path.stem, 'file': play['file'], 'chip_s_per_wall_s': rate,
           'step_vs_wall_drift_s': by_steps[-1] - rec_t[-1], 'chip_alarms': len(on),
           'sim_alarms': len(sim_on[(sim_on >= play['start_s']) &
                                    (sim_on < play['start_s'] + play['length_s'])]),
           'paired': len(pairs), 'offset_median_s': np.nan, 'offset_trend_s_per_600s': np.nan}
    if len(pairs) > 2:
        row['offset_median_s'] = float(np.median(pairs[:, 1]))
        row['offset_trend_s_per_600s'] = float(np.polyfit(pairs[:, 0], pairs[:, 1], 1)[0] * 600)

    return row


def call_levels(path):
    """The per-call table xylo_realtime.report prints, as a DataFrame."""
    args = SimpleNamespace(max_lag=2.0, merge=0.5, smooth=0.1, plot=False)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        xr.report(path, args)
    lines = buf.getvalue().splitlines()
    try:
        i = next(k for k, l in enumerate(lines) if l.startswith('calls at the microphone'))
    except StopIteration:
        return pd.DataFrame()
    rows = [l.split() for l in lines[i + 2:] if l.strip() and l.split()[-1] in ('True', 'False')]
    return pd.DataFrame([{'session': path.stem, 'start_s': float(r[0]), 'dB_SPL': float(r[1]),
                          'chip': r[2] == 'True', 'simulation': r[3] == 'True'} for r in rows])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run', type=Path, help='folder of real-time session .npz files')
    args = p.parse_args()

    files = sorted(args.run.glob('*.npz'))
    meta = json.loads(str(np.load(files[0], allow_pickle=True)['meta']))
    sim_all = np.load(ev.out_dir / f"annotated_{Path(meta['checkpoint']).stem}_trace.npz")

    s = pd.DataFrame([clock_and_offset(f, sim_all) for f in files])
    s.to_csv(args.run / 'realtime_checks_sessions.csv', index=False)
    print(s.round(5).to_string(index=False))

    c = pd.concat([call_levels(f) for f in files], ignore_index=True)
    c['bin'] = pd.cut(c.dB_SPL, LEVEL_BINS)
    lv = c.groupby('bin', observed=True).agg(calls=('chip', 'size'), chip=('chip', 'mean'),
                                             simulation=('simulation', 'mean')).reset_index()
    lv['bin'] = lv['bin'].astype(str)
    lv.to_csv(args.run / 'realtime_checks_levels.csv', index=False)
    print(f"\n{len(c)} calls; chip {c.chip.sum()}, simulation {c.simulation.sum()}, both "
          f"{(c.chip & c.simulation).sum()}")
    print(lv.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
