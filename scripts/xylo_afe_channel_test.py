"""
Why the dev kit loses calls in real-time playback of a rainy recording.

In the real-time run of all 24 annotated recordings (xylo_realtime_all.sh), the
dev kit found 1 call in MANABIFR_20210509 where the simulation found 28. Two
front-end recordings of 440-600 s of that recording (xylo_realtime.py --afe,
50 % and 100 % output volume) give the chip's own 16 front-end channels for the
same audio. This script asks where the difference arises:

  1. Call contrast per channel: the spike rate during annotated calls over the
     rate away from calls (>= 1.5 s from any call), for the chip's front end
     and the software front end (field_continuous.encode). Both 20 ms smoothed.
  2. The network (v18, chip arithmetic, so equal to XyloSim) run on the chip's
     front-end spikes, and on hybrids in which some channels are replaced, step
     for step, by the software front end's: low (0-4), middle (5-12), call
     band (8-9), high (13-15), low + high. Alarms and calls found are scored
     as in evaluate_annotated (merge 0.5 s; -0.25/+1.0 s around each call).

Each session is aligned to the recording by its logged playback start and a
constant lag, the one xylo_realtime.py --report fits on the summed channel
rate (-0.760 s at 50 %, -0.745 s at 100 %).

Writes data/xylo/afe_channel_test_contrast.csv and
data/xylo/afe_channel_test_network.csv.

Written with Claude (Anthropic, Claude Opus 5.5) from the scratch analysis of
2026-12-20; reviewed by the author.

Usage:
    python scripts/xylo_afe_channel_test.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import uniform_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import birdcalledge.nets
import evaluate_annotated as ev
import field_continuous
from birdcalledge import annotation

FILE = 'MANABIFR_20210509_050000.flac'
START, END = 440.0, 600.0
SESSIONS = {50: ('afe_MANABIFR_20210509_440_vol50.npz', -0.760),
            100: ('afe_MANABIFR_20210509_440_vol100.npz', -0.745)}
CHECKPOINT = 'synnetqatv18_stitch4_epoch_2500.pt'
THRESHOLD = 1.126
HYBRIDS = {'none (chip front end)': [], 'low 0-4': list(range(0, 5)),
           'middle 5-12': list(range(5, 13)), 'call band 8-9': [8, 9],
           'high 13-15': list(range(13, 16)), 'low + high': [0, 1, 2, 3, 4, 13, 14, 15]}
XYLO = ev.data_dir / 'xylo'


def load_session(name, lag, dt):
    d = np.load(XYLO / name, allow_pickle=True)
    meta = json.loads(str(d['meta']))
    raster = d['raster'].astype(np.float32)
    t = np.arange(len(raster)) * dt - meta['events']['play_start'] + START + lag
    return raster, t


def contrast(chip, t, soft, calls, dt):
    grid = np.arange(START + 2, END - 2, dt)
    c = np.stack([np.interp(grid, t, uniform_filter1d(chip[:, k], 4) / dt)
                  for k in range(chip.shape[1])], 1)
    s = uniform_filter1d(soft.astype(float), 4, axis=0)[np.round(grid / dt).astype(int)] / dt
    inside = ((grid[:, None] >= calls[None, :, 0]) & (grid[:, None] <= calls[None, :, 1])).any(1)
    near = ((grid[:, None] >= calls[None, :, 0] - 1.5) & (grid[:, None] <= calls[None, :, 1] + 1.5)).any(1)
    return c[inside].mean(0) / c[~near].mean(0), s[inside].mean(0) / s[~near].mean(0)


def run(net, x):
    net.reset_state()
    with torch.no_grad():
        y = net(torch.from_numpy(x[None].astype(np.float32)), record=False)[0][0, :, 0].numpy()
    net.reset_state()
    return y


def score(trace, t, calls, dt):
    on = ev.alarms(trace, dt, THRESHOLD, 0.5)[:, 0]
    on = t[np.clip(np.round(on / dt).astype(int), 0, len(t) - 1)]
    on = on[(on >= START) & (on < END)]
    hit = (on[:, None] >= calls[None, :, 0] - 0.25) & (on[:, None] <= calls[None, :, 1] + 1.0)
    return {'alarms': len(on), 'found': int(hit.any(0).sum()), 'calls': len(calls),
            'false_alarms': int((~hit.any(1)).sum()),
            'max_readout': float(trace[t >= START].max())}


def main():
    ann = {a.filename: a for a in annotation.load_all(ev.data_dir / 'annotations')}[FILE]
    calls = np.array(ann.call_periods()).reshape(-1, 2)
    calls = calls[(calls[:, 0] >= START + 1) & (calls[:, 1] <= END)]
    net = birdcalledge.nets.load_trained(ev.ckpt_dir / CHECKPOINT, output='vmem')
    dt = net.dt
    soft = field_continuous.encode(FILE, ann.duration, dt)

    rows_c, rows_n = [], []
    # the software front end from 30 s before the stretch, like the chip's quiet lead
    i0 = int(round((START - 30) / dt))
    xs = soft[i0:int(round(END / dt))]
    rows_n.append({'volume_pct': None, 'input': 'software front end',
                   **score(run(net, xs), (i0 + np.arange(len(xs))) * dt, calls, dt)})
    for vol, (name, lag) in SESSIONS.items():
        chip, t = load_session(name, lag, dt)
        c_chip, c_soft = contrast(chip, t, soft, calls, dt)
        rows_c += [{'volume_pct': vol, 'channel': k, 'chip_call_over_background': c_chip[k],
                    'software_call_over_background': c_soft[k]} for k in range(chip.shape[1])]
        play = np.flatnonzero((t >= START) & (t < END - dt))
        si = np.round(t[play] / dt).astype(int)
        for label, ch in HYBRIDS.items():
            x = chip.copy()
            if ch:
                x[np.ix_(play, ch)] = soft[np.ix_(si, ch)]
            rows_n.append({'volume_pct': vol, 'input': f'chip, software channels {label}'
                           if ch else 'chip front end', **score(run(net, x), t, calls, dt)})
        print(f"{vol} %: done", flush=True)

    c = pd.DataFrame(rows_c)
    n = pd.DataFrame(rows_n)
    c.to_csv(XYLO / 'afe_channel_test_contrast.csv', index=False)
    n.to_csv(XYLO / 'afe_channel_test_network.csv', index=False)
    print(c.pivot(index='channel', columns='volume_pct').round(2).to_string())
    print(n.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
