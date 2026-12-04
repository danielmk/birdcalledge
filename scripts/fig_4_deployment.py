# -*- coding: utf-8 -*-
"""
Figure 4. The final model on the XyloAudio 3 dev kit.

No chip data exists yet. Every panel draws from the files the deployment
scripts write, and draws a labelled placeholder where a file is missing, so
the figure fills itself in once the runs are done:

  a  chip readout against the simulated readout over one stretch of an
     annotated recording                  accelerated run: annotated_trace.npz
  b  agreement per recording: correlation and share of 5 ms steps on which
     chip and simulation disagree about threshold   accelerated run: chip_vs_sim.csv
  c  calls found against false alarms per hour, chip and simulation scored by
     the same rule on the recordings the chip ran whole
                                          accelerated run: annotated_trace.npz
  d  power per rail (IO, analogue, digital), idle and while a recording plays
                                          real-time sessions: <tag>.npz

Where the files come from:
  python scripts/xylo_accelerated.py
      -> data/xylo/accelerated_chip_<v15>/annotated_trace.npz, chip_vs_sim.csv, meta.json
  python scripts/xylo_realtime.py --duration 300 --tag idle
      -> data/xylo/idle.npz
  python scripts/xylo_realtime.py --play <recording> --start <s> --length <s>
      -> data/xylo/realtime_<recording>_<start>.npz   (power before and during playback)

A run on another backend (xylo_accelerated.py --backend torch or xylosim) can
stand in with --accelerated; the panels then say which backend they show, so a
software check can never pass for the chip.

    python scripts/fig_4_deployment.py
    python scripts/fig_4_deployment.py --accelerated data/xylo/test_torch   # layout check
"""

import argparse
import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import figstyle as fs
from figstyle import C

warnings.filterwarnings('ignore')

XYLO = fs.DATA / 'xylo'
RAILS = ('io_power', 'analog_power', 'digital_power')
RAIL_NAMES = ('IO', 'analogue', 'digital')
SIM = '#999999'
IDLE, ACTIVE = '#84b9f3', '#1757ac'     # one hue, light to dark: idle -> active


def placeholder(ax, title, source):
    import textwrap
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linestyle((0, (3, 2)))
        sp.set_edgecolor(C['line'])
    ax.set_facecolor('#fafafa')
    width = max(28, int(ax.get_position().width * 110))
    lines, cur = [], 'reads'
    for part in source.replace('/', '/ ').split(' '):
        if len(cur) + len(part) > width:
            lines.append(cur)
            cur = ''
        cur += part if cur.endswith('/') or not cur else ' ' + part
    body = textwrap.fill(title, width) + chr(10) * 2 + chr(10).join(lines + [cur])
    ax.text(0.5, 0.62, 'PLACEHOLDER: no chip data yet', transform=ax.transAxes,
            ha='center', va='center', fontsize=fs.FONT - 2, fontweight='bold', color=C['muted'])
    ax.text(0.5, 0.52, body, transform=ax.transAxes, ha='center', va='top',
            fontsize=fs.FONT - 2, color=C['muted'], linespacing=1.3)


def backend_note(ax, backend):
    if backend != 'chip':
        ax.text(0.99, 0.02, f'{backend} backend, not the chip', transform=ax.transAxes,
                ha='right', va='bottom', fontsize=fs.FONT - 2, color=C['text'],
                fontweight='bold')


def load_accelerated(run_dir):
    trace = run_dir / 'annotated_trace.npz'
    if not trace.exists():
        return None
    meta = json.loads((run_dir / 'meta.json').read_text())
    sim = np.load(fs.EVAL / f"annotated_{Path(meta['checkpoint']).stem}_trace.npz")
    chip = np.load(trace)
    csv = run_dir / 'chip_vs_sim.csv'
    return {'chip': chip, 'sim': sim, 'meta': meta, 'dt': float(chip['dt']),
            'backend': meta.get('backend', '?'),
            'agree': pd.read_csv(csv) if csv.exists() else None}


def panel_trace(ax, acc, length=40.0):
    """The stretch with the most simulated alarms in the first recording run."""
    files = [f for f in acc['chip'].files if f != 'dt']
    f = max(files, key=lambda k: (acc['sim'][k][:len(acc['chip'][k])] >= 1.0).sum())
    c, s = acc['chip'][f], acc['sim'][f][:len(acc['chip'][f])]
    dt = acc['dt']
    n = int(round(length / dt))
    score = np.convolve((s >= fs.THRESHOLD).astype(float), np.ones(n), 'valid')
    i0 = int(np.argmax(score)) if len(score) else 0
    t = (i0 + np.arange(min(n, len(c) - i0))) * dt
    ax.plot(t, s[i0:i0 + len(t)], color=SIM, lw=1.6, label='simulation')
    ax.plot(t, c[i0:i0 + len(t)], color=C['v15'], lw=0.7, label='chip')
    ax.axhline(fs.THRESHOLD, color=C['muted'], lw=0.6, ls=(0, (2, 1.5)))
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel(f'time in {Path(f).stem} (s)')
    ax.set_ylabel('readout potential')
    ax.legend(loc='upper right', ncol=2)
    backend_note(ax, acc['backend'])


def panel_agreement(ax, acc):
    d = acc['agree']
    y = np.arange(len(d))
    ax.scatter(d['disagree_pct'], y, s=10, color=C['v15'], lw=0, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{f.split('_')[0]} {f.split('_')[1][:4]}-{f.split('_')[1][4:6]}-{f.split('_')[1][6:8]}"
                        for f in d['file']],
                       fontsize=fs.FONT - 2)
    ax.set_xlabel('steps on opposite sides of threshold (%)')
    ax.set_xlim(0, max(1.0, d['disagree_pct'].max() * 1.2))
    ax.text(1.0, 1.0, f"r ≥ {d['r'].min():.4f} in every recording", transform=ax.transAxes,
            ha='right', va='bottom', fontsize=fs.FONT - 2, color=C['muted'])
    backend_note(ax, acc['backend'])


def panel_field(ax, acc):
    import evaluate_annotated as ev

    anns = {a.filename: a for a in ev.recordings(fs.DATA / 'annotations')}
    dt = acc['dt']
    done = [a for f, a in anns.items() if f in acc['chip'].files
            and len(acc['chip'][f]) * dt >= a.duration - 1]
    if not done:
        placeholder(ax, 'calls found vs false alarms, chip and simulation',
                    'annotated_trace.npz (needs whole recordings)')
        return
    rule = SimpleNamespace(merge=fs.MERGE, early=fs.EARLY, late=fs.LATE)
    ths = np.round(np.arange(0.6, 2.01, 0.1), 2)
    hours = sum(a.examined_seconds for a in done) / 3600
    for name, traces, colour, lw in (('simulation', acc['sim'], SIM, 2.0),
                                     ('chip', acc['chip'], C['v15'], 1.0)):
        pts = []
        for th in ths:
            s = [ev.score(a, traces[a.filename][:len(acc['chip'][a.filename])], dt, th, rule)
                 for a in done]
            pts.append((sum(x['false_alarms'] for x in s) / hours,
                        sum(x['found'] for x in s) / max(1, sum(x['calls'] for x in s))))
        pts = np.array(pts)
        ax.plot(pts[:, 0], pts[:, 1], color=colour, lw=lw, marker='o', ms=2, label=name)
    fs.fa_axis(ax, top=1000)
    ax.set_ylim(0, 1)
    ax.set_ylabel('share of calls found')
    ax.legend(loc='upper left')
    ax.set_title(f'{len(done)} of {len(anns)} recordings run whole', color=C['muted'],
                 fontsize=fs.FONT - 1)
    backend_note(ax, acc['backend'])


def session_power(path, window):
    """Mean power per rail (uW) in a session, whole or before/during playback."""
    d = np.load(path, allow_pickle=True)
    meta = json.loads(str(d['meta']))
    ev_ = meta.get('events', {})
    pw = d['power_wall']
    n = min(len(pw), *(len(d[k]) for k in RAILS))
    a, b = {'whole': (5.0, np.inf),
            'before': (5.0, ev_.get('play_start', np.nan)),
            'during': (ev_.get('play_start', np.nan), ev_.get('play_end', np.inf))}[window]
    sel = (pw[:n] >= a) & (pw[:n] < b)
    if not sel.any():
        return None
    return np.array([1e6 * d[k][:n][sel].mean() for k in RAILS])


def panel_power(ax, idle, playback):
    bars = []
    if idle is not None:
        p = session_power(idle, 'whole')
        if p is not None:
            bars.append(('idle, quiet room', p, IDLE))
    if playback is not None:
        p = session_power(playback, 'during')
        if p is not None:
            bars.append(('recording playing', p, ACTIVE))
    if not bars:
        placeholder(ax, 'power per rail, idle and active (µW)',
                    'data/xylo/idle.npz, realtime_<recording>_<start>.npz')
        return
    x = np.arange(len(RAILS))
    w = 0.8 / len(bars)
    for i, (name, p, colour) in enumerate(bars):
        ax.bar(x + (i - (len(bars) - 1) / 2) * w, p, width=w - 0.03, color=colour, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(RAIL_NAMES)
    ax.set_ylabel('power (µW)')
    ax.legend(loc='upper left')
    totals = ', '.join(f'{n}: {p.sum():.0f} µW' for n, p, _ in bars)
    ax.set_title(f'total {totals}', color=C['muted'], fontsize=fs.FONT - 1)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--accelerated', type=Path,
                   default=XYLO / f'accelerated_chip_{Path(fs.V15).stem}',
                   help='run directory of xylo_accelerated.py')
    p.add_argument('--idle', type=Path, default=XYLO / 'idle.npz',
                   help='an idle real-time session')
    p.add_argument('--playback', type=Path, default=None,
                   help='a real-time playback session (default: the newest realtime_*.npz)')
    p.add_argument('--name', default='fig_4_deployment')
    args = p.parse_args()
    if args.playback is None:
        found = sorted(XYLO.glob('realtime_*.npz'), key=lambda f: f.stat().st_mtime)
        args.playback = found[-1] if found else None
    idle = args.idle if args.idle.exists() else None

    fs.setup()
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(fs.DOUBLE, 4.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1], height_ratios=[1, 1.1],
                          hspace=0.6, wspace=0.45)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    ax_d = fig.add_subplot(gs[1, 2])

    acc = load_accelerated(args.accelerated)
    rel = args.accelerated.relative_to(fs.DATA) if args.accelerated.is_relative_to(fs.DATA) \
        else args.accelerated
    if acc is None:
        placeholder(ax_a, 'chip readout against simulation, one stretch of a recording',
                    f'data/{rel.as_posix()}/annotated_trace.npz (xylo_accelerated.py)')
        placeholder(ax_b, 'chip vs simulation per recording',
                    'chip_vs_sim.csv of the run in a')
        placeholder(ax_c, 'calls found vs false alarms, chip and simulation',
                    'annotated_trace.npz of the run in a')
    else:
        panel_trace(ax_a, acc)
        if acc['agree'] is not None:
            panel_agreement(ax_b, acc)
        else:
            placeholder(ax_b, 'chip vs simulation per recording', 'chip_vs_sim.csv')
        panel_field(ax_c, acc)
    panel_power(ax_d, idle, args.playback)

    fs.label(ax_a, 'a', x=-0.05)
    fs.label(ax_b, 'b', x=-0.35)
    fs.label(ax_c, 'c', x=-0.2)
    fs.label(ax_d, 'd', x=-0.2)
    print(f'accelerated run: {args.accelerated if acc else "missing"}; '
          f'idle: {idle or "missing"}; playback: {args.playback or "missing"}')
    fs.save(fig, args.name)


if __name__ == '__main__':
    main()
