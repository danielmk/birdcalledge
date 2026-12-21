# -*- coding: utf-8 -*-
"""
Figure 5. The final model (v18) on the XyloAudio 3 dev kit.

The network runs on the dev kit two ways. Accelerated: the software front
end's spikes of each annotated recording are fed to the chip's SNN as fast as
it runs, so the chip sees exactly what the simulation sees. Real time: each
recording is played through a speaker 20 cm from the dev kit and the chip
hears it with its own microphone and analogue front end.

  a  readout potential of the dev kit (accelerated, potential read out) and of
     XyloSim, the chip's simulator, over the 40 s with the most alarms of
     GESASHIOP_20200727; below, the dev kit minus XyloSim
  b  alarms per recording, dev kit (accelerated, readout spikes) against
     XyloSim, all 24 recordings
  c  calls found and false alarms per hour at the operating threshold 1.126:
     the trained network, XyloSim, the dev kit accelerated, and the dev kit in
     real time from the speaker, all on the 24 recordings (2.80 h, 712 calls)
  d  real time: share of calls found by the call's level at the microphone,
     dev kit against the simulation of the same audio
  e  power per rail on the dev kit in real time, mean over the 24 sessions:
     the 30 s of quiet room before playback, and during playback
  f  an example of the dev kit in real time: 40 s of GESASHIOP_20200727
     (135-175 s) as played through the speaker, with the hand-marked calls
     found or missed by the dev kit, its readout potential (each spike drawn
     as the crossing and the reset), its spikes, and the alarms of the
     simulation of the same audio. Chosen as typical, not best: the calls the
     dev kit finds there are at about 54 dB SPL, the median level of all calls
     it found in real time, and it finds 4 of 7 (simulation 3). The same
     recording as a

Alarms are scored by the rule of evaluate_annotated.py (onset rule, merged
within 0.5 s). The training network and XyloSim agree at every step (the
network was trained in the chip's arithmetic), so XyloSim stands for both
in a and b.

--compute reads the chip runs (and, for d, the played audio) and writes the
tables this figure draws from; normal runs read only those tables and the
readout traces of a:

  data/xylo/accelerated_chip_<v18>/annotated_trace.npz           (a) xylo_accelerated.py
  data/xylo/accelerated_xylosim_<v18>/annotated_trace.npz        (a)
  data/xylo/accelerated_{chip,xylosim}_spikes_<v18>/annotated_trace.npz  (b, c)
  data/xylo/realtime_chip_50percent_volume/field_g+0_<recording>.npz    (c-e) xylo_realtime.py
  data/evaluation/annotated_<v18>.csv, annotated_<v18>_trace.npz  (c)  evaluate_annotated.py
  -> data/figures/source/deployment_<v18>_{systems,alarms,realtime_calls,realtime_sessions}.csv
     and deployment_<v18>_realtime_example.npz (f; also reads the played audio)

    python scripts/fig_5_deployment.py --compute     # once
    python scripts/fig_5_deployment.py

Written with Claude (Anthropic, Claude Opus 5.5), an LLM coding assistant; reviewed by the author.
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
STEM = Path(fs.NET).stem
RUNS = {'chip': XYLO / f'accelerated_chip_{STEM}',
        'xylosim': XYLO / f'accelerated_xylosim_{STEM}',
        'chip spikes': XYLO / f'accelerated_chip_spikes_{STEM}',
        'xylosim spikes': XYLO / f'accelerated_xylosim_spikes_{STEM}'}
REALTIME = XYLO / 'realtime_chip_50percent_volume'
SOURCE = fs.OUT / 'source'
RAILS = ('io_power', 'analog_power', 'digital_power')
RAIL_NAMES = ('IO', 'analogue', 'digital')
SIM = '#999999'
IDLE, ACTIVE = '#84b9f3', '#1757ac'     # one hue, light to dark: idle -> active
#: the systems of panel c, top to bottom
SYSTEMS = [('trained network', 'trained network\n(simulation)'),
           ('xylosim', 'XyloSim'),
           ('chip', 'dev kit,\naccelerated'),
           ('chip, real time', 'dev kit, real time\n(speaker)')]
#: alarm onsets this many steps apart or fewer count as the same alarm in b
NEAR_STEPS = 3
LEVEL_BINS = [35, 40, 45, 50, 55, 60, 65, 70, 80]
#: panel f: recording and stretch of the real-time example
EXAMPLE = ('GESASHIOP_20200727_053000.flac', 135.0, 175.0)


def table(name):
    return SOURCE / f'deployment_{STEM}_{name}.csv'


def rule():
    return SimpleNamespace(merge=fs.MERGE, early=fs.EARLY, late=fs.LATE)


# ---------------------------------------------------------------- --compute

def compute_accelerated():
    """Per recording: calls found and false alarms for the trained network,
    XyloSim and the dev kit, and how the dev kit's alarms match XyloSim's."""
    import evaluate_annotated as ev

    anns = {a.filename: a for a in ev.recordings(fs.DATA / 'annotations')}
    trained = np.load(fs.EVAL / f'annotated_{STEM}_trace.npz')
    sim = np.load(RUNS['xylosim spikes'] / 'annotated_trace.npz')
    chip = np.load(RUNS['chip spikes'] / 'annotated_trace.npz')
    dt = float(chip['dt'])
    systems, match = [], []
    for f, a in anns.items():
        for name, trace, th in (('trained network', trained[f], fs.THRESHOLD),
                                ('xylosim', sim[f], 0.5), ('chip', chip[f], 0.5)):
            s = ev.score(a, trace, dt, th, rule())
            systems.append({'system': name, 'file': f, 'examined_s': a.examined_seconds,
                            **{k: s[k] for k in ('calls', 'found', 'alarms', 'false_alarms')}})
        on_sim = np.round(ev.alarms(sim[f], dt, 0.5, fs.MERGE)[:, 0] / dt).astype(int)
        on_chip = np.round(ev.alarms(chip[f], dt, 0.5, fs.MERGE)[:, 0] / dt).astype(int)
        gap = np.abs(on_chip[:, None] - on_sim[None, :]) if len(on_sim) and len(on_chip) \
            else np.full((len(on_chip), max(1, len(on_sim))), 10 ** 9)
        best = gap.min(axis=1) if len(on_chip) else np.zeros(0)
        match.append({'file': f, 'alarms_xylosim': len(on_sim), 'alarms_chip': len(on_chip),
                      'same_step': int((best == 0).sum()),
                      'within_steps': int(((best > 0) & (best <= NEAR_STEPS)).sum()),
                      'spike_steps_differ': int((sim[f] != chip[f]).sum()),
                      'steps': len(chip[f])})
    return pd.DataFrame(systems), pd.DataFrame(match)


def compute_realtime():
    """Per real-time session: its report (alarms, calls found, chip and
    simulation, power before and during playback), and per played call its
    level at the microphone and whether each found it."""
    import contextlib
    import io

    import xylo_realtime as xr

    args = SimpleNamespace(merge=fs.MERGE, max_lag=2.0, plot=False, smooth=0.1)
    sessions, calls = [], []
    for path in sorted(REALTIME.glob('field_g+0_*.npz')):
        with contextlib.redirect_stdout(io.StringIO()):
            s = xr.report(path, args, per_call_out=calls)
        d = np.load(path, allow_pickle=True)
        meta = json.loads(str(d['meta']))
        ev_ = meta['events']
        pw = d['power_wall']
        n = min(len(pw), *(len(d[k]) for k in RAILS))
        power = {}
        for win, (a, b) in (('quiet', (5.0, ev_['play_start'])),
                            ('playback', (ev_['play_start'], ev_['play_end']))):
            sel = (pw[:n] >= a) & (pw[:n] < b)
            power |= {f'{win}_{k}_uW': 1e6 * d[k][:n][sel].mean() for k in RAILS}
        sessions.append({'session': path.stem, 'file': meta['play']['file'],
                         'played_s': meta['play']['length_s'],
                         'spl_cal_db': meta['spl_cal']['spl_db'],
                         **{k: s[k] for k in ('readout_r', 'calls', 'found_chip', 'found_sim',
                                              'false_alarms_chip', 'false_alarms_sim')},
                         **power})
    return pd.DataFrame(sessions), pd.concat(calls, ignore_index=True)


def compute_example():
    """Panel f: the dev kit's real-time readout and spikes over the example
    stretch, aligned to the recording, with the calls, the simulation's alarms
    and the spectrogram of the audio that was played."""
    import contextlib
    import io

    import soundfile as sf
    from scipy.signal import spectrogram

    import xylo_realtime as xr
    from birdcalledge import annotation

    file, t0, t1 = EXAMPLE
    path = REALTIME / f'field_g+0_{Path(file).stem}.npz'
    args = SimpleNamespace(merge=fs.MERGE, max_lag=2.0, plot=False, smooth=0.1)
    tr = {}
    with contextlib.redirect_stdout(io.StringIO()):
        xr.report(path, args, trace_out=tr)
    sel = (tr['rec_t'] >= t0) & (tr['rec_t'] < t1)
    calls = tr['calls']
    keep = (calls[:, 0] < t1) & (calls[:, 1] > t0)
    audio, sr = sf.read(str(annotation.recording_path(file)), dtype='float32', always_2d=True)
    audio = audio[int(t0 * sr):int(t1 * sr), 0]
    fq, ts, S = spectrogram(audio, fs=sr, nperseg=1024, noverlap=768)
    band = fq <= 6000
    db = 10 * np.log10(S[band] + 1e-12)
    db -= np.median(db, axis=1, keepdims=True)
    out = SOURCE / f'deployment_{STEM}_realtime_example.npz'
    np.savez_compressed(
        out, recording=file, t0=t0, t1=t1, threshold=fs.THRESHOLD, lag=tr['lag'],
        t=tr['rec_t'][sel], readout=tr['readout'][sel].astype(np.float32),
        spike=tr['spike'][sel].astype(np.int8), calls=calls[keep],
        found_chip=tr['found_chip'][keep], found_sim=tr['found_sim'][keep],
        chip_onsets=tr['chip_onsets'][(tr['chip_onsets'] >= t0) & (tr['chip_onsets'] < t1)],
        sim_onsets=tr['sim_onsets'][(tr['sim_onsets'] >= t0) & (tr['sim_onsets'] < t1)],
        spec_f=fq[band], spec_t=ts + t0, spec_db=db.astype(np.float32))
    print(f'written {out}')


def compute():
    SOURCE.mkdir(parents=True, exist_ok=True)
    compute_example()
    systems, match = compute_accelerated()
    sessions, calls = compute_realtime()
    for name, df in (('systems', systems), ('alarms', match),
                     ('realtime_sessions', sessions), ('realtime_calls', calls)):
        df.to_csv(table(name), index=False)
        print(f'written {table(name)}')


# ---------------------------------------------------------------- panels

def panel_trace(ax, ax_d, file='GESASHIOP_20200727_053000.flac', length=40.0):
    chip = np.load(RUNS['chip'] / 'annotated_trace.npz')
    sim = np.load(RUNS['xylosim'] / 'annotated_trace.npz')
    dt = float(chip['dt'])
    c, s = chip[file], sim[file][:len(chip[file])]
    n = int(round(length / dt))
    score = np.convolve((s >= fs.THRESHOLD).astype(float), np.ones(n), 'valid')
    i0 = int(np.argmax(score))
    t = (i0 + np.arange(n)) * dt
    ax.plot(t, s[i0:i0 + n], color=SIM, lw=1.6, label='XyloSim')
    ax.plot(t, c[i0:i0 + n], color=C['net'], lw=0.6, label='dev kit')
    ax.axhline(fs.THRESHOLD, color=C['muted'], lw=0.6, ls=(0, (2, 1.5)),
               label=f'threshold {fs.THRESHOLD:g}')
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(-1.2, 2.6)
    ax.set_ylabel('readout\npotential')
    ax.legend(loc='upper left', ncol=3)
    ax.tick_params(labelbottom=False)
    agree = pd.read_csv(RUNS['chip'] / 'chip_vs_sim.csv')
    a = agree[agree.file == file].iloc[0]
    ax.set_title(f'accelerated: the same input spikes to both, readout without reset · '
                 f'{Path(file).stem}: r = {a.r:.4f}, {int(a.alarms_matched)} of '
                 f'{int(a.alarms_sim)} alarms matched', color=C['muted'],
                 fontsize=fs.FONT - 1, loc='left')
    diff = c[i0:i0 + n] - s[i0:i0 + n]
    ax_d.plot(t, diff, color=C['text'], lw=0.5)
    ax_d.axhline(0, color=C['line'], lw=0.5)
    ax_d.set_xlim(t[0], t[-1])
    lim = max(0.05, np.abs(diff).max() * 1.1)
    ax_d.set_ylim(-lim, lim)
    ax_d.set_ylabel('dev kit −\nXyloSim')
    ax_d.set_xlabel('time in recording (s)')


def panel_alarms(ax, match):
    top = max(match.alarms_xylosim.max(), match.alarms_chip.max()) * 1.08
    ax.plot([0, top], [0, top], color=C['line'], lw=0.6, ls=':')
    ax.scatter(match.alarms_xylosim, match.alarms_chip, s=10, color=C['net'], lw=0, zorder=3)
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_aspect('equal')
    ax.set_xlabel('alarms, XyloSim')
    ax.set_ylabel('alarms, dev kit')
    n_chip, n_sim = match.alarms_chip.sum(), match.alarms_xylosim.sum()
    same, near = match.same_step.sum(), match.within_steps.sum()
    # above the diagonal, where no recording lies
    ax.text(0.03, 0.98, f'{same + near} of {n_chip} dev kit alarms\nat a XyloSim alarm '
            f'({n_sim})\n{same} to the step, {near}\nwithin {NEAR_STEPS * 5} ms\n'
            f'spike steps differ:\n{match.spike_steps_differ.sum()} of '
            f'{match.steps.sum():,}', transform=ax.transAxes, va='top', ha='left',
            fontsize=fs.FONT - 2, color=C['text'], linespacing=1.2)
    ax.set_title(f'accelerated, spikes, {len(match)} recordings', color=C['muted'], fontsize=fs.FONT - 1)


def system_totals(systems, sessions):
    g = systems.groupby('system')[['calls', 'found', 'false_alarms', 'examined_s']].sum()
    rt = pd.Series({'calls': sessions.calls.sum(), 'found': sessions.found_chip.sum(),
                    'false_alarms': sessions.false_alarms_chip.sum(),
                    'examined_s': sessions.played_s.sum()}, name='chip, real time')
    g = pd.concat([g, rt.to_frame().T])
    g['recall'] = g.found / g.calls
    g['fa_h'] = g.false_alarms / (g.examined_s / 3600)
    return g.loc[[k for k, _ in SYSTEMS]]


def panel_systems(ax_r, ax_f, g):
    y = np.arange(len(g))[::-1]
    lo, hi = fs.wilson(g.found.to_numpy(int), g.calls.to_numpy(int))
    colours = [SIM, SIM, C['net'], C['net']]
    ax_r.barh(y, g.recall, height=0.6, color=colours, lw=0)
    ax_r.errorbar(g.recall, y, xerr=[g.recall - lo, hi - g.recall], fmt='none',
                  ecolor=C['text'], elinewidth=0.7, capsize=0)
    ax_f.barh(y, g.fa_h, height=0.6, color=colours, lw=0)
    for yy, h, (_, r) in zip(y, hi, g.iterrows()):
        ax_r.text(h + 0.01, yy, f'{int(r.found)}/{int(r.calls)}',
                  va='center', fontsize=fs.FONT - 2, color=C['text'])
        ax_f.text(r.fa_h + 0.4, yy, f'{int(r.false_alarms)} ({r.fa_h:.1f}/h)', va='center',
                  fontsize=fs.FONT - 2, color=C['text'])
    ax_r.set_yticks(y)
    ax_r.set_yticklabels([lab for _, lab in SYSTEMS])
    ax_f.set_yticks(y)
    ax_f.set_yticklabels([])
    ax_r.set_xlim(0, 0.4)
    ax_r.set_xticks([0, 0.2, 0.4])
    ax_r.set_xticklabels(['0', '0.2', '0.4'])
    ax_r.set_xlabel('share of calls found')
    ax_f.set_xlim(0, 30)
    ax_f.set_xlabel('false alarms/h')
    ax_r.set_title(f'{fs.NAME} at {fs.THRESHOLD:g}, 24 recordings', color=C['muted'],
                   fontsize=fs.FONT - 1, loc='left')


def panel_level(ax, calls):
    idx = np.digitize(calls.dB_SPL, LEVEL_BINS) - 1
    for name, col, colour, dx in (('simulation, same audio', 'simulation', SIM, -0.5),
                                  ('dev kit, real time', 'chip', C['net'], 0.5)):
        xs, ps, los, his, ns = [], [], [], [], []
        for i in range(len(LEVEL_BINS) - 1):
            sel = idx == i
            if sel.sum() < 5:
                continue
            k, m = int(calls[col][sel].sum()), int(sel.sum())
            lo, hi = fs.wilson(np.array([k]), np.array([m]))
            xs.append((LEVEL_BINS[i] + LEVEL_BINS[i + 1]) / 2 + dx)
            ps.append(k / m)
            los.append(lo[0])
            his.append(hi[0])
            ns.append(m)
        ps, los, his = map(np.array, (ps, los, his))
        ax.errorbar(xs, ps, yerr=[ps - los, his - ps], fmt='o-', color=colour, ms=3, lw=1.2,
                    elinewidth=0.7, capsize=0, label=name)
    for x, m in zip(np.array(xs) - 0.5, ns):
        ax.text(x, 1.11, f'{m}', ha='center', va='top', fontsize=fs.FONT - 2,
                color=C['muted'], rotation=90)
    ax.text(LEVEL_BINS[-1], 1.11, 'calls\nper bin', ha='right', va='top',
            fontsize=fs.FONT - 2, color=C['muted'])
    ax.set_xticks(LEVEL_BINS)
    ax.set_xticklabels([f'{b}' for b in LEVEL_BINS[:-1]] + [f'{LEVEL_BINS[-1]}'])
    ax.set_xlim(LEVEL_BINS[0], LEVEL_BINS[-1])
    ax.set_ylim(0, 1.13)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel('call level at the microphone (dB SPL)')
    ax.set_ylabel('share of calls found')
    ax.legend(loc='center left', bbox_to_anchor=(0.0, 0.62))
    ax.set_title('real time, speaker at 20 cm', color=C['muted'], fontsize=fs.FONT - 1)


def panel_power(ax, sessions):
    x = np.arange(len(RAILS))
    for i, (win, name, colour) in enumerate((('quiet', 'quiet room', IDLE),
                                             ('playback', 'recording playing', ACTIVE))):
        p = np.array([sessions[f'{win}_{k}_uW'].mean() for k in RAILS]) / 1000
        bars = ax.bar(x + (i - 0.5) * 0.38, p, width=0.36, color=colour, lw=0,
                      label=f'{name}: {p.sum():.2f} mW')
        for b, v in zip(bars, p):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f'{v:.2f}' if v >= 0.1
                    else f'{v * 1000:.0f} µW', ha='center', va='bottom',
                    fontsize=fs.FONT - 2, color=C['text'], rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(RAIL_NAMES)
    ax.set_ylim(0, 2.6)
    ax.set_ylabel('power (mW)')
    ax.legend(loc='upper left', title='total', title_fontsize=fs.FONT - 1,
              alignment='left')
    ax.set_title(f'dev kit, mean of {len(sessions)} sessions', color=C['muted'],
                 fontsize=fs.FONT - 1)


def panel_example(axes, ex):
    """Spectrogram with the calls, the dev kit's readout and spikes, and the
    simulation's alarms over the real-time example."""
    ax_s, ax_v, ax_k, ax_m = axes
    t0, t1, th = float(ex['t0']), float(ex['t1']), float(ex['threshold'])
    db = ex['spec_db']
    ax_s.imshow(db, origin='lower', aspect='auto', cmap='Greys',
                extent=(ex['spec_t'][0], ex['spec_t'][-1], 0, ex['spec_f'][-1] / 1000),
                vmin=np.percentile(db, 50), vmax=np.percentile(db, 99.7), rasterized=True)
    for (a, b), fd in zip(ex['calls'], ex['found_chip']):
        ax_s.plot([a, b], [6.5, 6.5], color=C['found'] if fd else C['missed'], lw=3,
                  clip_on=False, solid_capstyle='butt')
    nf = int(ex['found_chip'].sum())
    ax_s.text(1.005, 1.08, 'hand-marked calls,\ndev kit:', transform=ax_s.transAxes,
              va='top', fontsize=fs.FONT - 2, color=C['text'])
    ax_s.text(1.005, 0.62, f'■ found ({nf})', transform=ax_s.transAxes, va='top',
              fontsize=fs.FONT - 2, color=C['found'])
    ax_s.text(1.005, 0.36, f'■ missed ({len(ex["calls"]) - nf})', transform=ax_s.transAxes,
              va='top', fontsize=fs.FONT - 2, color=C['missed'])
    ax_s.set_ylim(0, 6)
    ax_s.set_yticks([0, 3, 6])
    ax_s.set_ylabel('kHz')
    ax_s.set_title(f'real time: {Path(str(ex["recording"])).stem} through the speaker, '
                   f'{t0:.0f}–{t1:.0f} s', color=C['muted'], fontsize=fs.FONT - 1, loc='left')

    # drawn on the aligned recording times themselves (not step x 5 ms: the
    # wall-clock mapping gives slightly uneven steps); the recorded potential
    # is the value after the reset, so each spike rises to it plus the threshold
    t, v, k = ex['t'], ex['readout'].astype(float), ex['spike']
    i = np.flatnonzero(k)
    ax_v.plot(np.insert(t, i, t[i]), np.insert(v, i, v[i] + th), color=C['text'], lw=0.35)
    ax_v.axhline(th, color=C['muted'], lw=0.6, ls=(0, (2, 1.5)))
    ax_v.text(1.005, th, f'threshold {th:g}', transform=ax_v.get_yaxis_transform(),
              va='center', fontsize=fs.FONT - 2, color=C['muted'])
    ax_v.set_ylabel('dev kit\nreadout', rotation=0, ha='right', va='center')
    ax_v.set_yticks([-1, 0, 1])
    ax_k.vlines(t[k > 0], 0, 1, color=C['text'], lw=0.5)
    ax_k.set_ylim(0, 1)
    ax_k.set_yticks([])
    ax_k.set_ylabel('dev kit spikes', rotation=0, ha='right', va='center')
    ax_k.text(1.005, 0.5, f'{int(k.sum())} spikes, {len(ex["chip_onsets"])} alarms',
              transform=ax_k.transAxes, va='center', fontsize=fs.FONT - 2, color=C['muted'])
    ax_m.plot(ex['sim_onsets'], np.full(len(ex['sim_onsets']), 0.5), 'v', ms=4,
              color=SIM, clip_on=False)
    ax_m.set_ylim(0, 1)
    ax_m.set_yticks([])
    ax_m.set_ylabel('simulation alarms', rotation=0, ha='right', va='center')
    ax_m.text(1.005, 0.5, f'{len(ex["sim_onsets"])} alarms (same audio)', transform=ax_m.transAxes,
              va='center', fontsize=fs.FONT - 2, color=C['muted'])
    for a in axes:
        a.set_xlim(t0, t1)
    for a in axes[:-1]:
        a.tick_params(labelbottom=False, bottom=False)
        a.spines['bottom'].set_visible(False)
    for a in (ax_k, ax_m):
        a.spines['left'].set_visible(False)
    ax_m.set_xlabel('time in recording (s)')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--compute', action='store_true',
                   help='read the chip runs and write the tables this figure draws from')
    args = p.parse_args()
    if args.compute:
        compute()
    example = SOURCE / f'deployment_{STEM}_realtime_example.npz'
    missing = [table(n) for n in ('systems', 'alarms', 'realtime_sessions', 'realtime_calls')
               if not table(n).exists()] + ([example] if not example.exists() else [])
    if missing:
        raise SystemExit(f'{missing[0]} is missing: run once with --compute')
    systems, match = pd.read_csv(table('systems')), pd.read_csv(table('alarms'))
    sessions, calls = pd.read_csv(table('realtime_sessions')), pd.read_csv(table('realtime_calls'))

    fs.setup()
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(fs.DOUBLE, 8.6))
    outer = fig.add_gridspec(4, 1, height_ratios=[1.25, 1.2, 1.3, 1.45], hspace=0.62)
    ga = outer[0].subgridspec(2, 1, height_ratios=[2.2, 1], hspace=0.12)
    ax_a, ax_ad = fig.add_subplot(ga[0]), fig.add_subplot(ga[1])
    gm = outer[1].subgridspec(1, 2, width_ratios=[0.7, 2], wspace=0.75)
    gc = gm[1].subgridspec(1, 2, wspace=0.12)
    ax_b = fig.add_subplot(gm[0])
    ax_c1, ax_c2 = fig.add_subplot(gc[0]), fig.add_subplot(gc[1])
    gl = outer[2].subgridspec(1, 2, width_ratios=[1.3, 1], wspace=0.3)
    ax_d, ax_e = fig.add_subplot(gl[0]), fig.add_subplot(gl[1])

    panel_trace(ax_a, ax_ad)
    panel_alarms(ax_b, match)
    g = system_totals(systems, sessions)
    panel_systems(ax_c1, ax_c2, g)
    panel_level(ax_d, calls)
    panel_power(ax_e, sessions)
    gf = outer[3].subgridspec(4, 1, height_ratios=[1.6, 1.3, 0.45, 0.45], hspace=0.2)
    ax_f = [fig.add_subplot(gf[i]) for i in range(4)]
    panel_example(ax_f, np.load(example, allow_pickle=True))

    fs.label(ax_a, 'a', x=-0.075)
    fs.label(ax_b, 'b', x=-0.4)
    fs.label(ax_c1, 'c', x=-0.62)
    fs.label(ax_d, 'd', x=-0.12)
    fs.label(ax_e, 'e', x=-0.17)
    fs.label(ax_f[0], 'f', x=-0.075, y=1.15)

    print(g[['calls', 'found', 'recall', 'false_alarms', 'fa_h']].round(3).to_string())
    print(f"alarms: {match.alarms_chip.sum()} dev kit, {match.alarms_xylosim.sum()} XyloSim; "
          f"{match.same_step.sum()} to the step, {match.within_steps.sum()} within "
          f"{NEAR_STEPS} steps; spike steps differ {match.spike_steps_differ.sum()} of "
          f"{match.steps.sum()}")
    for win in ('quiet', 'playback'):
        print(f"power {win}: " + ', '.join(
            f"{n} {sessions[f'{win}_{k}_uW'].mean() / 1000:.3f}" for n, k in zip(RAIL_NAMES, RAILS))
            + f" mW; total {sum(sessions[f'{win}_{k}_uW'].mean() for k in RAILS) / 1000:.3f} mW")
    fs.save(fig, 'fig_5_deployment')


if __name__ == '__main__':
    main()
