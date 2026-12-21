# -*- coding: utf-8 -*-
"""
Figure 1. The detector and how it was trained.

  a  the pipeline as it runs on the XyloAudio 3, shown with the first found
     call of panel c: its audio -> analogue front end (16 band-pass channels,
     divisive normalisation) -> its input spikes -> SynNetQAT (128 LIF,
     3 x 64 LIF, 1 readout; 5 ms steps) -> its readout potential against the
     threshold, and the readout's spikes -> alarm
  b  training data and procedure: BirdNET >= 0.8 candidates on OKEON
     recordings, each checked by hand for a correctly aligned call, sites
     split into train / tune / test folds, clips stitched into sequences of
     four (quantisation-aware training is shown in figure 2)
  c  the network at work on 40 s of a held-out field recording (YACHOOP):
     spectrogram with the hand-marked calls, AFE input, the spikes of every
     hidden layer, and the readout as the chip runs it: a spiking neuron at
     the operating threshold 1.126 that fires and subtracts it, drawn as its
     potential (each spike shown as the crossing and the reset) and its
     spikes. Alarms are its spike bursts, merged and matched to the calls by
     the rule of evaluate_annotated.py

Panel c needs the network's activity, which is the one thing here that comes
from running the network. It is computed once and saved; the figure reads the
saved file:

    python scripts/fig_1_architecture.py --compute-activity   # once, runs v18
    python scripts/fig_1_architecture.py

Reads:
  data/figures/source/activity_<v18>_<recording>_<start>.npz  (--compute-activity)
  data/evaluation/annotated_<v18>_trace.npz   to pick the window
  data/annotations/, data/audio_cache/ (the AFE raster), the recording's audio

Written with Claude (Anthropic, Claude Opus 5.5), an LLM coding assistant; reviewed by the author.
"""

import argparse
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import figstyle as fs
from figstyle import C

warnings.filterwarnings('ignore')

FILE = 'YACHOOP_20180606_060000.flac'
LENGTH = 40.0
SOURCE = fs.OUT / 'source'


def activity_path(start):
    return SOURCE / f'activity_{Path(fs.NET).stem}_{Path(FILE).stem}_{int(start)}.npz'


def pick_start():
    """The 40 s with the most calls holding at least two found and two missed,
    at the operating threshold, from the saved readout trace (no network run)."""
    import evaluate_annotated as ev
    import plot_spiking_example as pse
    from birdcalledge import annotation

    ann = next(a for a in annotation.load_all(fs.DATA / 'annotations') if a.filename == FILE)
    tr = np.load(fs.EVAL / f'annotated_{Path(fs.NET).stem}_trace.npz')
    rule = SimpleNamespace(merge=fs.MERGE, early=fs.EARLY, late=fs.LATE)
    return float(pse.pick_window(ann, tr[FILE], float(tr['dt']), fs.THRESHOLD, LENGTH, rule))


def compute_activity(start):
    """Run v18 from rest to the end of the window and save what panel c shows."""
    import soundfile as sf
    import torch
    from scipy.signal import spectrogram

    import birdcalledge
    import evaluate_annotated as ev
    import field_continuous
    from birdcalledge import annotation

    ann = next(a for a in annotation.load_all(fs.DATA / 'annotations') if a.filename == FILE)
    net = birdcalledge.nets.load_trained(ev.ckpt_dir / fs.NET, output='vmem')
    dt = net.dt
    raster = field_continuous.encode(ann.filename, ann.duration, dt)
    t0, t1 = start, start + LENGTH
    i0, n1 = int(round(t0 / dt)), int(round(t1 / dt))
    net.reset_state()
    with torch.no_grad():
        y, _, rec = net(torch.from_numpy(raster[None, :n1].astype(np.float32)), record=True)
    full = y[0, :, 0].numpy()
    layers = [k for k in rec if k.endswith('_neurons') and k != 'out_neurons']

    # the readout as the chip runs it: a spiking neuron at the operating threshold
    # that resets when it fires (the hidden layers are identical either way)
    snet = birdcalledge.nets.load_trained(ev.ckpt_dir / fs.NET, output='spikes',
                                          threshold_out=fs.THRESHOLD)
    snet.reset_state()
    with torch.no_grad():
        ys, _, srec = snet(torch.from_numpy(raster[None, :n1].astype(np.float32)), record=True)
    out_spikes = ys[0, i0:, 0].numpy().astype(np.int8)
    spiking_vmem = srec["out_neurons"]["vmem"][0, i0:, 0].numpy().astype(np.float32)
    print(f'readout spikes in the window: {int(out_spikes.sum())}')

    # the saved trace and this run should agree; say so if they do not
    saved = np.load(fs.EVAL / f'annotated_{Path(fs.NET).stem}_trace.npz')[FILE][:n1]
    print(f'max |readout - saved trace| over 0-{t1:.0f} s: {np.abs(full - saved).max():.2e}')

    rule = SimpleNamespace(merge=fs.MERGE, early=fs.EARLY, late=fs.LATE)
    runs, hit, _, false = ev.classify(ann, full, dt, fs.THRESHOLD, rule)
    calls = np.array(ann.call_periods()).reshape(-1, 2)

    audio, sr = sf.read(str(annotation.recording_path(FILE)), dtype='float32', always_2d=True)
    audio = audio[int(t0 * sr):int(t1 * sr), 0]
    f, ts, S = spectrogram(audio, fs=sr, nperseg=1024, noverlap=768)
    sel = f <= 6000
    db = 10 * np.log10(S[sel] + 1e-12)
    db -= np.median(db, axis=1, keepdims=True)

    SOURCE.mkdir(parents=True, exist_ok=True)
    out = activity_path(start)
    np.savez_compressed(
        out, recording=FILE, checkpoint=fs.NET, threshold=fs.THRESHOLD, t0=t0, t1=t1, dt=dt,
        readout=full[i0:], readout_spikes=out_spikes, readout_spiking=spiking_vmem,
        input=raster[i0:n1].astype(np.int8),
        layers=np.array(layers), **{f'spikes_{k}': rec[k]['spikes'][0, i0:].numpy().astype(np.int8)
                                    for k in layers},
        calls=calls, found=hit.any(axis=0), runs=runs, false=false,
        spec_f=f[sel], spec_t=ts, spec_db=db.astype(np.float32))
    print(f'written {out}')


# --- schematic helpers -----------------------------------------------------------

def box(ax, x, y, w, h, text, fc='white', ec=None, fontsize=fs.FONT - 1, **kw):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.02',
                                fc=fc, ec=ec or C['line'], lw=0.7, **kw))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fontsize,
            color=C['text'], linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, colour=None):
    ax.annotate('', (x1, y1), (x0, y0),
                arrowprops=dict(arrowstyle='-|>', color=colour or C['muted'], lw=0.8,
                                shrinkA=0, shrinkB=0, mutation_scale=7))


def rect(ax, x, y, w, h, **kw):
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((x, y), w, h, **kw))


def spiking_trace(v, spikes, dt, threshold):
    """Time and potential of the spiking readout, drawn with each spike's
    crossing and reset: the recorded potential is the value after the
    subtractive reset, so at a spike step the line rises to that value plus the
    threshold and drops back."""
    t = np.arange(len(v)) * dt
    k = np.flatnonzero(spikes)
    tt = np.insert(t, k, t[k])
    vv = np.insert(v.astype(float), k, v[k] + threshold * spikes[k])
    return tt, vv


def bursts(spike_t, calls, merge=fs.MERGE, early=fs.EARLY, late=fs.LATE):
    """Readout spikes closer than merge s are one alarm. An alarm is on a call
    when it starts between early s before the call and late s after it ends
    (the rule of evaluate_annotated.py), and a false alarm otherwise."""
    if not len(spike_t):
        return []
    groups = np.split(spike_t, np.flatnonzero(np.diff(spike_t) > merge) + 1)
    out = []
    for g in groups:
        hit = any(a - early <= g[0] <= b + late for a, b in calls)
        out.append((g[0], g[-1] + 0.005, not hit))
    return out


def example_call(d, pre=0.25, post=0.35):
    """The first found call in the activity window, with a little either side:
    its audio (read from the recording), AFE input and readout."""
    import soundfile as sf
    from birdcalledge import annotation

    t0, dt = float(d['t0']), float(d['dt'])
    calls, found = d['calls'], d['found']
    a, b = next((a, b) for (a, b), f in zip(calls, found) if f and a > t0 + pre)
    s0, s1 = a - pre, b + post
    i0, i1 = int(round((s0 - t0) / dt)), int(round((s1 - t0) / dt))
    with sf.SoundFile(str(annotation.recording_path(str(d['recording'])))) as f:
        sr = f.samplerate
        f.seek(int(s0 * sr))
        audio = f.read(int((s1 - s0) * sr), dtype='float32', always_2d=True)[:, 0]
    spikes = d['readout_spikes'][i0:i1]
    alarms = bursts(np.flatnonzero(spikes) * dt, [(a - s0, b - s0)])
    return SimpleNamespace(s0=s0, s1=s1, call=(a, b), dt=dt, sr=sr, audio=audio,
                           input=d['input'][i0:i1], readout=d['readout_spiking'][i0:i1],
                           spikes=spikes, alarms=alarms)


def inset(ax, x, y, w, h):
    sub = ax.inset_axes([x, y, w, h], transform=ax.transData)
    sub.set_xticks([])
    sub.set_yticks([])
    for sp in sub.spines.values():
        sp.set_visible(False)
    return sub


def panel_pipeline(ax, ex):
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.12, 1.05)
    ax.axis('off')
    mid = 0.48
    dur = ex.s1 - ex.s0

    # what runs on the chip
    rect(ax, 0.125, -0.1, 0.775, 1.13, fc='none', ec=C['muted'], lw=0.7, ls=(0, (3, 2)))
    ax.text(0.13, -0.08, 'XyloAudio 3', fontsize=fs.FONT - 1, color=C['muted'], va='bottom')

    # 1. the sound: one call from the field recording, as a spectrogram
    from scipy.signal import spectrogram
    ax.text(0.055, 0.92, 'audio', ha='center', va='top', fontsize=fs.FONT - 1)
    sp = inset(ax, 0.0, mid - 0.25, 0.11, 0.5)
    f, ts, S = spectrogram(ex.audio, fs=ex.sr, nperseg=512, noverlap=448)
    keep = f <= 6000
    db = 10 * np.log10(S[keep] + 1e-12)
    db -= np.median(db, axis=1, keepdims=True)
    sp.imshow(db, origin='lower', aspect='auto', cmap='Greys', extent=(0, dur, 0, 6),
              vmin=np.percentile(db, 50), vmax=np.percentile(db, 99.7), rasterized=True)
    for sp_ in ('left', 'bottom'):
        sp.spines[sp_].set_visible(True)
        sp.spines[sp_].set_color(C['line'])
        sp.spines[sp_].set_linewidth(0.6)
    sp.set_yticks([0, 6])
    sp.set_yticklabels(['0', '6 kHz'], fontsize=fs.FONT - 2)
    sp.tick_params(length=1.5, pad=1)
    ax.plot([0.0, 0.11 * 0.5 / dur], [mid - 0.3] * 2, color=C['text'], lw=0.8)
    ax.text(0.0, mid - 0.33, '0.5 s', va='top', fontsize=fs.FONT - 2, color=C['muted'])
    arrow(ax, 0.113, mid, 0.14, mid)

    box(ax, 0.14, mid - 0.32, 0.1, 0.64, '\n'.join(
        ['analogue', 'front end:', '16 band-pass', 'channels,', 'divisive', 'normalisation']),
        fontsize=fs.FONT - 2)
    arrow(ax, 0.24, mid, 0.265, mid)

    # 2. the network's input: the AFE spikes of the same call
    ax.text(0.325, 0.99, 'input spikes' + '\n' + '16 channels', ha='center', va='top',
            fontsize=fs.FONT - 1, linespacing=1.1)
    r = inset(ax, 0.27, mid - 0.25, 0.11, 0.5)
    counts = ex.input.astype(int)
    for ch in range(counts.shape[1]):
        c = counts[:, ch]
        steps = np.repeat(np.arange(len(c)), c)
        if not steps.size:
            continue
        k = np.concatenate([np.arange(n) for n in c if n])
        times = (steps + (k + 0.5) / np.repeat(c, c)) * ex.dt
        r.vlines(times, ch + 0.1, ch + 0.9, color=C['text'], lw=0.1, rasterized=True)
    r.set_xlim(0, dur)
    r.set_ylim(0, counts.shape[1])
    arrow(ax, 0.385, mid, 0.42, mid)

    # 3. SynNetQAT as columns of neurons, height ~ log(size)
    sizes = [128, 64, 64, 64, 1]
    names = ['LIF', 'LIF', 'LIF', 'LIF', 'readout']
    xs = np.linspace(0.44, 0.64, len(sizes))
    from matplotlib.patches import FancyBboxPatch
    for i, (x, n, name) in enumerate(zip(xs, sizes, names)):
        hh = 0.1 + 0.4 * np.log(n + 1) / np.log(sizes[0] + 1)
        fc = C['net'] if i < 4 else C['text']
        ax.add_patch(FancyBboxPatch((x - 0.012, mid - hh / 2), 0.024, hh,
                                    boxstyle='round,pad=0,rounding_size=0.008', fc=fc,
                                    ec='none'))
        ax.text(x, mid + hh / 2 + 0.03, f'{name}\n{n}', ha='center', va='bottom',
                fontsize=fs.FONT - 1, linespacing=1.1)
        if i:
            arrow(ax, xs[i - 1] + 0.013, mid, x - 0.013, mid)
    ax.text(xs.mean(), -0.06, 'SynNetQAT · leaky integrate-and-fire\ninteger weights '
            '· 5 ms steps', ha='center', va='bottom', fontsize=fs.FONT - 1, linespacing=1.15)
    arrow(ax, xs[-1] + 0.013, mid, 0.69, mid)

    # 4. the readout potential of the same call against the threshold
    ax.text(0.785, 0.92, 'readout potential', ha='center', va='top', fontsize=fs.FONT - 1)
    v = inset(ax, 0.69, mid - 0.26, 0.19, 0.56)
    for r0, r1, fa in ex.alarms:
        v.axvspan(r0, r1, color=C['false'] if fa else C['found'], alpha=0.3, lw=0)
    v.plot(*spiking_trace(ex.readout, ex.spikes, ex.dt, fs.THRESHOLD), color=C['text'],
           lw=0.35)
    v.axhline(fs.THRESHOLD, color=C['muted'], lw=0.6, ls=(0, (2, 1.5)))
    v.set_xlim(0, dur)
    v.text(dur, fs.THRESHOLD, f'threshold {fs.THRESHOLD:g}', fontsize=fs.FONT - 2,
           color=C['muted'], va='bottom', ha='right')
    sk = inset(ax, 0.69, mid - 0.37, 0.19, 0.08)
    sk.vlines(np.flatnonzero(ex.spikes) * ex.dt, 0, 1, color=C['text'], lw=0.5)
    sk.set_xlim(0, dur)
    sk.set_ylim(0, 1)
    ax.text(0.785, mid - 0.41, 'readout spike = alarm', ha='center', va='top',
            fontsize=fs.FONT - 2, color=C['text'])
    arrow(ax, 0.885, mid, 0.925, mid)
    box(ax, 0.925, mid - 0.18, 0.075, 0.36, 'alarm')


def panel_training(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    top = 1.0

    # 1. what the clips are
    ax.text(0.0, top, 'labelled clips', fontsize=fs.FONT - 1, color=C['muted'], va='top')
    box(ax, 0.0, 0.42, 0.2, 0.44, 'OKEON recordings, 20 sites:\n'
        'BirdNET ≥ 0.8 candidates,\n2.5 s clips, each checked\nby hand for an aligned call')
    box(ax, 0.0, 0.0, 0.2, 0.34, 'negatives: other species\n(prevalence weighted)\n'
        'and background noise')
    arrow(ax, 0.2, 0.45, 0.225, 0.45)

    # 2. folds by site
    ax.text(0.225, top, 'split by site (five folds of four)', fontsize=fs.FONT - 1,
            color=C['muted'], va='top')
    rows = [('train', 'folds 0, 1, 3 · 12 sites', 0.62, C['net']),
            ('tune', 'fold 4 · 4 sites · held-out curves', 0.34, C['muted']),
            ('test', 'fold 2 · 4 sites · 24 annotated\nrecordings, 2.80 h, 712 calls',
             0.02, C['text'])]
    for name, text, y, colour in rows:
        rect(ax, 0.225, y, 0.01, 0.22, fc=colour, lw=0)
        ax.text(0.242, y + 0.11, name, fontsize=fs.FONT - 1, va='center', fontweight='bold')
        ax.text(0.282, y + 0.11, text, fontsize=fs.FONT - 1, va='center', linespacing=1.2)
    arrow(ax, 0.505, 0.45, 0.55, 0.45)

    # 3. one training sequence
    ax.text(0.55, top, 'one training sequence', fontsize=fs.FONT - 1, color=C['muted'],
            va='top')
    w, y = 0.07, 0.42
    for i in range(4):
        rect(ax, 0.55 + i * w, y, w - 0.005, 0.26, fc=C['net'] if i % 2 == 0 else 'white',
             ec=C['net'], lw=0.8)
        ax.text(0.55 + (i + 0.5) * w, y - 0.03, '2.5 s', ha='center', va='top',
                fontsize=fs.FONT - 2, color=C['muted'])
    ax.text(0.55, y + 0.33, 'filled: kingfisher clip   open: negative', fontsize=fs.FONT - 2,
            color=C['muted'], va='bottom')
    ax.text(0.55, 0.22, 'four clips joined (10 s), run from rest;\nstate carried across '
            'clip boundaries,\nas in a continuous recording', fontsize=fs.FONT - 2,
            va='top', linespacing=1.15)


def panel_activity(fig, spec, d):
    t0, t1, dt = float(d['t0']), float(d['t1']), float(d['dt'])
    readout = d['readout']
    t = t0 + np.arange(len(readout)) * dt
    layers = [str(k) for k in d['layers']]
    spikes = {k: d[f'spikes_{k}'] for k in layers}
    calls, found = d['calls'], d['found']
    in_win = (calls[:, 1] > t0) & (calls[:, 0] < t1)

    heights = [1.6, 0.8] + [1.5 if s.shape[1] > 100 else 0.8 for s in spikes.values()] + [1.1, 0.35]
    gs = spec.subgridspec(len(heights), 1, height_ratios=heights, hspace=0.3)
    axes = [fig.add_subplot(gs[i]) for i in range(len(heights))]
    for ax in axes[1:]:
        ax.sharex(axes[0])

    ax = axes[0]
    ax.imshow(d['spec_db'], origin='lower', aspect='auto', cmap='Greys',
              extent=(t0, t0 + d['spec_t'][-1], 0, d['spec_f'][-1] / 1000),
              vmin=np.percentile(d['spec_db'], 50), vmax=np.percentile(d['spec_db'], 99.7),
              rasterized=True)
    for (a, b), fd in zip(calls[in_win], found[in_win]):
        ax.plot([a, b], [6.5, 6.5], color=C['found'] if fd else C['missed'], lw=3, clip_on=False,
                solid_capstyle='butt')
    ax.set_ylabel('kHz')
    ax.set_yticks([0, 3, 6])
    n_f, n_m = int(found[in_win].sum()), int((~found[in_win]).sum())
    ax.text(1.005, 0.95, f'hand-marked calls:\n■ found ({n_f})', transform=ax.transAxes,
            va='top', fontsize=fs.FONT - 2, color=C['found'])
    ax.text(1.005, 0.55, f'■ missed ({n_m})', transform=ax.transAxes, va='top',
            fontsize=fs.FONT - 2, color=C['missed'])

    # the AFE fires on most steps in every channel: show its rate above median
    x_in = d['input'].astype(float)
    k = max(1, int(round(0.05 / dt)))
    rate = np.stack([np.convolve(x_in[:, c], np.ones(k) / (k * dt), 'same')
                     for c in range(x_in.shape[1])])
    rate -= np.median(rate, axis=1, keepdims=True)
    axes[1].imshow(rate, origin='lower', aspect='auto', cmap='Greys',
                   extent=(t0, t1, -0.5, x_in.shape[1] - 0.5), vmin=0,
                   vmax=np.percentile(rate, 99.5), rasterized=True)
    axes[1].set_ylabel('input\n16', rotation=0, ha='right', va='center')
    axes[1].set_yticks([])

    call_mask = np.zeros(len(t), bool)
    for a, b in calls[in_win]:
        call_mask |= (t >= a) & (t <= b + 0.3)
    for ax, (key, s) in zip(axes[2:-1], spikes.items()):
        order = np.argsort(s[call_mask].mean(0) - s[~call_mask].mean(0))
        ti, ni = np.nonzero(s[:, order])
        ax.scatter(t[ti], ni, s=0.25, c=C['net'], marker='|', linewidths=0.3, rasterized=True)
        ax.set_ylim(-0.5, s.shape[1] - 0.5)
        ax.set_yticks([])
        ax.set_ylabel(f'LIF\n{s.shape[1]}', rotation=0, ha='right', va='center')
        hz = s.sum() / s.shape[1] / (len(t) * dt)
        ax.text(1.005, 0.5, f'{hz:.1f} Hz', transform=ax.transAxes, va='center',
                fontsize=fs.FONT - 2, color=C['muted'])

    # the readout as a spiking neuron, which is what the chip runs: it fires at
    # the threshold and resets, so each alarm is a burst of spikes
    ax = axes[-2]
    th = float(d['threshold'])
    rs = d['readout_spikes']
    tt, vv = spiking_trace(d['readout_spiking'], rs, dt, th)
    ax.plot(t0 + tt, vv, color=C['text'], lw=0.4)
    ax.axhline(th, color=C['muted'], lw=0.6, ls=(0, (2, 1.5)))
    vis = bursts(t[rs > 0], calls)
    for a, b, fa in vis:
        ax.axvspan(a, b, color=C['false'] if fa else C['found'], alpha=0.3, lw=0)
    ax.set_ylabel('readout', rotation=0, ha='right', va='center')
    n_hit = sum(1 for *_, fa in vis if not fa)
    n_false = sum(1 for *_, fa in vis if fa)
    ax.text(1.005, 1.0, f'- - threshold {th:g}', transform=ax.transAxes, va='top',
            fontsize=fs.FONT - 2, color=C['muted'])
    ax.text(1.005, 0.68, f'■ alarm on a call ({n_hit})', transform=ax.transAxes, va='top',
            fontsize=fs.FONT - 2, color=C['found'])
    ax.text(1.005, 0.36, f'■ false alarm ({n_false})', transform=ax.transAxes, va='top',
            fontsize=fs.FONT - 2, color=C['false'])
    ax = axes[-1]
    ts = t[d['readout_spikes'] > 0]
    ax.vlines(ts, 0, 1, color=C['text'], lw=0.4)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_ylabel('readout\nspikes', rotation=0, ha='right', va='center')
    ax.text(1.005, 0.5, f'{len(ts)} spikes', transform=ax.transAxes, va='center',
            fontsize=fs.FONT - 2, color=C['muted'])
    ax.spines['left'].set_visible(False)
    ax.set_xlim(t0, t1)
    ax.set_xlabel(f'time in recording {Path(str(d["recording"])).stem} (s)')
    for a in axes[:-1]:
        a.tick_params(labelbottom=False, bottom=False)
        a.spines['bottom'].set_visible(False)
    # each layer's rows get a bracket on the left, so where a layer starts
    # and ends is visible without reading the rasters
    for a in axes[1:2 + len(spikes)]:
        a.spines['left'].set_color(C['text'])
        a.spines['left'].set_linewidth(1.0)
        a.spines['left'].set_position(('outward', 3))
    return axes


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--compute-activity', action='store_true',
                   help='run v18 once over the example window and save its activity')
    p.add_argument('--start', type=float, help='window start in s (default: picked)')
    args = p.parse_args()
    start = args.start if args.start is not None else pick_start()
    if args.compute_activity:
        compute_activity(start)
    path = activity_path(start)
    if not path.exists():
        raise SystemExit(f'{path} is missing: run once with --compute-activity')

    fs.setup()
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(fs.DOUBLE, 7.1))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.55, 1.25, 4.2], hspace=0.22)
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])
    d = np.load(path, allow_pickle=True)
    panel_pipeline(ax_a, example_call(d))
    panel_training(ax_b)
    axes = panel_activity(fig, gs[2], d)
    fs.label(ax_a, 'a', x=0.0, y=0.92)
    fs.label(ax_b, 'b', x=-0.01, y=0.92)
    fs.label(axes[0], 'c', x=-0.045, y=0.9)
    fs.save(fig, 'fig_1_architecture')


if __name__ == '__main__':
    main()
