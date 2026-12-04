"""
Plot one stretch of a hand-annotated field recording as a trained network sees it:
the spectrogram, the AFE input spikes, every hidden layer's spikes and the readout.

The network runs from rest from the start of the recording to the end of the
stretch, as it does in evaluate_annotated.py. The stretch is either given with
--start or picked from the saved readout trace: the window with the most calls
that holds at least two found and two missed.

    python scripts/plot_spiking_example.py --file YACHOOP_20180606_060000.flac
"""

import argparse
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import spectrogram

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import birdcalledge
from birdcalledge import annotation
import field_continuous
import evaluate_annotated as ev

FOUND, MISSED, FALSE = '#1b9e77', '#d95f02', '#7570b3'


def pick_window(ann, trace, dt, threshold, length, args):
    runs, hit, _, _ = ev.classify(ann, trace, dt, threshold, args)
    calls = np.array(ann.call_periods()).reshape(-1, 2)
    found = hit.any(axis=0)
    best, best_n = 0.0, -1
    for s in np.arange(0, ann.duration - length, 2.5):
        inside = (calls[:, 0] >= s) & (calls[:, 1] <= s + length)
        nf, nm = found[inside].sum(), (~found[inside]).sum()
        if nf >= 2 and nm >= 2 and nf + nm > best_n:
            best, best_n = s, nf + nm
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', default='synnetqatv15_stitch4_epoch_2500.pt')
    p.add_argument('--file', default='YACHOOP_20180606_060000.flac')
    p.add_argument('--start', type=float, help='window start in s (default: picked)')
    p.add_argument('--length', type=float, default=40.0)
    p.add_argument('--threshold', type=float, default=1.0)
    p.add_argument('--annotations', type=Path, default=ev.data_dir / 'annotations')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    score_args = SimpleNamespace(merge=0.5, early=0.25, late=1.0)
    warnings.filterwarnings('ignore')

    ann = next(a for a in annotation.load_all(args.annotations) if a.filename == args.file)
    net = birdcalledge.nets.load_trained(ev.ckpt_dir / args.checkpoint, output='vmem')
    dt = net.dt
    raster = field_continuous.encode(ann.filename, ann.duration, dt)

    if args.start is None:
        saved = ev.out_dir / f"annotated_{Path(args.checkpoint).stem}_trace.npz"
        tr = np.load(saved, allow_pickle=True)
        trace = tr['traces'][list(tr['files']).index(args.file)] if 'files' in tr \
            else tr[args.file]
        args.start = pick_window(ann, trace, float(tr['dt']), args.threshold,
                                 args.length, score_args)
    t0, t1 = args.start, args.start + args.length
    n1 = int(round(t1 / dt))
    print(f"{args.file}: {t0:.1f}-{t1:.1f} s", flush=True)

    net.reset_state()
    with torch.no_grad():
        y, _, rec = net(torch.from_numpy(raster[None, :n1].astype(np.float32)), record=True)
    i0 = int(round(t0 / dt))
    readout = y[0, i0:, 0].numpy()
    layers = [k for k in rec if k.endswith('_neurons') and k != 'out_neurons']
    spikes = {k: rec[k]['spikes'][0, i0:].numpy() for k in layers}
    x_in = raster[i0:n1]
    t = t0 + np.arange(len(readout)) * dt

    runs, hit, _, false = ev.classify(ann, np.concatenate([np.zeros(i0), readout]),
                                      dt, args.threshold, score_args)
    calls = np.array(ann.call_periods()).reshape(-1, 2)
    found = hit.any(axis=0)
    in_win = (calls[:, 1] > t0) & (calls[:, 0] < t1)

    # sort each layer's neurons by how much more they fire during calls
    call_mask = np.zeros(len(t), bool)
    for a, b in calls[in_win]:
        call_mask |= (t >= a) & (t <= b + 0.3)

    def order(s):
        sel = s[call_mask].mean(0) - s[~call_mask].mean(0)
        return np.argsort(sel)

    audio, sr = sf.read(str(annotation.recording_path(ann.filename)), dtype='float32',
                        always_2d=True)
    audio = audio[int(t0 * sr):int(t1 * sr), 0]
    f, ts, S = spectrogram(audio, fs=sr, nperseg=1024, noverlap=768)
    sel = f <= 6000
    db = 10 * np.log10(S[sel] + 1e-12)
    db -= np.median(db, axis=1, keepdims=True)

    heights = [2.2, 1.0] + [2.0 if s.shape[1] > 100 else 1.2 for s in spikes.values()] + [1.4]
    fig, axes = plt.subplots(len(heights), 1, figsize=(14, 2.0 + sum(heights) * 1.1),
                             sharex=True, gridspec_kw={'height_ratios': heights})
    ax = axes[0]
    ax.imshow(db, origin='lower', aspect='auto', cmap='magma',
              extent=(t0, t0 + ts[-1], 0, f[sel][-1] / 1000),
              vmin=np.percentile(db, 50), vmax=np.percentile(db, 99.7))
    for (a, b), fd in zip(calls[in_win], found[in_win]):
        ax.plot([a, b], [5.7, 5.7], color=FOUND if fd else MISSED, lw=5,
                solid_capstyle='butt')
    ax.set_ylabel('kHz')
    ax.set_title(f"{ann.filename}  ·  {Path(args.checkpoint).stem}  ·  "
                 f"calls marked by hand: found (green) / missed (orange)", loc='left')

    def raster_plot(ax, s, label, colour='k'):
        ti, ni = np.nonzero(s)
        ax.scatter(t[ti], ni, s=0.6, c=colour, marker='|', linewidths=0.5, rasterized=True)
        ax.set_ylim(-0.5, s.shape[1] - 0.5)
        ax.set_ylabel(label)
        ax.set_yticks([0, s.shape[1] - 1])

    # the AFE input fires on most steps in every channel: show its rate instead
    k = max(1, int(round(0.05 / dt)))
    rate_in = np.stack([np.convolve(x_in[:, c], np.ones(k) / (k * dt), 'same')
                        for c in range(x_in.shape[1])])
    rate_in -= np.median(rate_in, axis=1, keepdims=True)
    axes[1].imshow(rate_in, origin='lower', aspect='auto', cmap='Greys',
                   extent=(t0, t1, -0.5, x_in.shape[1] - 0.5),
                   vmin=0, vmax=np.percentile(rate_in, 99.5))
    axes[1].set_ylabel(f'input\n({x_in.shape[1]} ch)')
    axes[1].set_yticks([0, x_in.shape[1] - 1])
    for ax, (k, s) in zip(axes[2:-1], spikes.items()):
        rate = s.sum() / s.shape[1] / (len(t) * dt)
        raster_plot(ax, s[:, order(s)], f"layer {k.split('_')[0]}\n({s.shape[1]})")
        ax.text(1.002, 0.5, f"{rate:.1f} Hz", transform=ax.transAxes, va='center',
                fontsize=8)

    ax = axes[-1]
    ax.plot(t, readout, color='k', lw=0.7)
    ax.axhline(args.threshold, color='#888888', ls='--', lw=0.8)
    for (a, b), fa in zip(runs, false):
        if b > t0 and a < t1:
            ax.axvspan(a, b, color=FALSE if fa else FOUND, alpha=0.25, lw=0)
    ax.set_ylabel('readout\nvmem')
    ax.set_xlabel('time in recording (s)')
    ax.set_xlim(t0, t1)
    fig.text(0.01, 0.005, "Input: AFE spike rate per channel in 50 ms, above its median. "
             "Hidden neurons sorted within each layer by firing during "
             "calls minus outside (most call-selective at top). Readout: shaded = alarm "
             "(green finds a call, purple false); dashed = threshold.", fontsize=8)
    fig.tight_layout(rect=(0, 0.015, 0.98, 1))
    out = args.out or ev.out_dir / f"spiking_{Path(args.checkpoint).stem}_{Path(args.file).stem}_{int(t0)}.png"
    fig.savefig(out, dpi=130)
    print('saved', out)


if __name__ == '__main__':
    main()
