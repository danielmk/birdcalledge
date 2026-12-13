# -*- coding: utf-8 -*-
"""
Figure 2. How the final model (v16) learned, measured on the held-out tune
fold (four sites none of the training clips came from).

  a  training loss per epoch
  b  held-out ROC AUC
  c  held-out balanced accuracy at the best threshold
  d  that best threshold; it stays near the trained threshold 1.0, which is the
     operating threshold on the annotated recordings (the epoch-2500 value,
     1.119, is marked for reference)

The held-out measurements are on streams: the 3456 tune clips joined into
streams of 8 and run from rest, each clip scored by its peak readout
(training.stream_peaks), which is how the device runs. They were recorded every
25 epochs during training.

Quantisation-aware training ramps the weights from float to the chip's integer
grid over epochs 0-1500 (shaded) and holds them there to epoch 2500.

Reads:
  data/loss/synnetqatv16_stitch4_history.json   held-out entries
  data/loss/synnetqatv16_stitch4_loss.npy

    python scripts/fig_2_training.py
"""

import json

import numpy as np

import figstyle as fs
from figstyle import C

QAT_END = 1500


def history():
    h = json.loads((fs.DATA / 'loss' / f'{fs.RUN}_history.json').read_text())
    e = [x for x in h['held_out'] if 'stream' in x]
    return {'epoch': np.array([x['epoch'] for x in e]),
            **{k: np.array([x['stream'][k] for x in e])
               for k in ('auc', 'best_bal', 'best_threshold')}}


def smooth(y, n=50):
    k = np.ones(n) / n
    pad = np.r_[np.full(n // 2, y[0]), y, np.full(n - n // 2 - 1, y[-1])]
    return np.convolve(pad, k, 'valid')


def qat_shade(ax, label=False):
    ax.axvspan(0, QAT_END, color=C['fill'], lw=0, zorder=0)
    if label:
        ax.text(QAT_END / 2, 1.0, 'quantisation ramp', transform=ax.get_xaxis_transform(),
                ha='center', va='top', fontsize=fs.FONT - 2, color=C['muted'])


def main():
    fs.setup()
    import matplotlib.pyplot as plt

    h = history()
    loss = np.load(fs.DATA / 'loss' / f'{fs.RUN}_loss.npy')

    fig, axes = plt.subplots(1, 4, figsize=(fs.DOUBLE, 1.95))
    plt.subplots_adjust(wspace=0.42)

    ax = axes[0]
    qat_shade(ax, label=True)
    ax.plot(loss, color=C['net'], lw=0.3, alpha=0.35)
    ax.plot(smooth(loss), color=C['net'], lw=1.2)
    ax.set_yscale('log')
    ax.set_ylim(0.07, 6)
    ax.set_ylabel('training loss')
    ax.text(2450, 3.5, 'thin: per epoch\nthick: 50-epoch mean', ha='right', va='top',
            fontsize=fs.FONT - 2, color=C['muted'])

    rows = [('auc', 'held-out ROC AUC', (0.45, 1.0)),
            ('best_bal', 'held-out balanced accuracy', (0.45, 1.0)),
            ('best_threshold', 'best threshold (readout)', (0, 2.0))]
    for ax, (key, ylabel, ylim) in zip(axes[1:], rows):
        qat_shade(ax)
        ax.plot(h['epoch'], h[key], color=C['net'], lw=1.1)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)

    ax = axes[3]
    ax.axhline(fs.THRESHOLD, color=C['line'], lw=0.6, ls=':')
    thr = h['best_threshold'][-1]
    ax.plot(h['epoch'][-1], thr, 'o', ms=5, mfc='white', mec=C['net'], mew=1.3, zorder=4,
            clip_on=False)
    ax.annotate(f'epoch 2500: {thr:.3f}', (h['epoch'][-1], thr), xytext=(2450, 1.75),
                ha='right', fontsize=fs.FONT - 2, color=C['text'],
                arrowprops=dict(arrowstyle='-', color=C['muted'], lw=0.5))
    ax.text(60, 0.1, f'dotted: threshold {fs.THRESHOLD:.1f} (trained, operating)',
            fontsize=fs.FONT - 2, color=C['muted'])

    for ax, letter in zip(axes, 'abcd'):
        ax.set_xlim(0, 2500)
        ax.set_xticks([0, 1000, 2000])
        ax.set_xlabel('epoch')
        fs.label(ax, letter, x=-0.22)

    print('epoch 2500, streams: ' + ', '.join(f'{k} {h[k][-1]:.3f}'
                                              for k in ('auc', 'best_bal', 'best_threshold')))
    fs.save(fig, 'fig_2_training')


if __name__ == '__main__':
    main()
