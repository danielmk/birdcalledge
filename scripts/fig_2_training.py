# -*- coding: utf-8 -*-
"""
Figure 2. Learning curves of the final model (v15, trained on stitched clip
sequences) and the ablation without stitching (v14), on the held-out tune fold
(four sites none of the training clips came from).

  a  training loss per epoch
  b  held-out ROC AUC
  c  held-out balanced accuracy at the best threshold
  d  that best threshold; the epoch-2500 stream value (1.058) is the operating
     threshold used on the annotated recordings

Two measurements of the tune fold:
  stream  the 3456 tune clips joined into streams of 8 and run from rest, each
          clip scored by its peak readout (training.stream_peaks); this is how
          the device runs. Recorded every 25 epochs for v15 only.
  clips   every clip run alone from rest. Every 25 epochs for v15 (run history),
          every 250 epochs for v14 (data/v14_curve.npz).

v14 was trained before the history file existed, so it has no stream curve.
Its clip curve comes from data/v14_curve.npz, whose generating script is not in
the repository; see the figure notes.

Quantisation-aware training ramps the weights from float to the chip's integer
grid over epochs 0-1500 (shaded) and holds them there to epoch 2500.

Reads:
  data/loss/synnetqatv15_stitch4_history.json   held-out entries
  data/loss/synnetqatv15_stitch4_loss.npy, synnetqatv14_wide4_loss.npy
  data/v14_curve.npz

    python scripts/fig_2_training.py
"""

import json

import numpy as np

import figstyle as fs
from figstyle import C

QAT_END = 1500


def v15_history():
    h = json.loads((fs.DATA / 'loss' / 'synnetqatv15_stitch4_history.json').read_text())
    e = h['held_out']
    get = lambda k, sub=None: np.array([(x[sub] if sub else x)[k] for x in e
                                        if sub is None or sub in x])
    return {'epoch': get('epoch'),
            'clip': {k: get(k) for k in ('auc', 'best_bal', 'best_threshold')},
            'stream_epoch': np.array([x['epoch'] for x in e if 'stream' in x]),
            'stream': {k: get(k, 'stream') for k in ('auc', 'best_bal', 'best_threshold')}}


def v14_curve():
    d = np.load(fs.DATA / 'v14_curve.npz')
    return {'epoch': d['epoch'], 'clip': {'auc': d['tune_auc'], 'best_bal': d['tune_best_bal'],
                                          'best_threshold': d['tune_best_thr']}}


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

    h15, h14 = v15_history(), v14_curve()
    loss = {k: np.load(fs.DATA / 'loss' / f'{run}_loss.npy') for k, run in
            (('v15', 'synnetqatv15_stitch4'), ('v14', 'synnetqatv14_wide4'))}

    fig, axes = plt.subplots(1, 4, figsize=(fs.DOUBLE, 1.95))
    plt.subplots_adjust(wspace=0.42)

    ax = axes[0]
    qat_shade(ax, label=True)
    for k, name in (('v14', 'v14 (no stitching)'), ('v15', 'v15')):
        ax.plot(loss[k], color=C[k], lw=0.3, alpha=0.35)
        ax.plot(smooth(loss[k]), color=C[k], lw=1.2, label=name)
    ax.set_yscale('log')
    ax.set_ylim(0.07, 40)
    ax.set_ylabel('training loss')
    ax.legend(loc='upper right', bbox_to_anchor=(1.02, 0.93))

    rows = [('auc', 'held-out ROC AUC', (0.45, 1.0)),
            ('best_bal', 'held-out balanced accuracy', (0.45, 1.0)),
            ('best_threshold', 'best threshold (readout)', None)]
    for ax, (key, ylabel, ylim) in zip(axes[1:], rows):
        qat_shade(ax)
        ax.plot(h14['epoch'], h14['clip'][key], color=C['v14'], lw=1.0, ls=(0, (2.5, 1.5)),
                marker='o', ms=2.5, label='v14, clips')
        ax.plot(h15['epoch'], h15['clip'][key], color=C['v15'], lw=0.8, ls=(0, (2.5, 1.5)),
                alpha=0.7, label='v15, clips')
        ax.plot(h15['stream_epoch'], h15['stream'][key], color=C['v15'], lw=1.1,
                label='v15, streams')
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(*ylim)
    axes[1].legend(loc='lower right')

    ax = axes[3]
    ax.axhline(1.0, color=C['line'], lw=0.6, ls=':')
    ax.set_ylim(0, 2.6)
    thr = h15['stream']['best_threshold'][-1]
    ax.plot(h15['stream_epoch'][-1], thr, 'o', ms=5, mfc='white', mec=C['v15'], mew=1.3,
            zorder=4)
    ax.annotate(f'operating\nthreshold {thr:.3f}', (h15['stream_epoch'][-1], thr),
                xytext=(2450, 2.05), ha='right', fontsize=fs.FONT - 2, color=C['text'],
                arrowprops=dict(arrowstyle='-', color=C['muted'], lw=0.5))
    ax.text(60, 0.12, 'dotted: trained threshold 1.0', fontsize=fs.FONT - 2,
            color=C['muted'])

    for ax, letter in zip(axes, 'abcd'):
        ax.set_xlim(0, 2500)
        ax.set_xticks([0, 1000, 2000])
        ax.set_xlabel('epoch')
        fs.label(ax, letter, x=-0.22)

    last = {k: h15['stream'][k][-1] for k in h15['stream']}
    print('v15 epoch 2500, streams: ' + ', '.join(f'{k} {v:.3f}' for k, v in last.items()))
    print('v14 epoch 2500, clips:   ' + ', '.join(f'{k} {v[-1]:.3f}'
                                                   for k, v in h14['clip'].items()))
    fs.save(fig, 'fig_2_training')


if __name__ == '__main__':
    main()
