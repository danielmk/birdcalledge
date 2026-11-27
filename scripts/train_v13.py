# -*- coding: utf-8 -*-
"""
One long run on a shape that fits the real-time budget, with QAT phased in.

The v12 bake-off trained three shapes from scratch for 251 epochs. All three
came out far worse than v9-250 on species false positives (33-84% mean against
5.6%), and the control arm is the *same* shape v9-250 uses -- so the gap is not
architecture, it is training history. v9-250 stands on roughly 3750 epochs
across three runs, the middle one of which trained under QAT. The v12 arms got
251 epochs and never saw quantization at all.

The two missing ingredients are therefore epochs and quantization-fitness, and
neither needs a staged curriculum to supply:

  * qat_warmup ramps qat_alpha from 0 to 1 over the first 1500 epochs. Rockpool
    blends with a straight-through estimator, W_eff = W + alpha * (W_q - W),
    so this pulls the weights onto the int8 grid gradually instead of switching
    quantization on at a stage boundary, while there is still learning rate
    left to adapt to it. qat_quantize_decay carries the same ramp to the
    bitshift decays, which on the chip are strictly powers of two anyway.

  * The ranking loss already works from scratch -- the v12 arms reached 0.942
    balanced accuracy by epoch 30 with it -- and already carries the MSE term
    at mse_weight, which is what a separate MSE pretraining stage would have
    provided. So there is nothing for an earlier stage to do.

Shape: wide4 [192, 64, 64, 64]. The threshold sweep showed it indistinguishable
from v9-250 on busy field audio once both are read at the same events/hour
(132/132 for both at ~1770 events/hour), at 70% of the Xylo Audio 3 cycle
budget against the v8 shape's 103%.

Kept from v12: threshold 1.0 with learning_window 2.0 (an absolute surrogate
window is what made threshold 0.7 necessary), and balanced init instead of
halving the first layer (balanced init already equalises the weight scale that
/2 was correcting).

Usage:
    python scripts/train_v13.py
    python scripts/train_v13.py --n-epochs 3001 --qat-warmup 1800
"""

import argparse
import sys
from pathlib import Path

# Running a script by path puts scripts/ on sys.path, not the repository root,
# so ``import birdcalledge`` would resolve to whichever copy pip installed.
sys.path.insert(0, str(Path(__file__).parent.parent))

import birdcalledge
from birdcalledge.training import TrainingConfig, train


def config(n_epochs=2501, qat_warmup=1500, run_name='synnetqatv13_wide4'):
    return TrainingConfig(
        run_name        = run_name,
        net_fn          = birdcalledge.nets.synnetqatv12_wide4,
        dataset_path    = 'dataset_split_context.h5',
        checkpoint_path = None,          # from scratch
        balanced_init   = True,
        batch_size      = 1024,
        optimizer       = 'AdamW',
        weight_decay    = 1e-6,
        lr              = 1e-4,
        grad_clip       = 1.0,
        n_epochs        = n_epochs,
        checkpoint_every= 250,
        lr_scheduler    = 'cosine',
        # Flat through the QAT ramp, then anneal across the fully quantized
        # tail. Decaying from epoch 0 would shrink the learning rate exactly as
        # the quantization perturbation grows -- lr would be at 35% of its
        # starting value by the time qat_alpha reached 1.0.
        scheduler_hold  = qat_warmup,
        scheduler_t_max = n_epochs - 1 - qat_warmup,

        # quantization phased in rather than switched on
        qat_enabled     = True,
        qat_warmup      = qat_warmup,
        qat_quantize_decay = True,

        loss            = 'ranking',
        score_threshold = 1.0,
        margin          = 0.3,
        pos_window      = 0.5,
        pos_pool_k      = 10,
        mse_weight      = 0.1,

        negative_mix    = {'noise': 0.2, 'context': 0.3, 'species': 0.5},
        species_weights = 'species_weights.json',

        rate_weight     = 0.005,
        tail_weight     = 0.03,
        tail_k          = 4,

        validate_every  = 25,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-epochs', type=int, default=2501)
    ap.add_argument('--qat-warmup', type=int, default=1500,
                    help='epochs over which qat_alpha ramps 0 -> 1')
    ap.add_argument('--run-name', default='synnetqatv13_wide4',
                    help='override the run name. Give a smoke run its own, or '
                         'it writes over the checkpoints of a real run.')
    args = ap.parse_args()

    cfg = config(args.n_epochs, args.qat_warmup, args.run_name)
    print(f"\n{'=' * 70}\n{cfg.run_name}: {cfg.n_epochs - 1} epochs, "
          f"qat ramp over {cfg.qat_warmup}\n{'=' * 70}", flush=True)
    train(cfg)


if __name__ == '__main__':
    main()
