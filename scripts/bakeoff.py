# -*- coding: utf-8 -*-
"""
Three architectures, from scratch, everything else held equal.

The shape in v3/v8 needs 103% of the Xylo Audio 3 real-time cycle budget at
dt=5ms once Rockpool's 20% worst-case margin is applied, so it has to change on
deployment grounds alone. Which shape to move to is not something the cycle
model can answer, so this runs the candidates for 250 epochs each -- v9 and v10
both showed everything useful by epoch 250 -- and compares the trajectories.

Held equal across all three: from scratch, balanced init, threshold 1.0 with
learning_window 2.0, the v10 loss, negative mix, species weights and activity
regularisation. Only size_hidden_layers and time_constants_per_layer differ.

  control  [128,96,64,64,64,64] x [2,2,4,4,8,8]  30720 syn  103% of budget
  taper6   [160,80,48,48,48,48] x [2,2,4,4,6,8]  23552 syn   84%
  wide4    [192,64,64,64]       x [2,4,6,8]      20480 syn   70%

The control cannot be deployed with margin; it is here to say whether the
shared changes hold up on a shape whose behaviour is already known.

Usage:
    python scripts/bakeoff.py --which wide4
    python scripts/bakeoff.py --which all        # sequential
"""

import argparse
import sys
from pathlib import Path

# Running a script by path puts scripts/ on sys.path, not the repository root,
# so ``import birdcalledge`` would resolve to whichever copy pip installed.
sys.path.insert(0, str(Path(__file__).parent.parent))

import birdcalledge
from birdcalledge.training import TrainingConfig, train

SHAPES = {
    'control': birdcalledge.nets.synnetqatv12_control,
    'taper6': birdcalledge.nets.synnetqatv12_taper6,
    'wide4': birdcalledge.nets.synnetqatv12_wide4,
}


def config_for(name, n_epochs=251, validate_every=10, run_name=None):
    return TrainingConfig(
        run_name        = run_name or f'synnetqatv12_{name}',
        net_fn          = SHAPES[name],
        dataset_path    = 'dataset_split_context.h5',
        checkpoint_path = None,          # from scratch
        balanced_init   = True,
        batch_size      = 1024,
        optimizer       = 'AdamW',
        weight_decay    = 1e-6,
        lr              = 1e-4,
        qat_enabled     = False,
        grad_clip       = 1.0,
        n_epochs        = n_epochs,
        checkpoint_every= 125,
        lr_scheduler    = 'cosine',
        scheduler_t_max = 250,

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

        validate_every  = validate_every,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--which', required=True,
                    choices=list(SHAPES) + ['all'])
    ap.add_argument('--n-epochs', type=int, default=251)
    ap.add_argument('--validate-every', type=int, default=10)
    ap.add_argument('--run-name', default=None,
                    help='override the run name. Give a smoke run its own, or '
                         'it writes over the checkpoints of a real run of the '
                         'same shape.')
    args = ap.parse_args()

    names = list(SHAPES) if args.which == 'all' else [args.which]
    for name in names:
        print(f"\n{'=' * 70}\n{name}\n{'=' * 70}", flush=True)
        train(config_for(name, args.n_epochs, args.validate_every,
                         args.run_name))


if __name__ == '__main__':
    main()
