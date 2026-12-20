"""
v16's recipe trained in the chip's own arithmetic.

Identical to v16 (train_v16.py) -- network, data, loss, stitching, seeds, QAT
ramp to step 1500, learning rate flat to 1500 then a cosine to zero over 1000
steps -- except that once the weights are fully on the int8 grid (step 1500)
the QAT network runs with qat_chip_dynamics: integer states, the chip's
bit-shift decays and its one-step delay on hidden spikes, which makes it
reproduce XyloSim at every step. Before step 1500 the weights are still
blending toward the grid, where integer arithmetic means nothing, so the
first 1500 steps are v16's float steps exactly; the difference lies in the
annealing phase, where v16 gained most.

v18 against v16 is then the training arithmetic alone, and against
train_v16chip.py (v16 fine-tuned in the chip's arithmetic after the fact)
whether it matters when the network meets it.

About 43 s per step to 1500 and 45-50 s after: roughly 31 hours.

Usage:
    python scripts/train_v18.py
"""

import argparse
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import birdcalledge
from birdcalledge.training import train
import train_v14


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-epochs', type=int, default=2501)
    ap.add_argument('--qat-warmup', type=int, default=1500)
    ap.add_argument('--run-name', default='synnetqatv18_stitch4')
    ap.add_argument('--checkpoint-every', type=int, default=50)
    ap.add_argument('--validate-every', type=int, default=25)
    args = ap.parse_args()

    cfg = dataclasses.replace(
        train_v14.config(args.n_epochs, args.qat_warmup, args.run_name),
        net_fn=birdcalledge.nets.synnetqatv16_in128,
        stitch=4,
        checkpoint_every=args.checkpoint_every,
        validate_every=args.validate_every,
        validate_stream=8,
        qat_chip_dynamics=True,
    )
    print(f"\n{'=' * 70}\n{cfg.run_name}: v16's recipe, {cfg.n_epochs - 1} steps, qat ramp over "
          f"{cfg.qat_warmup}, chip arithmetic from step {cfg.qat_warmup}\n{'=' * 70}", flush=True)
    train(cfg)


if __name__ == '__main__':
    main()
