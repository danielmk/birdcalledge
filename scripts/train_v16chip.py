"""
v16 fine-tuned in the chip's own arithmetic.

v16 was trained with the QAT network decaying its states in floating point
and passing spikes from layer to layer within one time step. The chip keeps
integer states, decays them by bit shifts (x -= x >> dash, rounding down),
and hands every hidden->hidden and hidden->readout spike on one step late.
Run on the chip, or on XyloSim, v16's readout follows the QAT network's only
loosely (r ~0.83 on a field recording) and spends about twice as long above
threshold, and in the chip's arithmetic v16's training loss is 0.146 against
0.108 in its own.

This continues v16 from its final checkpoint (step 2500) with
qat_chip_dynamics on, which makes the QAT network reproduce XyloSim at every
step: the weights now learn against the arithmetic they will be deployed in.
It keeps v16's optimizer state (a fresh optimizer's first step undoes a
converged network) and v16's batch stream, and runs its own short anneal: a
cosine from --lr to zero over --steps steps. Everything else is v16's recipe.

v18 (train_v18.py) asks the other question: the same recipe trained in the
chip's arithmetic from the start of full quantization.

About 45-50 s per step on the A5000: 1000 steps take roughly 13 hours.

Usage:
    python scripts/train_v16chip.py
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

V16 = 'synnetqatv16_stitch4'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--from-step', type=int, default=2500, help="v16's checkpoint to start from")
    ap.add_argument('--steps', type=int, default=1000, help='fine-tuning steps')
    ap.add_argument('--lr', type=float, default=2.5e-5,
                    help="peak learning rate of the fine-tune's cosine (v16 peaked at 1e-4)")
    ap.add_argument('--run-name', default='synnetqatv16chip_stitch4')
    ap.add_argument('--checkpoint-every', type=int, default=50)
    ap.add_argument('--validate-every', type=int, default=25)
    args = ap.parse_args()

    n_epochs = args.from_step + args.steps + 1
    cfg = dataclasses.replace(
        train_v14.config(n_epochs, 1500, args.run_name),
        net_fn=birdcalledge.nets.synnetqatv16_in128,
        stitch=4,
        checkpoint_every=args.checkpoint_every,
        validate_every=args.validate_every,
        validate_stream=8,
        checkpoint_path=f'{V16}_epoch_{args.from_step:04d}.pt',
        resume=True,
        resume_history=V16,
        resume_lr=args.lr,
        qat_chip_dynamics=True,
    )
    # the restored run is at step from_step: hold the rate flat until then
    # (only replayed, never trained), then the fine-tune's cosine
    cfg.scheduler_hold = args.from_step
    cfg.scheduler_t_max = args.steps
    print(f"\n{'=' * 70}\n{cfg.run_name}: {V16} from step {args.from_step} in the chip's "
          f"arithmetic, {args.steps} steps, lr cosine from {args.lr:.1e} to 0\n{'=' * 70}",
          flush=True)
    train(cfg)


if __name__ == '__main__':
    main()
