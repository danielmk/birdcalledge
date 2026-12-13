# -*- coding: utf-8 -*-
"""
v16 with the learning rate annealed over 8500 steps instead of 1000.

v16's held-out scores stopped improving while the learning rate was flat
(steps 1000-1500, clip AUC 0.959 -> 0.954) and rose only during the cosine
decay (0.959 -> 0.970 over steps 1500-2500), with almost nothing in the last
250 steps where the rate was near zero. So the open question is whether a
slower anneal, with far longer fully quantized training, buys more.

The run is a 10000-step version of v16's recipe: same network, data, loss,
stitching, QAT ramp (alpha reaches 1 at step 1500) and flat learning rate up
to step 1500, then a cosine to zero over 8500 steps. Up to step 1500 that is
exactly v16, so instead of repeating those steps it resumes from v16's
checkpoint at 1500 with its optimizer state, and replays the schedule and the
batch sampler to that point (TrainingConfig.resume). v16 against v17 is then
the length of the anneal alone. The loss and held-out history before 1500 are
v16's, so v17's curves cover all 10000 steps.

About 43 s per step on the A5000: 8500 steps take roughly 4 days.

Usage:
    python scripts/train_v17.py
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
    ap.add_argument('--n-epochs', type=int, default=10001)
    ap.add_argument('--qat-warmup', type=int, default=1500,
                    help="v16's, so the resumed run matches it up to this step")
    ap.add_argument('--resume-from', type=int, default=1500,
                    help="v16's checkpoint to continue from")
    ap.add_argument('--run-name', default='synnetqatv17_stitch4')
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
        checkpoint_path=f'{V16}_epoch_{args.resume_from:04d}.pt',
        resume=True,
        resume_history=V16,
    )
    print(f"\n{'=' * 70}\n{cfg.run_name}: {cfg.net_fn.__name__}, resuming {cfg.checkpoint_path}, "
          f"{cfg.n_epochs - 1} steps in all, lr flat to {cfg.scheduler_hold} then cosine "
          f"over {cfg.scheduler_t_max}\n{'=' * 70}", flush=True)
    train(cfg)


if __name__ == '__main__':
    main()
