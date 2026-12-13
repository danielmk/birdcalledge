# -*- coding: utf-8 -*-
"""
v15's recipe on a network the chip can run: the first hidden layer cut from
192 to 128 neurons (nets.synnetqatv16_in128).

XyloAudio 3 has input weights for only 128 hidden neurons (16 x 128; dev kit
manual section 1.1, and IWTRAM in rockpool's syns65302/ram.py). v15's wide4
shape feeds 192, and rockpool maps it without an error -- config_from_
specification keeps the first 128 and warns -- so on the chip a third of v15's
input weights would be gone. Xylo Audio 2 has no such limit, which is how the
shape came about.

Everything else is v15's: data, loss, schedule, stitching (4 clips per
sequence), sampling, seeds, depth and time constants, so v16 against v15 is the
64 first-layer neurons alone. Training now refuses any shape that does not fit
the chip (nets.check_xylo_a3).

Usage:
    python scripts/train_v16.py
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
    ap.add_argument('--stitch', type=int, default=4,
                    help='clips joined into one sequence per batch row, as in v15')
    ap.add_argument('--n-epochs', type=int, default=2501,
                    help='optimizer steps, one batch each, as in v14/v15')
    ap.add_argument('--qat-warmup', type=int, default=1500)
    ap.add_argument('--run-name', default=None,
                    help='default synnetqatv16_stitch<N>')
    ap.add_argument('--checkpoint-every', type=int, default=50)
    ap.add_argument('--validate-every', type=int, default=25)
    ap.add_argument('--validate-stream', type=int, default=8,
                    help='clips per held-out stream; 0 turns the stream measurement off')
    args = ap.parse_args()

    run_name = args.run_name or f'synnetqatv16_stitch{args.stitch}'
    cfg = dataclasses.replace(
        train_v14.config(args.n_epochs, args.qat_warmup, run_name),
        net_fn=birdcalledge.nets.synnetqatv16_in128,
        stitch=args.stitch,
        checkpoint_every=args.checkpoint_every,
        validate_every=args.validate_every,
        validate_stream=args.validate_stream,
    )
    print(f"\n{'=' * 70}\n{cfg.run_name}: {cfg.net_fn.__name__}, {cfg.n_epochs - 1} steps "
          f"of {cfg.batch_size} clips, {cfg.stitch} per sequence, "
          f"qat ramp over {cfg.qat_warmup}\n"
          f"train on folds {birdcalledge.folds.TRAIN_FOLDS}, "
          f"validate on fold {birdcalledge.folds.TUNE_FOLD}\n{'=' * 70}", flush=True)
    train(cfg)


if __name__ == '__main__':
    main()
