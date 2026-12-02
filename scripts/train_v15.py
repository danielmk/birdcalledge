# -*- coding: utf-8 -*-
"""
v14's recipe, trained on stitched sequences instead of single clips.

The one change is TrainingConfig.stitch: each batch row holds several clips
joined end to end and run in one forward call, so the neuron state and the
gradient both cross from one clip into the next. Everything else -- data,
network, loss, schedule, sampling, seeds -- is v14's, so any difference
between the two runs is the stitching.

Why: the chip runs one unbroken stream, and its false alarms come from what
the network does between calls, including what one sound leaves behind for
the next. v14 never saw that. Rockpool carries only batch row 0's state from
one forward call to the next and hands it to every row, and that state is
detached, so no clip was ever scored on what came before it in a way the
gradient could reach.

What does not change: each clip is still scored on its own 2.5 s exactly as
in v14 (positives on the onset window, negatives on any crossing), and the
batch still holds 1024 clips, half positives. Clips are shuffled before they
are joined, so a sequence mixes positives and negatives at random.

The cost is time, not memory: the network steps through time in a Python
loop, so a step takes roughly `stitch` times as long. Measured on the A5000:
11.9 s per step for single clips, 40.9 s for 4, 79.9 s for 8.

Held-out tracking adds the stream measurement (training.stream_peaks): tune
clips in a fixed order, 8 to a stream, each stream from rest. It does not
depend on the batch, so it is the number to compare v14 and v15 on.

Usage:
    python scripts/train_v15.py --stitch 4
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
                    help='clips joined into one sequence per batch row')
    ap.add_argument('--n-epochs', type=int, default=2501,
                    help='optimizer steps, one batch each, as in v14')
    ap.add_argument('--qat-warmup', type=int, default=1500)
    ap.add_argument('--run-name', default=None,
                    help='default synnetqatv15_stitch<N>')
    ap.add_argument('--checkpoint-every', type=int, default=50)
    ap.add_argument('--validate-every', type=int, default=25)
    ap.add_argument('--validate-stream', type=int, default=8,
                    help='clips per held-out stream; 0 turns the stream measurement off')
    args = ap.parse_args()

    run_name = args.run_name or f'synnetqatv15_stitch{args.stitch}'
    cfg = dataclasses.replace(
        train_v14.config(args.n_epochs, args.qat_warmup, run_name),
        stitch=args.stitch,
        checkpoint_every=args.checkpoint_every,
        validate_every=args.validate_every,
        validate_stream=args.validate_stream,
    )
    print(f"\n{'=' * 70}\n{cfg.run_name}: {cfg.n_epochs - 1} steps of "
          f"{cfg.batch_size} clips, {cfg.stitch} per sequence, "
          f"qat ramp over {cfg.qat_warmup}\n"
          f"train on folds {birdcalledge.folds.TRAIN_FOLDS}, "
          f"validate on fold {birdcalledge.folds.TUNE_FOLD}\n{'=' * 70}", flush=True)
    train(cfg)


if __name__ == '__main__':
    main()
