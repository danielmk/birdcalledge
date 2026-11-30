# -*- coding: utf-8 -*-
"""
v13's recipe, on data that is not contaminated.

Nothing about the network or the schedule changes here. v13 was trained on the
random window split, where a random forest reading only the site, month and
hour scored 0.935 balanced accuracy against the network's 0.960, where 52% of
the test positives came from recordings that also fed training, and where the
test set held no species negatives at all. Every number this project has
reported comes from that, so the only way to learn what the architecture is
worth is to run the same recipe on dataset_folds.h5 and change one thing.

What is different is therefore entirely in the data:

  * train, tune and test are disjoint sets of sites (birdcalledge.folds), so
    the held-out numbers are about places the network has never heard,
  * the confounded 'None' background windows are gone and context negatives --
    windows from a positive's own recording, minutes from the call -- do their
    job instead,
  * species negatives are Okinawa taxa only,
  * positives include the faint ones. quality_threshold=0 keeps ratings 1, 2
    and 3, where v13 trained on 2 and 3 alone; the rating now only says the
    sample is a correctly aligned call, and how hard it is to hear is recorded
    as snr_db. That triples the positives, from 1995 to 3447, and most of what
    is new is quiet.

snr_threshold stays None for this run, so everything the dataset holds is
trained on. The comparison run is snr_threshold=21.0, which reproduces the old
quality 2+ population and answers directly whether faint calls in training buy
recall or cost false positives -- the question this project has so far assumed
the answer to.

Validation runs against the tune fold, never test. Test is read once, at the
end, and nothing is chosen on it.

Usage:
    python scripts/train_v14.py
    python scripts/train_v14.py --snr-threshold 21 --run-name synnetqatv14_snr21
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import birdcalledge
from birdcalledge.training import TrainingConfig, train


def config(n_epochs=2501, qat_warmup=1500, run_name='synnetqatv14_wide4',
           snr_threshold=None):
    return TrainingConfig(
        run_name        = run_name,
        net_fn          = birdcalledge.nets.synnetqatv12_wide4,
        dataset_path    = 'dataset_folds.h5',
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
        scheduler_hold  = qat_warmup,
        scheduler_t_max = n_epochs - 1 - qat_warmup,

        qat_enabled     = True,
        qat_warmup      = qat_warmup,
        qat_quantize_decay = True,

        loss            = 'ranking',
        score_threshold = 1.0,
        margin          = 0.3,
        pos_window      = 0.5,
        pos_pool_k      = 10,
        mse_weight      = 0.1,

        # Ratings 1, 2 and 3 are all correctly aligned calls; 0 is not a call
        # or not aligned, and stayed out of the dataset entirely.
        quality_threshold = 0,
        snr_threshold   = snr_threshold,

        # No 'noise' stratum: those windows came from three sites, in two of
        # the five folds, and are the ones that carried the season and
        # time-of-day confound. plan_negative_counts drops an empty stratum
        # anyway, but naming only what exists keeps the log honest.
        negative_mix    = {'context': 0.4, 'species': 0.6},
        species_weights = 'species_weights.json',

        rate_weight     = 0.005,
        tail_weight     = 0.03,
        tail_k          = 4,

        validate_dataset = 'dataset_folds.h5',
        validate_group   = 'tune',
        validate_every   = 25,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-epochs', type=int, default=2501)
    ap.add_argument('--qat-warmup', type=int, default=1500)
    ap.add_argument('--run-name', default='synnetqatv14_wide4')
    ap.add_argument('--snr-threshold', type=float, default=None,
                    help='train only on positives above this SNR in dB. '
                         'Default: every positive. 21 reproduces quality 2+')
    args = ap.parse_args()

    cfg = config(args.n_epochs, args.qat_warmup, args.run_name,
                 args.snr_threshold)
    print(f"\n{'=' * 70}\n{cfg.run_name}: {cfg.n_epochs - 1} epochs, "
          f"qat ramp over {cfg.qat_warmup}\n"
          f"train on folds {birdcalledge.folds.TRAIN_FOLDS}, "
          f"validate on fold {birdcalledge.folds.TUNE_FOLD}\n{'=' * 70}", flush=True)
    train(cfg)


if __name__ == '__main__':
    main()
