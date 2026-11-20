# -*- coding: utf-8 -*-
"""
Isolation experiment: run the refactored train() QAT finetune with a config
IDENTICAL to the replicate run, changing ONLY the starting checkpoint --
from the ORIGINAL pretraining (synnetqatv2_pretraining_checkpoint_epoch_2000.pt)
instead of the replicate pretraining.

Purpose: determine whether the quantization-non-robust readout came from
train() itself or from the replicate *pretraining* checkpoint it started from.

  - result robust on XyloSim (~93%)  -> train() is fine; culprit was the
                                        replicate pretraining checkpoint.
  - result still broken (~50%)        -> train() differs from the old finetune
                                        script in a way that costs readout margin.

After this finishes, evaluate with: scripts/xylosim_check_isolation.py
"""

import birdcalledge
from birdcalledge.training import TrainingConfig, train

CONFIG = TrainingConfig(
    run_name        = 'synnetqatv2_scheduler_from_original_pretraining',
    net_fn          = birdcalledge.nets.synnetqatv2,
    checkpoint_path = 'synnetqatv2_pretraining_checkpoint_epoch_2000.pt',  # ORIGINAL pretraining
    optimizer       = 'Adam',
    lr              = 1e-4,
    qat_enabled     = True,
    qat_warmup      = 50,
    grad_clip       = 1.0,
    checkpoint_every= 250,
    lr_scheduler    = 'cosine',   # NEW: stepped once per epoch (original defined but never stepped one)
    scheduler_t_max = 2000,
)

train(CONFIG)
