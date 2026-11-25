# -*- coding: utf-8 -*-
"""
Single entry point for all training runs.
Set CONFIG to the experiment you want to run, then execute this script.

Past experiments (checkpoints in data/checkpoints/):
  synnetqatv2_pretraining          -- synnetqatv1, AdamW lr=1e-4 wd=1e-5, 2001 epochs, no QAT
                                       note: first linear weight halved before training
  synnetqatv2_from_checkpoint_2000 -- synnetqatv1, Adam lr=1e-4, QAT warmup=50, grad_clip=1.0,
                                       loaded from synnetqatv2_pretraining_checkpoint_epoch_2000.pt
  synnetqatv3_pretraining          -- synnetqatv3, AdamW lr=1e-4 wd=1e-6, 2001 epochs, t_stop=2.505, no QAT
                                       note: first linear weight halved before training
  synnetqatv3_from_checkpoint_2000 -- synnetqatv3, Adam lr=1e-4, QAT warmup=50, grad_clip=1.0,
                                       loaded from synnetqatv3_pretraining_checkpoint_epoch_2000.pt
  synnetqatv8_pretraining          -- synnetqatv8 (same net as v3), AdamW lr=1e-4 wd=1e-6,
                                       2001 epochs, dataset_split_negatives.h5, MSE loss,
                                       uniform draw over the negatives. Loss behaved like
                                       every other run; the species negatives were ~1% of
                                       each batch, so the false positives did not move.
"""

import birdcalledge
from birdcalledge.training import TrainingConfig, train
"""
CONFIG = TrainingConfig(
    run_name        = 'synnetqatv2_replicate_from_checkpoint_2000',
    net_fn          = birdcalledge.nets.synnetqatv2,
    checkpoint_path = 'synnetqatv2_pretraining_replicate_checkpoint_epoch_2000.pt',
    optimizer       = 'Adam',
    lr              = 1e-4,
    qat_enabled     = True,
    qat_warmup      = 50,
    grad_clip       = 1.0,
    checkpoint_every= 250,
)

train(CONFIG)

CONFIG = TrainingConfig(
    run_name        = 'synnetqatv4_pretraining',
    net_fn          = birdcalledge.nets.synnetqatv4,
    checkpoint_path = None,
    optimizer       = 'AdamW',
    weight_decay    = 1e-6,
    lr              = 1e-4,
    qat_enabled     = False,
    grad_clip       = None,
    checkpoint_every= 250,
)

train(CONFIG)

CONFIG = TrainingConfig(
    run_name        = 'synnetqatv5_pretraining',
    net_fn          = birdcalledge.nets.synnetqatv5,
    checkpoint_path = None,
    optimizer       = 'AdamW',
    weight_decay    = 1e-6,
    lr              = 1e-4,
    qat_enabled     = False,
    grad_clip       = None,
    checkpoint_every= 250,
)

train(CONFIG)

CONFIG = TrainingConfig(
    run_name        = 'synnetqatv5_from_checkpoint_2000',
    net_fn          = birdcalledge.nets.synnetqatv5,
    checkpoint_path = 'synnetqatv5_pretraining_epoch_2000.pt',
    optimizer       = 'Adam',
    lr              = 1e-4,
    qat_enabled     = True,
    qat_warmup      = 50,
    grad_clip       = 1.0,
    checkpoint_every= 250,
)

train(CONFIG)

CONFIG = TrainingConfig(
    run_name        = 'synnetqatv6_pretraining',
    net_fn          = birdcalledge.nets.synnetqatv6,
    checkpoint_path = None,
    optimizer       = 'AdamW',
    weight_decay    = 1e-6,
    lr              = 1e-4,
    qat_enabled     = False,
    grad_clip       = None,
    checkpoint_every= 250,
    lr_scheduler='cosine',
)

train(CONFIG)

CONFIG = TrainingConfig(
    run_name        = 'synnetqatv7_QAT',
    net_fn          = birdcalledge.nets.synnetqatv7,
    checkpoint_path = None,
    optimizer       = 'AdamW',
    weight_decay    = 1e-6,
    lr              = 1e-4,
    qat_enabled     = False,
    grad_clip       = None,
    checkpoint_every= 250,
    lr_scheduler='cosine',
)

train(CONFIG)


CONFIG = TrainingConfig(
    run_name        = 'synnetqatv6_QAT',
    net_fn          = birdcalledge.nets.synnetqatv6,
    checkpoint_path = 'synnetqatv6_pretraining_epoch_2000.pt',
    optimizer       = 'Adam',
    weight_decay    = 0.0,
    lr              = 1e-4,
    qat_enabled     = True,
    qat_warmup      = 50,
    grad_clip       = 1.0,
    checkpoint_every= 250,
    lr_scheduler='cosine',
    qat_quantize_decay = True,
)

train(CONFIG)

CONFIG = TrainingConfig(
    run_name        = 'synnetqatv7_QAT',
    net_fn          = birdcalledge.nets.synnetqatv7,
    checkpoint_path = 'synnetqatv7_pretraining_epoch_2000.pt',
    optimizer       = 'Adam',
    weight_decay    = 0.0,
    lr              = 1e-4,
    qat_enabled     = True,
    qat_warmup      = 50,
    grad_clip       = 1.0,
    checkpoint_every= 250,
    lr_scheduler='cosine',
    qat_quantize_decay = True,
)

train(CONFIG)


CONFIG = TrainingConfig(
    run_name        = 'synnetqatv7_QAT_from_1500',
    net_fn          = birdcalledge.nets.synnetqatv7,
    checkpoint_path = 'synnetqatv7_pretraining_epoch_1500.pt',
    optimizer       = 'Adam',
    weight_decay    = 0.0,
    lr              = 1e-4,
    qat_enabled     = True,
    qat_warmup      = 50,
    grad_clip       = 1.0,
    checkpoint_every= 250,
    lr_scheduler='cosine',
    qat_quantize_decay = True,
    torch_seed = 66,
    numpy_seed = 89,
)

train(CONFIG)


CONFIG = TrainingConfig(
    run_name        = 'synnetqatv7_QAT_from_1500_decay_off',
    net_fn          = birdcalledge.nets.synnetqatv7,
    checkpoint_path = 'synnetqatv7_pretraining_epoch_1500.pt',
    optimizer       = 'Adam',
    weight_decay    = 0.0,
    lr              = 1e-4,
    qat_enabled     = True,
    qat_warmup      = 50,
    grad_clip       = 1.0,
    checkpoint_every= 250,
    lr_scheduler='cosine',
    qat_quantize_decay = False,
    torch_seed = 69,
    numpy_seed = 24,
)

train(CONFIG)
"""

# Context-matched negatives and a loss that scores a sample the way the deployment
# rule does. Needs two things built first:
#
#   python scripts/process_context_negatives.py
#   python scripts/process_context_negatives.py \
#       --append-to data/dataset_split_negatives.h5 \
#       --out-split data/dataset_split_context.h5
#   python scripts/process_species_weights.py --fp-exponent 2 \
#       --false-positives data/false_positives_synnetqatv3_from_checkpoint_2000_epoch_1500_validation.npz \
#       --boost "Large Brown Cicada=6" "Black Giant Cicada=3"
#
# Warm started from the deployed network rather than from scratch: v8 is the same
# architecture as v3, so the kingfisher sensitivity already in that checkpoint is
# kept instead of being relearned. Redo QAT from whatever this produces.
"""
CONFIG = TrainingConfig(
    run_name        = 'synnetqatv9_context_ranking',
    net_fn          = birdcalledge.nets.synnetqatv8,
    dataset_path    = 'dataset_split_context.h5',
    checkpoint_path = 'synnetqatv3_from_checkpoint_2000_epoch_1500.pt',
    batch_size      = 1024,
    optimizer       = 'AdamW',
    weight_decay    = 1e-6,
    lr              = 1e-4,
    qat_enabled     = False,
    grad_clip       = 1.0,
    checkpoint_every= 250,
    lr_scheduler    = 'cosine',

    loss            = 'ranking',
    score_threshold = 1.0,   # THRESHOLDS in deploy_accelerated_mode_validation.py
    margin          = 0.3,
    pos_window      = 0.5,   # the call has to be detected within 0.5 s of its onset
    pos_pool_k      = 10,
    mse_weight      = 0.1,   # anchors the readout scale for QAT

    negative_mix    = {'noise': 0.2, 'context': 0.3, 'species': 0.5},
    species_weights = 'species_weights.json',
)
"""

# v9 worked, and then unworked itself. Epoch 250 eliminated the Large Brown
# Cicada (31.3% of windows down to 0.0% through XyloSim) and cut the mean false
# positive rate across 69 species from 6.2% to 1.7%; on continuous field audio
# it fired 231 times against the deployed network's 1088, with 81% of its
# events near a kingfisher against 24%. But it peaked there. By epoch 2000 the
# last hidden layer had gone from 0.10 to 1.94 spikes/timestep and deployed
# balanced accuracy had fallen from 0.920 to 0.734, with float accuracy falling
# too. The hinges have no upper bound, so raising the network's gain is always
# an available way to satisfy a stubborn pair, and nothing was pushing back.
#
# Same start and same settings as v9 so the trajectories can be read against
# each other epoch for epoch. What is different: the activity terms push back
# on the gain, and a held-out split is scored every 50 epochs so the next time
# a run gets worse it says so. Shorter too -- v9 had learned everything useful
# it was going to by epoch 250.
#
# Redo QAT from whatever this produces.
CONFIG = TrainingConfig(
    run_name        = 'synnetqatv10_context_ranking_rate',
    net_fn          = birdcalledge.nets.synnetqatv8,
    dataset_path    = 'dataset_split_context.h5',
    checkpoint_path = 'synnetqatv3_from_checkpoint_2000_epoch_1500.pt',
    batch_size      = 1024,
    optimizer       = 'AdamW',
    weight_decay    = 1e-6,
    lr              = 1e-4,
    qat_enabled     = False,
    grad_clip       = 1.0,
    n_epochs        = 751,
    checkpoint_every= 125,
    lr_scheduler    = 'cosine',
    scheduler_t_max = 750,

    loss            = 'ranking',
    score_threshold = 1.0,   # THRESHOLDS in deploy_accelerated_mode_validation.py
    margin          = 0.3,
    pos_window      = 0.5,   # the call has to be detected within 0.5 s of its onset
    pos_pool_k      = 10,
    mse_weight      = 0.1,   # anchors the readout scale for QAT

    negative_mix    = {'noise': 0.2, 'context': 0.3, 'species': 0.5},
    species_weights = 'species_weights.json',

    # Both weights put their term at roughly a fifth of the detection loss at
    # the point v9 was still healthy, measured on one batch of that checkpoint.
    rate_weight     = 0.005,
    tail_weight     = 0.03,
    tail_k          = 4,

    validate_every  = 50,
)

train(CONFIG)