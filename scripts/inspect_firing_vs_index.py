# -*- coding: utf-8 -*-
"""
Diagnostic: does the readout's firing depend on sample processing ORDER?
If hardware state is not reset between samples, charge accumulates and later
samples fire regardless of class. We test that here.
"""

import numpy as np
from pathlib import Path
import birdcalledge

results_dir = Path(__file__).parent.parent / 'data'
dataset_path = results_dir / 'dataset_split.h5'
input_file = results_dir / 'accelerate_time_deployment_synnetqatv2_replicate_from_checkpoint_2000_epoch_2000.npz'

dt = 0.001
eval_start_idx = int(1.0 / dt)

y_true, species = birdcalledge.datastructure.load_test_labels(dataset_path)

data = np.load(input_file, allow_pickle=True)
output = np.asarray(data['output'])
sl = output[0][:, eval_start_idx:, 0]           # (n_samples, n_timesteps)
fired = np.any(sl > 0, axis=1).astype(int)       # per-sample prediction, in processing order

# Silent negatives: where are they in the sequence?
silent_neg_idx = np.where((y_true == 0) & (fired == 0))[0]
print(f"Indices of the {len(silent_neg_idx)} silent (correct) negatives:")
print(silent_neg_idx)

# Firing fraction in successive blocks of the processing order
n = len(fired)
n_blocks = 10
block = n // n_blocks
print(f"\nFiring fraction by processing-order block (block size ~{block}):")
for b in range(n_blocks):
    lo, hi = b * block, (b + 1) * block if b < n_blocks - 1 else n
    frac_fire = fired[lo:hi].mean()
    frac_pos = (y_true[lo:hi] == 1).mean()
    print(f"  samples {lo:4d}-{hi:4d}: fired={frac_fire:.2f}  (true-positive fraction={frac_pos:.2f})")

# Also: total spike COUNT per sample vs index (saturation should raise counts)
total_spikes = sl.sum(axis=1)
print(f"\nMean total spikes/sample, first 50 vs last 50: "
      f"{total_spikes[:50].mean():.1f} vs {total_spikes[-50:].mean():.1f}")
