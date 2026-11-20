# -*- coding: utf-8 -*-
"""
Diagnostic: inspect the raw per-bin output values from the accelerated-time
hardware deployment, split by true label, to test whether the readout emits
more than one spike per bin (which would break the `== 1` prediction rule).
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
output = np.asarray(data['output'])   # (n_thresholds, n_samples, n_timesteps, n_channels)
print(f"output shape: {output.shape}, dtype={output.dtype}")

sl = output[0][:, eval_start_idx:, 0]  # (n_samples, n_timesteps) for threshold slice 0
print(f"eval-window channel-0 slice shape: {sl.shape}")
print(f"global unique values: {np.unique(sl)[:20]}")
print(f"global max per-bin value: {sl.max()}")

pos = sl[y_true == 1]
neg = sl[y_true == 0]

def summarize(name, arr):
    per_sample_max = arr.max(axis=1)
    print(f"\n[{name}]  n={arr.shape[0]}")
    print(f"  max per-bin value overall: {arr.max()}")
    print(f"  # samples with ANY bin >0 : {(per_sample_max > 0).sum()}")
    print(f"  # samples with ANY bin ==1: {np.any(arr == 1, axis=1).sum()}")
    print(f"  # samples with max bin >=2: {(per_sample_max >= 2).sum()}")

summarize("POSITIVE (Ruddy Kingfisher)", pos)
summarize("NEGATIVE (noise/other)", neg)

# Accuracy under the two rules
for rule_name, mask in [("== 1", sl == 1), ("> 0", sl > 0)]:
    y_pred = np.any(mask, axis=1)
    rates = birdcalledge.evaluation.confusion_rates(y_true, y_pred)
    print(f"\nRule '{rule_name}': TPR={rates['tpr']:.3f} TNR={rates['tnr']:.3f} "
          f"balanced_acc={rates['balanced_accuracy']:.3f}")
