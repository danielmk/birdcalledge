# -*- coding: utf-8 -*-
"""
Evaluate the isolation-experiment checkpoint through XyloSim at the deployment
settings (threshold_out=1.0, global_quantize), same pipeline as the old good
checkpoint's 93% run. Also compares against the old-good and broken-new
checkpoints so all three appear side by side.
"""

import numpy as np
import tables
import torch
from pathlib import Path

from rockpool.devices.xylo.syns65302 import mapper
import rockpool.transform.quantize_methods as q
from rockpool.devices.xylo.syns65302 import XyloSim

import birdcalledge

results_dir = Path(__file__).parent.parent / 'data'
ckpt_dir = results_dir / "checkpoints"
dataset_path = results_dir / 'dataset_split.h5'

test_net = birdcalledge.nets.synnetqatv2
t_stop = 2.504
threshold_out = 1.0

cases = [
    ("OLD_GOOD",   "synnetqatv2_from_checkpoint_2000_epoch_2000.pt"),
    ("NEW_BROKEN", "synnetqatv2_replicate_from_checkpoint_2000_epoch_2000.pt"),
    ("ISOLATION",  "synnetqatv2_isolation_from_original_pretraining_epoch_2000.pt"),
    ("SCHEDULER",  "synnetqatv2_scheduler_from_original_pretraining_epoch_2000.pt"),
]

y_true, species = birdcalledge.datastructure.load_test_labels(dataset_path)

dst = tables.open_file(dataset_path, mode="r")
test = dst.root.test

net0 = test_net(output='spikes', threshold_out=threshold_out)
all_rasters = np.array(
    birdcalledge.training.build_all_rasters_new(test, t_stop, net0.dt, net0.size_in)
)
eval_start_idx = int(1.0 / net0.dt)

for label, fname in cases:
    path = ckpt_dir / fname
    if not path.exists():
        print(f"\n=== {label}: {fname} ===  (not found, skipping)")
        continue

    print(f"\n=== {label}: {fname} ===")
    net = test_net(output='spikes', threshold_out=threshold_out)
    net.load_state_dict(torch.load(path, map_location="cpu")["model_state"])

    spec = mapper(net.as_graph(), weight_dtype='float', threshold_dtype='float', dash_dtype='float')
    spec.update(q.global_quantize(**spec))
    quantized_net = XyloSim.from_specification(**spec)

    outputs = []
    for idx, raster in enumerate(all_rasters):
        quantized_net.reset_state()
        out, _, _ = quantized_net(raster, record=False)
        outputs.append(out)
    outputs = np.array(outputs)

    sl = outputs[:, eval_start_idx:, 0]
    y_pred = np.any(sl > 0, axis=1)
    rates = birdcalledge.evaluation.confusion_rates(y_true, y_pred)
    print(f"  balanced_acc={rates['balanced_accuracy']:.3f}  "
          f"TPR={rates['tpr']:.3f}  TNR={rates['tnr']:.3f}  "
          f"fired_fraction={y_pred.mean():.3f}  "
          f"spikes/sample={sl.sum(axis=1).mean():.1f}")
