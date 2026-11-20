# -*- coding: utf-8 -*-
"""
Decisive test: run the NEW replicate checkpoint through XyloSim at exactly the
deployment settings (threshold_out=1.0, global_quantize). The only difference
from the 52% hardware run is XyloSim vs XyloSamna.

  - XyloSim also fires-for-everything  -> quantized config / checkpoint problem
  - XyloSim discriminates (~90%)        -> pure hardware-path problem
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

checkpoint = Path('synnetqatv2_replicate_from_checkpoint_2000_epoch_2000.pt')
test_net = birdcalledge.nets.synnetqatv2
t_stop = 2.504
threshold_out = 1.0

y_true, species = birdcalledge.datastructure.load_test_labels(dataset_path)

dst = tables.open_file(dataset_path, mode="r")
test = dst.root.test

net = test_net(output='spikes', threshold_out=threshold_out)
curr_ckpt = torch.load(ckpt_dir / checkpoint, map_location="cpu")

all_rasters = birdcalledge.training.build_all_rasters_new(test, t_stop, net.dt, net.size_in)
all_rasters = np.array(all_rasters)

net.load_state_dict(curr_ckpt["model_state"])

spec = mapper(net.as_graph(), weight_dtype='float', threshold_dtype='float', dash_dtype='float')
spec.update(q.global_quantize(**spec))
quantized_net = XyloSim.from_specification(**spec)

eval_start_idx = int(1.0 / net.dt)
outputs = []
for idx, raster in enumerate(all_rasters):
    quantized_net.reset_state()
    out, _, _ = quantized_net(raster, record=False)
    outputs.append(out)
    if idx % 50 == 0:
        print(f"  sample {idx}/{len(all_rasters)}")
outputs = np.array(outputs)                       # (n_samples, n_timesteps, n_channels)

sl = outputs[:, eval_start_idx:, 0]
y_pred = np.any(sl > 0, axis=1)
rates = birdcalledge.evaluation.confusion_rates(y_true, y_pred)

print(f"\nXyloSim, NEW checkpoint, threshold_out={threshold_out}")
print(f"  TPR={rates['tpr']:.3f}  TNR={rates['tnr']:.3f}  balanced_acc={rates['balanced_accuracy']:.3f}")
print(f"  fired fraction overall: {y_pred.mean():.3f}")
print(f"  mean spikes/sample: {sl.sum(axis=1).mean():.1f}  (max per-bin value: {sl.max()})")
