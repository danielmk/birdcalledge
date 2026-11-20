# -*- coding: utf-8 -*-
"""
Sweep every saved epoch of a training run through XyloSim at deployment
settings (threshold_out=1.0, global_quantize) and report balanced accuracy.

Tells us whether quantization robustness fluctuates DURING training -- i.e.
whether an earlier epoch is robust even if the final (epoch 2000) is not.

Set RUN_PREFIX to the run you want to sweep.
"""

import re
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

RUN_PREFIX = 'synnetqatv2_isolation_from_original_pretraining'   # <-- change to sweep another run
test_net = birdcalledge.nets.synnetqatv2
t_stop = 2.504
threshold_out = 1.0

y_true, species = birdcalledge.datastructure.load_test_labels(dataset_path)

dst = tables.open_file(dataset_path, mode="r")
test = dst.root.test

net0 = test_net(output='spikes', threshold_out=threshold_out)
all_rasters = np.array(
    birdcalledge.training.build_all_rasters_new(test, t_stop, net0.dt, net0.size_in)
)
eval_start_idx = int(1.0 / net0.dt)

# collect checkpoints for this run, sorted by epoch
paths = []
for p in ckpt_dir.glob(f'{RUN_PREFIX}_epoch_*.pt'):
    m = re.search(r'_epoch_(\d+)\.pt$', p.name)
    if m:
        paths.append((int(m.group(1)), p))
paths.sort()

if not paths:
    raise SystemExit(f"No checkpoints found for prefix '{RUN_PREFIX}' in {ckpt_dir}")

print(f"Sweeping {len(paths)} checkpoints for '{RUN_PREFIX}'\n")
for epoch, path in paths:
    net = test_net(output='spikes', threshold_out=threshold_out)
    net.load_state_dict(torch.load(path, map_location="cpu")["model_state"])

    spec = mapper(net.as_graph(), weight_dtype='float', threshold_dtype='float', dash_dtype='float')
    spec.update(q.global_quantize(**spec))
    quantized_net = XyloSim.from_specification(**spec)

    outputs = []
    for raster in all_rasters:
        quantized_net.reset_state()
        out, _, _ = quantized_net(raster, record=False)
        outputs.append(out)
    outputs = np.array(outputs)

    sl = outputs[:, eval_start_idx:, 0]
    y_pred = np.any(sl > 0, axis=1)
    rates = birdcalledge.evaluation.confusion_rates(y_true, y_pred)
    print(f"  epoch {epoch:4d}: balanced_acc={rates['balanced_accuracy']:.3f}  "
          f"TPR={rates['tpr']:.3f}  TNR={rates['tnr']:.3f}  "
          f"fired={y_pred.mean():.3f}  spikes/sample={sl.sum(axis=1).mean():.1f}")
