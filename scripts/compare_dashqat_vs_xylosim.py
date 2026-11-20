# -*- coding: utf-8 -*-
"""
Validate the dash-aware QAT: on a FIXED checkpoint, does the torch fake-quant
forward with qat_quantize_decay=True reproduce XyloSim's true-quant behavior
better than the old fake-quant (decay off)?

For each checkpoint it prints balanced accuracy + fired-fraction under:
  (A) torch fake-quant, decay OFF  (the QAT you trained with)
  (B) torch fake-quant, decay ON   (the new dash-aware QAT)
  (C) XyloSim                       (ground-truth deployment)
plus per-sample prediction agreement of (A) and (B) with (C).

If (B) tracks (C) while (A) doesn't, the decay mismatch was the gap -- and
training WITH qat_quantize_decay=True should yield deploy-robust checkpoints.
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

# Checkpoints to inspect (edit as needed)
checkpoints = [
    "synnetqatv2_replicate_from_checkpoint_2000_epoch_2000.pt",   # XyloSim: fires-for-everything
    "synnetqatv2_isolation_from_original_pretraining_epoch_1500.pt",  # XyloSim: ~0.96 (robust)
]

y_true, species = birdcalledge.datastructure.load_test_labels(dataset_path)

dst = tables.open_file(dataset_path, mode="r")
test = dst.root.test

net0 = test_net(output='spikes', threshold_out=threshold_out)
all_rasters = np.array(
    birdcalledge.training.build_all_rasters_new(test, t_stop, net0.dt, net0.size_in)
)
eval_start_idx = int(1.0 / net0.dt)
rasters_t = torch.tensor(all_rasters, dtype=torch.float32)


def torch_fakequant_preds(state_dict, quantize_decay):
    net = test_net(output='spikes', threshold_out=threshold_out)
    net.load_state_dict(state_dict)
    net.qat_enabled = True
    net.qat_alpha = 1.0
    net.qat_quantize_decay = quantize_decay
    net.eval()
    with torch.no_grad():
        out, _, _ = net(rasters_t, record=False)          # (n_samples, n_steps, 1)
    sl = out[:, eval_start_idx:, 0].cpu().numpy()
    return np.any(sl > 0, axis=1), sl.sum(axis=1).mean()


def xylosim_preds(state_dict):
    net = test_net(output='spikes', threshold_out=threshold_out)
    net.load_state_dict(state_dict)
    spec = mapper(net.as_graph(), weight_dtype='float', threshold_dtype='float', dash_dtype='float')
    spec.update(q.global_quantize(**spec))
    qnet = XyloSim.from_specification(**spec)
    outs = []
    for raster in all_rasters:
        qnet.reset_state()
        o, _, _ = qnet(raster, record=False)
        outs.append(o)
    outs = np.array(outs)
    sl = outs[:, eval_start_idx:, 0]
    return np.any(sl > 0, axis=1), sl.sum(axis=1).mean()


def report(tag, y_pred, spikes):
    r = birdcalledge.evaluation.confusion_rates(y_true, y_pred)
    print(f"    {tag:28s} bal_acc={r['balanced_accuracy']:.3f}  "
          f"fired={y_pred.mean():.3f}  spikes/sample={spikes:.1f}")
    return y_pred


for fname in checkpoints:
    path = ckpt_dir / fname
    if not path.exists():
        print(f"\n=== {fname} ===  (not found, skipping)")
        continue
    print(f"\n=== {fname} ===")
    sd = torch.load(path, map_location="cpu")["model_state"]

    a_pred, a_sp = torch_fakequant_preds(sd, quantize_decay=False)
    b_pred, b_sp = torch_fakequant_preds(sd, quantize_decay=True)
    c_pred, c_sp = xylosim_preds(sd)

    report("(A) fake-quant decay OFF", a_pred, a_sp)
    report("(B) fake-quant decay ON",  b_pred, b_sp)
    report("(C) XyloSim (deploy)",     c_pred, c_sp)

    print(f"    per-sample agreement with XyloSim:  "
          f"A={np.mean(a_pred == c_pred):.3f}   B={np.mean(b_pred == c_pred):.3f}")
