# -*- coding: utf-8 -*-
"""
Localize WHERE the new checkpoint's quantized network diverges from the old one.
Runs both through the identical mapper->global_quantize->XyloSim pipeline and
records per-layer spike activity on the first N test samples.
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
N = 30  # samples to inspect

cases = [
    ("OLD_GOOD", "synnetqatv2_from_checkpoint_2000_epoch_2000.pt"),
    ("NEW_REPLICATE", "synnetqatv2_replicate_from_checkpoint_2000_epoch_2000.pt"),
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
    print(f"\n=== {label}: {fname} ===")
    net = test_net(output='spikes', threshold_out=threshold_out)
    ckpt = torch.load(ckpt_dir / fname, map_location="cpu")
    net.load_state_dict(ckpt["model_state"])

    spec = mapper(net.as_graph(), weight_dtype='float', threshold_dtype='float', dash_dtype='float')
    spec.update(q.global_quantize(**spec))

    # report a few spec statistics that a summary-only compare would miss
    w_in_q = np.asarray(spec['weights_in'])
    w_rec_q = np.asarray(spec['weights_rec'])
    w_out_q = np.asarray(spec['weights_out'])
    def stats(name, w):
        nz = w[w != 0]
        print(f"  {name}: nonzero={np.count_nonzero(w)}/{w.size}  "
              f"|max|={np.abs(w).max()}  "
              f"n_at_+-127={np.sum(np.abs(w) == 127)}  "
              f"mean|nz|={np.abs(nz).mean():.2f}" if nz.size else f"  {name}: all zero")
    stats("w_in_q ", w_in_q)
    stats("w_rec_q", w_rec_q)
    stats("w_out_q", w_out_q)

    quantized_net = XyloSim.from_specification(**spec)

    out_spikes = []
    hidden_spike_totals = []
    rec_keys_printed = False
    for idx in range(N):
        quantized_net.reset_state()
        out, _, rec = quantized_net(all_rasters[idx], record=True)
        if not rec_keys_printed:
            print(f"  record keys: {list(rec.keys())}")
            rec_keys_printed = True
        out_spikes.append(np.asarray(out)[eval_start_idx:, 0].sum())
        # hidden spikes: look for a 'Spikes' style key
        hid = None
        for k in rec:
            if 'spik' in k.lower() and 'out' not in k.lower():
                hid = np.asarray(rec[k])
                break
        hidden_spike_totals.append(hid.sum() if hid is not None else np.nan)

    out_spikes = np.array(out_spikes)
    hidden_spike_totals = np.array(hidden_spike_totals)
    yt = y_true[:N]
    print(f"  output spikes/sample: pos mean={out_spikes[yt==1].mean():.1f}  "
          f"neg mean={out_spikes[yt==0].mean():.1f}")
    print(f"  hidden spikes/sample (all hidden): mean={np.nanmean(hidden_spike_totals):.0f}")
    fired = out_spikes > 0
    print(f"  fired fraction (first {N}): pos={fired[yt==1].mean():.2f}  neg={fired[yt==0].mean():.2f}")
