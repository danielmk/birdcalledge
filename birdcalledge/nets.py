# -*- coding: utf-8 -*-
"""
Created on Wed Apr 29 11:05:40 2026

@author: Daniel
"""

from rockpool.nn.networks import SynNet, SynNetQAT

def synnetqatv2(output, threshold_out=1.0):
    """This is the basic net with QAT"""
    if output == 'vmem': threshold_out = None
    return SynNetQAT(
    n_channels = 16,
    n_classes = 1,
    size_hidden_layers = [128, 96, 64, 64, 64, 64],
    time_constants_per_layer = [2, 2, 4, 4, 8, 8],
    output=output,
    threshold_out=threshold_out,
    threshold=1.0,
    tau_syn_out=2e-3,
    tau_mem=2e-2,
    )

def synnetqatv3(output, threshold_out=1.0):
    """This is the basic net with QAT"""
    if output == 'vmem': threshold_out = None
    return SynNetQAT(
    n_channels = 16,
    n_classes = 1,
    size_hidden_layers = [128, 96, 64, 64, 64, 64],
    time_constants_per_layer = [2, 2, 4, 4, 8, 8],
    output=output,
    threshold_out=threshold_out,
    threshold=0.7,
    tau_syn_base=1e-2,
    tau_syn_out=1e-2,
    tau_mem=1e-2,
    dt=5e-3
    )

def synnetqatv4(output, threshold_out=1.0):
    """Same as v3 but with the same dt as v1"""
    if output == 'vmem': threshold_out = None
    return SynNetQAT(
    n_channels = 16,
    n_classes = 1,
    size_hidden_layers = [128, 96, 64, 64, 64, 64],
    time_constants_per_layer = [2, 2, 4, 4, 8, 8],
    output=output,
    threshold_out=threshold_out,
    threshold=0.7,
    tau_syn_base=1e-2,
    tau_syn_out=1e-2,
    tau_mem=1e-2,
    dt=1e-3
    )

def synnetqatv5(output, threshold_out=1.0):
    if output == 'vmem': threshold_out = None
    return SynNetQAT(
    n_channels = 16,
    n_classes = 1,
    size_hidden_layers = [64, 48, 32, 32, 32, 32],
    time_constants_per_layer = [2, 2, 4, 4, 8, 8],
    output=output,
    threshold_out=threshold_out,
    threshold=1.0,
    tau_syn_out=2e-3,
    tau_mem=2e-2,
    dt=1e-3
    )

def synnetqatv6(output, threshold_out=1.0):
    if output == 'vmem': threshold_out = None
    return SynNetQAT(
    n_channels = 16,
    n_classes = 1,
    size_hidden_layers = [128, 96, 64],
    time_constants_per_layer = [2, 4, 8],
    output=output,
    threshold_out=threshold_out,
    threshold=1.0,
    tau_syn_out=2e-3,
    tau_mem=2e-2,
    dt=1e-3
    )

def synnetqatv7(output, threshold_out=1.0):
    if output == 'vmem': threshold_out = None
    return SynNetQAT(
    n_channels = 16,
    n_classes = 1,
    size_hidden_layers = [96, 64, 64, 64, 64, 64],
    time_constants_per_layer = [2, 2, 4, 4, 8, 8],
    output=output,
    threshold_out=threshold_out,
    threshold=1.0,
    tau_syn_out=2e-3,
    tau_mem=2e-2,
    dt=1e-3
    )

def synnetqatv8(output, threshold_out=1.0):
    """This is the basic net with QAT"""
    if output == 'vmem': threshold_out = None
    return SynNetQAT(
    n_channels = 16,
    n_classes = 1,
    size_hidden_layers = [128, 96, 64, 64, 64, 64],
    time_constants_per_layer = [2, 2, 4, 4, 8, 8],
    output=output,
    threshold_out=threshold_out,
    threshold=0.7,
    tau_syn_base=1e-2,
    tau_syn_out=1e-2,
    tau_mem=1e-2,
    dt=5e-3
    )
def synnetqatv11(output, threshold_out=1.0, learning_window=2.0):
    """v8 with a wider surrogate gradient, and the threshold left alone.

    The spike function is exactly invariant to scaling weights and threshold
    together: the forward pass is ``floor(vmem / threshold)`` and the reset is
    subtractive, so ``(W, th) -> (cW, c*th)`` is the same network. Checked
    directly -- at ``c = 2`` (exact in binary) a v10 checkpoint produces
    bit-identical spikes in all six hidden layers; at c = 1/0.7 and c = 10 the
    only differences are 0.0001-0.07% of slots rounding across the floor
    boundary. So the threshold is a free parameter, and the 0.7 in v3/v8 was
    not doing what it looked like it was doing.

    What it does change is the gradient. ``PeriodicExponential.backward``
    weights by ``exp(-|vmem - threshold| / window) / threshold`` with
    ``learning_window`` fixed at 0.5 in absolute membrane units, so the
    surrogate's width *relative to threshold* is ``window / threshold``:
    0.71 at threshold 0.7, 0.50 at 1.0. Lowering the threshold to 0.7 widened
    the surrogate by 43%, and that -- not the firing threshold -- is why
    training ran at 0.7 and stalled at 1.0.

    Raising the window instead separates the two knobs. It matters most for
    the long synaptic time constants, which sit far below threshold and are
    starved of gradient: on v10 epoch 750, layer 4's dash-8 neurons receive a
    mean surrogate of 1.5e-2 against dash 1's 3.7e-1 at window 0.5, and
    9.1e-2 against 8.7e-1 at window 2.0 -- a 24x deficit narrowed to 10x.

    The threshold stays at 0.7 deliberately. These runs warm start from
    synnetqatv3_from_checkpoint_2000_epoch_1500.pt, whose weights mean what
    they mean at 0.7; moving to 1.0 would need every weight scaled by 1/0.7 to
    land at the same operating point, which would confound the one change
    being tested here.

    This will not revive the neurons that are already dead. Layer 4's dash-7
    and dash-8 neurons sit 14 to 20 thresholds below firing, where the
    surrogate is exp(-20) or smaller for any window worth using; those need
    the mean drive cancelled at initialisation, not a wider window.
    """
    if output == 'vmem': threshold_out = None
    return SynNetQAT(
    n_channels = 16,
    n_classes = 1,
    size_hidden_layers = [128, 96, 64, 64, 64, 64],
    time_constants_per_layer = [2, 2, 4, 4, 8, 8],
    output=output,
    threshold_out=threshold_out,
    threshold=0.7,
    tau_syn_base=1e-2,
    tau_syn_out=1e-2,
    tau_mem=1e-2,
    dt=5e-3,
    neuron_kwargs={'learning_window': learning_window},
    )
