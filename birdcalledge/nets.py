# -*- coding: utf-8 -*-
"""
Created on Wed Apr 29 11:05:40 2026

@author: Daniel
"""

import sys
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


# The bake-off: three shapes, everything else held equal.
#
# Measured against the Xylo Audio 3 real-time budget at dt=5ms (50 MHz main
# clock, 250000 cycles per timestep raw, 208333 keeping Rockpool's 20% margin),
# the shape in v3/v8 needs 214841 cycles -- 103% of the margin budget. It
# deploys only because the network fires sparsely; worst case it does not fit.
# Cost is about 7 cycles per hidden-to-hidden synapse plus 22 per neuron, so it
# tracks the sum of products of adjacent layer sizes, and the 128x96 connection
# alone is 12288 of the 30720 synapses.
#
# All three use threshold 1.0 with learning_window scaled to match: the spike
# function is invariant to scaling weights and threshold together, so the
# threshold only ever acted through window/threshold. 2.0 here is the wider
# surrogate from v11, applied equally to all three so the comparison is clean.

def _bakeoff(sizes, taus, output, threshold_out, learning_window):
    if output == 'vmem': threshold_out = None
    return SynNetQAT(
    n_channels = 16,
    n_classes = 1,
    size_hidden_layers = sizes,
    time_constants_per_layer = taus,
    output=output,
    threshold_out=threshold_out,
    threshold=1.0,
    tau_syn_base=1e-2,
    tau_syn_out=1e-2,
    tau_mem=1e-2,
    dt=5e-3,
    neuron_kwargs={'learning_window': learning_window},
    )


def synnetqatv12_wide4(output, threshold_out=1.0, learning_window=2.0):
    """Four layers, wide where the input arrives. 20480 synapses, 70% of budget.

    Drops the 128x96 connection entirely and spends the saving on a wider first
    hidden layer than v8 has (192 against 128), which is cheap because input
    weights cost 3.5 cycles per channel pair over only 16 channels. Two thirds
    of v8's BPTT depth, which matters because the drift that kills the long-tau
    neurons compounds layer by layer.

    The ladder lands better too: layer 0 gets 7 and 17 ms, the band where the
    Brown Cicada separates best (d' 1.05 at 10 ms against 0.38 at 1280 ms), and
    only the last layer carries dash 1-8, so no middle layer sits on time
    constants it cannot keep alive -- which is layer 4's failure mode in v8.
    """
    return _bakeoff([192, 64, 64, 64], [2, 4, 6, 8], output, threshold_out,
                    learning_window)


def synnetqatv12_taper6(output, threshold_out=1.0, learning_window=2.0):
    """Six layers tapering from 160. 23552 synapses, 84% of budget.

    The conservative option: keeps v8's depth and most of its neurons (432
    against 480) while fitting the real-time margin, by tapering rather than
    holding 64 wide for four layers. Layer 4 stops at dash 6 (317 ms, the peak
    of the non-target d' curve); layer 5 keeps dash 1-8 because ablation shows
    the readout depends on its dash-8 group -- cutting it alone drops v8 to
    chance.
    """
    return _bakeoff([160, 80, 48, 48, 48, 48], [2, 2, 4, 4, 6, 8], output,
                    threshold_out, learning_window)


def synnetqatv12_control(output, threshold_out=1.0, learning_window=2.0):
    """v8's shape, as the control. 30720 synapses, 103% of budget.

    Does not fit the real-time margin, so it is not a candidate -- it is here to
    say whether the other changes in this bake-off (from scratch, zero-sum init,
    threshold 1.0) hold up on a shape whose behaviour is already known.
    """
    return _bakeoff([128, 96, 64, 64, 64, 64], [2, 2, 4, 4, 8, 8], output,
                    threshold_out, learning_window)


def load_trained(path, output='vmem', threshold_out=None, net_fn=None,
                 epoch=None, map_location='cpu'):
    """A trained network, restored in the state training left it in.

    Quantization-aware training is held in three plain attributes --
    qat_enabled, qat_quantize_decay and qat_alpha -- rather than in parameters
    or buffers, so none of them is in the state dict. A network rebuilt from a
    constructor and loaded with load_state_dict therefore comes back with QAT
    switched off, evaluating the floating-point weights instead of the int8
    grid the weights were trained onto. It runs, it produces plausible
    numbers, and the numbers are wrong: on the tune fold v14 reads TPR 0.992
    TNR 0.239 that way against its true TPR 0.933 TNR 0.805.

    Everything needed to avoid that is already in the checkpoint, so this
    reads it back: the network shape from config['net_fn'], the readout
    threshold from config['score_threshold'], and the QAT state that the saved
    epoch corresponds to. Prefer this over building a net by hand.

    Pass net_fn, threshold_out or epoch to override what the checkpoint says,
    which is only wanted for deliberately evaluating a checkpoint off its own
    settings -- a float/QAT comparison, say.
    """
    import torch

    ck = torch.load(path, map_location=map_location)
    cfg = ck.get('config') or {}
    if not isinstance(cfg, dict):
        cfg = vars(cfg)

    name = net_fn or cfg.get('net_fn')
    if name is None:
        raise ValueError(f"{path} records no net_fn; pass net_fn explicitly")
    builder = getattr(sys.modules[__name__], name) if isinstance(name, str) else name

    thr = threshold_out if threshold_out is not None else cfg.get('score_threshold', 1.0)
    net = builder(output=output, threshold_out=thr)
    net.load_state_dict(ck['model_state'])

    net.qat_enabled = bool(cfg.get('qat_enabled', False))
    net.qat_quantize_decay = bool(cfg.get('qat_quantize_decay', False))
    warmup = cfg.get('qat_warmup', 0) or 0
    at = ck.get('epoch', 0) if epoch is None else epoch
    net.qat_alpha = (1.0 if not warmup else min(1.0, at / warmup)) if net.qat_enabled else 0.0
    net.eval()

    return net
