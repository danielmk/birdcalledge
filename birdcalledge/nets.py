# -*- coding: utf-8 -*-
"""
Created on Wed Apr 29 11:05:40 2026

@author: Daniel
"""

import sys
import warnings

import numpy as np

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


def synnetqatv16_in128(output, threshold_out=1.0, learning_window=2.0):
    """v12_wide4 with the first layer cut to the 128 neurons the chip can feed.

    XyloAudio 3 has input weights for only 128 hidden neurons (16 x 128,
    XYLO_A3['input_expansion']); wide4's 192 does not fit, and rockpool maps it
    anyway, warning and dropping the inputs to neurons 128-191. Everything else
    is wide4's -- depth, time constants, everything downstream -- so v16 against
    v15 isolates the 64 first-layer neurons. 16384 hidden synapses.
    """
    return _bakeoff([128, 64, 64, 64], [2, 4, 6, 8], output, threshold_out,
                    learning_window)


# --------------------------------------------------------------------------
# what fits on the chip
# --------------------------------------------------------------------------

#: XyloAudio 3 (SYNS65302) SNN core limits. Sources: the dev kit manual
#: (Oct 2024) section 1.1/2.2, and the RAM map in rockpool's syns65302/ram.py,
#: whose bank sizes give the same numbers (IWTRAM 2048 = 16 x 128,
#: HWTRAM 31744 = 992 x 32, OWTRAM 4096 = 128 x 32). Xylo Audio 2 differs --
#: its input layer may fan out to any hidden neuron -- so its tutorials and
#: architectures do not carry over.
XYLO_A3 = {
    'input_channels': 16,
    'input_expansion': 128,     # hidden neurons that can receive input weights
    'hidden': 992,
    'hidden_synapses': 31744,   # weight RAM for hidden -> hidden (mean fan-in 32)
    'output_expansion': 128,    # hidden neurons the readout can read from (the last ids)
    'outputs': 32,
    'fan_out': 1024,            # per hidden neuron
}


def xylo_a3_violations(net):
    """What in a SynNet-shaped network does not fit XyloAudio 3; empty if it fits.

    Reads the layer sizes off the network's linear layers. Hidden synapses are
    counted dense, the worst case: a weight that quantizes to zero frees its
    slot, but training does not promise any will.
    """
    linears = [m for name, m in net.seq.named_children() if name.endswith('_linear')]
    shapes = [tuple(m.shape) for m in linears]
    n_in, first = shapes[0]
    last, n_out = shapes[-1]
    hidden = sum(s[1] for s in shapes[:-1])
    synapses = sum(a * b for a, b in shapes[1:-1])
    lim = XYLO_A3
    out = []
    if n_in > lim['input_channels']:
        out.append(f"{n_in} input channels, the chip has {lim['input_channels']}")
    if first > lim['input_expansion']:
        out.append(f"first hidden layer {first} wide, but input weights reach only "
                   f"{lim['input_expansion']} neurons")
    if last > lim['output_expansion']:
        out.append(f"readout from {last} neurons, the chip reads from at most "
                   f"{lim['output_expansion']}")
    if hidden > lim['hidden']:
        out.append(f"{hidden} hidden neurons, the chip has {lim['hidden']}")
    if synapses > lim['hidden_synapses']:
        out.append(f"{synapses} hidden synapses, the chip holds {lim['hidden_synapses']}")
    if n_out > lim['outputs']:
        out.append(f"{n_out} outputs, the chip has {lim['outputs']}")
    for a, b in shapes[1:-1]:
        if b > lim['fan_out']:
            out.append(f"a layer of {b} exceeds the fan-out of {lim['fan_out']}")

    return out


def check_xylo_a3(net):
    """Raise if the network cannot run on XyloAudio 3."""
    problems = xylo_a3_violations(net)
    if problems:
        raise ValueError("does not fit XyloAudio 3: " + "; ".join(problems))


# --------------------------------------------------------------------------
# restoring trained networks, and proving they came back the same
# --------------------------------------------------------------------------

#: The keys the QAT state occupies in a state dict. Checkpoints written before
#: the state became buffers lack them, and are the only thing allowed to.
QAT_KEYS = ('_qat_alpha', '_qat_enabled', '_qat_quantize_decay')

#: How a fingerprint is taken. Stored beside each fingerprint, so changing this
#: never invalidates an old one -- it is just measured the old way.
#:
#: The probe is Poisson spike counts at the audio front end's own intensity,
#: about 1.3 events per channel per bin. A sparse binary raster never drives a
#: trained network past its first layer, and an untrained one does not carry
#: even this probe as far as the readout -- six epochs in, activity has died
#: out by the third hidden layer. That is why every layer is recorded rather
#: than the readout alone: a readout-only fingerprint of an early checkpoint is
#: all zeros, matches any network, and verifies nothing.
FINGERPRINT_SPEC = {'version': 2, 'seed': 0, 'batch': 4, 'n_steps': 200,
                    'rate': 1.3}

#: A layer agrees if no more than this fraction of its summary values differ
#: by more than FINGERPRINT_ATOL. Not exact equality: a spiking network is
#: discontinuous, so a rounding difference between two CPUs can flip one spike
#: near threshold and move what follows. Summarising over neurons damps that,
#: and every real mismatch seen so far -- QAT switched off, another epoch's
#: weights -- moves most of a layer. Judged per layer, so that a change
#: confined to the first layers is not diluted by silent deeper ones.
FINGERPRINT_ATOL = 1e-3
FINGERPRINT_MAX_FRACTION = 0.05

#: A layer whose mean absolute potential stays below this carries no
#: information about the network, and is reported as such.
FINGERPRINT_SILENT = 1e-4


def builder_of(name):
    """The constructor a checkpoint names, from this module."""
    if callable(name):
        return name
    fn = getattr(sys.modules[__name__], name, None)
    if fn is None:
        raise ValueError(f"birdcalledge.nets has no network called {name!r}")

    return fn


def probe(net, spec=None):
    """Every layer's membrane potential for a fixed input, from rest.

    Returns (layer names, array of shape (layers, 2, batch, steps)), holding
    per time step the mean and the mean absolute potential across each layer's
    neurons. Two summaries because a signed mean can cancel to nothing while
    the layer is busy. Taken through record=True, which gives the same values
    whether the network was built for 'vmem' or 'spikes' output and in train
    or eval mode alike, so one fingerprint covers every way a checkpoint gets
    loaded. The network is left at rest afterwards, in the mode it arrived in.
    """
    import torch

    spec = dict(FINGERPRINT_SPEC if spec is None else spec)
    g = torch.Generator().manual_seed(int(spec['seed']))
    x = torch.poisson(torch.full((int(spec['batch']), int(spec['n_steps']),
                                  net.size_in), float(spec['rate'])), generator=g)

    was_training = net.training
    net.eval()
    net.reset_state()
    with torch.no_grad():
        _, _, rec = net(x, record=True)
    net.reset_state()
    net.train(was_training)

    names, rows = [], []
    for name, layer in rec.items():
        if isinstance(layer, dict) and 'vmem' in layer:
            v = layer['vmem'].detach().cpu().float()
            names.append(name)
            rows.append(torch.stack([v.mean(dim=-1), v.abs().mean(dim=-1)]))

    return names, torch.stack(rows).numpy().astype(np.float32)


def fingerprint(net_fn, state_dict, spec=None):
    """A fingerprint of saved weights, taken on a fresh network built from them.

    Deliberately not taken on the network being trained. A checkpoint is
    written mid-step, after the forward pass and before backward(), when that
    network carries forward hooks and its state tensors are still part of the
    autograd graph. Rebuilding from the detached state dict sidesteps both, and
    is exactly what loading does, so save and load measure the same thing.

    Building that network initialises its weights from the global random
    state before they are overwritten, which would make a training run's
    trajectory depend on how often it checkpoints. Every generator it could
    touch is saved and put back.

    The trace is stored as a tensor and everything else as plain Python,
    because a numpy array in a checkpoint makes torch.load refuse the whole
    file under its default weights_only=True.
    """
    import random

    import torch

    spec = dict(FINGERPRINT_SPEC if spec is None else spec)
    py_state, np_state = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count()))
    try:
        with torch.random.fork_rng(devices=devices):
            net = builder_of(net_fn)(output='vmem')
            net.load_state_dict({k: v.detach().cpu() for k, v in state_dict.items()})
            names, trace = probe(net, spec)
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)

    live = [n for n, t in zip(names, trace) if float(t[1].mean()) > FINGERPRINT_SILENT]

    return {'spec': spec, 'output': 'vmem', 'readout': net.label_last_LIF,
            'layers': list(names), 'live_layers': live,
            'trace': torch.from_numpy(trace)}


def compare_fingerprint(stored, names, trace, ignore=()):
    """(agrees, worst layer's fraction of values off, that layer, largest difference).

    Layers named in ignore are left out of the judgement.
    """
    if list(stored['layers']) != list(names):
        return False, 1.0, 'layer structure', float('inf')

    ref = stored['trace']
    ref = (ref.numpy() if hasattr(ref, 'numpy') else np.asarray(ref)).astype(np.float32)
    if ref.shape != trace.shape:
        return False, 1.0, 'shape', float('inf')

    diff = np.abs(ref - trace)
    per_layer = (diff > FINGERPRINT_ATOL).reshape(len(names), -1).mean(axis=1)
    per_layer[[i for i, n in enumerate(names) if n in ignore]] = 0.0
    worst = int(np.argmax(per_layer))

    return (bool(per_layer[worst] <= FINGERPRINT_MAX_FRACTION),
            float(per_layer[worst]), names[worst], float(diff.max()))


class FingerprintMismatch(RuntimeError):
    """A checkpoint loaded, but the network does not behave as it did when saved."""


def load_trained(path, output='vmem', threshold_out=None, net_fn=None,
                 epoch=None, verify=True, map_location='cpu'):
    """A trained network, restored and checked against how it behaved when saved.

    Building a network from its constructor and calling load_state_dict used to
    bring it back with quantization-aware training switched off. The QAT state
    lived in plain attributes outside the state dict, so the net evaluated its
    floating-point weights instead of the int8 grid they were trained onto,
    and did so without complaint: v14 on the tune fold read TPR 0.992 TNR 0.239
    that way, against its true TPR 0.933 TNR 0.805. The state is now in
    buffers in the rockpool fork, so new checkpoints restore it on their own;
    checkpoints written before that still need it supplied, and get it here
    from the training config they were saved with.

    The network is built exactly as training built it -- the constructor named
    in config['net_fn'] with its default threshold -- and, where the
    checkpoint carries a fingerprint, the returned network is probed and must
    reproduce it. That catches the whole class of quiet restoration errors,
    not only this one: QAT off or at the wrong alpha, the wrong epoch's
    weights, a change to the neuron model or time step in the fork. A mismatch
    raises FingerprintMismatch rather than warning, because a warning is what
    gets scrolled past.

    output may be 'vmem' or 'spikes'. They differ only in the readout neuron:
    for 'vmem' rockpool pins its threshold to 2**15 - 1, so it integrates and
    never resets, while 'spikes' uses threshold_out and can. The fingerprint
    is taken in 'vmem' mode, so a 'spikes' network is checked on its hidden
    layers, which are identical either way, and its readout is left out rather
    than failed for a difference that is intended. threshold_out therefore
    means nothing for 'vmem'.

    threshold_out sets the readout threshold for a 'spikes' network -- a
    detection-threshold sweep, say -- and the hidden layers are still verified
    with it. net_fn naming a different network, or epoch, evaluates a
    checkpoint off its own settings on purpose, and verification is skipped
    then since the network is meant to differ. verify=False skips it too.
    """
    import torch

    ck = torch.load(path, map_location=map_location)
    cfg = ck.get('config') or {}
    if not isinstance(cfg, dict):
        cfg = vars(cfg)

    name = net_fn or cfg.get('net_fn')
    if name is None:
        raise ValueError(f"{path} records no net_fn; pass net_fn explicitly")
    builder = builder_of(name)

    # as training built it: cfg.net_fn(output='vmem'), default threshold.
    # score_threshold is the loss's decision threshold on the readout's
    # potential, not a neuron threshold, and is not passed here.
    net = builder(output=output) if threshold_out is None else \
        builder(output=output, threshold_out=threshold_out)

    # strict: anything that does not fit is an error. A checkpoint from before
    # the QAT buffers is not -- the fork fills those in and says it did.
    net.load_state_dict(ck['model_state'])
    legacy = not getattr(net, 'qat_state_restored', True)
    if legacy or epoch is not None:
        # a checkpoint from before the QAT state was persisted, or a
        # deliberate override: reconstruct it from the training config
        net.qat_enabled = bool(cfg.get('qat_enabled', False))
        net.qat_quantize_decay = bool(cfg.get('qat_quantize_decay', False))
        warmup = cfg.get('qat_warmup', 0) or 0
        at = ck.get('epoch', 0) if epoch is None else epoch
        net.qat_alpha = ((1.0 if not warmup else min(1.0, at / warmup))
                         if net.qat_enabled else 0.0)

    # A different network or epoch is meant to behave differently everywhere,
    # so there is nothing to check against. A different readout threshold or
    # output mode touches only the readout neuron, so the hidden layers are
    # still checked and only the readout is set aside.
    recorded = cfg.get('net_fn')
    other_net = net_fn is not None and getattr(builder, '__name__', name) != recorded
    overridden = other_net or epoch is not None
    stored = ck.get('fingerprint')
    if verify and not overridden:
        if stored is None:
            warnings.warn(
                f"{getattr(path, 'name', path)} carries no fingerprint, so this "
                f"restore is unverified. Checkpoints written from now on carry "
                f"one.", stacklevel=2)
        else:
            if not stored.get('live_layers'):
                warnings.warn(
                    f"{getattr(path, 'name', path)}: the probe did not drive any "
                    f"layer of this network when it was saved, so its fingerprint "
                    f"cannot tell it apart from another. Verification is "
                    f"nominal.", stacklevel=2)
            readout_differs = (output != stored.get('output', 'vmem')
                               or threshold_out is not None)
            ignore = (stored.get('readout', net.label_last_LIF),) if readout_differs else ()
            agrees, frac, layer, worst = compare_fingerprint(
                stored, *probe(net, stored['spec']), ignore=ignore)
            if not agrees:
                raise FingerprintMismatch(
                    f"{getattr(path, 'name', path)}: the restored network does not "
                    f"reproduce its fingerprint ({100 * frac:.1f}% of layer "
                    f"{layer!r} off by more than {FINGERPRINT_ATOL}, largest "
                    f"difference {worst:.3f}). Its behaviour has changed since it "
                    f"was saved -- check the QAT state, the readout threshold and "
                    f"the rockpool fork. Pass verify=False only if that change is "
                    f"intended.")

    net.eval()
    net.legacy_qat = legacy

    return net
