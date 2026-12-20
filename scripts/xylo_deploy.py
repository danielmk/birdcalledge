"""
What the two Xylo deployment scripts share: turning a checkpoint into a
quantized XyloAudio 3 configuration, finding the dev kit, and writing results
so that an interrupted run loses nothing.

    xylo_accelerated.py   the annotated recordings through the chip's SNN core,
                          faster than real time, input from the software AFE
    xylo_realtime.py      the whole chip, microphone and AFE included, in real
                          time, with power

Units. The quantizer scales the readout weights and threshold by one factor,
so the chip's integer readout potential divided by that factor
(``Deployment.scale_out``) is the simulation's readout in the same units the
field evaluation thresholds at. That is what lets the chip's output go through
evaluate_annotated.py unchanged.

Why the network is mapped in 'spikes' mode. In 'vmem' mode rockpool pins the
readout threshold at 2**15 - 1, and global_quantize, finding a threshold over
its 16-bit range, shrinks the readout *and the recurrent* weights to fit it --
the network on the chip would not be the trained one. So the network is mapped
at the detection threshold, and where a readout without reset is wanted the
integer threshold is raised afterwards, in the configuration only.
"""

import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

import birdcalledge

data_dir = Path(__file__).parent.parent / 'data'
ckpt_dir = data_dir / 'checkpoints'
out_dir = data_dir / 'xylo'

# v18: v16's recipe trained in the chip's own arithmetic (qat_chip_dynamics),
# so the training network and XyloSim give the same readout at every step.
CHECKPOINT = 'synnetqatv18_stitch4_epoch_2500.pt'
# Its operating threshold, chosen as v16's 1.119 was: the held-out (tune fold)
# stream threshold with the best balanced accuracy at the checkpoint's step,
# from the run's history -- measured in the chip's arithmetic.
THRESHOLD = 1.126
NEVER = 2 ** 15 - 1          # a readout threshold the potential cannot reach


@dataclass
class Deployment:
    """A checkpoint quantized for XyloAudio 3."""
    checkpoint: str
    threshold: float          # detection threshold, in readout units
    net: object               # the torch network, 'spikes' readout at threshold
    spec: dict                # quantized specification, real threshold
    scale_out: float          # integer readout units per readout unit
    settle_steps: int         # silent steps for the state to decay to rest
    meta: dict = field(default_factory=dict)

    @property
    def dt(self):
        return self.net.dt

    def config(self, reset=True):
        """The samna configuration. reset=False raises the readout threshold out
        of reach, so the readout integrates without ever resetting -- the
        simulation's 'vmem' readout, and what the field evaluation scores."""
        import warnings
        from rockpool.devices.xylo.syns65302 import config_from_specification

        spec = dict(self.spec)
        if not reset:
            spec['threshold_out'] = np.full_like(np.asarray(spec['threshold_out']), NEVER)
        with warnings.catch_warnings():
            # rockpool truncates to the first/last 128 neurons with only a
            # warning; a network that loses connections is not the trained one
            warnings.filterwarnings('error', message='More than 128')
            config, ok, msg = config_from_specification(**spec)
        if not ok:
            raise ValueError(f"invalid XyloAudio 3 configuration: {msg}")

        return config


def deployment(checkpoint=CHECKPOINT, threshold=THRESHOLD, method='global_quantize'):
    """Map and quantize a checkpoint as it will run on the chip."""
    import rockpool.transform.quantize_methods as q
    from rockpool.devices.xylo.syns65302 import mapper

    net = birdcalledge.nets.load_trained(ckpt_dir / checkpoint, output='spikes',
                                         threshold_out=threshold)
    net.eval()
    birdcalledge.nets.check_xylo_a3(net)
    spec = mapper(net.as_graph(), weight_dtype='float', threshold_dtype='float',
                  dash_dtype='float')
    quant = getattr(q, method)(**spec)
    spec.update(quant)

    check_spec(spec)
    # The readout's integer units per readout unit: the factor the QAT network
    # put its readout weights on the int8 grid with, not the rounded threshold
    # (755 for v18 where the factor is 755.149). With it the chip's integer
    # readout divided by scale_out is the training network's readout exactly,
    # and the chip's integer threshold -- the smallest integer at or above
    # threshold * scale_out -- makes the same decision as the training network
    # at every step, since a readout of v integer units reaches threshold
    # exactly when v >= threshold * scale_out.
    lin = [m for k, m in net.seq.modules().items() if k.endswith('_linear')]
    scale_out = float(net.compute_output_scale(lin))
    w_out = lin[-1].weight.detach().numpy()
    if not np.array_equal(np.clip(np.round(w_out * scale_out), -127, 127),
                          np.asarray(spec['weights_out']).reshape(w_out.shape)):
        raise ValueError("the quantized readout weights are not on the QAT network's grid")
    th_out = np.asarray(spec['threshold_out'])
    spec['threshold_out'] = np.full_like(th_out, int(np.ceil(threshold * scale_out - 1e-6)))
    if np.abs(np.asarray(spec['bias_out'])).max() > 0:
        # global_quantize scales bias_out by the hidden factor, not the readout one
        raise ValueError("readout bias is non-zero; global_quantize scales it wrongly")

    # the slowest decay on the chip is v -= v >> dash, a time constant of
    # 2**dash steps; ten of those leave nothing of a previous recording
    dashes = [np.round(np.asarray(spec[k], float)).max()
              for k in ('dash_mem', 'dash_syn', 'dash_syn_2', 'dash_mem_out', 'dash_syn_out')]
    settle = int(10 * 2 ** max(dashes))

    meta = {
        'checkpoint': checkpoint, 'threshold': threshold, 'quantize': method,
        'scale_out': scale_out, 'threshold_out_int': int(np.asarray(spec['threshold_out']).ravel()[0]),
        'threshold_hidden_int': np.unique(np.asarray(spec['threshold'])).tolist(),
        'max_dash': float(max(dashes)), 'settle_steps': settle, 'dt': net.dt,
        'git': git_commit(), 'versions': versions(),
    }

    return Deployment(checkpoint, threshold, net, spec, scale_out, settle, meta)


def check_spec(spec):
    """The mapped weights against the chip's memory, as a second line behind
    nets.check_xylo_a3: this counts what the mapper actually produced."""
    lim = birdcalledge.nets.XYLO_A3
    w_in = np.asarray(spec['weights_in'])
    w_rec = np.asarray(spec['weights_rec'])
    w_out = np.asarray(spec['weights_out'])
    fed = np.nonzero(np.abs(w_in).reshape(w_in.shape[0], w_in.shape[1], -1).sum((0, 2)))[0]
    problems = []
    if len(fed) and fed.max() >= lim['input_expansion']:
        problems.append(f"input weights reach hidden neuron {fed.max()}, the chip "
                        f"feeds only 0-{lim['input_expansion'] - 1}")
    if w_out.shape[0] > lim['output_expansion']:
        problems.append(f"readout from {w_out.shape[0]} neurons, at most "
                        f"{lim['output_expansion']}")
    if w_rec.shape[0] > lim['hidden']:
        problems.append(f"{w_rec.shape[0]} hidden neurons, the chip has {lim['hidden']}")
    n_syn = int(np.count_nonzero(w_rec))
    if n_syn > lim['hidden_synapses']:
        problems.append(f"{n_syn} hidden synapses, the chip holds {lim['hidden_synapses']}")
    if problems:
        raise ValueError("does not fit XyloAudio 3: " + "; ".join(problems))


def find_board():
    """The first XyloAudio 3 dev kit, or a clear error."""
    import samna
    if getattr(samna, '__version__', '').endswith('stub'):
        raise RuntimeError("samna here is a stub; run this on the machine with the dev kit")
    from rockpool.devices.xylo.syns65302 import xa3_devkit_utils as hdu

    boards = hdu.find_xylo_a3_boards()
    if not boards:
        raise RuntimeError("no XyloAudio 3 dev kit found; is it plugged in?")

    return boards[0]


def save_npz(path, **arrays):
    """Write atomically: a crash mid-write leaves the previous file intact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as handle:      # np.savez appends .npz to a bare path
        np.savez_compressed(handle, **arrays)
    os.replace(tmp, path)


def git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'],
                              cwd=Path(__file__).parent, capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except Exception:
        return ''


def versions():
    out = {}
    for name in ('rockpool', 'samna', 'torch', 'numpy'):
        try:
            out[name] = getattr(__import__(name), '__version__', '?')
        except Exception:
            out[name] = 'missing'

    return out


def stamp():
    return time.strftime('%Y%m%d_%H%M%S')
