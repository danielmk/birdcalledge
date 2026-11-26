# -*- coding: utf-8 -*-
"""
Created on Wed Apr 29 11:05:40 2026

@author: Daniel
"""
import collections
import json

import numpy as np
import torch
from rockpool.timeseries import TSEvent
from dataclasses import dataclass, field
from typing import Optional, Callable
from pathlib import Path
import tables
import pdb

_DATA_DIR = Path(__file__).parent.parent / 'data'
_CHECKPOINTS_DIR = _DATA_DIR / 'checkpoints'
_LOSS_DIR = _DATA_DIR / 'loss'
_DATASET_PATH = _DATA_DIR / 'dataset_split.h5'

TARGET_SPECIES = 'Ruddy Kingfisher'

# the three kinds of negative, told apart by the species string
NOISE_SPECIES = 'None'              # background windows, process_noise_extraction.py
CONTEXT_SPECIES = 'Context noise'   # process_context_negatives.py


def is_target(species, target_species=TARGET_SPECIES):
    """Positive samples, as a boolean mask or scalar.

    Negatives used to be noise only, stored with the species "None", so code
    tested for that string. The multi-species negatives keep their own species
    name, so a negative is now anything that is not the target.
    """
    return np.asarray(species) == target_species


@dataclass
class TrainingConfig:
    run_name: str
    net_fn: Callable
    n_epochs: int = 2001
    batch_size: int = 512
    t_stop: float = 2.504
    lr: float = 1e-4
    optimizer: str = 'AdamW'      # 'Adam' or 'AdamW'
    weight_decay: float = 0.0
    checkpoint_path: Optional[str] = None  # filename relative to checkpoints dir; if set, load before training
    qat_enabled: bool = False
    qat_warmup: int = 0           # epochs over which qat_alpha ramps from 0 to 1; 0 means no ramp
    qat_quantize_decay: bool = False  # if True, also fake-quantize the dash (bitshift) decays during QAT
    grad_clip: Optional[float] = None
    label_amplitude: float = 1.0
    checkpoint_every: int = 50
    torch_seed: int = 65
    numpy_seed: int = 68
    quality_threshold: int = 1    # signal samples require quality_rating > quality_threshold
    lr_scheduler: Optional[str] = None   # None or 'cosine' (CosineAnnealingLR, stepped once per epoch)
    scheduler_t_max: int = 2000          # T_max for the cosine schedule
    batch_seed: int = 0                  # seeds the batch-sampling RNG so training is reproducible
    dataset_path: Optional[str] = None   # filename in data/; default dataset_split.h5. Use
                                         # dataset_split_negatives.h5 to train against the
                                         # multi-species negatives

    # ---- loss -------------------------------------------------------------
    # 'mse' is the original membrane-potential regression and the default, so every
    # earlier run reproduces unchanged. 'margin' and 'ranking' score a sample the way
    # the deployment rule does, by pooling the readout over time, and then push that
    # one number across the readout threshold.
    loss: str = 'mse'               # 'mse', 'margin' or 'ranking'
    score_threshold: float = 1.0    # theta: the readout threshold used at deployment
    margin: float = 0.3             # hinge margin either side of theta
    pos_window: float = 0.5         # seconds after onset a positive may score in
    pos_pool_k: int = 10            # timesteps averaged for the positive score
    neg_weight: float = 1.0         # weight of the negative hinge
    rank_weight: float = 1.0        # weight of the pairwise term ('ranking' only)
    mse_weight: float = 0.1         # the original MSE, kept as a scale anchor for QAT

    # ---- negative sampling ------------------------------------------------
    # None keeps the original single uniform draw over every negative. A dict such as
    # {'noise': 0.25, 'context': 0.25, 'species': 0.5} splits the negative half of the
    # batch between background, context-matched and species negatives; empty strata
    # are dropped and the rest renormalised.
    negative_mix: Optional[dict] = None
    species_weights: Optional[str] = None  # filename in data/, from process_species_weights.py
    context_species: str = CONTEXT_SPECIES

    # ---- activity regularisation ------------------------------------------
    # The margin and ranking terms are hinges on a score with no upper bound, so
    # for a pair the network cannot separate, the cheapest move is to raise its
    # overall gain. Unchecked it does exactly that: over the first v9 run the
    # last hidden layer went from 0.10 to 1.94 spikes per timestep while
    # deployed accuracy fell from 0.920 to 0.734.
    #
    # That matters beyond energy, because the simulator and the chip only agree
    # while firing stays moderate. Measured per layer against XyloSim: layers
    # emitting more than 4 spikes/timestep on 1.3-3.3% of neuron-timesteps
    # tracked it to within 2%, while the one doing so on 11.7% tracked at 0.85.
    # So the tail is what to hold down, and ``tail_k`` sits at the top of the
    # range that was faithful.
    rate_weight: float = 0.0        # L1 on mean spikes per neuron per timestep
    tail_weight: float = 0.0        # squared penalty on counts above tail_k
    tail_k: int = 4                 # spikes per timestep that cost nothing

    # ---- held-out tracking -------------------------------------------------
    # Batch TPR/FPR is measured on the training data, so it cannot show the
    # network getting worse. This evaluates a held-out split under the
    # deployment rule every so often, which is what actually went unnoticed.
    # Whether to clear the neuron state before each batch.
    #
    # The state persists across forward calls, so with this off a batch begins
    # with whatever the previous batch left behind. That sounds like a defect
    # and is not quite one: the deployed chip runs continuously and is never
    # reset either, so a network that uses an ambient offset is using something
    # the field really provides. Continuous field audio bears that out --
    # synnetqatv9 epoch 750 finds 130 of 132 kingfishers in a ten minute
    # recording while scoring 0.613 on a benchmark that resets per clip.
    #
    # What it is not is the *field's* state. Consecutive batches are unrelated
    # clips, so the offset is arbitrary rather than the preceding seconds of
    # the same soundscape. Off is the honest default because it matches both
    # the deployed device and every checkpoint trained so far; turn it on to
    # train a network that must work from rest, such as one that has to be
    # right in the first seconds after power-on.
    #
    # Whichever is chosen, the evaluation has to agree with it. The two
    # disagreeing is what made training look like it was destroying the
    # network for deployment when it was not.
    reset_state: bool = False

    # Centre every neuron's incoming weights so they sum to zero.
    #
    # A neuron's expected synaptic current is the sum of its incoming weights
    # times the input rate times a synaptic gain of about 2**dash. SynNet
    # normalises the weight SCALE by dt/tau, which cancels the gain, but not
    # the MEAN, so whatever sign a neuron's weight sum happens to take gets
    # multiplied by 2**dash. The row sums come out the same size at every dash
    # -- it is 2**dash that makes a harmless drift at dash 1 fatal at dash 8.
    #
    # Measured on v8: predicting a layer-4 neuron's median membrane from its
    # weight row sum alone correlates at 0.90. Every dash-8 neuron in layer 4
    # is silent in every trained checkpoint, 13 thresholds below firing in the
    # deployed network and 42 by synnetqatv9 epoch 2000, and they cannot climb
    # back because the surrogate gradient is exp(-|vmem - threshold| / window):
    # at 10 thresholds down that is exp(-14), at 42 it is zero in float.
    #
    # Centring alone is not enough, and on its own it is harmful. The mean
    # drive is also what carries signal through depth: remove it and the
    # network starts dead, std(vmem) falling 0.88, 0.45, 0.10, 0.01 across
    # layers 0-3 of the v8 shape. A uniform gain cannot fix that either,
    # because the per-layer factor compounds -- at threshold 1.0, gain 1.5
    # dies and gain 3.0 explodes to 8.7 spikes/timestep.
    #
    # So the second half walks the layers in order and rescales each one's
    # incoming weights to put std(vmem) at `balanced_init_target` thresholds
    # before measuring the next. Fixing each layer before the next is
    # measured is what stops the compounding. Measured on a 64-clip batch,
    # this gives flat rates near 0.10-0.13 and std/threshold 0.90-0.98 in
    # every layer of all three shapes, against a readout that fires not at
    # all under the default initialisation at threshold 1.0.
    #
    # It also makes the threshold genuinely free, which it is not otherwise:
    # the scaling adapts to whatever threshold it is given.
    #
    # This only has an effect from scratch -- loading a checkpoint overwrites
    # the initialisation.
    balanced_init: bool = False
    balanced_init_target: float = 1.0    # std(vmem) per layer, in thresholds

    # Halve the first layer's weights before training, from scratch only.
    #
    # Added when the deployed accuracy drop looked like a quantization problem.
    # The reasoning held at initialisation: fan-in 16 against 64-128 makes the
    # first layer's default weights about twice everything else, and
    # global_quantize takes a single 127/max|w| over all of them, so the first
    # layer was costing every other layer half its resolution. Halving it takes
    # layers 1-5 from 91-127 of 255 levels to 181-255.
    #
    # It does not survive training. In both synnetqatv3 epoch 1500 and
    # synnetqatv10 epoch 750 the largest weight sits in layer 4, not layer 0,
    # and every layer ends up using 148-172 levels -- the optimiser sets its own
    # scales. And the problem it protects against turned out to be small: float
    # and XyloSim agree to within 0.01-0.03 balanced accuracy once both use the
    # same reset convention.
    #
    # With balanced_init on it does nothing at all, since the per-layer scaling
    # divides any constant straight back out (measured: 0.3% on the global max,
    # which is the iteration's convergence).
    #
    # Off by default. Turn it on to reproduce the from-scratch runs that
    # predate this flag -- synnetqatv2_pretraining, synnetqatv3_pretraining and
    # synnetqatv8_pretraining were all trained with it.
    halve_first_layer: bool = False

    validate_every: int = 0              # 0 disables
    validate_dataset: str = 'dataset_split.h5'
    validate_group: str = 'test'

    def to_dict(self):
        d = {k: v for k, v in self.__dict__.items()}
        d['net_fn'] = self.net_fn.__name__
        return d


def train(cfg: TrainingConfig):
    torch.manual_seed(cfg.torch_seed)
    np.random.seed(cfg.numpy_seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    dataset_path = _DATA_DIR / cfg.dataset_path if cfg.dataset_path else _DATASET_PATH
    dst = tables.open_file(dataset_path, mode="r")
    train_data = dst.root.train

    q = train_data.quality_rating[:]
    species = train_data.samples.col("species")
    species = np.array([s.decode() if isinstance(s, bytes) else s for s in species])

    signal_idx = np.where((q > cfg.quality_threshold) & is_target(species))[0]
    noise_idx = np.where(~is_target(species))[0]

    print(f"{dataset_path.name}: {len(signal_idx)} signal, {len(noise_idx)} noise "
          f"({np.sum(~is_target(species) & (species != 'None'))} species negatives)",
          flush=True)

    if cfg.negative_mix is None:
        strata, mix = {'all': noise_idx}, {'all': 1.0}
    else:
        strata = negative_strata(species, cfg.context_species)
        mix = dict(cfg.negative_mix)

    neg_p = {}
    if cfg.species_weights is not None:
        if cfg.negative_mix is None:
            raise ValueError("species_weights needs negative_mix, so the weights apply "
                             "to the species stratum and not to the background windows")
        weights = load_species_weights(_DATA_DIR / cfg.species_weights)
        neg_p['species'] = species_sampling_weights(species, strata['species'], weights)

    for name, count in plan_negative_counts(cfg.batch_size // 2, strata, mix).items():
        print(f"  negatives '{name}': {len(strata[name])} available, {count} per batch"
              f"{', prevalence weighted' if neg_p.get(name) is not None else ''}",
              flush=True)

    net = cfg.net_fn(output='vmem')

    if cfg.checkpoint_path is not None:
        ckpt = torch.load(_CHECKPOINTS_DIR / cfg.checkpoint_path, map_location=device)
        net.load_state_dict(ckpt['model_state'])
    elif cfg.halve_first_layer:
        with torch.no_grad():
            net.seq['0_linear'].weight.data /= 2
        print('halving the first layer (see halve_first_layer)', flush=True)

    net.qat_enabled = cfg.qat_enabled
    net.qat_quantize_decay = cfg.qat_quantize_decay
    net.qat_alpha = 0.0 if cfg.qat_warmup > 0 else 1.0

    net.to(device)
    net.train()

    # Capture each hidden layer's spike train on the way past. The readout is
    # excluded; its firing is the answer, not overhead. Hooks rather than
    # record=True because the record dictionary is cleared once evolve returns,
    # and because this keeps the membrane and current traces out of memory.
    hidden_spikes = {}
    hidden_names = [k for k in net.seq.modules()
                    if k.endswith('_neurons') and k != 'out_neurons']
    for name in hidden_names:
        net.seq[name].register_forward_hook(
            lambda mod, inp, out, name=name: hidden_spikes.__setitem__(name, out))
    regularised = cfg.rate_weight > 0 or cfg.tail_weight > 0
    if regularised:
        print(f"regularising activity over {len(hidden_names)} hidden layers: "
              f"rate_weight {cfg.rate_weight}, tail_weight {cfg.tail_weight} "
              f"above {cfg.tail_k} spikes/timestep", flush=True)

    all_rasters = build_all_rasters_new(train_data, cfg.t_stop, net.dt, net.size_in).to(device)
    n_steps = all_rasters.shape[1]
    all_labels = build_all_labels_new(train_data, species, n_steps, net.dt, net.size_out,
                                      label_amplitude=cfg.label_amplitude).to(device)

    if cfg.balanced_init and cfg.checkpoint_path is None:
        apply_balanced_init(net, all_rasters[:64], cfg.balanced_init_target)

    dst.close()

    val_rasters = val_is_pos = None
    if cfg.validate_every > 0:
        with tables.open_file(_DATA_DIR / cfg.validate_dataset, mode="r") as vst:
            val_group = vst.root._f_get_child(cfg.validate_group)
            val_species = np.array([s.decode() if isinstance(s, bytes) else s
                                    for s in val_group.samples.col("species")])
            val_rasters = build_all_rasters_new(
                val_group, cfg.t_stop, net.dt, net.size_in).to(device)
        val_is_pos = torch.from_numpy(is_target(val_species)).to(device)
        print(f"held-out {cfg.validate_dataset}/{cfg.validate_group}: "
              f"{len(val_rasters)} samples, {int(val_is_pos.sum())} target, "
              f"evaluated every {cfg.validate_every} epochs", flush=True)

    if cfg.optimizer == 'AdamW':
        from torch.optim import AdamW
        optimizer = AdamW(net.parameters().astorch(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    elif cfg.optimizer == 'Adam':
        from torch.optim import Adam
        optimizer = Adam(net.parameters().astorch(), lr=cfg.lr)
    else:
        raise ValueError(f"Unknown optimizer: {cfg.optimizer}")

    if cfg.lr_scheduler is None:
        scheduler = None
    elif cfg.lr_scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.scheduler_t_max)
    else:
        raise ValueError(f"Unknown lr_scheduler: {cfg.lr_scheduler}")

    loss_fun = torch.nn.MSELoss().to(device=device)

    all_is_pos = torch.from_numpy(is_target(species)).to(device)
    onset_idx = int(1 / net.dt)
    pos_steps = max(1, int(cfg.pos_window / net.dt))

    batch_rng = np.random.default_rng(cfg.batch_seed)

    loss_t = []
    for epoch in range(cfg.n_epochs):
        if cfg.qat_warmup > 0:
            net.qat_alpha = min(1.0, epoch / cfg.qat_warmup)

        batch_idc = sample_batch(cfg.batch_size, signal_idx, strata,
                                 generator=batch_rng, mix=mix, neg_p=neg_p)
        rasters, labels = all_rasters[batch_idc], all_labels[batch_idc]
        is_pos = all_is_pos[batch_idc.to(device)]

        optimizer.zero_grad()
        if cfg.reset_state:
            net.reset_state()
        output, _, _ = net(rasters, record=False)
        output = output.to(device)

        if cfg.loss == 'mse':
            loss = loss_fun(output, labels)
            rates = ''
        else:
            loss, window_score, peak_score = detection_loss(
                output, labels, is_pos, cfg, onset_idx, pos_steps)
            rates = batch_rates(peak_score, is_pos, cfg.score_threshold)

        spikes = list(hidden_spikes.values())
        if regularised:
            activity = activity_loss(spikes, cfg)
            if activity is not None:
                loss = loss + activity
        rates += activity_report(spikes)

        this_loss = loss.item()

        if epoch % cfg.checkpoint_every == 0:
            save_checkpoint(
                _CHECKPOINTS_DIR / f'{cfg.run_name}_epoch_{epoch:04d}.pt',
                net, optimizer, epoch, this_loss,
                extra={'config': cfg.to_dict()},
            )

        loss.backward()

        if cfg.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(net.parameters().astorch(), cfg.grad_clip)

        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        loss_t.append(this_loss)

        held_out = ''
        if cfg.validate_every > 0 and epoch % cfg.validate_every == 0:
            tpr, tnr, bal = validate(net, val_rasters, val_is_pos, cfg,
                                     onset_idx, pos_steps)
            held_out = (f' | held-out TPR {100 * tpr:5.1f}% TNR {100 * tnr:5.1f}% '
                        f'bal {bal:.3f}')

        print(f'Epoch: {epoch} | Loss: {this_loss}{rates} | LR: {optimizer.param_groups[0]["lr"]:.2e} | Global scale: {net.global_scale} | Output scale: {net.output_scale}{held_out}')

    _LOSS_DIR.mkdir(exist_ok=True)
    np.save(_LOSS_DIR / f'{cfg.run_name}_loss.npy', loss_t)

rng = np.random.default_rng()

def build_all_rasters(train, t_stop, dt, size_in):
    n = train.spike_times.nrows
    n_steps = int(t_stop / dt)

    rasters_np = np.zeros((n, n_steps, size_in), dtype=np.float32)

    for i in range(n):
        event = TSEvent(
            times=train.spike_times[i],
            channels=train.spike_channels[i],
            t_start=0.0,
            t_stop=t_stop
        )

        rasters_np[i] = event.raster(
            dt, t_start=0.0, t_stop=t_stop, add_events=True
        )

    return torch.from_numpy(rasters_np)

def build_all_rasters_new(train, t_stop, dt, size_in):
    n = train.spike_times.nrows

    first_event = TSEvent(
        times=train.spike_times[0],
        channels=train.spike_channels[0],
        t_start=0.0,
        t_stop=t_stop
    )

    first_raster = first_event.raster(dt, t_start=0.0, t_stop=t_stop, add_events=True)
    n_steps = first_raster.shape[0]

    rasters_np = np.zeros((n, n_steps, size_in), dtype=np.float32)
    rasters_np[0] = first_raster

    for i in range(1, n):
        event = TSEvent(
            times=train.spike_times[i],
            channels=train.spike_channels[i],
            t_start=0.0,
            t_stop=t_stop
        )
        rasters_np[i] = event.raster(dt, t_start=0.0, t_stop=t_stop, add_events=True)

    return torch.from_numpy(rasters_np)


def apply_balanced_init(net, batch, target=1.0, iters=4):
    """Centre each neuron's incoming weights, then set each layer's scale.

    Two separate problems, one pass. Centring removes the mean drive that a
    synaptic gain of ~2**dash turns into a dead long-tau neuron. Rescaling
    layer by layer fixes the signal scale, which SynNet never sets: it
    normalises weights by dt/tau, cancelling the synaptic gain, but nothing
    says how big a layer's membrane excursions should be relative to its
    threshold, so the default initialisation contracts with depth.

    Layers are done in order, each fixed before the next is measured, so the
    per-layer factors never compound.
    """
    # The readout is deliberately excluded. With output='vmem' SynNet sets its
    # threshold to 2**15-1, a placeholder standing in for "never spike", so
    # scaling against it would drive the readout's membrane toward 32767 and
    # blow out_linear up by four orders of magnitude. The readout's scale is
    # anchored by the MSE term in the loss instead.
    names = [k for k in net.seq._modules
             if k.endswith('_neurons') and k != 'out_neurons']
    with torch.no_grad():
        for name, mod in net.seq._modules.items():
            if name.endswith('_linear') and name != 'out_linear':
                mod.weight.data -= mod.weight.data.mean(dim=0, keepdim=True)

        for nm in names:
            lin = net.seq._modules[nm.replace('neurons', 'linear')]
            th = float(net.seq._modules[nm].threshold.flatten()[0])
            for _ in range(iters):
                net.reset_state()
                _, _, rec = net(batch, record=True)
                s = float(rec[nm]['vmem'].std()) / th
                if not np.isfinite(s) or s < 1e-9:
                    lin.weight.data *= 4.0       # layer is silent; open it up
                    continue
                lin.weight.data *= (target / s) ** 0.5
        net.reset_state()

        net.reset_state()
        _, _, rec = net(batch, record=True)
        report = []
        for nm in names:
            th = float(net.seq._modules[nm].threshold.flatten()[0])
            report.append(f"{float(rec[nm]['vmem'].std()) / th:.2f}")
        net.reset_state()

    print(f"balanced init: weights centred, std(vmem)/threshold per layer now "
          f"{', '.join(report)} (target {target})", flush=True)


def build_all_labels(train, species, t_stop, dt, size_out, label_amplitude=1.0):
    n = train.samples.nrows
    n_steps = int(t_stop / dt)

    labels = torch.zeros((n, n_steps, size_out), dtype=torch.float32)

    for i, sample in enumerate(train.samples):
        if not is_target(species[i]):
            continue

        start = int(1 / dt)
        stop = start + int(sample["call_duration"] / dt)
        labels[i, start:stop, 0] = label_amplitude

    return labels

def build_all_labels_new(train, species, n_steps, dt, size_out, label_amplitude=1.0):
    n = train.samples.nrows

    labels = torch.zeros((n, n_steps, size_out), dtype=torch.float32)

    for i, sample in enumerate(train.samples):
        if not is_target(species[i]):
            continue

        start = int(1 / dt)
        stop = start + int(sample["call_duration"] / dt)

        stop = min(stop, n_steps)  # ✅ prevent overflow

        labels[i, start:stop, 0] = label_amplitude

    return labels

def pooled_scores(output, onset_idx, pos_steps, k):
    """The two statistics the loss works on, both pooled over time.

    `peak` is the maximum over the whole window. That is exactly what the
    deployment rule reads: `fired()` counts readout spikes, and with
    min_spikes=1 a sample fires if the membrane potential crosses the threshold
    at any single timestep. It is therefore the right score for a negative,
    where one excursion anywhere is one false positive.

    `window` is the mean of the k largest timesteps between the onset and the
    end of the latency budget. A positive is scored on that instead of on the
    whole window for two reasons: the detection has to arrive while the call is
    still happening, not two seconds later, and a hard maximum would hand the
    gradient to a single timestep, which early in training is as likely to be a
    noise peak as the call.
    """
    v = output[..., 0]                                   # (batch, timesteps)

    peak = v.max(dim=1).values

    window = v[:, onset_idx:onset_idx + pos_steps]
    k = min(k, window.shape[1])
    window = window.topk(k, dim=1).values.mean(dim=1)

    return window, peak


def detection_loss(output, labels, is_pos, cfg, onset_idx, pos_steps):
    """Margin loss on the pooled readout, optionally with a ranking term.

    The deployed decision is a threshold on a time-pooled score, so that is what
    is trained here: positives are pushed above theta + margin, negatives below
    theta - margin. 'ranking' adds a pairwise term that asks every positive to
    outscore every negative, which is what a swept threshold actually reads and
    which puts most of the gradient on whichever negatives currently score
    highest, without having to name them in advance.

    A fraction of the original MSE is kept because a pure margin or ranking term
    fixes only the ordering, and both QAT and the fixed hardware threshold need
    the absolute scale of the readout to stay where it is.
    """
    window_score, peak_score = pooled_scores(output, onset_idx, pos_steps, cfg.pos_pool_k)

    theta, margin = cfg.score_threshold, cfg.margin
    pos, neg = window_score[is_pos], peak_score[~is_pos]

    terms = []
    if pos.numel():
        terms.append(torch.relu(theta + margin - pos).pow(2).mean())
    if neg.numel():
        terms.append(cfg.neg_weight * torch.relu(neg - theta + margin).pow(2).mean())

    if cfg.loss == 'ranking' and pos.numel() and neg.numel():
        gap = pos[:, None] - neg[None, :]
        terms.append(cfg.rank_weight * torch.relu(2 * margin - gap).pow(2).mean())

    if not terms:
        raise ValueError("batch holds neither positives nor negatives")

    loss = torch.stack(terms).sum()

    if cfg.mse_weight > 0:
        loss = loss + cfg.mse_weight * torch.nn.functional.mse_loss(output, labels)

    return loss, window_score, peak_score


def activity_loss(spikes, cfg):
    """Hold the hidden layers in the firing regime the chip reproduces.

    Two terms, doing different jobs. The L1 charges for every spike, which is
    what costs energy on the device. The tail term charges only for counts
    above ``tail_k``, so it is free in the regime where XyloSim and the float
    model agree and grows quadratically where they come apart.

    The readout is left out. Its firing is the answer, not overhead, and
    penalising it would pull directly against detection.
    """
    terms = []
    if cfg.rate_weight > 0:
        terms.append(cfg.rate_weight
                     * torch.stack([s.mean() for s in spikes]).sum())
    if cfg.tail_weight > 0:
        terms.append(cfg.tail_weight
                     * torch.stack([torch.relu(s - cfg.tail_k).pow(2).mean()
                                    for s in spikes]).sum())

    return torch.stack(terms).sum() if terms else None


def activity_report(spikes):
    """Mean rate and tail fraction per layer, for the log."""
    with torch.no_grad():
        rates = [s.mean().item() for s in spikes]
        tail = max((s > 4).float().mean().item() for s in spikes)

    return f' | rate {sum(rates) / len(rates):.2f} last {rates[-1]:.2f} tail {100 * tail:.1f}%'


@torch.no_grad()
def validate(net, rasters, is_pos, cfg, onset_idx, pos_steps, batch=256):
    """Detection rates on a held-out split, scored exactly as the batch is.

    The same pooled score and threshold ``batch_rates`` uses, so the held-out
    and training numbers sit side by side in the log and mean the same thing.
    """
    was_training = net.training
    net.eval()
    peaks = []
    for i in range(0, len(rasters), batch):
        if cfg.reset_state:
            net.reset_state()
        out, _, _ = net(rasters[i:i + batch], record=False)
        # the network hands its output back on the cpu, as it does in the loop
        out = out.to(is_pos.device)
        peaks.append(pooled_scores(out, onset_idx, pos_steps, cfg.pos_pool_k)[1])
    if was_training:
        net.train()

    fired = torch.cat(peaks) >= cfg.score_threshold
    tpr = fired[is_pos].float().mean().item()
    tnr = 1.0 - fired[~is_pos].float().mean().item()

    return tpr, tnr, 0.5 * (tpr + tnr)


def batch_rates(peak_score, is_pos, threshold):
    """Detection rates on this batch under the deployment rule, for the log.

    Once the loss is a margin or a ranking term its value no longer says whether
    the network detects anything, so the thing being optimised is printed too.
    """
    with torch.no_grad():
        fired = peak_score >= threshold
        tpr = fired[is_pos].float().mean().item() if is_pos.any() else float('nan')
        fpr = fired[~is_pos].float().mean().item() if (~is_pos).any() else float('nan')

    return f' | TPR: {100 * tpr:5.1f}% FPR: {100 * fpr:5.1f}%'


def negative_strata(species, context_species=CONTEXT_SPECIES):
    """The negatives, split into the three kinds that get sampled separately."""
    other = (~is_target(species)
             & (species != NOISE_SPECIES)
             & (species != context_species))

    return {
        'noise': np.where(species == NOISE_SPECIES)[0],
        'context': np.where(species == context_species)[0],
        'species': np.where(other)[0],
    }


def load_species_weights(path):
    """{species: weight} as written by process_species_weights.py."""
    with open(path) as handle:
        return {str(k): float(v) for k, v in json.load(handle).items()}


def species_sampling_weights(species, idx, weights):
    """Per-sample draw probabilities that give each species its weighted share.

    The weights are per species, so each one is spread over however many samples
    that species contributed: a species capped at 150 windows and one with 20 get
    the share the weight asks for either way. A species the weight file does not
    mention keeps a small floor rather than dropping out of training entirely.
    """
    if len(idx) == 0:
        return None

    names = species[idx]
    w = np.array([weights.get(n, 0.0) for n in names], dtype=float)

    if not np.any(w > 0):
        return None

    w = np.maximum(w, w[w > 0].min() * 1e-2)

    counts = collections.Counter(names)
    w = w / np.array([counts[n] for n in names], dtype=float)

    return w / w.sum()


def plan_negative_counts(n, strata, mix):
    """How many negatives to draw from each stratum.

    Strata that the dataset does not have are dropped and the remaining shares
    renormalised, so a mix naming context negatives still works on a dataset
    built before they existed.
    """
    live = {k: v for k, v in mix.items() if v > 0 and len(strata.get(k, ())) > 0}
    if not live:
        raise ValueError(f"none of the negative strata {list(mix)} hold any samples")

    total = sum(live.values())
    counts = {k: int(n * v / total) for k, v in live.items()}

    # integer division leaves a few draws over, which go to the largest shares
    order = sorted(live, key=lambda k: -live[k])
    for i in range(n - sum(counts.values())):
        counts[order[i % len(order)]] += 1

    return counts


def sample_batch(batch_size, signal_idx, strata, generator=None, mix=None, neg_p=None):
    """Half positives, half negatives drawn stratum by stratum.

    Weighted strata are drawn with replacement: without it, taking a few hundred
    draws out of a pool of a few thousand exhausts the heavily weighted species
    and the realised mix drifts away from the weights that were asked for.
    """
    gen = generator if generator is not None else rng
    half = batch_size // 2

    if mix is None:
        strata, mix = {'all': strata}, {'all': 1.0}
    neg_p = neg_p or {}

    sig = gen.choice(signal_idx, size=half, replace=len(signal_idx) < half)

    noi = []
    for name, count in plan_negative_counts(half, strata, mix).items():
        pool, p = strata[name], neg_p.get(name)
        if p is None:
            noi.append(gen.choice(pool, size=count, replace=len(pool) < count))
        else:
            noi.append(gen.choice(pool, size=count, replace=True, p=p))

    idx = np.concatenate([sig] + noi).astype(np.int64)
    gen.shuffle(idx)

    return torch.as_tensor(idx)

def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    loss,
    extra=None
):
    checkpoint = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "loss": loss,
    }

    if extra is not None:
        checkpoint.update(extra)

    torch.save(checkpoint, path)

