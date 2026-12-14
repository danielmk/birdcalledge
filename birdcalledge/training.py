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

from . import nets, okinawa
from .data import (TARGET_SPECIES, NOISE_SPECIES, CONTEXT_SPECIES, is_target,
                   build_all_rasters, build_all_labels)
from .losses import (pooled_scores, detection_loss, activity_loss,
                     activity_report, batch_rates)
from .sampling import (negative_strata, load_species_weights,
                       species_sampling_weights, plan_negative_counts,
                       sample_batch)

_DATA_DIR = Path(__file__).parent.parent / 'data'
_CHECKPOINTS_DIR = _DATA_DIR / 'checkpoints'
_LOSS_DIR = _DATA_DIR / 'loss'
_DATASET_PATH = _DATA_DIR / 'dataset_split.h5'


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
    # Run the neurons in the chip's own arithmetic once qat_alpha is 1:
    # integer states, floor-shift decays, and the one-step delay on hidden
    # spikes (rockpool SynNetQAT.qat_chip_dynamics). Without it the network
    # decays in floating point and passes spikes between layers within a step,
    # and the deployed chip parts ways with it (XyloSim readout r ~0.83 on a
    # field recording, about twice the time above threshold). With it the
    # network reproduces XyloSim at every step. It needs the weights on the
    # int8 grid, so during a qat_warmup ramp it switches on when alpha reaches 1.
    qat_chip_dynamics: bool = False
    # With resume: the base learning rate the restored optimizer's schedule
    # starts from, instead of the one saved in its state. A run resumed after
    # its anneal finished (lr at zero) to train on, e.g. a fine-tune in the
    # chip's arithmetic, needs a schedule of its own and usually a lower peak.
    # The optimizer's moment estimates still come from the checkpoint: a fresh
    # optimizer's first step moves every weight by the full learning rate and
    # set a converged v16 back from loss 0.11 to 0.54 in one step.
    resume_lr: Optional[float] = None
    grad_clip: Optional[float] = None
    label_amplitude: float = 1.0
    checkpoint_every: int = 50
    torch_seed: int = 65
    numpy_seed: int = 68
    quality_threshold: int = 1    # signal samples require quality_rating > quality_threshold

    # Minimum signal-to-noise ratio, in dB, for a positive to be trained on.
    #
    # This is what quality_threshold used to stand in for, and it is a better
    # handle. The hand rating did two jobs at once: level 0 says the sample is
    # not a correctly aligned call, which only a person can judge, and levels 1
    # to 3 say how loud it is, which is a measurement -- over 400 samples per
    # level, measured SNR reproduces the second (quality 2+ against 1, AUC
    # 0.94) and not the first (1 against 0, AUC 0.67). So correctness stays
    # with the rating and difficulty moves here, where it is a number that can
    # be stated in a methods section and varied in an experiment rather than a
    # judgement baked into which samples exist.
    #
    # None trains on every positive the dataset holds. The old quality 2+ set
    # sits at roughly 21 dB, which is the value to use to reproduce it.
    # Ignored on a dataset with no snr_db array.
    snr_threshold: Optional[float] = None
    lr_scheduler: Optional[str] = None   # None or 'cosine' (CosineAnnealingLR, stepped once per epoch)
    scheduler_t_max: int = 2000          # T_max for the cosine schedule
    # Epochs to hold the learning rate at lr before the cosine starts. Decaying
    # from epoch 0 while qat_alpha ramps up means the quantization perturbation
    # grows exactly as the capacity to adapt to it shrinks: at qat_warmup 1500
    # of 2500 epochs, alpha reaches 1.0 where cosine has already taken lr to 35%
    # of its starting value. Set this to qat_warmup to hold lr flat through the
    # ramp and anneal only once the network is training fully quantized.
    scheduler_hold: int = 0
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
    # Treat the species that do not occur in Okinawa as one class when weighting
    # the species negatives. Their clips are real local audio and stay in, but
    # their labels are BirdNET misidentifications -- 2453 of the 5948 species
    # negatives carry one -- so weighting them per species weights by the shape
    # of BirdNET's errors instead of by what is out there. See okinawa.py.
    pool_off_range_species: bool = False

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

    # Clips joined end to end into one sequence per batch row.
    #
    # The chip runs one unbroken stream, but training scores 2.5 s clips one at
    # a time. reset_state=False does not close that gap, for two reasons.
    # Rockpool's LIF layers keep only batch row 0's final state between
    # forward calls and hand it to every row of the next batch, so each clip
    # starts from whatever one other clip left behind, not from its own past.
    # And the carried state is detached, so a false alarm in one clip can never
    # send gradient back into how the clip before it was processed -- nothing
    # teaches the network to settle after a call or a loud non-call.
    #
    # With stitch > 1 the sampled batch is reshaped so each row holds `stitch`
    # consecutive clips in a single forward call. State and gradient then flow
    # across the joins, and the output is cut back into clips before the loss,
    # so every clip is scored exactly as before: a negative fails on any
    # crossing in its own 2.5 s, including one carried over from the clip
    # ahead of it. Memory is unchanged (rows times timesteps is the same);
    # time per step grows almost linearly with `stitch`, because the layers
    # step through time in a Python loop.
    #
    # batch_size counts clips, so it must be a multiple of stitch.
    stitch: int = 1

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

    # Continue a run from checkpoint_path instead of only starting from its
    # weights: the optimizer's moments, the step count, the learning-rate
    # schedule and the batch sampler all pick up where that checkpoint was
    # saved, so the run is the one a from-scratch run of this config would have
    # been from that step on -- except for the neuron state carried between
    # batches (reset_state=False), which starts from rest. The checkpoint holds
    # the weights before its own epoch's update, so training resumes at that
    # epoch. resume_history names the run whose loss and held-out history fill
    # the steps before it, so the new run's curves start at zero.
    resume: bool = False
    resume_history: Optional[str] = None

    validate_every: int = 0              # 0 disables
    validate_dataset: str = 'dataset_split.h5'
    validate_group: str = 'test'

    # A second held-out measurement, alongside the one above, that does not
    # depend on the batch: the held-out clips in one fixed shuffled order, cut
    # into streams of this many clips, each stream run from rest in a single
    # forward call. That is the closest the clip datasets come to the field,
    # and it gives the same number whatever batch size is used. 0 disables.
    validate_stream: int = 0
    validate_stream_seed: int = 0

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

    keep = (q > cfg.quality_threshold) & is_target(species)

    if cfg.snr_threshold is not None and 'snr_db' in train_data._v_children:
        snr = train_data.snr_db[:]
        dropped = int((keep & ~(snr > cfg.snr_threshold)).sum())
        keep = keep & (snr > cfg.snr_threshold)
        print(f"  SNR > {cfg.snr_threshold} dB drops {dropped} positives, "
              f"keeping {int(keep.sum())}", flush=True)
    elif cfg.snr_threshold is not None:
        print(f"  warning: snr_threshold={cfg.snr_threshold} but "
              f"{dataset_path.name} has no snr_db; ignoring it", flush=True)

    signal_idx = np.where(keep)[0]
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
        neg_p['species'] = species_sampling_weights(
            species, strata['species'], weights,
            pool_off_range=cfg.pool_off_range_species)

    if cfg.pool_off_range_species:
        counts = okinawa.summarise(species[strata['species']])
        print(f"  pooling {counts.get('no', 0)} off-range species negatives into "
              f"one class, leaving {counts.get('yes', 0) + counts.get('nonbird', 0)} "
              f"weighted by species", flush=True)

    if cfg.stitch < 1 or cfg.batch_size % cfg.stitch:
        raise ValueError(f"batch_size {cfg.batch_size} must be a multiple of "
                         f"stitch {cfg.stitch}")
    if cfg.stitch > 1:
        print(f"  stitching {cfg.stitch} clips per sequence: "
              f"{cfg.batch_size // cfg.stitch} sequences per batch", flush=True)

    for name, count in plan_negative_counts(cfg.batch_size // 2, strata, mix).items():
        print(f"  negatives '{name}': {len(strata[name])} available, {count} per batch"
              f"{', prevalence weighted' if neg_p.get(name) is not None else ''}",
              flush=True)

    net = cfg.net_fn(output='vmem')
    # a shape the chip cannot run is not worth a day of GPU time
    from birdcalledge import nets
    nets.check_xylo_a3(net)

    start_epoch, ckpt = 0, None
    if cfg.resume and cfg.checkpoint_path is None:
        raise ValueError("resume needs checkpoint_path")
    if cfg.checkpoint_path is not None:
        ckpt = torch.load(_CHECKPOINTS_DIR / cfg.checkpoint_path, map_location=device)
        net.load_state_dict(ckpt['model_state'])
        if cfg.resume:
            start_epoch = int(ckpt['epoch'])
            print(f"resuming {cfg.checkpoint_path} at epoch {start_epoch}", flush=True)
    elif cfg.halve_first_layer:
        with torch.no_grad():
            net.seq['0_linear'].weight.data /= 2
        print('halving the first layer (see halve_first_layer)', flush=True)

    net.qat_enabled = cfg.qat_enabled
    net.qat_quantize_decay = cfg.qat_quantize_decay
    net.qat_alpha = 0.0 if cfg.qat_warmup > 0 else 1.0
    net.qat_chip_dynamics = cfg.qat_chip_dynamics and net.qat_alpha >= 1.0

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

    all_rasters = build_all_rasters(train_data, cfg.t_stop, net.dt, net.size_in).to(device)
    n_steps = all_rasters.shape[1]
    all_labels = build_all_labels(train_data, species, n_steps, net.dt, net.size_out,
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
            val_rasters = build_all_rasters(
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
    if cfg.resume:
        optimizer.load_state_dict(ckpt['optimizer_state'])
        if cfg.resume_lr is not None:
            for group in optimizer.param_groups:
                group['lr'] = group['initial_lr'] = cfg.resume_lr

    if cfg.lr_scheduler is None:
        scheduler = None
    elif cfg.lr_scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.scheduler_t_max)
        if cfg.scheduler_hold > 0:
            flat = torch.optim.lr_scheduler.ConstantLR(
                optimizer, factor=1.0, total_iters=cfg.scheduler_hold)
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, [flat, scheduler], milestones=[cfg.scheduler_hold])
    else:
        raise ValueError(f"Unknown lr_scheduler: {cfg.lr_scheduler}")

    loss_fun = torch.nn.MSELoss().to(device=device)

    all_is_pos = torch.from_numpy(is_target(species)).to(device)
    onset_idx = int(1 / net.dt)
    pos_steps = max(1, int(cfg.pos_window / net.dt))

    batch_rng = np.random.default_rng(cfg.batch_seed)

    loss_t = []
    history = []
    if start_epoch:
        # replay what the skipped epochs did to the schedule and the sampler;
        # stepping a scheduler with no optimizer step only warns
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for _ in range(start_epoch):
                if scheduler is not None:
                    scheduler.step()
                sample_batch(cfg.batch_size, signal_idx, strata,
                             generator=batch_rng, mix=mix, neg_p=neg_p)
        if cfg.resume_history:
            loss_t = list(np.load(_LOSS_DIR / f'{cfg.resume_history}_loss.npy')[:start_epoch])
            with open(_LOSS_DIR / f'{cfg.resume_history}_history.json') as handle:
                history = [e for e in json.load(handle)['held_out']
                           if e['epoch'] < start_epoch]
            if len(loss_t) != start_epoch:
                raise ValueError(f"{cfg.resume_history} has {len(loss_t)} losses, "
                                 f"resuming needs {start_epoch}")
        print(f"  learning rate at epoch {start_epoch}: "
              f"{optimizer.param_groups[0]['lr']:.2e}", flush=True)

    for epoch in range(start_epoch, cfg.n_epochs):
        if cfg.qat_warmup > 0:
            net.qat_alpha = min(1.0, epoch / cfg.qat_warmup)
        net.qat_chip_dynamics = cfg.qat_chip_dynamics and net.qat_alpha >= 1.0

        batch_idc = sample_batch(cfg.batch_size, signal_idx, strata,
                                 generator=batch_rng, mix=mix, neg_p=neg_p)
        rasters, labels = all_rasters[batch_idc], all_labels[batch_idc]
        is_pos = all_is_pos[batch_idc.to(device)]

        optimizer.zero_grad()
        if cfg.reset_state:
            net.reset_state()
        if cfg.stitch > 1:
            # rows of `stitch` consecutive clips; a contiguous reshape, so
            # reshaping the output back returns every clip to its own row
            n_clips, n_t, n_in = rasters.shape
            rasters = rasters.reshape(n_clips // cfg.stitch, cfg.stitch * n_t, n_in)
        output, _, _ = net(rasters, record=False)
        output = output.to(device)
        if cfg.stitch > 1:
            output = output.reshape(n_clips, n_t, output.shape[-1])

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
            peaks = validate_peaks(net, val_rasters, cfg, onset_idx, pos_steps)
            warm = score_summary(peaks, val_is_pos, cfg.score_threshold)
            held_out = (f" | held-out TPR {100 * warm['tpr']:5.1f}% "
                        f"TNR {100 * warm['tnr']:5.1f}% bal {warm['bal']:.3f} "
                        f"AUC {warm['auc']:.3f}")
            entry = {'epoch': epoch, 'loss': this_loss,
                     'lr': optimizer.param_groups[0]['lr'],
                     'qat_alpha': float(getattr(net, 'qat_alpha', 0.0)),
                     **warm}
            if cfg.validate_stream > 0:
                stream = score_summary(
                    stream_peaks(net, val_rasters, cfg.validate_stream,
                                 cfg.validate_stream_seed),
                    val_is_pos, cfg.score_threshold)
                entry['stream'] = stream
                held_out += (f" | stream bal {stream['bal']:.3f} "
                             f"AUC {stream['auc']:.3f} best {stream['best_bal']:.3f}"
                             f"@{stream['best_threshold']:.2f}")
            history.append(entry)
            _write_history(cfg, loss_t, history)

        print(f'Epoch: {epoch} | Loss: {this_loss}{rates} | LR: {optimizer.param_groups[0]["lr"]:.2e} | Global scale: {net.global_scale} | Output scale: {net.output_scale}{held_out}')

    _write_history(cfg, loss_t, history)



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


@torch.no_grad()
def _write_history(cfg, loss_t, history):
    """The loss and the held-out rates so far, rewritten at every validation.

    The held-out line used to exist only in the terminal, so when the terminal
    closed the learning curve went with it -- v14's had to be rebuilt from its
    eleven checkpoints. Rewriting the files each time means an interrupted run
    keeps everything up to its last validation.
    """
    _LOSS_DIR.mkdir(exist_ok=True)
    np.save(_LOSS_DIR / f'{cfg.run_name}_loss.npy', loss_t)
    with open(_LOSS_DIR / f'{cfg.run_name}_history.json', 'w') as handle:
        json.dump({'run_name': cfg.run_name,
                   'validate_dataset': cfg.validate_dataset,
                   'validate_group': cfg.validate_group,
                   'held_out': history}, handle, indent=1)


@torch.no_grad()
def validate_peaks(net, rasters, cfg, onset_idx, pos_steps, batch=256):
    """Each held-out clip's peak readout, scored exactly as the batch is.

    The same pooled score ``batch_rates`` uses, so the held-out and training
    numbers sit side by side in the log and mean the same thing. Like the
    training batches, every chunk starts from whatever state the chunk before
    left in row 0, so the result moves by a couple of points with ``batch``;
    stream_peaks is the measurement that does not.
    """
    was_training = net.training
    net.eval()
    peaks = []
    for i in range(0, len(rasters), batch):
        if cfg.reset_state:
            net.reset_state()
        out, _, _ = net(rasters[i:i + batch], record=False)
        # the network hands its output back on the cpu, as it does in the loop
        out = out.to(rasters.device)
        peaks.append(pooled_scores(out, onset_idx, pos_steps, cfg.pos_pool_k)[1])
    if was_training:
        net.train()

    return torch.cat(peaks)


def validate(net, rasters, is_pos, cfg, onset_idx, pos_steps, batch=256):
    """Detection rates on a held-out split: (tpr, tnr, balanced accuracy)."""
    s = score_summary(validate_peaks(net, rasters, cfg, onset_idx, pos_steps, batch),
                      is_pos, cfg.score_threshold)
    return s['tpr'], s['tnr'], s['bal']


@torch.no_grad()
def stream_peaks(net, rasters, clips_per_stream, seed=0, rows=512):
    """Each clip's peak readout when the clips are played as continuous streams.

    The clips go in one fixed shuffled order (``seed``), are cut into streams of
    ``clips_per_stream`` and joined end to end, and every stream runs from rest
    in a single forward call, so its state is its own past and nothing else.
    The result does not depend on the batch, on what ran before, or on the
    training configuration -- only on the network, the clips and the seed.
    Peaks come back in the clips' original order, and the network is left at
    rest.
    """
    was_training = net.training
    net.eval()
    n, n_t, n_in = rasters.shape
    order = torch.from_numpy(np.random.default_rng(seed).permutation(n)).to(rasters.device)
    peaks = torch.empty(n, device=rasters.device)

    full = (n // clips_per_stream) * clips_per_stream
    pieces = [(order[:full], clips_per_stream)]
    if full < n:
        pieces.append((order[full:], n - full))      # the remainder, one shorter stream
    for idx, length in pieces:
        streams = rasters[idx].reshape(-1, length * n_t, n_in)
        for i in range(0, len(streams), rows):
            net.reset_state()
            out, _, _ = net(streams[i:i + rows], record=False)
            v = out.to(rasters.device)[..., 0].reshape(-1, n_t)
            peaks[idx[i * length:i * length + len(v)]] = v.max(dim=1).values
    net.reset_state()
    if was_training:
        net.train()

    return peaks


def score_summary(peaks, is_pos, threshold):
    """Rates at the deployed threshold, and what the scores could do at any.

    The fixed-threshold numbers are what the chip would do. AUC and the best
    balanced accuracy over all thresholds say how well the network separates
    the classes regardless of where its readout level happens to sit, which
    moves between checkpoints by more than the separation does.
    """
    peaks = peaks.detach().float().cpu().numpy()
    pos = is_pos.detach().cpu().numpy().astype(bool)
    p, q = peaks[pos], peaks[~pos]
    tpr, tnr = float((p >= threshold).mean()), float((q < threshold).mean())

    # Mann-Whitney AUC with ties counted half
    q_sorted = np.sort(q)
    below = np.searchsorted(q_sorted, p, side='left')
    tied = np.searchsorted(q_sorted, p, side='right') - below
    auc = float((below + 0.5 * tied).sum() / (len(p) * len(q)))

    cand = np.unique(peaks)
    tpr_c = 1.0 - np.searchsorted(np.sort(p), cand, side='left') / len(p)
    tnr_c = np.searchsorted(q_sorted, cand, side='left') / len(q)
    best = int(np.argmax(tpr_c + tnr_c))

    return {'tpr': tpr, 'tnr': tnr, 'bal': 0.5 * (tpr + tnr), 'auc': auc,
            'best_bal': float(0.5 * (tpr_c[best] + tnr_c[best])),
            'best_threshold': float(cand[best]),
            'median_pos': float(np.median(p)), 'median_neg': float(np.median(q))}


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

    # The QAT state rides in model_state now that the fork keeps it in buffers;
    # this copy is only so a person reading a checkpoint can see it at a glance.
    if hasattr(model, 'qat_state'):
        checkpoint["qat_state"] = model.qat_state()

    # A fingerprint lets load_trained prove the network came back behaving as
    # it did here. It must never cost the weights: if taking it fails, say so
    # and save without it, since an unverified checkpoint beats a lost epoch.
    net_fn = (checkpoint.get("config") or {}).get("net_fn")
    if net_fn is not None:
        try:
            checkpoint["fingerprint"] = nets.fingerprint(net_fn, checkpoint["model_state"])
        except Exception as err:                       # noqa: BLE001
            print(f"  warning: no fingerprint for {Path(path).name}: {err}", flush=True)

    torch.save(checkpoint, path)

