# -*- coding: utf-8 -*-
"""
What the training loop minimises.

The detection terms score a sample the way deployment reads it -- pooled over
time, compared against a threshold -- rather than per timestep. The activity
terms hold the hidden layers in a firing regime the chip can keep up with:
worst-case cycle cost at dt=5ms leaves only about 14% headroom, so sparsity is
a deployment requirement and not only an energy one.
"""
import numpy as np
import torch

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
