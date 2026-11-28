# -*- coding: utf-8 -*-
"""
Choosing what goes in a batch.

Negatives come in three kinds -- plain noise, context windows from the same
soundscapes as the calls, and other species -- and they are drawn stratum by
stratum so the mix is held fixed rather than left to the prevalence in the
file. Species negatives can be weighted further, which is how the cicada gets
its share.
"""
import collections
import json

import numpy as np
import torch

from . import okinawa
from .data import CONTEXT_SPECIES, NOISE_SPECIES, is_target

# The fallback draw when a caller passes no generator. Training passes its
# own, seeded from cfg.batch_seed, so runs reproduce.
rng = np.random.default_rng()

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


def species_sampling_weights(species, idx, weights, pool_off_range=False):
    """Per-sample draw probabilities that give each species its weighted share.

    The weights are per species, so each one is spread over however many samples
    that species contributed: a species capped at 150 windows and one with 20 get
    the share the weight asks for either way. A species the weight file does not
    mention keeps a small floor rather than dropping out of training entirely.

    With pool_off_range, the species BirdNET could not have heard in Okinawa are
    treated as a single class instead of as themselves. Their clips are real
    local sound and belong in training, but their *names* are misidentifications,
    so weighting them by species prevalence weights by the shape of BirdNET's
    errors. See birdcalledge.okinawa.
    """
    if len(idx) == 0:
        return None

    names = species[idx]

    if pool_off_range:
        names = okinawa.pool_off_range(names)
        weights = okinawa.pool_weights(weights)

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
