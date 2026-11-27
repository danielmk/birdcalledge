# -*- coding: utf-8 -*-
"""
Turning the stored dataset into the tensors training consumes.

Rasters are the encoded audio as the chip sees it; labels are the target the
readout is asked to match. Both are built once for the whole split and indexed
per batch.
"""
import numpy as np
import torch
from rockpool.timeseries import TSEvent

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


def build_all_rasters(train, t_stop, dt, size_in):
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


def build_all_labels(train, species, n_steps, dt, size_out, label_amplitude=1.0):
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
