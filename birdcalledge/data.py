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

#: the band the Ruddy Kingfisher call sits in, and the band every sample's
#: onset was detected in (process_sample_extraction.py)
CALL_BAND = (1200.0, 2500.0)


def call_snr_db(audio, sr, call_duration, time_pre=1.0, band=CALL_BAND,
                smooth_ms=20, percentile=95):
    """How far a call stands above the noise it sits in, in decibels.

    This replaces the hand quality rating as the difficulty axis. The rating
    was doing two jobs at once: deciding whether the sample really is a
    correctly aligned Ruddy Kingfisher, which only a person can do, and
    deciding how hard it is to hear, which is a measurement. Measured on 400
    samples per level, this number reproduces the second job almost exactly
    (quality 2+ against quality 1, AUC 0.94) and not the first (quality 1
    against quality 0, AUC 0.67), which is the expected result if level 0 is
    about correctness and levels 1 to 3 are about loudness.

    Having it as a number rather than an ordinal matters for three reasons: it
    exists for every sample instead of the third that were rated, it is the
    same for every rater, and it lets detection be reported as a function of
    difficulty rather than as one accuracy on a subset somebody judged easy.

    Every window stores time_pre seconds before the onset, so the noise floor
    is read from the sample itself: the median of the band envelope before the
    call, against a high percentile of the envelope during it. The percentile
    rather than the maximum keeps a single click from setting the level.
    """
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import butter, sosfiltfilt

    x = np.asarray(audio, dtype=np.float64)
    sos = butter(4, list(band), btype='band', fs=sr, output='sos')
    env = uniform_filter1d(np.abs(sosfiltfilt(sos, x)),
                           max(1, int(smooth_ms * 1e-3 * sr)))

    # stop a little short of the onset, so a call that starts marginally early
    # cannot raise its own noise floor
    pre = env[:max(1, int(0.9 * time_pre * sr))]
    i0 = int(time_pre * sr)
    i1 = min(len(env), i0 + int(max(float(call_duration), 0.1) * sr))
    call = env[i0:i1]

    if len(pre) < 10 or len(call) < 10:
        return float('nan')

    floor = np.median(pre)
    if not floor > 0:
        return float('nan')

    return float(20 * np.log10(np.percentile(call, percentile) / floor))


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
