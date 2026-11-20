# -*- coding: utf-8 -*-
"""
Detection latency of the deployed networks, measured on the accelerated-time
hardware recordings.

Every test sample is aligned such that the labelled call onset falls at
`T_ONSET` = 1.0 s (see process_sample_extraction.py). The latency of a detection
is therefore the time from that onset to the first output spike emitted at or
after it:

    latency = (first_spike_idx - onset_idx) * dt

Only true positives contribute a latency; call samples that never produce a
spike after the onset are counted as misses and excluded from the latency
statistics (they are reported separately as the detection rate, so the latency
is not silently computed on a biased subset). Noise samples are ignored here --
their false positives are quantified in evaluate_accelerated_time_output.py.

Each network was deployed five times, but the Xylo digital SNN core is
deterministic: given the same input raster and configuration it returns a
bit-identical spike train. The script checks this explicitly and, when the runs
agree, reports latencies from a single run so that n is the number of test
calls (205) rather than five copies of it. Run-to-run variability is real for
the power measurement (analog domain) but not for the spike timing.

The accelerated-time NPZ files contain
  - output    : (n_runs, n_samples, n_timesteps, n_channels) binary spikes
  - thresholds: (n_runs,) readout threshold of each run
  - recs      : per-sample power recordings (unused here)
and the sample axis is in the same order as the test split of dataset_split.h5,
so labels can be taken straight from the HDF5 file.

Outputs
  data/detection_latency.npz  : per-sample latencies and summary per network
  data/detection_latency.pdf  : ECDF and per-network distribution
"""

import numpy as np
import matplotlib.pyplot as plt
import tables
from pathlib import Path

import birdcalledge

plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['pdf.fonttype'] = 42  # embed TrueType so text stays editable in Illustrator
plt.rcParams.update({'font.size': 16})
plt.rcParams['font.family'] = 'Arial'

"""HYPERPARAMETERS"""
results_dir = Path(__file__).parent.parent / 'data'
dataset_path = results_dir / 'dataset_split.h5'

T_STOP = 2.504    # sample duration (s), must match the deployment runs
T_ONSET = 1.0     # labelled call onset within each sample (s)
KNOWN_DT = (1e-3, 5e-3)  # candidate network time steps used for deployment

CROSSNET_FILES = {
    'SynNetQATv2 Pretraining': results_dir / 'accelerate_time_deployment_synnetqatv2_pretraining_checkpoint_epoch_2000.npz',
    'SynNetQATv2 QAT':         results_dir / 'accelerate_time_deployment_synnetqatv2_from_checkpoint_2000_epoch_2000.npz',
    'SynNetQATv6 QAT':         results_dir / 'accelerate_time_deployment_synnetqatv6_QAT_epoch_2000.npz',
    'SynNetQATv3 QAT':         results_dir / 'accelerate_time_deployment_synnetqatv3_from_checkpoint_2000_epoch_1500.npz',
}


def infer_dt(n_timesteps, t_stop=T_STOP, candidates=KNOWN_DT):
    """Recover the network dt from the number of recorded time steps.

    Rasters are built with TSEvent.raster(dt, t_start=0, t_stop=t_stop), which
    yields ceil(t_stop / dt) bins, so the dt is identifiable from the shape.
    """
    for dt in candidates:
        if int(np.ceil(round(t_stop / dt, 9))) == n_timesteps:
            return dt
    raise ValueError(
        f"Cannot infer dt for {n_timesteps} time steps over {t_stop} s; "
        f"tried {candidates}. Add the correct dt to KNOWN_DT."
    )


def load_test_call_metadata(path):
    """Return (y_true, call_duration) for the test split, in file order."""
    y_true, _ = birdcalledge.datastructure.load_test_labels(path)
    with tables.open_file(path, mode="r") as dst:
        call_duration = dst.root.test.samples.col("call_duration")
    return y_true, np.asarray(call_duration, dtype=float)


def first_spike_latencies(spikes, dt, onset_idx):
    """Latency (s) to the first spike at or after `onset_idx`, per sample.

    Parameters
    ----------
    spikes : array (n_samples, n_timesteps, n_channels)
    dt : float
    onset_idx : int

    Returns
    -------
    latency : array (n_samples,) of float, np.nan where no spike occurred.
    """
    post = np.asarray(spikes)[:, onset_idx:, 0] > 0
    detected = post.any(axis=1)

    latency = np.full(post.shape[0], np.nan)
    latency[detected] = post[detected].argmax(axis=1) * dt
    return latency


def summarize(latencies):
    """Median / IQR / percentile summary of a pooled latency sample (in ms)."""
    lat_ms = np.asarray(latencies) * 1e3
    return {
        'n':      int(lat_ms.size),
        'median': float(np.median(lat_ms)),
        'mean':   float(np.mean(lat_ms)),
        'std':    float(np.std(lat_ms)),
        'q25':    float(np.percentile(lat_ms, 25)),
        'q75':    float(np.percentile(lat_ms, 75)),
        'p10':    float(np.percentile(lat_ms, 10)),
        'p90':    float(np.percentile(lat_ms, 90)),
        'min':    float(np.min(lat_ms)),
        'max':    float(np.max(lat_ms)),
    }


y_true, call_duration = load_test_call_metadata(dataset_path)
call_idx = np.flatnonzero(y_true == 1)

results = {}

for name, path in CROSSNET_FILES.items():
    data = np.load(path, allow_pickle=True)
    output = data['output']            # (n_runs, n_samples, n_timesteps, n_channels)
    thresholds = np.asarray(data['thresholds'])

    n_runs, n_samples, n_timesteps, _ = output.shape
    if n_samples != y_true.size:
        raise ValueError(
            f"{name}: {n_samples} deployed samples but {y_true.size} test labels."
        )

    dt = infer_dt(n_timesteps)
    onset_idx = int(round(T_ONSET / dt))

    # (n_runs, n_calls): latency of every call sample in every deployment run
    lat_runs = np.array([
        first_spike_latencies(output[run][call_idx], dt, onset_idx)
        for run in range(n_runs)
    ])

    detected = ~np.isnan(lat_runs)

    # The digital core is deterministic, so the five runs are expected to be
    # bit-identical. Only average over runs if they are not.
    runs_identical = all(
        np.array_equal(output[0], output[run]) for run in range(1, n_runs)
    )
    if runs_identical:
        lat_used = lat_runs[0]
        det_used = detected[0]
    else:
        lat_used = np.nanmean(lat_runs, axis=0)   # mean latency per call sample
        det_used = detected.any(axis=0)

    lat_valid = lat_used[det_used]

    # Was the first spike emitted while the call was still going on?
    within_call = (lat_used <= call_duration[call_idx]) & det_used

    # Some call samples already contain output spikes in the 1 s baseline
    # window that precedes the labelled onset -- either because the readout was
    # still active from an earlier call in the same recording, or because the
    # envelope-based onset label lags the acoustic start of the call. For those
    # samples the "first spike after onset" underestimates the true response
    # time, so the latency is also reported on the clean-baseline subset.
    pre_onset_active = (np.asarray(output[0])[call_idx, :onset_idx, 0] > 0).any(axis=1)
    clean = det_used & ~pre_onset_active
    lat_clean = lat_used[clean]

    results[name] = {
        'dt':                 dt,
        'thresholds':         thresholds,
        'n_runs':             n_runs,
        'n_calls':            call_idx.size,
        'runs_identical':     runs_identical,
        'latency_runs':       lat_runs,      # (n_runs, n_calls), NaN = miss
        'latency_per_call':   lat_used,      # (n_calls,), NaN = miss
        'latency_valid':      lat_valid,     # detections only
        'latency_clean':      lat_clean,     # detections with a silent baseline
        'pre_onset_active':   pre_onset_active,
        'detection_rate':     float(det_used.mean()),
        'within_call_rate':   float(within_call.sum() / max(det_used.sum(), 1)),
        'pre_onset_rate':     float(pre_onset_active.mean()),
        'summary':            summarize(lat_valid),
        'summary_clean':      summarize(lat_clean) if lat_clean.size else None,
    }

    s = results[name]['summary']
    print(f"\n{name}  (dt = {dt*1e3:.0f} ms, thresholds = {np.unique(thresholds)})")
    print(f"  deployment runs        : {n_runs}"
          f"  ({'bit-identical, using run 0' if runs_identical else 'differ, averaged'})")
    print(f"  detection rate         : {results[name]['detection_rate']*100:.1f} %"
          f"  ({int(det_used.sum())} / {call_idx.size} calls)")
    print(f"  first spike within call: {results[name]['within_call_rate']*100:.1f} % of detections")
    print(f"  latency median [IQR]   : {s['median']:.1f} ms "
          f"[{s['q25']:.1f}, {s['q75']:.1f}]  (n = {s['n']})")
    print(f"  latency mean +- SD     : {s['mean']:.1f} +- {s['std']:.1f} ms")
    print(f"  latency 10th-90th pct  : {s['p10']:.1f} - {s['p90']:.1f} ms")
    print(f"  latency range          : {s['min']:.1f} - {s['max']:.1f} ms")
    print(f"  spikes before onset in : {int(pre_onset_active.sum())} / {call_idx.size} calls "
          f"({results[name]['pre_onset_rate']*100:.1f} %)")
    sc = results[name]['summary_clean']
    if sc is not None:
        print(f"  latency, silent baseline: {sc['median']:.1f} ms "
              f"[{sc['q25']:.1f}, {sc['q75']:.1f}]  (n = {sc['n']})")

np.savez(
    results_dir / 'detection_latency.npz',
    results=results,
    t_onset=T_ONSET,
    t_stop=T_STOP,
    allow_pickle=True,
)
print(f"\nSaved {results_dir / 'detection_latency.npz'}")

"""FIGURE"""
names = list(results.keys())
colors = birdcalledge.config.colors_qual

fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

# Panel 1: ECDF of detection latency, pooled over runs and samples
for i, name in enumerate(names):
    lat_ms = np.sort(results[name]['latency_valid']) * 1e3
    ecdf = np.arange(1, lat_ms.size + 1) / lat_ms.size
    axes[0].step(lat_ms, ecdf, where='post', color=colors[i], lw=2, label=name)

axes[0].set_xlabel('Detection latency (ms)')
axes[0].set_ylabel('Cumulative fraction of detections')
axes[0].set_ylim(0, 1)
axes[0].set_xlim(left=0)
axes[0].legend(fontsize=11)

# Panel 2: distribution per network
data_list = [results[name]['latency_valid'] * 1e3 for name in names]

bp = axes[1].boxplot(data_list, patch_artist=True)
for i, patch in enumerate(bp['boxes']):
    patch.set_facecolor(colors[i])
    patch.set_edgecolor(colors[i])
for median in bp['medians']:
    median.set_color('black')
for i, whisker in enumerate(bp['whiskers']):
    whisker.set_color(colors[i // 2])
for i, cap in enumerate(bp['caps']):
    cap.set_color(colors[i // 2])
for i, flier in enumerate(bp['fliers']):
    flier.set_markeredgecolor(colors[i])

axes[1].set_xticks(range(1, len(names) + 1))
axes[1].set_xticklabels(names, rotation=15, ha='right')
axes[1].set_ylabel('Detection latency (ms)')
axes[1].set_ylim(bottom=0)

fig.savefig(results_dir / 'detection_latency.pdf')
fig.savefig(results_dir / 'detection_latency.png', dpi=200)
print(f"Saved {results_dir / 'detection_latency.pdf'}")
print(f"Saved {results_dir / 'detection_latency.png'}")

plt.show()
