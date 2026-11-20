# -*- coding: utf-8 -*-
"""
Panel 1: Detection latency per network (ms), from the accelerated-time
         recordings. Only call samples whose readout was silent during the 1 s
         baseline preceding the labelled onset are included, because a readout
         that is already active underestimates the true response time.
Panel 2: Mean energy per inference vs. mean balanced test accuracy.

Panel 1 requires data/detection_latency.npz, written by
scripts/evaluate_detection_latency.py -- run that first.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import birdcalledge

plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['pdf.fonttype'] = 42  # embed TrueType so text stays editable in Illustrator
plt.rcParams.update({'font.size': 16})
plt.rcParams['font.family'] = 'Arial'

results_dir = Path(__file__).parent.parent / 'data'

# Files with multiple samples at a fixed threshold
# TODO: add synnetqatv2_pretraining and synnetqatv2_QAT once deployed at fixed threshold
CROSSNET_FILES = {
    'SynNetQATv2 Pretraining': results_dir /'confusion_metric_accelerated_time_synnetqatv2_pretraining_checkpoint_epoch_2000.npz',
    'SynNetQATv2 QAT': results_dir / 'confusion_metric_accelerated_time_synnetqatv2_from_checkpoint_2000_epoch_2000.npz',
    'SynNetQATv6 QAT': results_dir / 'confusion_metric_accelerated_time_synnetqatv6_QAT_epoch_2000.npz',
    'SynNetQATv3 QAT': results_dir / 'confusion_metric_accelerated_time_synnetqatv3_from_checkpoint_2000_epoch_1500.npz'
}

LATENCY_FILE = results_dir / 'detection_latency.npz'

POWER_KEYS = ['io_power', 'analog_power', 'digital_power']


def energy_by_run_mJ(recs):
    """Return a list of per-sample energy arrays (mJ), one array per run.

    recs is shaped (n_runs, n_samples). Per-inference energy is
    mean total power (W) x inference duration (s), converted to mJ.
    """
    runs = []
    for run_recs in recs:
        sample_energies = []
        for rec in run_recs:
            total_power_W = sum(np.mean(rec[k]) for k in POWER_KEYS)
            duration_s = float(np.asarray(rec['inf_duration']))
            sample_energies.append(total_power_W * duration_s * 1e3)
        runs.append(np.array(sample_energies))
    return runs


# --- Load cross-network data ---
crossnet_results = {}
for name, path in CROSSNET_FILES.items():
    data = np.load(path, allow_pickle=True)
    energy_runs = energy_by_run_mJ(data['recs'])
    energy_samples = np.concatenate(energy_runs)          # all single samples
    energy_per_run = np.array([r.mean() for r in energy_runs])  # per-run means (n=5)
    balanced_accuracy = np.array(data['test_metrics'].item()['balanced_accuracy'])
    crossnet_results[name] = {
        'energy_samples':     energy_samples,
        'mean_energy':        np.mean(energy_per_run),
        'std_energy':         np.std(energy_per_run),
        'mean_balanced_acc':  np.mean(balanced_accuracy),
        'std_balanced_acc':   np.std(balanced_accuracy),
    }

names = list(crossnet_results.keys())

# --- Load detection latency (clean-baseline subset) ---
if not LATENCY_FILE.exists():
    raise FileNotFoundError(
        f"{LATENCY_FILE} not found. Run scripts/evaluate_detection_latency.py first."
    )

latency_results = np.load(LATENCY_FILE, allow_pickle=True)['results'].item()

missing = [n for n in names if n not in latency_results]
if missing:
    raise KeyError(
        f"No latency data for {missing}. The network names in CROSSNET_FILES must "
        f"match those in evaluate_detection_latency.py."
    )

# Latencies in ms, restricted to detections with a silent pre-onset baseline.
latency_ms = {n: latency_results[n]['latency_clean'] * 1e3 for n in names}

print("Detection latency (silent-baseline detections only):")
for name in names:
    lat = latency_ms[name]
    print(f"  {name:24s} n = {lat.size:3d}  "
          f"median = {np.median(lat):6.1f} ms  "
          f"mean = {np.mean(lat):6.1f} +- {np.std(lat):5.1f} ms  "
          f"IQR = [{np.percentile(lat, 25):.1f}, {np.percentile(lat, 75):.1f}] ms")

# --- Figure ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

# Panel 1: detection latency per network (silent-baseline detections)
data_list = [latency_ms[n] for n in names]

colors = birdcalledge.config.colors_qual
bp = axes[0].boxplot(data_list, patch_artist=True)
for i, patch in enumerate(bp['boxes']):
    patch.set_facecolor(colors[i])
    patch.set_edgecolor(colors[i])
for i, median in enumerate(bp['medians']):
    median.set_color('black')
# whiskers and caps come in pairs (two per box)
for i, whisker in enumerate(bp['whiskers']):
    whisker.set_color(colors[i // 2])
for i, cap in enumerate(bp['caps']):
    cap.set_color(colors[i // 2])
for i, flier in enumerate(bp['fliers']):
    flier.set_markeredgecolor(colors[i])

axes[0].set_xticks(range(1, len(names) + 1))
axes[0].set_xticklabels(names, rotation=15, ha='right')
axes[0].set_ylabel('Detection latency (ms)')
axes[0].set_ylim(bottom=0)

# Panel 2: energy vs. accuracy scatter (one point per condition)
for i, name in enumerate(names):
    res = crossnet_results[name]
    color = colors[i]
    axes[1].scatter(
        res['mean_balanced_acc'], res['mean_energy'],
        s=100, color=color, label=name,
    )

axes[1].set_xlabel('Mean balanced test accuracy')
axes[1].set_ylabel('Mean energy per inference (mJ)')
axes[1].set_ylim(bottom=0)
axes[1].legend(fontsize=11)

# Save as PDF: Illustrator opens this with correct, editable text
fig.savefig(results_dir / 'power_usage.pdf')
fig.savefig(results_dir / 'power_usage.png', dpi=200)

plt.show()
