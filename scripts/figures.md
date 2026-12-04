# Paper figures: panels, sources, open choices

Each figure has its own script, `scripts/fig_<n>_<name>.py`. Each script writes `data/figures/fig_<n>_<name>.{pdf,svg,png}` and reads only saved results. The shared style is in `scripts/figstyle.py`: Arial at 7 pt, editable text (`pdf.fonttype 42`, `svg.fonttype none`), widths of 88 and 180 mm, and one colour per entity across all figures. The colours are v15 blue, BirdNET orange and v14 aqua. Found, missed and false alarm are green, red and violet. Both colour sets pass the dataviz palette validator, with every pair compared.

The operating threshold in every figure is `figstyle.THRESHOLD = 1.058`. It is the tune-fold stream threshold at v15 epoch 2500, read from the run history.

## Figure 1: architecture and training (`fig_1_architecture.py`)

| Panel | Shows | Reads |
|---|---|---|
| a | Pipeline schematic: audio → AFE (16 channels, divisive normalisation) → 16 → 192 LIF → 64 → 64 → 64 → readout, 5 ms steps → readout vs threshold → alarm | nothing (drawn) |
| b | Training schematic: BirdNET ≥ 0.8 candidates on OKEON clips, rated by hand; negatives; site folds; v14 single clip vs v15 four stitched clips; QAT ramp 0 → 1500, held to 2500 | nothing (drawn); counts from `birdcalledge/folds.py` and the v15 log |
| c | 40 s of YACHOOP_20180606 (410–450 s): spectrogram with hand-marked calls found/missed, AFE input rate, spikes of all four hidden layers, readout vs 1.058 | `data/figures/source/activity_<v15>_YACHOOP_20180606_060000_410.npz` |

Panel c is the only panel whose data came from running a network. `--compute-activity` runs v15 once and writes the source file; normal runs only read it. That one run reproduced the saved trace exactly (max difference 0). The window is picked from the saved trace with `plot_spiking_example.pick_window`. Its rule is the 40 s with the most calls, at least two found and two missed.

## Figure 2: learning curves (`fig_2_training.py`)

| Panel | Shows | Reads |
|---|---|---|
| a | Training loss per epoch (raw and 50-epoch mean), v15 and v14 | `data/loss/synnetqatv1{5_stitch4,4_wide4}_loss.npy` |
| b–d | Held-out tune-fold ROC AUC, best balanced accuracy and best threshold; v15 on streams (solid) and on clips (dashed); v14 on clips only | `data/loss/synnetqatv15_stitch4_history.json` (`held_out`), `data/v14_curve.npz` |

## Figure 3: field validation and BirdNET (`fig_3_validation.py`)

| Panel | Shows | Reads |
|---|---|---|
| a | Calls found vs false alarms per hour over the threshold sweep, v15 and v14, at 5 ms resolution (onset rule); 1.058 marked: 24 % found, 26 false alarms/h | `data/evaluation/annotated_v15.csv`, `annotated_v14.csv` |
| b | Share of calls found by call SNR (4 dB bins, 95 % Wilson intervals, n per bin); below it, the median and IQR SNR of each human quality rating (q1 18, q2 29, q3 39 dB) | `annotated_<v15>_trace.npz` scored with `evaluate_annotated.classify`, `annotated_v14_2500_call_snr.csv` (`snr_ds`), `data/dataset_folds.h5` (`quality_rating`, `snr_db`) |
| c | Per site at 1.058: share of calls found and false alarms per hour, with recordings as dots | `annotated_v15.csv` |
| d–f | BirdNET 3.0 vs v15 on the same 3 s windows (1 s hop): all calls, audible ≥ 21 dB, bouts; v15 at 5 ms dashed; 10/h line | `compare_birdnet3.0_hop1_vs_<v15>.csv` (`--hop 3` for the hop-3 table) |

## Figure 4: deployment (`fig_4_deployment.py`)

There is no chip data yet, so every panel is a labelled placeholder that names the file it will read. Once that file exists, the panel draws itself from it.

| Panel | Shows | Reads |
|---|---|---|
| a | Chip readout over simulated readout, the 40 s with the most alarms | `data/xylo/accelerated_chip_<v15>/annotated_trace.npz`, `meta.json` and the simulation trace |
| b | Per recording, the share of steps where chip and simulation fall on opposite sides of the threshold, and the minimum r | the same run's `chip_vs_sim.csv` |
| c | Calls found vs false alarms per hour for chip and simulation, on the recordings the chip ran whole | the same run's `annotated_trace.npz` |
| d | Power per rail (IO, analogue, digital), idle vs during playback | `data/xylo/idle.npz` and the newest `data/xylo/realtime_*.npz` (`--idle`, `--playback`) |

`--accelerated data/xylo/test_torch --name fig_4_deployment_TEST_torch` exercises panels a and b on the torch smoke-test run, and each panel is stamped "torch backend, not the chip". Panel c needs whole recordings. The test run has only 120 s, so panel c stays a placeholder there.

## Open choices

1. **Operating threshold: claims-relevant.** Figures 1c, 3b and 3c use the tune-fold threshold 1.058, where v15 finds 23.6 % of calls at 26 false alarms/h. The headline numbers so far quote 1.0, where v15 finds 28.8 % at 40/h and runs at the chip's trained threshold. The paper should give one operating point consistently.
2. **v14 learning curve.** v14 predates the run history, so it has no stream metric. Its clip-level tune curve, every 250 epochs, comes from `data/v14_curve.npz`, and no script in the repo generates that file. A stream curve for v14 would need one evaluation pass of its 11 checkpoints on the tune fold. That pass runs networks, but does no training.
3. **Training loss (2a).** v14 takes its loss over single clips and v15 over four-clip sequences, so the two levels may not compare. I have not checked this in `losses.py`. The panel could be dropped.
4. **BirdNET window hop.** Panels 3d–f use the 1 s hop, which is how BirdNET was run. `--hop 3` draws BirdNET's default instead (`fig_3_validation_hop3.*`).
5. **Markers in 3d–f.** Open circles mark BirdNET 0.8 (the survey threshold) and v15 at 1.06, the nearest point on the comparison grid to 1.058.
6. **Figure split.** Figure 3 holds both validation (a–c) and the BirdNET comparison (d–f). They could be split into two figures, which would make deployment figure 5.
7. **Example window (1c).** The automatic pick lands on YACHOOP, the best site at 56 % found. It shows 6 found, 3 missed and 0 false alarms. A second example from KEMINFR, the failure site, would be more representative. `--start` picks another window in the same recording; another recording needs a `FILE` change.
8. **Quality-rating ranges (3b)** pool all labelled positives across the five folds (3656, 1754 and 446 clips for q1–q3). The 3 annotated calls without a dataset SNR are left out of 3b.
