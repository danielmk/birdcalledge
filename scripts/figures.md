# Paper figures: panels, sources, open choices

Each figure has its own script, `scripts/fig_<n>_<name>.py`. Each script writes `data/figures/fig_<n>_<name>.{pdf,svg,png}` and reads only saved results. The shared style is in `scripts/figstyle.py`: Arial at 7 pt, editable text (`pdf.fonttype 42`, `svg.fonttype none`), widths of 88 and 180 mm, and one colour per entity across all figures. The colours are v15 blue and BirdNET orange. Found, missed and false alarm are green, red and violet. Both colour sets pass the dataviz palette validator, with every pair compared.

Only the final model, v15, is shown. There is no ablation.

The operating threshold in every figure is `figstyle.THRESHOLD = 1.0`. The network was trained and quantised at this threshold, and the chip runs at it, so an output spike is an alarm. The tune-fold best threshold at epoch 2500, `figstyle.TUNE_THRESHOLD = 1.058`, is marked for reference in 2d and 3a.

## Figure 1: architecture and training (`fig_1_architecture.py`)

| Panel | Shows | Reads |
|---|---|---|
| a | Pipeline, drawn with the first found call of panel c (410.6–411.6 s): its spectrogram → AFE (16 channels, divisive normalisation) → its input spikes → 192 LIF → 64 → 64 → 64 → readout, 5 ms steps → the spiking readout potential against 1.0 with each reset drawn, the alarm shaded, and the readout's spikes → alarm | the same activity file as c (input spikes, readout, alarm runs) and the recording's audio for that second |
| b | Training schematic: BirdNET ≥ 0.8 candidates on OKEON clips, each checked by hand for a correctly aligned call; negatives; site folds; four clips stitched into one 10 s sequence. The quantisation ramp is left to figure 2 and the text | nothing (drawn); counts from `birdcalledge/folds.py` and the v15 log |
| c | 40 s of YACHOOP_20180606 (410–450 s): spectrogram with hand-marked calls found/missed, AFE input rate, spikes of all four hidden layers (each bracketed on the left), readout of the spiking readout neuron: its potential with each reset, and its spikes; alarms are its merged spike bursts | `data/figures/source/activity_<v15>_YACHOOP_20180606_060000_410.npz` |

Panels a and c are the only panels whose data came from running a network, and both read the same saved run. `--compute-activity` runs v15 once and writes the source file; normal runs only read it. That run reproduced the saved trace exactly (max difference 0). It also runs v15 a second time with a spiking readout (`output='spikes'`, `threshold_out=1.0`), which fires at the threshold and subtracts it, as on the chip. Both readout rows draw this spiking readout; the recorded potential is the value after the reset, so each spike is drawn as the rise to that value plus 1.0 and the drop back. The non-resetting trace is still saved (`readout`) and is what figure 3 scores. In this window all 192 readout spikes fall inside the six alarm stretches, in bursts of 25–45, with none elsewhere. The input row of c is the input spike rate (50 ms window, channel median subtracted), not individual spikes; the LIF rows and the input in a are individual spikes. The window is picked from the saved trace with `plot_spiking_example.pick_window`. Its rule is the 40 s with the most calls, at least two found and two missed.

## Table 1: site folds (`table_1_folds.py`)

One row per site, grouped by role (train folds 0, 1, 3, then tune 4, then test 2), with a total per fold and for all training folds. Columns: kingfisher clips, species negatives and context negatives (2.5 s clips), and for test sites the annotated recordings, hours and calls. Writes `data/figures/table_1_folds.{csv,md,tex}`. Reads `data/dataset_folds.h5`, `annotated_v15.csv` and `birdcalledge/folds.py`. The training totals (3447, 2184 and 1833) match v15's log. The test fold's clips are not used by the network.

## Figure 2: learning curves (`fig_2_training.py`)

| Panel | Shows | Reads |
|---|---|---|
| a | Training loss per epoch (raw and 50-epoch mean) | `data/loss/synnetqatv15_stitch4_loss.npy` |
| b–d | Held-out tune-fold ROC AUC, best balanced accuracy and best threshold, every 25 epochs. Each is measured on streams of 8 clips run from rest, the way the device runs | `data/loss/synnetqatv15_stitch4_history.json` (`held_out[*].stream`) |

## Figure 3: field validation (`fig_3_validation.py`)

| Panel | Shows | Reads |
|---|---|---|
| a | Calls found vs false alarms per hour over the threshold sweep, at 5 ms resolution (onset rule). 1.0 is marked: 28.8 % found, 40 false alarms/h. 1.058 (tune fold) is marked smaller | `data/evaluation/annotated_v15.csv` |
| b | Share of calls found by call SNR at 1.0 (4 dB bins, 95 % Wilson intervals, n per bin) | `annotated_<v15>_trace.npz` scored with `evaluate_annotated.classify`, `annotated_v14_2500_call_snr.csv` (`snr_ds`) |
| c | Per site at 1.0: share of calls found and false alarms per hour, with recordings as dots | `annotated_v15.csv` |
| d | Detection latency at 1.0: for each found call, the first finding alarm's start minus the hand-marked call start (40 ms bins), with the same calls' lengths as an outline. Median 163 ms; 98 % of found calls alarm before the call ends. Capped by the matching rule (an alarm counts up to 1 s after the call ends), and network time only, without any chip delay | `annotated_<v15>_trace.npz` scored with `evaluate_annotated.classify`, `data/annotations/` |

The hand quality rating is used only to check that each positive clip holds a correctly aligned call (rating 0 is dropped, 1–3 kept). It does not restrict training or testing by loudness, so no figure shows it; loudness is the measured SNR. 3 annotated calls have no SNR and are left out of 3b.

The per-call SNR file has "v14" in its name, but the SNR it holds belongs to the calls, not to the model. Only its `snr_ds` column is used.

## Figure 4: BirdNET (`fig_4_birdnet.py`)

| Panel | Shows | Reads |
|---|---|---|
| a–c | BirdNET 3.0 vs v15 on the same 3 s windows (1 s hop): all calls, audible ≥ 21 dB, bouts; v15 at 5 ms dashed; 10/h line; open circles mark BirdNET 0.8 and v15 1.0 | `compare_birdnet3.0_hop1_vs_<v15>.csv` (`--hop 3` for the hop-3 table) |

The 1 s hop is the decided choice: it is how BirdNET was run and gives BirdNET its strongest result. BirdNET's default 3 s hop belongs in one sentence of the methods or a supplementary panel (`--hop 3` draws `fig_4_birdnet_hop3.*`). At 0.8, the 3 s hop finds 28 % of calls at 0.7 false alarms/h, against 40 % at 2.5/h with the 1 s hop. At ≤ 10 false alarms/h, BirdNET's best is 65 % against 69 %, and v15's is 20 % with either hop.

## Figure 5: deployment (`fig_5_deployment.py`)

There is no chip data yet, so every panel is a labelled placeholder that names the file it will read. Once that file exists, the panel draws itself from it.

| Panel | Shows | Reads |
|---|---|---|
| a | Chip readout over simulated readout, the 40 s with the most alarms | `data/xylo/accelerated_chip_<v15>/annotated_trace.npz`, `meta.json` and the simulation trace |
| b | Per recording, the share of steps where chip and simulation fall on opposite sides of the threshold, and the minimum r | the same run's `chip_vs_sim.csv` |
| c | Calls found vs false alarms per hour for chip and simulation, on the recordings the chip ran whole | the same run's `annotated_trace.npz` |
| d | Power per rail (IO, analogue, digital), idle vs during playback | `data/xylo/idle.npz` and the newest `data/xylo/realtime_*.npz` (`--idle`, `--playback`) |

Not drawn yet: the delay the chip adds to figure 3d's latency. It would be each call's chip alarm time in the real-time playback minus its simulated alarm time, and needs that run to record alarm timestamps against the audio.

`--accelerated data/xylo/test_torch --name fig_5_deployment_TEST_torch` exercises panels a and b on the torch smoke-test run, and each panel is stamped "torch backend, not the chip".

## Decided

**Example window (1c).** There is one example: YACHOOP, the best site at 59 % found. It shows 6 found, 3 missed and 0 false alarms. No second example from KEMINFR is drawn. If a reviewer asks, more activity windows can go into the supplement. `--start` picks another window in the same recording; another recording needs a `FILE` change.

There are no open figure choices.
