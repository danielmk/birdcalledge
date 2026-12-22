# Paper figures: panels, sources, open choices

Each figure has its own script, `scripts/fig_<n>_<name>.py`. Each script writes `data/figures/fig_<n>_<name>.{pdf,svg,png}` and reads only saved results. The shared style is in `scripts/figstyle.py`: Arial at 7 pt, editable text (`pdf.fonttype 42`, `svg.fonttype none`), widths of 88 and 180 mm, and one colour per entity across all figures. The colours are network blue and BirdNET orange. Found, missed and false alarm are green, red and violet. Both colour sets pass the dataviz palette validator, with every pair compared.

Only the final model, v18 (`synnetqatv18_stitch4_epoch_2500.pt`), is shown. There is no ablation. v18 is 16 → 128 → 64 → 64 → 64 → 1: 320 hidden neurons and 16384 hidden synapses of the chip's 31744. XyloAudio 3 has input weights for only 128 hidden neurons, so the earlier v15 (192 wide) could not run on the chip; Rockpool's mapper keeps the first 128 and only warns. v18 is v16's network and recipe (stitch 4, 2500 steps, quantisation ramp to step 1500) trained from step 1500 in the chip's own arithmetic (`qat_chip_dynamics`: integer states, bit-shift decays, the one-step delay on hidden spikes). The trained network and XyloSim are therefore bit-exact (2,015,992 of 2,015,992 readout steps equal). v15, v16 and v17 appear in no figure. The figure scripts name the model in one place, `figstyle.NET` (with `RUN` and `NAME`).

The operating threshold in every figure is `figstyle.THRESHOLD = 1.126`, the same as `xylo_deploy.THRESHOLD`. It is the tune-fold stream threshold with the best balanced accuracy at epoch 2500, chosen as v16's was. On the chip it is readout threshold 851 at readout scale 755.149. The readout fires and resets there, so an output spike is an alarm. The threshold the network was trained at, `figstyle.TRAINED_THRESHOLD = 1.0`, is marked for reference in 2d and 3a.

## Figure 1: architecture and training (`fig_1_architecture.py`)

| Panel | Shows | Reads |
|---|---|---|
| a | Pipeline, drawn with the first found call of panel c (410.6–411.6 s): its spectrogram → AFE (16 channels, divisive normalisation) → its input spikes → 128 LIF → 64 → 64 → 64 → readout, 5 ms steps → the spiking readout potential against 1.126 with each reset drawn, the alarm shaded, and the readout's spikes → alarm | the same activity file as c (input spikes, readout, alarm runs) and the recording's audio for that second |
| b | Training schematic: BirdNET ≥ 0.8 candidates on OKEON clips, each checked by hand for a correctly aligned call; negatives; site folds; four clips stitched into one 10 s sequence. The quantisation ramp is left to figure 2 and the text | nothing (drawn); counts from `birdcalledge/folds.py` and the training log |
| c | 40 s of YACHOOP_20180606 (410–450 s): spectrogram with hand-marked calls found/missed, AFE input rate, spikes of all four hidden layers (each bracketed on the left), readout of the spiking readout neuron: its potential with each reset, and its spikes; alarms are its merged spike bursts | `data/figures/source/activity_<v18>_YACHOOP_20180606_060000_410.npz` |

Panels a and c are the only panels whose data came from running a network, and both read the same saved run. `--compute-activity` runs v18 once and writes the source file; normal runs only read it. That run reproduced the saved trace exactly (max difference 0). It also runs v18 a second time with a spiking readout (`output='spikes'`, `threshold_out=1.126`), which fires at the threshold and subtracts it, as on the chip. Both readout rows draw this spiking readout; the recorded potential is the value after the reset, so each spike is drawn as the rise to that value plus 1.126 and the drop back. The non-resetting trace is still saved (`readout`) and is what figure 3 scores. In this window all 121 readout spikes fall inside the six alarm stretches, with none elsewhere; XyloSim and the dev kit (accelerated, spikes) fire the same 121, 117 on the same step and 4 one step (5 ms) later. The input row of c is the input spike rate (50 ms window, channel median subtracted), not individual spikes; the LIF rows and the input in a are individual spikes. The window is picked from the saved trace with `plot_spiking_example.pick_window`. Its rule is the 40 s with the most calls, at least two found and two missed.

## Table 1: site folds (`table_1_folds.py`)

One row per site, grouped by role (train folds 0, 1, 3, then tune 4, then test 2), with a total per fold and for all training folds. Columns: kingfisher clips, species negatives and context negatives (2.5 s clips), and for test sites the annotated recordings, hours and calls. Writes `data/figures/table_1_folds.{csv,md,tex}`. Reads `data/dataset_folds.h5`, `annotated_<v18>.csv` and `birdcalledge/folds.py`. The training totals (3447, 2184 and 1833) match the training log; every network since v15 trained on the same clips. The test fold's clips are not used by the network.

## Figure 2: learning curves (`fig_2_training.py`)

| Panel | Shows | Reads |
|---|---|---|
| a | Training loss per epoch (raw and 50-epoch mean); shaded the quantisation ramp, unshaded labelled chip arithmetic | `data/loss/synnetqatv18_stitch4_loss.npy` |
| b–d | Held-out tune-fold ROC AUC, best balanced accuracy and best threshold, every 25 epochs. Each is measured on streams of 8 clips run from rest, the way the device runs. At epoch 2500: AUC 0.959, best balanced accuracy 0.907 at 1.126 (the operating threshold, marked); dotted line 1.0 (trained) | `data/loss/synnetqatv18_stitch4_history.json` (`held_out[*].stream`) |

## Figure 3: field validation (`fig_3_validation.py`)

| Panel | Shows | Reads |
|---|---|---|
| a | Calls found vs false alarms per hour over the threshold sweep, at 5 ms resolution (onset rule). 1.126 (operating) is marked: 19.5 % found (139 of 712), 17 false alarms/h (48). 1.0 (trained, 27.0 % at 32.9/h) is marked smaller | `data/evaluation/annotated_<v18>.csv` |
| b | Share of calls found by call SNR at 1.126, each recording counted once (4 dB bins with ≥ 5 calls): a grey dot per recording with calls in the bin (area ~ its calls there), the line the mean over those recordings, 95 % intervals from a bootstrap over recordings; recordings/calls per bin on top. Means 0.00, 0.04, 0.13, 0.39, 0.40, 0.54 (20–24 dB, 8 recordings, 43 calls) and 0.33 [0, 1] (24–28 dB, 3 recordings, 23 calls). `--pooled` draws the pooled version, Wilson intervals over calls (`fig_3_validation_pooled.*`): 0.44 at 20–24 dB, 0.17 above | `annotated_<v18>_trace.npz` scored with `evaluate_annotated.classify`, `annotated_call_snr.csv` (`snr_db`, from `annotated_call_snr.py`) |
| c | Per site at 1.126: share of calls found and false alarms per hour, with recordings as dots. YACHOOP 49/95, 9.1/h; GESASHIOP 53/242, 29.1/h; MANABIFR 33/172, 16.5/h; KEMINFR 4/203, 15.3/h | `annotated_<v18>.csv` |
| d | Detection latency at 1.126: for each found call, the first finding alarm's start minus the hand-marked call start (40 ms bins), with the same calls' lengths as an outline. Median 192 ms; 95 % of the 139 found calls alarm before the call ends. Capped by the matching rule (an alarm counts up to 1 s after the call ends), and network time only, without any chip delay | `annotated_<v18>_trace.npz` scored with `evaluate_annotated.classify`, `data/annotations/` |

The hand quality rating is used only to check that each positive clip holds a correctly aligned call (rating 0 is dropped, 1–3 kept). It does not restrict training or testing by loudness, so no figure shows it; loudness is the measured SNR. 3 annotated calls have no SNR and are left out of 3b.

`figstyle.recording_mean` gives the mean over recordings and its bootstrap interval (10,000 resamples of the recordings, percentile interval) for 3b and 4.

The per-call SNR is a property of the calls, not of a model. `annotated_call_snr.py` computes it (`snr_db`) with the same measure the training clips carry, `birdcalledge.data.call_snr_db`. Figure 3b and the audible stratum of figure 4 (≥ 21 dB) use it. It replaced a file made by an unsaved scratch script; the rerun matches that file exactly for all 712 calls, and figures 3 and 4 and the BirdNET tables are unchanged by the switch.

## Figure 4: BirdNET (`fig_4_birdnet.py`)

| Panel | Shows | Reads |
|---|---|---|
| a–c | BirdNET 3.0 vs v18 on the same 3 s windows (1 s hop): all calls (23 recordings with calls), audible ≥ 21 dB (6 recordings), bouts (23). Each recording counts once: the share found is the mean over the recordings with calls of that kind, with a 95 % band from a bootstrap over them; false alarms/h are pooled over all 24 (the bands are on the share only). v18 at 5 ms dashed, without a band; 10/h line; open circles at BirdNET 0.8 and v18 1.126. `--pooled` draws the pooled version (`fig_4_birdnet_pooled.*`) | `compare_birdnet3.0_hop1_vs_<v18>.csv` and `_by_recording.csv` (`--hop 3` for the hop-3 tables) |

The 1 s hop is the decided choice: it is how BirdNET was run and gives BirdNET its strongest result. BirdNET's default 3 s hop belongs in one sentence of the methods or a supplementary panel (`--hop 3` draws `fig_4_birdnet_hop3.*`). At 0.8, the 3 s hop finds 28 % of calls at 0.7 false alarms/h, against 40 % at 2.5/h with the 1 s hop. At ≤ 10 false alarms/h, BirdNET's best is 65 % against 69 %, and v18's is 19 % (hop 3) or 18 % (hop 1). Pooled over calls, v18's share of audible calls stays at 31 % from 5 to 20 false alarms/h (BirdNET 96–100 %); pooled over calls, that is one bout (below). Numbers by recording, hop 1, at the open circles: BirdNET 0.8 at 2.5/h finds 38.6 % of calls [26, 52], 78.6 % of audible calls [46, 100] and 80.8 % of bouts [66, 94]; v18 1.126 at 14.3/h finds 38.8 % [23, 56], 58.1 % [25, 91] and 62.3 % [44, 81]. Best within ≤ 10/h: BirdNET 0.67 / 1.00 / 0.99, v18 0.24 / 0.58 / 0.47; within ≤ 40/h: 0.91 / 1.00 / 1.00 against 0.46 / 0.85 / 0.75. Hop 3: BirdNET 0.8 finds 27.2 % of calls by recording; v18 within ≤ 10/h 0.33 / 0.58 / 0.58.

The audible panel rests on 6 recordings, and its bands are wide and overlap. Audible calls found at the open circles (BirdNET 0.8 / v18 1.126 / audible calls): GESASHIOP_20200727 3/2/3, GESASHIOP_20240526 0/1/1, KEMINFR_20200806 1/0/1, MANABIFR_20170629 30/0/31, YACHOOP_20170529 3/4/4, YACHOOP_20180606 11/9/11.

**Why by recording.** Pooled over calls, one calling bout dominated the loud end: MANABIFR_20170629_053000, 307–418 s. It holds 19 of the 24 calls above 24 dB SNR and 31 of the 51 calls at ≥ 21 dB (figure 4's audible set). v18 finds none of its 87 calls, at 1.126 or at 1.0, because its readout peaks at 0.56–0.97 on them; v16 at 1.0 found 21 of them, barely (peaks 1.04–1.40). The input does not clip (peak 0.50). Without that bout, 20 calls are at ≥ 21 dB: v16 at 1.0 finds 18, v18 at 1.0 finds 18 and v18 at 1.126 finds 16. Neither scoring nor threshold explains the miss. The pooled top SNR bin and the pooled audible curve therefore measure one bout, not loud calls in general, so the user chose to show 3b and 4 by recording, with the pooled versions kept for comparison (checked by the deployment session, `loud_calls.py`, same matching rule). Figures 3a, 3c, 3d and 5 stay pooled: their counts are totals, and 3c already shows each recording as a dot.

The v18 tables were made with `compare_birdnet_annotated.py --threshold 1.126` (and `--hop 3`), which adds the operating threshold to the network's 0.02-step sweep. The script also writes the same counts per recording to `compare_<tag>_by_recording.csv`; the pooled tables did not change.

## Figure 5: deployment (`fig_5_deployment.py`)

All chip runs are v18 at 1.126 on the dev kit, made by the deployment session (`xylo_accelerated.py`, `xylo_realtime.py`). `--compute` reads them, and for d and f the played audio, and writes four tables and the example of f to `data/figures/source/deployment_<v18>_*`. Normal runs read those tables and the two readout traces of a.

| Panel | Shows | Reads |
|---|---|---|
| a | Accelerated (the software front end's spikes fed to the chip), readout potential without reset: dev kit over XyloSim for the 40 s of GESASHIOP_20200727 with the most steps above threshold, and dev kit − XyloSim below. Whole recording r = 0.9985, 16 of 16 alarms matched. The differences are short transient runs, here one at 60 s | `data/xylo/accelerated_chip_<v18>/` and `accelerated_xylosim_<v18>/` (`annotated_trace.npz`, `chip_vs_sim.csv`) |
| b | Accelerated, readout spikes, all 24 recordings: alarms per recording, dev kit against XyloSim. 197 of the dev kit's 199 alarms start at one of XyloSim's 197 (189 to the step, 8 within 15 ms); spike steps differ at 83 of 2,015,992 | `accelerated_{chip,xylosim}_spikes_<v18>/annotated_trace.npz` → `deployment_<v18>_alarms.csv` |
| c | Calls found (95 % Wilson) and false alarms/h at 1.126 on the 24 recordings: trained network 139/712, 48 (17.1/h); XyloSim 139, 48; dev kit accelerated 140, 49 (17.5/h); dev kit real time 94/711, 34 (12.1/h) | the above, `annotated_<v18>_trace.npz`, the real-time sessions → `deployment_<v18>_systems.csv`, `_realtime_sessions.csv` |
| d | Real time: share of calls found by the call's level at the microphone (5 dB bins from 35 dB, 70–80 dB last; n per bin), dev kit against the simulation of the same played audio. Above 60 dB they nearly agree (60–65: .73 vs .82; 65–70: .93 vs 1.0); below 55 dB the dev kit finds about half as many | `realtime_chip_50percent_volume/field_g+0_*.npz` via `xylo_realtime.report` → `deployment_<v18>_realtime_calls.csv` |
| e | Power per rail on the dev kit in real time, mean of the 24 sessions: the quiet lead before playback (5 s to the start of playback) and during playback. IO 0.60, analogue 0.012, digital 1.84 → 1.86 mW; total 2.46 mW quiet, 2.47 mW playing | the same sessions → `deployment_<v18>_realtime_sessions.csv` |
| f | Real-time example, 40 s of GESASHIOP_20200727 (135–175 s, the recording of a) as played through the speaker: spectrogram with the hand-marked calls coloured by whether the dev kit found them (4 found, 3 missed), the dev kit's readout potential (recorded after each reset, so each spike is drawn as the crossing and the drop), its 40 spikes in 4 alarms, and the 3 alarms of the simulation of the same audio. Chosen as typical, not best: its found calls are at about 54 dB SPL, the median level of every call the dev kit found in real time (all calls: 47 dB). The figure 1c window would be the best case: 6 of 9 found, calls at 63–65 dB. The chip's times are mapped onto the recording through the session's wall clock, with the constant offset fitted against the simulation (`xylo_realtime.report`); the potential is drawn at those times, since the mapped steps are slightly uneven (median 5.13 ms) | `realtime_chip_50percent_volume/field_g+0_GESASHIOP_20200727_053000.npz` and the played audio → `deployment_<v18>_realtime_example.npz` |

Real-time set-up, from the session meta: speaker 20 cm from the dev kit, 50 % sink volume, calibration noise 83 dB at the microphone at that volume (`spl_cal`, measured A-weighted), room 38–40 dBA. Each session is 30 s quiet, the recording, then 10 s quiet. The real-time tally has 711 calls, not 712: the last call of MANABIFR_20210509 ends after the 599.998 s that were played, and the report counts only calls that end inside playback. The real-time readout follows the simulated one only loosely (r 0.06–0.70 per session) because the chip hears the speaker through its own microphone and analogue front end. The chip's clock does not drift (within 1e-4 of the wall clock); the report fits out a constant chip–simulation offset per session (about −0.85 s for 10 min files).

Frame for the text, from the user: real time is reported as it is, a proof of principle that the microphone path works and the trained network deploys. Speaker playback is not field deployment, and the network is not tuned for the speaker. The rainy MANABIFR_20210509 (chip 1 found, simulation 28) was traced with front-end recordings (`afe_MANABIFR_20210509_440_vol{50,100}.npz`; analysis in `data/manuscript/analysis/`): through the speaker, low channels 0–4 fire about 3× less and high channels 13–15 up to 2× more than the software front end, while the call channels 8–9 keep 91–95 % of their contrast. Feeding the chip's front-end spikes to v18 in simulation reproduces the loss (2/23 against 21/23); putting software channels 0–4 and 13–15 back restores 17/23, and channels 8–9 alone restore nothing. This belongs in the text or the supplement, not in figure 5.

Not drawn: the delay the chip adds to figure 3d's latency. The real-time sessions are aligned to the simulation by fitting the offset, so they cannot measure it; accelerated runs share the simulation's time base and add none.

## Decided

**Example window (1c).** There is one example: YACHOOP, the best site (52 % found with v18). The window rule picks the same 40 s for v18 as for v16, with 6 found, 3 missed and 0 false alarms. No second example from KEMINFR is drawn. If a reviewer asks, more activity windows can go into the supplement. `--start` picks another window in the same recording; another recording needs a `FILE` change.

There are no open figure choices.

## Reproducing the paper

Every figure and table is drawn by a committed script from files in `data/`. `data/manuscript/` archives those files at the same relative paths, with sha256 checksums in its README. To rebuild from the archive, copy `data/manuscript/*` into `data/` and run the steps below from the repository root.

On 2026-12-21 every step marked **rerun** was run again from its script's defaults on the archived inputs. Each output was compared with the archived file. They matched exactly: byte for byte for tables and CSVs, array by array for `.npz` and `.h5` files. The figures were then drawn from those inputs. Every PNG and every Table 1 file was byte-identical to the earlier copies, and the SVGs differed only in their date stamp and matplotlib's per-run ids. `figstyle.save` now writes no date and fixes the SVG ids, so a rerun gives identical bytes in every format.

**Environments.**
- `birdcalledge` (Windows or Linux) for everything except BirdNET and the chip. Rockpool is the fork `danielmk/rockpool`, branch `feature/qat`, commit `d4d07379`. v18 needs it: `qat_chip_dynamics` and the `_qat_chip_dynamics` entry of the checkpoint do not exist in older commits, and loading fails there.
- `birdnet`, with birdnet 1.6.0 (acoustic model 3.0, `pt` backend), for step 3.
- `birdcalledge-xylo` (Linux), with samna 0.48.6.0 and rockpool 3.0.5.dev3 from the same fork commit, for XyloSim and the dev kit. In WSL here, the fork commit has to be put first with `PYTHONPATH`, because WSL's own rockpool checkout is at the older `3f8f2649`. Runs from `/mnt/c` record `"git": ""` in their `meta.json`, because git there refuses the Windows-owned checkout.

**Inputs that cannot be regenerated cheaply** (archived; their scripts are committed):

| Input | Made by | Why not rerun |
|---|---|---|
| the field recordings (24 × 10 min, OKEON) | the recorders | raw data, read from the OKEON bucket (`birdcalledge.config`); not in `data/manuscript` |
| `annotations/*.json` | `annotate_recording.py`, by hand | human annotation |
| `dataset_folds.h5` (7.5 GB, Table 1) | `process_build_dataset.py` from the OKEON `dataset.h5`, `dataset_split_context.h5` and `dataset_validation.h5` | **rerun** on 2026-12-21 in 10 min: identical in all 21 arrays and every attribute. Not in `data/manuscript` because of its size. Its own inputs are the earlier dataset pipeline (`dataset_provenance.py`) |
| `species_weights.json` (v18's sampling weights for the species negatives) | `process_species_weights.py --fp-exponent 2 --false-positives false_positives_synnetqatv3_from_checkpoint_2000_epoch_1500_validation.npz --boost "Large Brown Cicada=6" "Black Giant Cicada=3"`, from the BirdNET survey's airtime per species and the false-positive rates of an early network (v3) | **rerun** on 2026-12-22: byte-identical. The false-positive file came from `evaluate_validation_false_positives.py` and the v3 network, which are in tag `development-history`, not on this branch; the file is archived |
| `checkpoints/synnetqatv18_stitch4_epoch_2500.pt`, `loss/synnetqatv18_stitch4_{loss.npy,history.json}` | `train_v18.py` (defaults; `birdcalledge/training.py` writes the loss and history) | about a day on an A5000; GPU training is not bit-reproducible |
| `xylo/accelerated_chip_<v18>/` | `xylo_accelerated.py --backend chip --files GESASHIOP_20200727_053000.flac KEMINFR_20200724_053000.flac` (commit `deea9e7`) | dev kit, about 65 min per recording |
| `xylo/accelerated_chip_spikes_<v18>/` | `xylo_accelerated.py --backend chip --readout spikes` (commit `792f6e0`) | dev kit |
| `xylo/realtime_chip_50percent_volume/` | `xylo_realtime_all.sh --spl-cal 83 --note "paplay, 20 cm, dBA"`, with the sink at 50 % and the speaker 20 cm from the dev kit (commit `aca5b85`); the sessions were written to `data/xylo/` and gathered into this folder | dev kit and speaker in a room |

**The dataset pipeline** (before `dataset_folds.h5`; run once, on the HPC and here, between April and December 2026). In order:

1. `process_sample_extraction.py`: onset-aligned 2.5 s Ruddy Kingfisher clips from `2sp_detect_forDaniel.csv` into `dataset.h5`. It skips recordings already in `dataset.h5`, so it resumes where a run stopped. (A stray `sys.exit()` before the extraction loop was removed on 2026-12-22.)
2. `process_quality_check_gui.ipynb`: hand ratings 0–3 of a random subset of those clips.
3. `process_make_dataset.py`: `dataset_split.h5`, the rated clips.
4. `process_birdnet_survey.py` (birdnet environment): BirdNET over the whole archive, `all_detections.csv`.
5. `process_validation_dataset.py`: species clips from the survey, `dataset_validation.h5`.
6. `process_add_negatives_to_split.py`: `dataset_split_negatives.h5`.
7. `process_context_negatives.py --append-to data/dataset_split_negatives.h5 --out-split data/dataset_split_context.h5`: the context negatives.
8. `process_species_weights.py` (command in the table above): `species_weights.json`.
9. `process_build_dataset.py`: `dataset_folds.h5`.

`dataset_provenance.py` prints the counts at each stage. Steps 1 and 3 were written for the package's earlier name, `xylo`; on 2026-12-22 their imports were changed to `birdcalledge`, nothing else.

**Code not on this branch.** Every model version, experiment and diagnostic that did not produce a result in the paper was removed on 2026-12-22 (v3 to v17, the bakeoff, the early deployment and XyloSim checks, exploratory plots). Git tag `development-history` holds the repository as it was before; `git checkout development-history` brings it back. Docstrings that mention a script no longer here refer to that tag.

**Steps.** Times are on the workstation here.

1. `python scripts/annotated_call_snr.py` → `evaluation/annotated_call_snr.csv` (**rerun**, a few minutes; needs the recordings)
2. `python scripts/evaluate_annotated.py --checkpoint synnetqatv18_stitch4_epoch_2500.pt --threshold 1.0 --threshold 1.126` → `evaluation/annotated_<v18>.csv` and `_trace.npz` (**rerun**, CPU, about 10 min)
3. in `birdnet`: `python scripts/birdnet_annotated.py` → `evaluation/birdnet_3.0_annotated.npz` (**rerun**; all scores identical, and the script's own check against an all-species run passed). The archived file records the package version as "?", because the package has no `__version__`; the script now reads it from the package metadata.
4. `python scripts/compare_birdnet_annotated.py --threshold 1.126` and the same with `--hop 3` → `evaluation/compare_birdnet3.0_hop{1,3}_vs_<v18>.csv` and `_by_recording.csv` (**rerun**)
5. in `birdcalledge-xylo`: `python scripts/xylo_accelerated.py --backend xylosim` and the same with `--readout spikes` → `xylo/accelerated_xylosim[_spikes]_<v18>/` (**rerun**, about 40 min each; all 2,015,992 readout steps identical, and both reports identical)
6. `python scripts/xylo_accelerated.py --report-only` and the same with `--readout spikes` → each chip run's `chip[_spikes]_vs_sim.csv`, from its archived trace and step 2 (**rerun**, identical)
7. `python scripts/fig_1_architecture.py --compute-activity` → `figures/source/activity_<v18>_YACHOOP_20180606_060000_410.npz` (**rerun**, identical)
8. `python scripts/fig_5_deployment.py --compute` → `figures/source/deployment_<v18>_*` (**rerun**, all five identical; reads steps 2 and 5, the chip runs and the real-time sessions)
9. `python scripts/table_1_folds.py` (Table 1)
10. `python scripts/fig_1_architecture.py`, `fig_2_training.py`, `fig_3_validation.py` (also with `--pooled`), `fig_4_birdnet.py` (also with `--pooled`, `--hop 3`, and `--hop 3 --pooled`), `fig_5_deployment.py` → `figures/`

11. `python scripts/table_2_validation.py` → `figures/table_2_validation.csv` (Table 2: the 24 annotated recordings; reads the annotations and `annotation_queue.csv`) (**rerun**, identical)
12. `python scripts/tables_word.py` → `figures/table_1_training_word.html` and `table_2_validation_word.html`, Tables 1 and 2 for Word; Table 1 there shows the training folds only (**rerun**, identical)
13. `python scripts/loud_call_check.py` → `evaluation/loud_call_check.csv`, the loud-call bout behind 3b and 4 being shown by recording; reads step 1, step 2 and v16's field trace `evaluation/annotated_synnetqatv16_stitch4_epoch_2500_trace.npz` (`evaluate_annotated.py --checkpoint synnetqatv16_stitch4_epoch_2500.pt`) (**rerun**, identical)
14. `python scripts/xylo_realtime_checks.py data/xylo/realtime_chip_50percent_volume` → `realtime_checks_sessions.csv` and `realtime_checks_levels.csv` in that folder: the dev kit's clock and alarm offsets per session, and recall by level (**rerun**, identical)
15. `python scripts/xylo_afe_channel_test.py` → `xylo/afe_channel_test_contrast.csv` and `afe_channel_test_network.csv`, from the dev kit's front-end recordings `xylo/afe_MANABIFR_20210509_440_vol{50,100}.npz` (`xylo_realtime.py --afe`, dev kit) (**rerun**, identical; about 25 min on CPU)
16. `python scripts/dataset_provenance.py --okeon Y:/danielmk/okeon`: the dataset counts quoted in the methods, printed only; reads the OKEON folder and `dataset_folds.h5` (**rerun**; it saves nothing to compare)

Steps 1, 2, 3, 5, 7 and 8, and figure 1 (the audio of panel a), read the recordings; step 16 reads the OKEON folder. The other steps run from the archive alone.

Figure 5d and `realtime_checks_levels.csv` score the same 711 calls the same way and differ only in binning. The checks script bins the levels as `xylo_realtime.report` prints them, rounded to 0.1 dB, into (a, b] bins with a 65–80 dB top bin. Figure 5d bins the unrounded levels into [a, b) bins with 65–70 and 70–80 dB. Rounded and binned the checks' way, figure 5d's per-call table gives the checks table exactly; three calls sit on a 5 dB edge (40–45: 177 against 180, 50–55: 166 against 163).

The 24 test recordings, `annotation_queue.csv` (read by Table 2), were drawn by `python scripts/choose_annotation_recordings.py --fold 2 --n-per-site 6 --activity mixed --seed 20261130` (**rerun**, byte-identical). It reads the OKEON archive listing of the four test sites, the BirdNET survey table (`all_detections.csv` on the bucket) and the OKEON `dataset.h5`, which supplies the exclusions. None of these has changed since the queue was drawn on 2026-11-30 at 08:51 JST. The seed is 20261130, not the script's default of 0; with seed 0, only 1–3 of the 24 recordings match. The queue was drawn 10 minutes before the selection code was first committed (62a89cf), but today's committed script reproduces it, so the committed script is the record. This is step 0, before annotation.

## Code written with an LLM

Every script on the paper's path was written or changed with Claude (Anthropic): git history shows Claude-co-authored commits on all of them. That covers the figure scripts and their inputs' scripts listed above, and the package modules they use (`birdcalledge/training.py`, `nets.py`, `data.py`, `annotation.py`, `folds.py`). For MEE's policy, the scripts written in this figure session carry the line "Written with Claude (Anthropic, Claude Opus 5.5); reviewed by the author." in their docstring: `figstyle.py`, `fig_1_architecture.py`, `fig_2_training.py`, `fig_3_validation.py`, `fig_4_birdnet.py`, `fig_5_deployment.py`, `table_1_folds.py` and `compare_birdnet_annotated.py`. The deployment session's scripts carry it too: `dataset_provenance.py`, `table_2_validation.py`, `tables_word.py`, `loud_call_check.py`, `xylo_realtime_checks.py` and `xylo_afe_channel_test.py`. The older scripts listed above, `annotated_call_snr.py` among them, do not carry it yet. "Reviewed by the author" is the user's statement to make.
