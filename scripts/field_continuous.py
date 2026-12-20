# -*- coding: utf-8 -*-
"""
Run a checkpoint over unbroken field audio the way the chip sees it: one
continuous stream, neuron state carried across the whole recording, no
windowing and no resets.

Every other evaluation in this repo scores one decision per short clip. That
hides two things a deployed network does: it never shows how often the
network fires during the long stretches between calls, and it never shows how
the network behaves when the soundscape changes under it. Both decide whether
a detector is usable in the field, and neither is visible in a windowed
benchmark -- a network that fires every two seconds will still score well per
clip, because each clip contains one of its firings.

Firings are grouped into events (separated by more than --event-gap seconds)
and compared against the BirdNET detections for the same recording. BirdNET is
not ground truth -- it is the thing whose false positives we are trying to
beat -- so read the per-species agreement as a relative comparison between
checkpoints, not as an accuracy.

The activity column exists to test for offset responses: a network whose
hidden layers run hot can discharge into its readout when the input drops,
firing at the end of a sound rather than at a call. If that is happening, the
events cluster after falling activity.

Examples
--------
    python scripts/field_continuous.py \\
        --recording KURASHIKIOP_20170718_060000.flac \\
        --checkpoint synnetqatv9_context_ranking_epoch_0250.pt --net synnetqatv8

Several checkpoints over the same audio, encoded once and reused:

    python scripts/field_continuous.py \\
        --recording YONAFR_20210731_070000.flac --duration 600 \\
        --checkpoint synnetqatv9_context_ranking_epoch_0250.pt --net synnetqatv8 \\
        --checkpoint synnetqatv3_from_checkpoint_2000_epoch_1500.pt --net synnetqatv3
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Running a script by path puts scripts/ on sys.path, not the repository root,
# so ``import birdcalledge`` would resolve to whichever copy pip installed
# rather than this checkout. In a worktree those are different branches.
sys.path.insert(0, str(Path(__file__).parent.parent))

import birdcalledge

results_dir = Path(__file__).parent.parent / 'data'
ckpt_dir = results_dir / 'checkpoints'
cache_dir = results_dir / 'audio_cache'

TARGET_SPECIES = 'Ruddy Kingfisher'

# The front end settings the datasets were built with. Anything else and the
# spikes are not comparable with what the networks were trained on.
DT_AFE = 0.009994
EXPECTED_SR = 44100.0


def recording_path(filename):
    """A local copy of the recording; libsndfile cannot open these over UNC.
    data/raw_audio first (copied there by hand where there is no bucket), then
    the cache, then a copy from the bucket into the cache."""
    source = birdcalledge.annotation.recording_path(filename)
    if source.is_relative_to(birdcalledge.config.raw_audio_dir):
        return source
    cache_dir.mkdir(parents=True, exist_ok=True)
    local = cache_dir / filename
    if not local.exists():
        if not source.exists():
            raise FileNotFoundError(
                f"{filename}: not in {birdcalledge.config.raw_audio_dir} nor {cache_dir}, "
                f"and the bucket copy {source} is not reachable")
        shutil.copy2(source, local)

    return local


def encode(filename, duration, net_dt):
    """Continuous audio -> the spike raster the network consumes."""
    cached = cache_dir / f'raster_{filename}_{int(duration)}_{net_dt}.npy'
    if cached.exists():
        return np.load(cached)

    import librosa
    from rockpool.devices.xylo.syns65302 import AFESimExternal
    from rockpool.timeseries import TSEvent

    t0 = time.time()
    audio, sr = librosa.load(str(recording_path(filename)), sr=None,
                             offset=0.0, duration=duration)
    if sr != EXPECTED_SR:
        raise ValueError(f"{filename} is {sr} Hz, expected {EXPECTED_SR}")

    afe = AFESimExternal.from_specification(spike_gen_mode="divisive_norm",
                                            fixed_threshold_vec=None, dt=DT_AFE)
    out, _, _ = afe((audio, sr))
    raster = TSEvent.from_raster(out, dt=DT_AFE).raster(
        net_dt, t_start=0.0, t_stop=duration, add_events=True).astype(np.float32)

    print(f"  encoded {duration:.0f}s in {time.time() - t0:.0f}s "
          f"-> raster {raster.shape}", flush=True)
    np.save(cached, raster)

    return raster


def run_stream(net, raster, chunk):
    """One continuous pass. State carries between chunks and is never reset."""
    out = []
    with torch.no_grad():
        for i in range(0, len(raster), chunk):
            block = torch.tensor(raster[i:i + chunk][None], dtype=torch.float32)
            spikes, _, _ = net(block, record=False)
            out.append(np.asarray(spikes.detach())[0, :, 0])

    return np.concatenate(out)


def to_events(spikes, net_dt, gap):
    """Firing times grouped into events separated by more than ``gap``."""
    times = np.where(spikes > 0)[0] * net_dt
    events = []
    for t in times:
        if not events or t - events[-1] > gap:
            events.append(t)

    return np.array(events), len(times)


def agreement(events, detections, slack):
    """How many events sit near a detection, and how many detections are found."""
    if len(detections) == 0:
        return 0, 0
    near = sum(any(a - slack <= e <= b + slack for a, b in detections)
               for e in events)
    found = sum(any(a - slack <= e <= b + slack for e in events)
                for a, b in detections)

    return near, found


def activity_slope(events, raster, net_dt, window):
    """Change in input activity over the ``window`` before each event."""
    smoothed = np.convolve(raster.sum(axis=1),
                           np.ones(window) / window, mode='same')
    idx = (events / net_dt).astype(int)
    idx = idx[(idx > window) & (idx < len(smoothed) - window // 4)]

    return smoothed[idx] - smoothed[idx - window]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recording", required=True,
                        help="a filename in the OKEON archive, e.g. SITE_YYYYMMDD_HHMMSS.flac")
    parser.add_argument("--checkpoint", required=True, action="append",
                        help="filename in data/checkpoints; repeat to compare networks")
    parser.add_argument("--net", required=True, action="append",
                        help="a factory in birdcalledge.nets, one per --checkpoint")
    parser.add_argument("--duration", type=float, default=600.0,
                        help="seconds from the start of the recording")
    parser.add_argument("--target-species", default=TARGET_SPECIES)
    parser.add_argument("--threshold-out", type=float, default=1.0)
    parser.add_argument("--event-gap", type=float, default=1.0,
                        help="firings closer together than this are one event")
    parser.add_argument("--slack", type=float, default=1.0,
                        help="seconds of tolerance when matching a BirdNET detection")
    parser.add_argument("--chunk", type=int, default=2000,
                        help="timesteps per forward call; state carries across them")
    parser.add_argument("--detections", default=None,
                        help="the BirdNET csv; defaults to all_detections.csv on the bucket")

    args = parser.parse_args()
    if len(args.checkpoint) != len(args.net):
        parser.error("give one --net for each --checkpoint")

    return args


def main():
    args = parse_args()
    net_dt = birdcalledge.nets.__dict__[args.net[0]](
        output='spikes', threshold_out=args.threshold_out).dt

    print(f"=== {args.recording}, first {args.duration:.0f}s ===", flush=True)
    raster = encode(args.recording, args.duration, net_dt)

    csv = Path(args.detections) if args.detections else \
        birdcalledge.config.birdnet_bucket / "all_detections.csv"
    det = pd.read_csv(csv)
    det = det[(det.Filename == args.recording) & (det.Time_start < args.duration)]
    target = det[det.Species_Name == args.target_species][['Time_start', 'Time_End']].values
    print(f"  BirdNET here: {len(det)} detections, {len(target)} {args.target_species}")
    print(f"  input activity: {raster.sum(axis=1).mean():.2f} spikes/bin", flush=True)

    for ckpt, net_name in zip(args.checkpoint, args.net):
        # load_trained restores the QAT state the checkpoint was saved in and
        # checks the hidden layers against its fingerprint. This used to set
        # QAT on at alpha 1.0 by hand, which is right only for a checkpoint
        # that finished its QAT ramp with decay quantization on.
        net = birdcalledge.nets.load_trained(
            ckpt_dir / ckpt, output='spikes', threshold_out=args.threshold_out,
            net_fn=net_name)
        print(f"  {ckpt}: QAT {net.qat_state()}"
              f"{' (from the training config)' if net.legacy_qat else ''}", flush=True)

        spikes = run_stream(net, raster, args.chunk)
        events, n_spikes = to_events(spikes, net_dt, args.event_gap)
        near, found = agreement(events, target, args.slack)

        print(f"\n  {ckpt}")
        print(f"    {n_spikes} spikes, {len(events)} events "
              f"-> {3600 * len(events) / args.duration:.0f} events/hour")
        print(f"    {near}/{len(events)} events near a {args.target_species} detection; "
              f"{found}/{len(target)} detections found")

        slopes = activity_slope(events, raster, net_dt, int(1.0 / net_dt))
        if len(slopes):
            print(f"    activity change over the 1 s before each event: "
                  f"median {np.median(slopes):+.2f}, "
                  f"{100 * (slopes < 0).mean():.0f}% falling")


if __name__ == "__main__":
    main()
