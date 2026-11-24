# -*- coding: utf-8 -*-
"""
Negatives taken from the recordings the positives themselves came from.

The training positives and the training negatives come from different
soundscapes. Every Ruddy Kingfisher sample is April-September and three
quarters of them are between 04:00 and 09:59, while the background windows from
process_noise_extraction.py are 42% April-September and 29% in those hours,
only 11% in both. "Summer dawn in Okinawa" therefore predicted the label about
seven to one, and summer dawn in Okinawa is cicadas. A network has every reason
to read the cicada band as evidence for the kingfisher, which is what the 56%
false-positive rate on the Large Brown Cicada looks like. The same holds for
most of the other high-rate species: they are summer dawn singers.

The negative that removes the confound is a window from the same recording as a
positive, minutes away from the call: identical site, identical day, identical
hour, identical weather and insect background, no kingfisher. This script cuts
those windows. Candidates come in two kinds, both read off the BirdNET survey
so no audio has to be touched to plan the run:

  * "sound" windows, the last TIME_PRE + TIME_POST seconds of a non-target
    detection in the recording, so something is audibly happening,
  * "gap" windows, the middle of a stretch long enough to hold one between two
    consecutive detections, which catches the ambient bed that BirdNET never
    labels and that the cicada mostly lives in.

Every candidate is rejected if it comes within --guard seconds of any Ruddy
Kingfisher detection. The survey only holds detections at confidence >= 0.8, so
the guard is what stands in for the quieter calls it never recorded; it is
deliberately generous.

Recordings that contributed anything to /test are skipped. The existing split
was made per sample rather than per recording, so 107 of the 205 test positives
already share a recording with a training positive. That is worth fixing on its
own, but this script at least does not deepen it.

Samples are written with the species "Context noise", which
birdcalledge.training samples as its own stratum. The BirdNET species of a
"sound" window is not stored, since the schema has nowhere to put it; it is
recoverable from the detections table through (filename, t_start).

Writing is resumable: samples already in the output are skipped, so an
interrupted run continues where it stopped.

Run with the birdcalledge conda environment, e.g.

    conda run -n birdcalledge python scripts/process_context_negatives.py --dry-run
    conda run -n birdcalledge python scripts/process_context_negatives.py
    conda run -n birdcalledge python scripts/process_context_negatives.py \
        --append-to data/dataset_split_negatives.h5 \
        --out-split data/dataset_split_context.h5

@author: Daniel
"""

import argparse
import collections
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tables

import birdcalledge

results_dir = Path(__file__).parent.parent / 'data'

if platform.system() == "Windows":
    BUCKET = Path(r"\\bucket.oist.jp\bucket\FukaiU\danielmk")
else:
    BUCKET = Path("/bucket/FukaiU/danielmk")

DETECTIONS = BUCKET / "okeon_birdnet" / "all_detections.csv"
RAW_ROOT = BUCKET / "okeon"

SPLIT = results_dir / 'dataset_split.h5'
OUT_PATH = results_dir / 'dataset_context_negatives.h5'

GROUP_NAME = "train"
TARGET_SPECIES = 'Ruddy Kingfisher'
CONTEXT_SPECIES = 'Context noise'

# EXTRACTION TIMES, as in process_sample_extraction.py so the windows match
TIME_PRE = 1.0
TIME_POST = 1.5

# how far a window has to stay from any target detection
GUARD = 15.0

# how many windows one recording may contribute, and how many of those are
# ambient rather than sitting on a detection
PER_RECORDING = 6
GAP_FRACTION = 0.4

SEED = 20261123

# NOT APPLIED HERE, recorded as such in the sample table
BANDPASS_ORDER = 0

# AFE SIMULATION, identical to process_sample_extraction.py
DT_S = 0.009994
EXPECTED_SR = 44100.0


def positive_recordings(split_path, group_name, target_species):
    """Recordings holding a training positive, minus anything used by /test."""
    with tables.open_file(split_path, mode="r") as h5:
        def names(group):
            table = h5.get_node(f"/{group}").samples
            species = np.array([s.decode() for s in table.col("species")])
            files = np.array([f.decode() for f in table.col("filename")])
            return species, files

        species, files = names(group_name)
        wanted = set(files[species == target_species])

        held_out = set()
        if "/test" in h5:
            _, test_files = names("test")
            held_out = set(test_files)

    shared = wanted & held_out
    if shared:
        print(f"  {len(shared)} recordings also appear in /test and are skipped",
              flush=True)

    return wanted - held_out


def target_intervals(detections, target_species, guard):
    """{filename: [(start, stop), ...]} of time to stay away from, guard included."""
    rows = detections[detections.Species_Name == target_species]

    blocked = collections.defaultdict(list)
    for name, start, stop in zip(rows.Filename.values,
                                 rows.Time_start.values, rows.Time_End.values):
        blocked[name].append((start - guard, stop + guard))

    return {name: merge(spans) for name, spans in blocked.items()}


def merge(spans):
    """Overlapping spans joined, so the clear check is a single pass."""
    spans = sorted(spans)
    merged = [spans[0]]
    for start, stop in spans[1:]:
        if start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], stop))
        else:
            merged.append((start, stop))

    return merged


def is_clear(blocked, t_start, t_stop):
    """True when the window touches none of the blocked spans."""
    for start, stop in blocked:
        if start < t_stop and stop > t_start:
            return False

    return True


def candidate_windows(rows, blocked, window, target_species):
    """Window starts for one recording, sound ones first then gap ones.

    Both kinds are read off the detection table alone. A gap is the stretch
    between two consecutive detections of any species, so a window placed in its
    middle is ambient by construction without anyone having to open the audio.
    """
    rows = rows.sort_values("Time_start")

    sound = []
    for species, start, stop in zip(rows.Species_Name.values,
                                    rows.Time_start.values, rows.Time_End.values):
        if species == target_species:
            continue
        t_start = max(0.0, stop - window)
        if is_clear(blocked, t_start, t_start + window):
            sound.append(t_start)

    gap = []
    ends = rows.Time_End.values
    starts = rows.Time_start.values
    for previous_end, next_start in zip(ends[:-1], starts[1:]):
        if next_start - previous_end < window + 2.0:
            continue
        t_start = previous_end + (next_start - previous_end - window) / 2
        if is_clear(blocked, t_start, t_start + window):
            gap.append(t_start)

    return sound, gap


def plan(detections, recordings, args):
    """One table of (filename, t_start, kind) for the whole run."""
    window = args.time_pre + args.time_post
    blocked_by_file = target_intervals(detections, args.target_species, args.guard)

    rng = np.random.default_rng(args.seed)
    n_gap_wanted = int(round(args.per_recording * args.gap_fraction))

    chosen = []
    counts = collections.Counter()
    for name, rows in detections[detections.Filename.isin(recordings)].groupby("Filename"):
        sound, gap = candidate_windows(rows, blocked_by_file.get(name, []),
                                       window, args.target_species)
        if not sound and not gap:
            counts["no clear window"] += 1
            continue

        rng.shuffle(sound)
        rng.shuffle(gap)

        take_gap = gap[:n_gap_wanted]
        take_sound = sound[:args.per_recording - len(take_gap)]
        # a recording short of one kind makes its quota up with the other
        spare = args.per_recording - len(take_gap) - len(take_sound)
        if spare > 0:
            take_gap = gap[:len(take_gap) + spare]

        for t_start in take_sound:
            chosen.append((name, float(t_start), "sound"))
        for t_start in take_gap:
            chosen.append((name, float(t_start), "gap"))

        counts["recordings used"] += 1

    if counts["no clear window"]:
        print(f"  {counts['no clear window']} recordings had no window clear of the "
              f"target and were skipped", flush=True)

    planned = pd.DataFrame(chosen, columns=["Filename", "t_start", "kind"])

    # a sound candidate and a gap candidate can land on the same t_start, which
    # would otherwise write the identical window twice
    planned = planned.drop_duplicates(subset=["Filename", "t_start"], keep="first")

    return planned.sort_values(["Filename", "t_start"]).reset_index(drop=True)


def recording_path(raw_root, filename):
    """SITE/YEAR/SITE_YYYYMMDD_HHMMSS.flac, the layout of the raw archive."""
    site, date, _ = Path(filename).stem.split("_")

    return raw_root / site / date[:4] / filename


def encode_spikes(audio, sr):
    """Xylo audio front end spikes for one sample, as in the training set."""
    from rockpool.devices.xylo.syns65302 import AFESimExternal
    from rockpool.timeseries import TSEvent

    afesim = AFESimExternal.from_specification(
        spike_gen_mode="divisive_norm",
        fixed_threshold_vec=None,
        dt=DT_S,
    )

    out_external, _, _ = afesim((audio, sr))

    return TSEvent.from_raster(out_external, dt=DT_S)


def sample_keys(group):
    """(filename, t_start) of the samples in an already open dataset group."""
    table = group.samples
    if table.nrows == 0:
        return set()

    names = np.char.decode(table.col("filename"), encoding="utf-8")

    return set(zip(names.tolist(), np.round(table.col("t_start"), 6).tolist()))


def existing_samples(out_path, group_name):
    """(filename, t_start) of samples already written, for resuming."""
    if not out_path.exists():
        return set()

    with tables.open_file(out_path, mode="r") as h5:
        return sample_keys(h5.get_node(f"/{group_name}"))


def extract(planned, args):
    """Write one sample per planned window into the dataset."""
    import librosa

    window = args.time_pre + args.time_post
    target_len = int(round(window * EXPECTED_SR))

    if not args.out_path.exists():
        args.out_path.parent.mkdir(parents=True, exist_ok=True)
        birdcalledge.datastructure.create_empty_dataset(
            str(args.out_path), audio_length=target_len, group_name=args.group_name)
        print(f"created {args.out_path} for {target_len} sample windows", flush=True)

    done = existing_samples(args.out_path, args.group_name)
    print(f"{len(done)} samples already in the dataset", flush=True)

    counts = {"written": 0, "resumed": 0, "short": 0, "sample rate": 0, "unreadable": 0}
    t0 = time.time()

    with tables.open_file(args.out_path, mode="r+") as h5:
        for i, row in enumerate(planned.itertuples(index=False), start=1):
            if (row.Filename, round(row.t_start, 6)) in done:
                counts["resumed"] += 1
                continue

            audio_path = recording_path(args.raw_root, row.Filename)

            try:
                audio, sr = librosa.load(audio_path, sr=None, offset=row.t_start,
                                         duration=window)
            except Exception as error:
                counts["unreadable"] += 1
                print(f"    unreadable {row.Filename}: {error!r}", flush=True)
                continue

            if sr != EXPECTED_SR:
                counts["sample rate"] += 1
                continue

            if len(audio) < target_len:
                counts["short"] += 1
                continue

            clip = audio[:target_len]
            spikes = encode_spikes(clip, sr)

            birdcalledge.datastructure.append_sample(
                h5,
                0.0,                      # no call, so no duration to label
                0.0,                      # and no detection confidence
                row.t_start,
                row.t_start + target_len / sr,
                CONTEXT_SPECIES,
                row.Filename,
                args.confidence_threshold,
                np.nan,
                np.nan,
                BANDPASS_ORDER,
                np.nan,
                args.time_pre,
                args.time_post,
                sr,
                clip,
                spikes.times,
                spikes.channels,
                group_name=args.group_name,
            )

            counts["written"] += 1
            done.add((row.Filename, round(row.t_start, 6)))
            elapsed = time.time() - t0
            remaining = (len(planned) - i) * elapsed / i
            print(f"[{i}/{len(planned)}] {row.kind}: {row.Filename} at "
                  f"{row.t_start:.1f}s ({counts['written']} written, "
                  f"{remaining / 3600:.1f} h left)", flush=True)

    print(f"\n{counts['written']} samples written to {args.out_path}", flush=True)
    print("  %d already present, skipped: %d too short, %d wrong sample rate, "
          "%d unreadable" % (counts["resumed"], counts["short"],
                             counts["sample rate"], counts["unreadable"]), flush=True)


def append_to_split(args):
    """Copy a split and fold the context negatives into its /train group."""
    if args.out_split is None:
        raise SystemExit("--append-to needs --out-split, the split is never modified")
    if args.out_split.exists():
        raise SystemExit(f"{args.out_split} exists, delete it to rebuild")

    print(f"\ncopying {args.append_to.name} -> {args.out_split.name}", flush=True)
    shutil.copy2(args.append_to, args.out_split)

    with tables.open_file(args.out_path, mode="r") as src, \
            tables.open_file(args.out_split, mode="r+") as dest:
        source = src.get_node(f"/{args.group_name}")
        already = sample_keys(dest.root.train)
        before = dest.root.train.samples.nrows

        added = 0
        for i in range(source.samples.nrows):
            meta = source.samples[i]
            key = (meta['filename'].decode(), round(float(meta['t_start']), 6))
            if key in already:
                continue

            birdcalledge.datastructure.append_sample(
                dest,
                float(meta['call_duration']), float(meta['confidence']),
                float(meta['t_start']), float(meta['t_stop']),
                meta['species'].decode(), meta['filename'].decode(),
                float(meta['confidence_threshold']),
                float(meta['f_low']), float(meta['f_high']),
                int(meta['bandpass_order']), float(meta['threshold_k']),
                float(meta['time_pre']), float(meta['time_post']), float(meta['sr']),
                source.audio[i], source.spike_times[i], source.spike_channels[i],
                group_name="train",
            )
            added += 1

        print(f"/train {before} -> {dest.root.train.samples.nrows} ({added} added)")

    print(f"\nwrote {args.out_split}")


def summarise(planned, recordings):
    counts = planned.kind.value_counts()
    print(f"\nplanned {len(planned)} windows from {planned.Filename.nunique()} of "
          f"{len(recordings)} positive recordings")
    print(counts.to_string())

    stamps = planned.Filename.str.rsplit(".", n=1).str[0].str.split("_")
    month = stamps.str[1].str[4:6].astype(int)
    hour = stamps.str[2].str[:2].astype(int)
    in_context = (month.between(4, 9) & hour.between(4, 9)).mean()
    print(f"  April-September {100 * month.between(4, 9).mean():.1f}%, "
          f"04-09h {100 * hour.between(4, 9).mean():.1f}%, "
          f"both {100 * in_context:.1f}%   (positives: 100.0% / 76.2% / 76.2%)")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detections", type=Path, default=DETECTIONS)
    parser.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    parser.add_argument("--split", type=Path, default=SPLIT,
                        help="split the positive recordings are read from")
    parser.add_argument("--out-path", type=Path, default=OUT_PATH)
    parser.add_argument("--group-name", default=GROUP_NAME)
    parser.add_argument("--target-species", default=TARGET_SPECIES)
    parser.add_argument("--confidence-threshold", type=float, default=0.8,
                        help="recorded in the sample table; the survey is already "
                             "filtered to this")
    parser.add_argument("--time-pre", type=float, default=TIME_PRE)
    parser.add_argument("--time-post", type=float, default=TIME_POST)
    parser.add_argument("--guard", type=float, default=GUARD,
                        help="seconds a window must keep away from a target detection")
    parser.add_argument("--per-recording", type=int, default=PER_RECORDING)
    parser.add_argument("--gap-fraction", type=float, default=GAP_FRACTION,
                        help="share of each recording's quota taken from ambient gaps")
    parser.add_argument("--limit", type=int, default=None,
                        help="stop after this many windows, for test runs")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--append-to", type=Path, default=None,
                        help="a split to fold the finished negatives into")
    parser.add_argument("--out-split", type=Path, default=None,
                        help="where --append-to writes its copy")
    parser.add_argument("--dry-run", action="store_true",
                        help="report the plan without reading any audio")

    return parser.parse_args()


def main():
    args = parse_args()

    if args.append_to is not None:
        append_to_split(args)
        return

    print(f"reading positive recordings from {args.split.name}", flush=True)
    recordings = positive_recordings(args.split, args.group_name, args.target_species)
    print(f"  {len(recordings)} usable recordings", flush=True)

    detections = pd.read_csv(args.detections,
                             usecols=["Filename", "Time_start", "Time_End", "Species_Name"])
    print(f"{len(detections)} detections over {detections.Filename.nunique()} recordings",
          flush=True)

    planned = plan(detections, recordings, args)
    summarise(planned, recordings)

    if args.limit is not None:
        planned = planned.iloc[:args.limit]

    if args.dry_run:
        return

    extract(planned, args)


if __name__ == "__main__":
    main()
