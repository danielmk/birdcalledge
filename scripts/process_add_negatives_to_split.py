# -*- coding: utf-8 -*-
"""
Move part of the multi-species validation set into the training split.

The deployed network fires on many non-target species (18% of non-target
samples at one spike), almost certainly because the only negatives it ever saw
were background noise. This script turns most of dataset_validation.h5 into
training negatives and keeps the rest as a held-out specificity benchmark.

The split is per species and by recording: for every species a subset of its
recordings goes to training and the remainder stays in validation, so no
recording, and therefore no individual bird or background, appears on both
sides. All Ruddy Kingfisher samples stay in validation, both because they are
the measure of sensitivity and because their windows are not onset aligned, so
build_all_labels would place the label wrongly.

Fresh negatives from untouched recordings were not an option: the validation
selection already consumed every recording containing the rarer species, which
leaves 0 events for 60 of the 70 species.

The output is a new file, dataset_split.h5 is never modified:

    /train       existing samples + the new species negatives
    /test        copied unchanged
    /validation  the held-out remainder

Negatives keep their real species name, so training code must treat anything
that is not the target species as a negative. birdcalledge.training.is_target
does that; the train_*.py scripts need the same change.

@author: Daniel
"""

import argparse
import collections
import platform
import shutil
from pathlib import Path

import numpy as np
import tables

import birdcalledge

results_dir = Path(__file__).parent.parent / 'data'

if platform.system() == "Windows":
    VALIDATION = Path(r"\\bucket.oist.jp\bucket\FukaiU\danielmk\okeon\dataset_validation.h5")
else:
    VALIDATION = Path("/bucket/FukaiU/danielmk/okeon/dataset_validation.h5")

SPLIT = results_dir / 'dataset_split.h5'
OUT_PATH = results_dir / 'dataset_split_negatives.h5'

TARGET_SPECIES = 'Ruddy Kingfisher'
TRAIN_FRACTION = 0.75
SEED = 20261001


def plan_split(species, filename, train_fraction, rng):
    """Assign whole recordings to one side or the other.

    One recording usually holds several species, so the assignment has to be
    global: splitting each species independently puts the same recording in
    both halves and leaks its background across the split. Species are handled
    rarest first, because they have the fewest recordings to work with and the
    common species can absorb whatever constraint is left over.
    """
    assignment = {}

    # anything sharing a recording with a target sample stays in validation,
    # so the sensitivity measurement keeps all of its material
    for recording in sorted(set(filename[species == TARGET_SPECIES])):
        assignment[recording] = "validation"

    # the name breaks ties, otherwise equally common species are ordered by set
    # iteration and the seed alone does not reproduce the split
    rarest_first = sorted(set(species),
                          key=lambda name: (int((species == name).sum()), name))

    for name in rarest_first:
        if name == TARGET_SPECIES:
            continue

        rows = np.where(species == name)[0]
        counts = collections.Counter(filename[rows])
        recordings = list(counts)

        wanted_validation = (1.0 - train_fraction) * len(rows)
        in_validation = sum(n for r, n in counts.items()
                            if assignment.get(r) == "validation")

        unassigned = [r for r in recordings if r not in assignment]
        rng.shuffle(unassigned)

        for recording in unassigned:
            if in_validation < wanted_validation:
                assignment[recording] = "validation"
                in_validation += counts[recording]
            else:
                assignment[recording] = "train"

    side = np.array([assignment.get(f, "validation") for f in filename])

    return np.where(side == "train")[0], np.where(side == "validation")[0]


def copy_samples(source, dest_h5, rows, group_name):
    """Append the given rows of a dataset group to another file."""
    table = source.samples

    for i in rows:
        meta = table[i]
        birdcalledge.datastructure.append_sample(
            dest_h5,
            float(meta['call_duration']),
            float(meta['confidence']),
            float(meta['t_start']),
            float(meta['t_stop']),
            meta['species'].decode(),
            meta['filename'].decode(),
            float(meta['confidence_threshold']),
            float(meta['f_low']),
            float(meta['f_high']),
            int(meta['bandpass_order']),
            float(meta['threshold_k']),
            float(meta['time_pre']),
            float(meta['time_post']),
            float(meta['sr']),
            source.audio[i],
            source.spike_times[i],
            source.spike_channels[i],
            group_name=group_name,
        )


def report_species_coverage(species, train_rows, val_rows):
    """Species that ended up entirely on one side, which the split cannot avoid."""
    in_train = collections.Counter(species[train_rows])
    in_val = collections.Counter(species[val_rows])

    no_validation = sorted(n for n in set(species) if in_val[n] == 0)
    no_training = sorted(n for n in set(species)
                         if in_train[n] == 0 and n != TARGET_SPECIES)

    thin = sorted((in_val[n], n) for n in set(species)
                  if 0 < in_val[n] < 10 and n != TARGET_SPECIES)[:6]

    print(f"  species with no held-out samples : {len(no_validation)}")
    for name in no_validation:
        print(f"      {name} ({in_train[name]} in training)")

    print(f"  species absent from training     : {len(no_training)}"
          f"{' (unseen-species controls)' if no_training else ''}")
    for name in no_training:
        print(f"      {name} ({in_val[name]} held out)")

    if thin:
        print("  thinnest held-out species        : "
              + ", ".join(f"{name} n={n}" for n, name in thin))


def report_baseline(kept_rows, species, args):
    """What the current network scores on the samples that stay in validation."""
    if args.false_positives is None or not args.false_positives.exists():
        return

    with np.load(args.false_positives, allow_pickle=True) as data:
        y_pred = data['y_pred']

    if len(y_pred) != len(species):
        print(f"  (skipping baseline, {len(y_pred)} predictions for {len(species)} samples)")
        return

    kept = np.zeros(len(species), dtype=bool)
    kept[kept_rows] = True
    target = species == TARGET_SPECIES

    before = np.mean(y_pred[~target])
    after = np.mean(y_pred[kept & ~target])
    print(f"\ncurrent network on non-target samples:")
    print(f"  whole validation set   : {100 * before:.2f}% false positives")
    print(f"  samples kept held out  : {100 * after:.2f}%  <- the number to beat")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--validation", type=Path, default=VALIDATION)
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--out-path", type=Path, default=OUT_PATH)
    parser.add_argument("--train-fraction", type=float, default=TRAIN_FRACTION)
    parser.add_argument("--false-positives", type=Path, default=None,
                        help="false_positives_*.npz, to report the baseline on the "
                             "samples that stay held out")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dry-run", action="store_true",
                        help="report the split without writing the dataset")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    with tables.open_file(args.validation, mode="r") as src:
        table = src.root.validation.samples
        species = np.array([s.decode() for s in table.col("species")])
        filename = np.array([f.decode() for f in table.col("filename")])

        train_rows, val_rows = plan_split(species, filename, args.train_fraction, rng)

        print(f"{len(species)} validation samples, {len(set(species))} species")
        print(f"  to training  : {len(train_rows)} negatives")
        print(f"  held out     : {len(val_rows)} "
              f"({(species[val_rows] == TARGET_SPECIES).sum()} {TARGET_SPECIES})")

        shared = set(filename[train_rows]) & set(filename[val_rows])
        if shared:
            raise RuntimeError(f"{len(shared)} recordings would appear on both sides")
        print("  no recording appears on both sides")

        report_species_coverage(species, train_rows, val_rows)
        report_baseline(val_rows, species, args)

        if args.dry_run:
            return

        if args.out_path.exists():
            raise FileExistsError(f"{args.out_path} exists, delete it to rebuild")

        print(f"\ncopying {args.split.name} -> {args.out_path.name}", flush=True)
        shutil.copy2(args.split, args.out_path)

        with tables.open_file(args.out_path, mode="r+") as dest:
            before = dest.root.train.samples.nrows

            print(f"appending {len(train_rows)} negatives to /train", flush=True)
            copy_samples(src.root.validation, dest, train_rows, "train")

            print(f"writing {len(val_rows)} samples to /validation", flush=True)
            _create_group_like(dest, src.root.validation, "validation")
            copy_samples(src.root.validation, dest, val_rows, "validation")

            print(f"\n/train      {before} -> {dest.root.train.samples.nrows}")
            print(f"/test       {dest.root.test.samples.nrows}")
            print(f"/validation {dest.root.validation.samples.nrows}")

    print(f"\nwrote {args.out_path}")


def _create_group_like(dest_h5, source_group, group_name):
    """An empty group inside an existing file, laid out like source_group."""
    filters = tables.Filters(complevel=5, complib='blosc')
    group = dest_h5.create_group("/", group_name)

    dest_h5.create_table(group, "samples",
                         description=birdcalledge.datastructure.SampleMeta,
                         filters=filters)
    dest_h5.create_earray(group, "audio", atom=tables.Float32Atom(),
                          shape=(0, source_group.audio.shape[1]), filters=filters)
    dest_h5.create_vlarray(group, "spike_times", atom=tables.Float64Atom(), filters=filters)
    dest_h5.create_vlarray(group, "spike_channels", atom=tables.Int16Atom(), filters=filters)
    dest_h5.create_earray(group, "quality_rating", atom=tables.Float32Atom(),
                          shape=(0,), filters=filters)


if __name__ == "__main__":
    main()
