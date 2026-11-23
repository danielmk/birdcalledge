# -*- coding: utf-8 -*-
"""
Sampling weights for the species negatives, from how much airtime each species
actually holds in the OKEON soundscape.

Negatives are capped per species when they are extracted (MAX_PER_SPECIES in
process_validation_dataset.py), which is right for a benchmark and wrong for
training: it hands a species that sings all summer the same share of the batch
as one detected fifty times in six years. A uniform draw over the 5948 species
negatives gives the Large Brown Cicada 136 of them, so roughly 0.9% of a 1024
sample batch goes to the sound that causes more than half of the false
positives.

The weight of a species is its share of total detection seconds in the whole
BirdNET survey, optionally multiplied by the false-positive rate the current
network scores on it, so the batch is spent where the field damage is:

    weight = airtime_share * (fp_rate + fp_floor) ** fp_exponent

By airtime alone the Brown-eared Bulbul (17.8% of all detection seconds) is a
far bigger field problem than the Large Brown Cicada (0.14%), even though the
cicada has the worse per-sample rate. Both matter, which is what the product is
for.

One caveat worth knowing before trusting the numbers: BirdNET only labels a
cicada when the cicada is the dominant sound, so its airtime share badly
understates how much of the summer soundscape it is actually in. --boost exists
for exactly that case.

Writes data/species_weights.json, which birdcalledge.training reads when
TrainingConfig.species_weights is set.

Run with the birdcalledge conda environment, e.g.

    conda run -n birdcalledge python scripts/process_species_weights.py \
        --false-positives data/false_positives_synnetqatv3_from_checkpoint_2000_epoch_1500_validation.npz

@author: Daniel
"""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import tables

results_dir = Path(__file__).parent.parent / 'data'

if platform.system() == "Windows":
    DETECTIONS = Path(r"\\bucket.oist.jp\bucket\FukaiU\danielmk\okeon_birdnet\all_detections.csv")
else:
    DETECTIONS = Path("/bucket/FukaiU/danielmk/okeon_birdnet/all_detections.csv")

OUT_PATH = results_dir / 'species_weights.json'

TARGET_SPECIES = 'Ruddy Kingfisher'

# a species that never fires should still be trained on, so the rate it is
# multiplied by has a floor rather than going to zero
FP_FLOOR = 0.05

# no single species may take more than this share of the species stratum, which
# keeps one abundant confuser from crowding out the other sixty-nine
MAX_SHARE = 0.25


def airtime_share(detections, target_species):
    """Each species' share of total detection seconds, target excluded."""
    d = detections[detections.Species_Name != target_species].copy()
    d["seconds"] = d.Time_End - d.Time_start

    secs = d.groupby("Species_Name").seconds.sum()

    return secs / secs.sum()


def false_positive_rates(path):
    """{species: rate} from an evaluate_validation_false_positives.py output."""
    if path is None:
        return None

    with np.load(path, allow_pickle=True) as data:
        names = [str(s) for s in data['species']]
        rates = [float(r) for r in data['fp_rate']]

    return dict(zip(names, rates))


def cap_shares(weights, max_share):
    """Hold every weight under max_share, spreading what is taken off the rest.

    Capping changes the total, which can push a second species over the cap, so
    this repeats until nothing is above it.
    """
    w = weights / weights.sum()

    for _ in range(100):
        over = w > max_share
        if not over.any():
            break
        spare = (w[over] - max_share).sum()
        w[over] = max_share
        if (~over).any():
            w[~over] += spare * w[~over] / w[~over].sum()

    return w / w.sum()


def dataset_species(path, group_name="train"):
    """Species present as negatives in a split, to report coverage."""
    if path is None or not Path(path).exists():
        return None

    with tables.open_file(path, mode="r") as h5:
        raw = h5.get_node(f"/{group_name}").samples.col("species")

    species = np.array([s.decode() if isinstance(s, bytes) else s for s in raw])

    return set(species) - {TARGET_SPECIES, 'None', 'Context noise'}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detections", type=Path, default=DETECTIONS)
    parser.add_argument("--out-path", type=Path, default=OUT_PATH)
    parser.add_argument("--false-positives", type=Path, default=None,
                        help="false_positives_*.npz; without it the weights are "
                             "airtime alone")
    parser.add_argument("--fp-exponent", type=float, default=1.0,
                        help="0 for pure prevalence, 1 for prevalence x FP rate")
    parser.add_argument("--fp-floor", type=float, default=FP_FLOOR)
    parser.add_argument("--max-share", type=float, default=MAX_SHARE)
    parser.add_argument("--min-detections", type=int, default=10,
                        help="species below this are left out of the weight file "
                             "and fall back to the floor at sampling time")
    parser.add_argument("--boost", nargs="+", default=None, metavar="SPECIES=FACTOR",
                        help="multiply a species' weight, for one whose airtime the "
                             "survey understates, e.g. \"Large Brown Cicada=4\"")
    parser.add_argument("--dataset", type=Path,
                        default=results_dir / 'dataset_split_negatives.h5',
                        help="split to report weight coverage against")
    parser.add_argument("--dry-run", action="store_true",
                        help="report the weights without writing them")
    args = parser.parse_args()

    detections = pd.read_csv(args.detections,
                             usecols=["Filename", "Time_start", "Time_End", "Species_Name"])
    print(f"{len(detections)} detections, {detections.Species_Name.nunique()} species",
          flush=True)

    counts = detections.groupby("Species_Name").size()
    keep = counts[counts >= args.min_detections].index
    detections = detections[detections.Species_Name.isin(keep)]
    print(f"{len(keep)} species with at least {args.min_detections} detections", flush=True)

    share = airtime_share(detections, TARGET_SPECIES)

    rates = false_positive_rates(args.false_positives)
    if rates is None:
        weights = share.copy()
        print("no false-positive file given, weighting by airtime alone", flush=True)
    else:
        rate = share.index.map(lambda n: rates.get(n, 0.0))
        weights = share * (np.asarray(rate, dtype=float) + args.fp_floor) ** args.fp_exponent
        missing = sum(1 for n in share.index if n not in rates)
        print(f"false-positive rates for {len(share) - missing} of {len(share)} species, "
              f"the rest scored at the floor {args.fp_floor}", flush=True)

    if args.boost:
        for item in args.boost:
            name, _, factor = item.partition("=")
            if name not in weights.index:
                raise SystemExit(f"--boost names {name!r}, which is not in the survey")
            weights[name] *= float(factor)
            print(f"boosted {name} by {factor}", flush=True)

    weights = cap_shares(weights, args.max_share).sort_values(ascending=False)

    print(f"\ntop 20 of {len(weights)} weighted species:")
    print(f"  {'species':<32} {'weight':>8} {'airtime':>9} {'FP rate':>9}")
    for name in weights.index[:20]:
        fp = "-" if rates is None else f"{100 * rates.get(name, float('nan')):8.1f}%"
        print(f"  {name:<32} {100 * weights[name]:7.2f}% {100 * share[name]:8.2f}% {fp:>9}")

    present = dataset_species(args.dataset)
    if present is not None:
        covered = present & set(weights.index)
        print(f"\n{len(covered)} of the {len(present)} species negatives in "
              f"{args.dataset.name} are weighted, "
              f"{len(present - covered)} fall back to the floor")
        print(f"  weighted share going to species the dataset actually holds: "
              f"{100 * weights[weights.index.isin(present)].sum():.1f}%")

    if args.dry_run:
        return

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_path, "w") as handle:
        json.dump({str(k): float(v) for k, v in weights.items()}, handle, indent=1)

    print(f"\nwrote {args.out_path}")


if __name__ == "__main__":
    main()
