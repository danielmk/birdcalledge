# -*- coding: utf-8 -*-
"""
Run a checkpoint through XyloSim at the deployment settings and report how it
scores, including the per-species false positive rates when the split holds
more than the two training classes.

This is the simulation counterpart of deploy_accelerated_mode_validation.py:
same mapper -> quantize -> threshold pipeline, but XyloSim instead of
XyloSamna, so it needs no dev kit. It does need the xylosim package, which
ships manylinux wheels only -- on a Windows machine run it under WSL:

    wsl -e bash -c "cd <worktree> && PYTHONPATH=\\$PWD \\
        ~/miniforge3/envs/birdcalledge/bin/python scripts/xylosim_validate.py ..."

The older xylosim_check_*.py scripts each pin one checkpoint at module level.
This one takes it as an argument, so the same baseline can be rerun against a
new run without editing anything.

Examples
--------
The deployed network over the two-class test split:

    python scripts/xylosim_validate.py \\
        --checkpoint synnetqatv3_from_checkpoint_2000_epoch_1500.pt \\
        --net synnetqatv3

The same network over the 70-species validation set, which is the one that
says anything about the cicada:

    python scripts/xylosim_validate.py \\
        --checkpoint synnetqatv3_from_checkpoint_2000_epoch_1500.pt \\
        --net synnetqatv3 \\
        --dataset dataset_validation.h5 --group validation
"""

import argparse
import time
from pathlib import Path

import numpy as np
import tables
import torch

import sys
from pathlib import Path

# Running a script by path puts scripts/ on sys.path, not the repository root,
# so ``import birdcalledge`` resolves to whichever copy pip installed rather
# than this checkout. In a worktree those are different branches, and the
# failure is silent: the configs below come from this file while the code they
# name comes from somewhere else.
sys.path.insert(0, str(Path(__file__).parent.parent))

import birdcalledge
import rockpool.transform.quantize_methods as q
from rockpool.devices.xylo.syns65302 import XyloSim, mapper

results_dir = Path(__file__).parent.parent / 'data'
ckpt_dir = results_dir / 'checkpoints'

TARGET_SPECIES = 'Ruddy Kingfisher'


def quantize(net, method):
    """The deployment pipeline: float graph -> quantized XyloSim network."""
    spec = mapper(net.as_graph(), weight_dtype='float',
                  threshold_dtype='float', dash_dtype='float')
    spec.update(getattr(q, method)(**spec))

    return XyloSim.from_specification(**spec)


def run(qnet, rasters, eval_start_idx, reset=False):
    """Whether each sample fires at any point after the evaluation start.

    ``reset`` clears the neuron state before each sample. It defaults to off,
    because the deployed chip runs continuously and never resets, and because
    training does not reset either -- and a benchmark that disagrees with both
    reports a failure deployment does not have. Resetting here rated
    synnetqatv9 epoch 750 at 0.613 balanced accuracy while the same checkpoint
    found 130 of 132 kingfishers in ten minutes of continuous field audio, and
    scored 0.955-0.967 here without the reset.

    The cost of leaving it off is that each clip inherits the state left by
    whichever unrelated clip preceded it, so the score depends on the order of
    the split. Measured over three shuffles that moves the balanced accuracy by
    0.004 to 0.031 depending on the checkpoint, which is the noise floor of any
    comparison made this way. Turn it on to measure a clip in isolation, or to
    ask how a network behaves from rest.
    """
    fired = np.zeros(len(rasters), dtype=bool)
    counts = np.zeros(len(rasters), dtype=int)
    t0 = time.time()
    qnet.reset_state()

    for i, raster in enumerate(rasters):
        if reset:
            qnet.reset_state()
        out, _, _ = qnet(raster, record=False)
        tail = np.asarray(out)[eval_start_idx:, 0]
        fired[i] = np.any(tail > 0)
        counts[i] = tail.sum()

        if (i + 1) % 250 == 0:
            rate = (i + 1) / (time.time() - t0)
            print(f"  {i + 1}/{len(rasters)}  ({rate:.1f}/s, "
                  f"{(len(rasters) - i - 1) / rate / 60:.1f} min left)", flush=True)

    return fired, counts


def per_species(fired, species, target_species, min_samples):
    """False positive rate for each non-target species, worst first."""
    rows = []
    for name in sorted(set(species)):
        if name == target_species:
            continue
        mask = species == name
        if mask.sum() < min_samples:
            continue
        rows.append((name, int(mask.sum()), float(fired[mask].mean())))

    return sorted(rows, key=lambda r: -r[2])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True,
                        help="filename in data/checkpoints")
    parser.add_argument("--net", required=True,
                        help="a factory in birdcalledge.nets, e.g. synnetqatv3")
    parser.add_argument("--dataset", default="dataset_split.h5",
                        help="filename in data/")
    parser.add_argument("--group", default="test")
    parser.add_argument("--target-species", default=TARGET_SPECIES)
    parser.add_argument("--threshold-out", type=float, default=1.0,
                        help="the readout threshold used at deployment")
    parser.add_argument("--t-stop", type=float, default=2.504)
    parser.add_argument("--eval-start", type=float, default=1.0,
                        help="seconds to ignore before counting a firing")
    parser.add_argument("--reset", action="store_true",
                        help="clear the neuron state before each sample; off by "
                             "default, so the run matches the continuously "
                             "running device and the training loop")
    parser.add_argument("--quantize-method", default="global_quantize",
                        choices=["global_quantize", "channel_quantize"])
    parser.add_argument("--limit", type=int, default=None,
                        help="stop after this many samples, for a quick look")
    parser.add_argument("--min-species-samples", type=int, default=10,
                        help="species with fewer samples are left out of the table")
    parser.add_argument("--out", default=None,
                        help="npz to write the per-sample result to; defaults to "
                             "xylosim_<checkpoint stem>_<group>.npz")

    return parser.parse_args()


def main():
    args = parse_args()

    dataset_path = results_dir / args.dataset
    net_fn = getattr(birdcalledge.nets, args.net)

    net = net_fn(output='spikes', threshold_out=args.threshold_out)
    ckpt = torch.load(ckpt_dir / args.checkpoint, map_location="cpu")
    net.load_state_dict(ckpt["model_state"])
    print(f"{args.checkpoint} loaded into {args.net} "
          f"(threshold_out={args.threshold_out})", flush=True)

    y_true, species = birdcalledge.datastructure.load_test_labels(
        str(dataset_path), target_species=args.target_species,
        group_name=args.group)

    with tables.open_file(dataset_path, mode="r") as dst:
        group = dst.root.__getattr__(args.group)
        rasters = np.array(birdcalledge.training.build_all_rasters_new(
            group, args.t_stop, net.dt, net.size_in))

    if args.limit is not None:
        rasters, y_true, species = (rasters[:args.limit], y_true[:args.limit],
                                    species[:args.limit])

    print(f"{dataset_path.name} /{args.group}: {len(rasters)} samples, "
          f"{int((y_true == 1).sum())} target, {len(set(species))} species",
          flush=True)

    qnet = quantize(net, args.quantize_method)
    print(f"mapped and {args.quantize_method}d", flush=True)

    fired, counts = run(qnet, rasters, int(args.eval_start / net.dt), args.reset)
    rates = birdcalledge.evaluation.confusion_rates(y_true, fired.astype(int))

    print(f"\nXyloSim, {args.checkpoint}, {args.quantize_method}, "
          f"threshold_out={args.threshold_out}, "
          f"{'reset per sample' if args.reset else 'state carried between samples'}")
    print(f"  TPR {rates['tpr']:.3f}   TNR {rates['tnr']:.3f}   "
          f"balanced accuracy {rates['balanced_accuracy']:.3f}")
    print(f"  fired overall {fired.mean():.3f}   "
          f"mean spikes/sample {counts.mean():.1f}")

    table = per_species(fired, species, args.target_species,
                        args.min_species_samples)
    if len(table) > 1:
        print(f"\nfalse positive rate by species "
              f"(>= {args.min_species_samples} samples), worst first:")
        for name, n, fp in table[:25]:
            print(f"  {name:<34} n={n:>5}  {100 * fp:5.1f}%")

    out = args.out or f"xylosim_{Path(args.checkpoint).stem}_{args.group}.npz"
    np.savez(results_dir / out, fired=fired, counts=counts,
             y_true=y_true, species=species,
             checkpoint=args.checkpoint, net=args.net,
             threshold_out=args.threshold_out,
             quantize_method=args.quantize_method)
    print(f"\nwrote {results_dir / out}")


if __name__ == "__main__":
    main()
