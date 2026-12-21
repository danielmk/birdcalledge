# -*- coding: utf-8 -*-
"""
BirdNET's Ruddy Kingfisher score for every window of the hand-annotated
recordings: the reference detector for the field evaluation.

The survey (process_birdnet_survey.py) kept only detections at confidence
>= 0.8 among each window's top five species, which gives one point on
BirdNET's curve. Comparing it with the network needs the whole curve, so this
keeps the target's score for every window, however low, and the threshold is
swept afterwards by compare_birdnet_annotated.py, exactly as the network's
readout threshold is.

Settings, and why only these matter:

  * model: acoustic 3.0, the version that ran the survey and so labelled the
    training clips (--version to change, e.g. 2.4 as a secondary run).
  * windows: 3 s, with --overlap 2 s, a 1 s hop. The default non-overlapping
    windows (0, 3, 6 ... s) are an exact subset, so one run gives both.
  * species: only the target is requested. BirdNET 3.0 scores species
    independently (sigmoid, multi-label), so leaving the others out changes
    nothing about the target's score; the location/week filter likewise.
    The script verifies this on the first recording against a run over all
    species (--no-check skips it).
  * sensitivity and threshold: sensitivity shifts every logit equally and so
    never reorders windows; the threshold is swept later. The run asks for
    everything at a near-zero threshold and fails loudly if a window is
    missing rather than assuming it scored below it.

Output, data/evaluation/birdnet_<version>_annotated.npz: per recording the
window start times and target scores, plus the settings.

Runs in an environment with the birdnet package (pip install "birdnet[pt]"),
not the training one; it reads the annotation JSONs directly so it needs
nothing from this repository's package:

    python scripts/birdnet_annotated.py
    python scripts/birdnet_annotated.py --version 2.4 --backend tf
"""

import argparse
import json
import os
import pathlib
import platform
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
ANNOTATIONS = ROOT / 'data' / 'annotations'
OUT_DIR = ROOT / 'data' / 'evaluation'
if platform.system() == 'Windows':
    RAW_ROOT = pathlib.Path('//bucket.oist.jp/bucket/FukaiU/danielmk/okeon')
else:
    RAW_ROOT = pathlib.Path('/bucket/FukaiU/danielmk/okeon')

TARGET_SCIENTIFIC = 'Halcyon coromanda'
FLOOR = 1e-6          # near-zero threshold: every window should come back


def annotated_recordings(ann_dir):
    """The complete annotations, as (filename, duration)."""
    out = []
    for path in sorted(ann_dir.glob('*.json')):
        d = json.loads(path.read_text(encoding='utf-8'))
        if d.get('complete'):
            out.append((d['filename'], float(d['duration'])))
    if not out:
        raise SystemExit(f"no complete annotations in {ann_dir}")

    return out


def recording_path(raw_root, filename):
    """SITE/YEAR/SITE_YYYYMMDD_HHMMSS.flac, as birdcalledge.annotation has it."""
    site, date = filename.split('_')[:2]

    return raw_root / site / date[:4] / filename


def target_label(model):
    labels = [s for s in model.species_list if TARGET_SCIENTIFIC in s]
    if len(labels) != 1:
        raise SystemExit(f"expected one label for {TARGET_SCIENTIFIC}, found {labels}")

    return labels[0]


def frame(result):
    """The result as a table with start, end, species, confidence columns,
    whatever this version of birdnet calls them."""
    df = result.to_dataframe()
    cols = {c.lower(): c for c in df.columns}
    pick = lambda *names: next(cols[n] for n in names if n in cols)
    return df.rename(columns={
        pick('start_time', 'start', 'time_start'): 'start',
        pick('end_time', 'end', 'time_end'): 'end',
        pick('species_name', 'species', 'label'): 'species',
        pick('confidence', 'score', 'prob'): 'confidence',
        pick('input', 'file', 'filename', 'input_path'): 'input',
    })


def windows(df, label, duration, hop, segment):
    """Start times and target scores of every window, complete or an error."""
    df = df[df['species'] == label]
    starts = np.round(df['start'].to_numpy(float), 3)
    expected = np.round(np.arange(0, duration - segment + 1e-6, hop), 3)
    missing = np.setdiff1d(expected, starts)
    if len(missing):
        raise RuntimeError(f"{len(missing)} of {len(expected)} windows came back without "
                           f"a target score (first at {missing[0]} s); the threshold "
                           f"does not return everything in this birdnet version")
    order = np.argsort(starts)

    return starts[order], df['confidence'].to_numpy(float)[order]


def predict(model, files, args, species=None):
    kw = dict(top_k=1 if species else args.top_k_check,
              default_confidence_threshold=FLOOR,
              overlap_duration_s=args.overlap, n_workers=args.workers,
              batch_size=args.batch_size, device=args.device)
    if species:
        kw['custom_species_list'] = species

    return frame(model.predict([str(f) for f in files], **kw))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--version', default='3.0')
    p.add_argument('--backend', default='pt')
    p.add_argument('--overlap', type=float, default=2.0, help='s; 2 gives a 1 s hop')
    p.add_argument('--raw-root', type=pathlib.Path, default=RAW_ROOT)
    p.add_argument('--annotations', type=pathlib.Path, default=ANNOTATIONS)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--device', default='CPU')
    p.add_argument('--top-k-check', type=int, default=20,
                   help='species per window in the all-species check run')
    p.add_argument('--no-check', action='store_true')
    p.add_argument('--out', type=pathlib.Path)
    args = p.parse_args()

    import birdnet
    from importlib.metadata import version
    birdnet_version = version('birdnet')   # the package has no __version__

    recs = annotated_recordings(args.annotations)
    files = [recording_path(args.raw_root, f) for f, _ in recs]
    absent = [str(f) for f in files if not f.exists()]
    if absent:
        raise SystemExit(f"cannot find {absent}")

    print(f"birdnet {birdnet_version}: acoustic {args.version} "
          f"({args.backend}), {len(files)} recordings, overlap {args.overlap} s", flush=True)
    model = birdnet.load('acoustic', args.version, args.backend)
    label = target_label(model)
    segment = 3.0
    hop = segment - args.overlap
    print(f"target label: {label!r}", flush=True)

    t0 = time.time()
    df = predict(model, files, args, species=[label])
    print(f"predicted {sum(d for _, d in recs) / 3600:.2f} h in {time.time() - t0:.0f} s",
          flush=True)

    out = {}
    for (name, duration), f in zip(recs, files):
        sel = df[df['input'].astype(str).map(lambda s: pathlib.Path(s).name) == name]
        out[f'{name}/start'], out[f'{name}/score'] = windows(sel, label, duration, hop, segment)

    if not args.no_check:
        # the target alone and among all species must score the same
        full = predict(model, files[:1], args)
        full = full[full['species'] == label]
        name = recs[0][0]
        s_alone = dict(zip(out[f'{name}/start'], out[f'{name}/score']))
        diff = [abs(s_alone[round(s, 3)] - c) for s, c in
                zip(full['start'].to_numpy(float), full['confidence'].to_numpy(float))
                if round(s, 3) in s_alone]
        if not diff:
            print("check: the target never made the top "
                  f"{args.top_k_check} in {name}; nothing to compare", flush=True)
        elif max(diff) > 1e-4:
            raise SystemExit(f"target scores differ with and without the other species "
                             f"(max {max(diff):.4f}); the species filter is not neutral")
        else:
            print(f"check: target scores identical with all species "
                  f"({len(diff)} windows, max diff {max(diff):.1e})", flush=True)

    meta = {'birdnet': birdnet_version, 'model': args.version,
            'backend': args.backend, 'label': label, 'segment_s': segment,
            'overlap_s': args.overlap, 'hop_s': hop, 'floor': FLOOR,
            'recordings': [n for n, _ in recs]}
    dest = args.out or OUT_DIR / f"birdnet_{args.version}_annotated.npz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + '.tmp')
    with open(tmp, 'wb') as handle:
        np.savez_compressed(handle, meta=json.dumps(meta), **out)
    os.replace(tmp, dest)
    print(f"wrote {dest}", flush=True)


if __name__ == '__main__':    # birdnet spawns worker processes
    main()
