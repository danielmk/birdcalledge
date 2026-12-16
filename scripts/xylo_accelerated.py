"""
Run a checkpoint on the XyloAudio 3 dev kit in accelerated time over the
hand-annotated field recordings, and score the chip exactly as the simulation
was scored.

Each recording is encoded by the software AFE (the same cached rasters
evaluate_annotated.py uses), streamed into the chip's SNN core as one unbroken
run in chunks, and the readout potential is read back at every 5 ms step. The
readout threshold is raised out of reach on the chip, so the readout integrates
without reset like the simulation's 'vmem' readout, and the integer potential
divided by the quantizer's readout scale is in the same units. The traces are
written in the layout evaluate_annotated.py reads, so the chip gets the same
recall and false-alarm table as the paper's simulation numbers:

    python scripts/evaluate_annotated.py --traces data/xylo/<run>/annotated_trace.npz

The board cannot reset its state (rockpool's XyloSamna.reset_state is a no-op),
so every recording is preceded by enough silence for all state to decay -- ten
of the slowest time constants -- and the readout at the end of that silence is
logged; it should be zero.

After the run it compares the chip trace with the simulation's saved trace for
the same checkpoint, recording by recording.

With --readout spikes the chip keeps its readout threshold and returns only the
readout neuron's spikes, monitoring nothing else -- far faster on the board,
where the 'vmem' readout reads every hidden neuron's state each step. A spike
is a step at or above the threshold, so the alarms at that one threshold are
the simulation's -- except that the readout then resets, which the field
evaluation's readout never does; the report says how many alarms that changes.
The saved traces are then spike counts, and only the operating threshold is
scored.

    python scripts/xylo_accelerated.py --limit 1 --seconds 60     # quick check
    python scripts/xylo_accelerated.py                             # all 24, resumes
    python scripts/xylo_accelerated.py --backend torch --limit 1   # no board: the
        # same pipeline with the QAT network standing in for the chip
    python scripts/xylo_accelerated.py --readout spikes            # all 24, fast

Backends: 'chip' (default; needs the dev kit and a real samna), 'xylosim'
(bit-exact simulator; Linux/WSL only) and 'torch' (the QAT network; anywhere).
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import xylo_deploy as xd
import evaluate_annotated as ev
import field_continuous


class Chip:
    """The SNN core of the dev kit, accelerated time, readout potential out."""

    def __init__(self, dep, args):
        from rockpool.devices.xylo.syns65302 import XyloSamna

        spikes = args.readout == 'spikes'
        self.xm = XyloSamna(device=xd.find_board(), config=dep.config(reset=spikes),
                            dt=dep.dt, output_mode='Spike' if spikes else 'Vmem',
                            power_frequency=args.power_frequency)
        time.sleep(args.warmup)

    def __call__(self, x, record_power=False):
        out, _, rec = self.xm.evolve(x.astype(int), record=False, record_power=record_power)
        return np.asarray(out, dtype=np.int64)[:, 0], rec


class Sim:
    """XyloSim: the chip's arithmetic in software. State carries across calls."""

    def __init__(self, dep, args):
        from rockpool.devices.xylo.syns65302 import XyloSim

        # the mapper's specification already carries dt
        spec = dict(dep.spec, dt=dep.dt)
        if args.readout == 'vmem':
            spec['threshold_out'] = np.full_like(np.asarray(spec['threshold_out']), xd.NEVER)
        self.xs = XyloSim.from_specification(
            **spec, output_mode='Spike' if args.readout == 'spikes' else 'Vmem')

    def __call__(self, x, record_power=False):
        out, _, _ = self.xs(x.astype(int), record=False)
        return np.asarray(out, dtype=np.int64)[:, 0], {}


class Torch:
    """The QAT network, scaled to integer readout units. For testing the
    pipeline without a board; rockpool carries its state across calls."""

    def __init__(self, dep, args):
        import torch
        import birdcalledge
        if args.readout != 'vmem':
            raise ValueError("the torch backend has the 'vmem' readout only")
        self.torch = torch
        self.net = birdcalledge.nets.load_trained(xd.ckpt_dir / dep.checkpoint, output='vmem')
        self.scale = dep.scale_out

    def __call__(self, x, record_power=False):
        with self.torch.no_grad():
            y = self.net(self.torch.from_numpy(x[None].astype(np.float32)), record=False)[0]
        return np.round(y[0, :, 0].numpy() * self.scale).astype(np.int64), {}


BACKENDS = {'chip': Chip, 'xylosim': Sim, 'torch': Torch}


def run_recording(backend, raster, dep, chunk, record_power):
    """Silence until the state is at rest, then the recording in chunks."""
    quiet = np.zeros((dep.settle_steps, raster.shape[1]), raster.dtype)
    v_settle, _ = backend(quiet)
    pieces, power = [], []
    t0 = time.time()
    for i in range(0, len(raster), chunk):
        v, rec = backend(raster[i:i + chunk], record_power)
        pieces.append(v)
        if record_power and rec:
            power.append({k: float(np.mean(rec[k])) for k in
                          ('io_power', 'analog_power', 'digital_power') if len(rec.get(k, []))}
                         | {'wall_s': float(rec.get('inf_duration', np.nan)),
                            'steps': len(v)})
    v = np.concatenate(pieces)
    if len(v) != len(raster):
        raise RuntimeError(f"got {len(v)} readout steps for {len(raster)} input steps")

    return v, int(v_settle[-1]), time.time() - t0, power


def compare(chip, sim, dt, threshold, args):
    """How closely one chip trace follows the simulation's."""
    a_c = ev.alarms(chip, dt, threshold, args.merge)[:, 0]
    a_s = ev.alarms(sim, dt, threshold, args.merge)[:, 0]
    matched = sum(np.any(np.abs(a_s - t) <= 0.25) for t in a_c) if len(a_s) else 0

    return {
        'r': float(np.corrcoef(chip, sim)[0, 1]),
        'mean_abs_diff': float(np.mean(np.abs(chip - sim))),
        'max_abs_diff': float(np.max(np.abs(chip - sim))),
        'disagree_pct': float(100 * np.mean((chip >= threshold) != (sim >= threshold))),
        'alarms_chip': len(a_c), 'alarms_sim': len(a_s), 'alarms_matched': int(matched),
    }


def report(run_dir, anns, args):
    """Chip against the simulation, per recording and in the field metrics."""
    chip = np.load(run_dir / 'annotated_trace.npz')
    meta = json.loads((run_dir / 'meta.json').read_text())
    dt, th = float(chip['dt']), meta['threshold']
    b = meta.get('backend', 'chip')       # which backend made these traces
    if meta.get('readout', 'vmem') == 'spikes':
        return report_spikes(run_dir, anns, args, chip, meta)
    sim_file = ev.out_dir / f"annotated_{Path(meta['checkpoint']).stem}_trace.npz"
    sim = np.load(sim_file) if sim_file.exists() else None
    done = [a for a in anns if a.filename in chip.files]

    import pandas as pd
    pd.set_option('display.width', 160)
    if sim is not None:
        rows = []
        for a in done:
            c = chip[a.filename]
            rows.append({'file': a.filename, **compare(c, sim[a.filename][:len(c)], dt, th, args)})
        df = pd.DataFrame(rows).set_index('file')
        df.columns = [c.replace('chip', b) for c in df.columns]
        print(f"\n{b} against the training network's simulation ({sim_file.name}), "
              f"threshold {th}:")
        print(df.round(4).to_string())
        print(f"alarms on both: {df.alarms_matched.sum()} of {df[f'alarms_{b}'].sum()} {b}, "
              f"{df.alarms_sim.sum()} simulated")
        df.to_csv(run_dir / f'{b}_vs_sim.csv')
    else:
        print(f"\nno simulated trace at {sim_file}; run evaluate_annotated.py first")

    done = [a for a in done if len(chip[a.filename]) * dt >= a.duration - 1]
    if not done:
        print("\n(field metrics need whole recordings; none run whole yet)")
        return
    score_args = SimpleNamespace(merge=args.merge, early=0.25, late=1.0)
    rows = []
    for name, traces in [(b, chip)] + ([('sim', sim)] if sim is not None else []):
        for t in sorted({0.8, 0.9, 1.0, 1.1, 1.2, th}):
            s = [ev.score(a, traces[a.filename][:len(chip[a.filename])], dt, t, score_args)
                 for a in done]
            hours = sum(len(chip[a.filename]) * dt for a in done) / 3600
            rows.append({'run': name, 'threshold': t,
                         'recall': sum(x['found'] for x in s) / max(1, sum(x['calls'] for x in s)),
                         'false_alarms_per_h': sum(x['false_alarms'] for x in s) / hours})
    print(f"\nfield metrics on the {len(done)} recordings run so far "
          f"({b} = this run, sim = the training network):")
    print(pd.DataFrame(rows).pivot(index='threshold', columns='run').round(3).to_string())


def report_spikes(run_dir, anns, args, chip, meta):
    """A spike-readout run against the training network at the operating
    threshold: spikes against the steps at or above it, alarms, field metrics."""
    dt, th = float(chip['dt']), meta['threshold']
    b = meta['backend']
    sim_file = ev.out_dir / f"annotated_{Path(meta['checkpoint']).stem}_trace.npz"
    if not sim_file.exists():
        print(f"\nno simulated trace at {sim_file}; run evaluate_annotated.py first")
        return
    sim = np.load(sim_file)
    done = [a for a in anns if a.filename in chip.files]
    # a spike is the readout at or above threshold: as a trace, threshold or 0
    spk = {a.filename: np.where(chip[a.filename] > 0, th, 0.0) for a in done}

    import pandas as pd
    pd.set_option('display.width', 160)
    rows = []
    for a in done:
        c, s = spk[a.filename], sim[a.filename][:len(spk[a.filename])]
        a_c = ev.alarms(c, dt, th, args.merge)[:, 0]
        a_s = ev.alarms(s, dt, th, args.merge)[:, 0]
        rows.append({'file': a.filename,
                     'spike_steps': int((c >= th).sum()), 'sim_steps_above': int((s >= th).sum()),
                     'spike_not_above': int(((c >= th) & (s < th)).sum()),
                     'above_no_spike': int(((s >= th) & (c < th)).sum()),
                     f'alarms_{b}': len(a_c), 'alarms_sim': len(a_s),
                     'onsets_equal': int(len(a_c) == len(a_s) and np.array_equal(a_c, a_s))})
    df = pd.DataFrame(rows).set_index('file')
    print(f"\n{b} readout spikes against the training network's readout at or above "
          f"{th} ({sim_file.name}):")
    print(df.to_string())
    print(f"alarms: {df[f'alarms_{b}'].sum()} {b}, {df.alarms_sim.sum()} simulated; "
          f"identical onsets in {df.onsets_equal.sum()} of {len(df)} recordings")
    df.to_csv(run_dir / f'{b}_spikes_vs_sim.csv')

    done = [a for a in done if len(spk[a.filename]) * dt >= a.duration - 1]
    if not done:
        print("\n(field metrics need whole recordings; none run whole yet)")
        return
    score_args = SimpleNamespace(merge=args.merge, early=0.25, late=1.0)
    hours = sum(len(spk[a.filename]) * dt for a in done) / 3600
    rows = []
    for name, traces in ((b, spk), ('sim', sim)):
        s = [ev.score(a, traces[a.filename][:len(spk[a.filename])], dt, th, score_args)
             for a in done]
        rows.append({'run': name, 'found': sum(x['found'] for x in s),
                     'calls': sum(x['calls'] for x in s),
                     'recall': sum(x['found'] for x in s) / max(1, sum(x['calls'] for x in s)),
                     'false_alarms': sum(x['false_alarms'] for x in s),
                     'false_alarms_per_h': sum(x['false_alarms'] for x in s) / hours})
    print(f"\nfield metrics at {th} on the {len(done)} recordings run so far ({hours:.2f} h):")
    print(pd.DataFrame(rows).set_index('run').round(3).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', default=xd.CHECKPOINT)
    p.add_argument('--threshold', type=float, default=xd.THRESHOLD,
                   help='detection threshold (default the operating one, xylo_deploy.THRESHOLD); '
                        'it sets the chip readout threshold only, not the weights')
    p.add_argument('--backend', choices=BACKENDS, default='chip')
    p.add_argument('--readout', choices=('vmem', 'spikes'), default='vmem',
                   help="'vmem': the readout potential every step, slow on the board; "
                        "'spikes': only the readout's spikes at the threshold, fast")
    p.add_argument('--chunk', type=float, default=30.0, help='seconds per evolve call')
    p.add_argument('--limit', type=int, help='only the first N recordings')
    p.add_argument('--seconds', type=float, help='only the first S seconds of each')
    p.add_argument('--files', nargs='*', help='only these recordings')
    p.add_argument('--record-power', action='store_true',
                   help='measure power too (accelerated-time power is not '
                        'real-time power; use xylo_realtime.py for the paper)')
    p.add_argument('--power-frequency', type=float, default=20.0)
    p.add_argument('--warmup', type=float, default=5.0, help='s to wait after configuring')
    p.add_argument('--merge', type=float, default=0.5)
    p.add_argument('--tag', help='run directory name under data/xylo')
    p.add_argument('--annotations', type=Path, default=ev.data_dir / 'annotations')
    p.add_argument('--report-only', action='store_true',
                   help='only compare an existing run (needs --tag)')
    args = p.parse_args()
    warnings.filterwarnings('ignore', message='.*ported to the v2 API.*')

    anns = ev.recordings(args.annotations)
    if args.files:
        anns = [a for a in anns if a.filename in args.files]
    anns = anns[:args.limit] if args.limit else anns

    spikes = '_spikes' if args.readout == 'spikes' else ''
    tag = args.tag or f"accelerated_{args.backend}{spikes}_{Path(args.checkpoint).stem}"
    run_dir = xd.out_dir / tag
    trace_path = run_dir / 'annotated_trace.npz'
    if args.report_only:
        return report(run_dir, anns, args)

    dep = xd.deployment(args.checkpoint, args.threshold)
    dt = dep.dt
    print(f"{args.checkpoint} on {args.backend}: readout threshold {args.threshold} = "
          f"{dep.meta['threshold_out_int']} on the chip (scale {dep.scale_out:.1f}), "
          f"{dep.settle_steps * dt:.1f} s of silence before each recording; "
          f"{args.readout} readout", flush=True)

    meta_path = run_dir / 'meta.json'
    traces, log = {}, []
    if trace_path.exists():
        with np.load(trace_path) as saved:
            traces = {k: saved[k] for k in saved.files if k != 'dt'}
        log = json.loads(meta_path.read_text()).get('recordings', [])
        print(f"resuming: {len(traces)} recordings already in {trace_path}", flush=True)

    backend = BACKENDS[args.backend](dep, args)
    chunk = int(round(args.chunk / dt))
    for i, a in enumerate(anns):
        raster = field_continuous.encode(a.filename, a.duration, dt)
        if args.seconds:
            raster = raster[:int(round(args.seconds / dt))]
        if a.filename in traces:
            if len(traces[a.filename]) == len(raster):
                continue
            # a shorter test run (--seconds) of this recording: run it again
            print(f"{a.filename}: saved trace has {len(traces[a.filename])} steps, "
                  f"this run wants {len(raster)}; running it again", flush=True)
            del traces[a.filename]
            log = [r for r in log if r['file'] != a.filename]
        if raster.max() > 15:
            raise ValueError(f"{a.filename}: {raster.max():.0f} events in one bin, the chip takes 15")

        v, v_rest, wall, power = run_recording(backend, raster, dep, chunk, args.record_power)
        # the readout potential in readout units, or the readout's spike counts
        traces[a.filename] = (v.astype(np.int8) if args.readout == 'spikes'
                              else (v / dep.scale_out).astype(np.float32))
        # with the spike readout, the spike count in the last silent step
        log.append({'file': a.filename, 'steps': len(v), 'wall_s': wall,
                    'readout_after_silence': v_rest, 'power': power})
        print(f"[{i + 1}/{len(anns)}] {a.filename}: {len(v) * dt:.0f} s in {wall:.0f} s, "
              f"readout after silence {v_rest}" + ("  <- not at rest" if v_rest else ""),
              flush=True)

        xd.save_npz(trace_path, dt=dt, **traces)
        meta_path.write_text(json.dumps(dep.meta | {'backend': args.backend,
                                                    'readout': args.readout,
                                                    'chunk_s': args.chunk,
                                                    'seconds': args.seconds,
                                                    'recordings': log}, indent=1))

    print(f"\nwrote {trace_path}")
    report(run_dir, anns, args)


if __name__ == '__main__':
    main()
