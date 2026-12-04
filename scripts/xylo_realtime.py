"""
Run a checkpoint on the whole XyloAudio 3 chip in real time -- its microphone,
its analogue/digital front end with divisive normalisation, and the SNN -- and
log the readout and the power rails as it runs.

Three kinds of session, all written the same way:

  idle      nothing played: the chip's power at rest in a quiet room, and how
            often it alarms with nothing calling
                python scripts/xylo_realtime.py --duration 300 --tag idle

  playback  a field recording played through a speaker next to the dev kit,
            after --lead seconds of quiet, so one file holds idle power,
            active power, and the chip's alarms on a recording that is
            annotated and was scored in simulation
                python scripts/xylo_realtime.py --play YACHOOP_20180606_060000.flac \\
                    --start 400 --length 120 --gain -6

  live      the dev kit outdoors or wherever, for as long as --duration;
            Ctrl-C ends it early and keeps everything

The readout runs with its real threshold, so the output spikes are the chip's
alarms as a field device would log them. The readout potential comes with
every step as well, divided by the quantizer's scale into the units the
simulation uses.

The script reads the event stream itself rather than calling
XyloMonitor.evolve in a loop: evolve clears the buffer on entry, so whatever
arrives between two calls is lost. Data are written every --save-every
seconds, so a crash or a pulled cable loses at most that much.

--report analyses a session: power per rail before and during playback, and,
for a played annotated recording, the chip's readout aligned with the
simulated readout of the same audio, alarms on each, and which annotated calls
the chip found:

    python scripts/xylo_realtime.py --report data/xylo/<session>.npz

Playback level matters and is not known in absolute terms. Keep the speaker,
distance and system volume fixed for every session, write them down, and
consider repeating a playback at two or three --gain values.
"""

import argparse
import json
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import xylo_deploy as xd

RAILS = ('io_power', 'analog_power', 'digital_power')


def load_playback(name, start, length, gain_db):
    """The audio to play: a recording by name or a path, mono, at gain."""
    import soundfile as sf
    from birdcalledge import annotation

    path = Path(name)
    if not path.exists():
        path = annotation.recording_path(name)
    info = sf.info(str(path))
    frames = None if length is None else int(length * info.samplerate)
    audio, sr = sf.read(str(path), start=int(start * info.samplerate), frames=frames or -1,
                        dtype='float32', always_2d=True)
    audio = audio[:, 0] * 10 ** (gain_db / 20)
    if np.abs(audio).max() >= 1.0:
        warnings.warn(f"playback clips at {gain_db} dB gain; lower --gain")

    return path.name, np.clip(audio, -1, 1), sr


class Session:
    """Everything recorded, kept as lists and written out on demand."""

    def __init__(self, dep, meta):
        self.dep, self.meta = dep, meta
        self.step, self.spike, self.vmem = [], [], []
        self.power = {k: [] for k in RAILS}
        self.power_wall = []
        self.clock = []                  # (wall s since start, last step seen)
        self.events = {}                 # named wall times: play_start, play_end
        self.t0 = time.perf_counter()

    def now(self):
        return time.perf_counter() - self.t0

    def save(self, path):
        step = np.asarray(self.step, np.int64)
        xd.save_npz(path,
                    step=step, spike=np.asarray(self.spike, np.int8),
                    vmem_int=np.asarray(self.vmem, np.int32),
                    readout=np.asarray(self.vmem, np.float32) / self.dep.scale_out,
                    clock=np.asarray(self.clock, float).reshape(-1, 2),
                    power_wall=np.asarray(self.power_wall, float),
                    **{k: np.asarray(v, float) for k, v in self.power.items()},
                    meta=json.dumps(self.meta | {'events': self.events}))


def record(args):
    import samna
    from rockpool.devices.xylo.syns65302 import XyloMonitor

    dep = xd.deployment(args.checkpoint, args.threshold)
    play = load_playback(args.play, args.start, args.length, args.gain) if args.play else None
    duration = args.duration
    if play:
        duration = args.lead + len(play[1]) / play[2] + args.tail

    meta = dep.meta | {
        'mode': 'realtime', 'clock_mhz': args.clock, 'dn_active': not args.no_dn,
        'power_frequency': args.power_frequency, 'duration_s': duration,
        'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'note': args.note,
        'play': None if not play else {'file': play[0], 'start_s': args.start,
                                       'length_s': len(play[1]) / play[2],
                                       'gain_db': args.gain, 'lead_s': args.lead,
                                       'output_device': args.output_device},
    }
    tag = args.tag or (f"realtime_{Path(play[0]).stem}_{int(args.start)}" if play
                       else f"realtime_{xd.stamp()}")
    path = xd.out_dir / f"{tag}.npz"
    print(f"{args.checkpoint}: threshold {args.threshold} = {dep.meta['threshold_out_int']} "
          f"on the chip; clock {args.clock} MHz; {duration:.0f} s -> {path}", flush=True)

    xm = XyloMonitor(device=xd.find_board(), config=dep.config(reset=True), dt=dep.dt,
                     output_mode='Spike', main_clk_rate=args.clock,
                     power_frequency=args.power_frequency, dn_active=not args.no_dn)
    time.sleep(args.warmup)

    s = Session(dep, meta)
    readout_type = samna.xyloAudio3.event.Readout
    channels = samna.xyloAudio3.MeasurementChannels
    rail_of = {int(channels.Io): 'io_power', int(channels.AnalogLogic): 'analog_power',
               int(channels.DigitalLogic): 'digital_power'}

    xm._power_buf.get_events()
    xm._power_monitor.start_auto_power_measurement(args.power_frequency)
    xm._write_buffer.write([samna.xyloAudio3.event.TriggerProcessing()])
    xm._read_buffer.get_events()
    s.t0 = time.perf_counter()

    player = None
    if play:
        import sounddevice as sd

        def start_playback():
            time.sleep(args.lead)
            s.events['play_start'] = s.now()
            sd.play(play[1], play[2], device=args.output_device, blocking=True)
            s.events['play_end'] = s.now()

        player = threading.Thread(target=start_playback, daemon=True)
        player.start()

    last_save, n_missing = 0.0, 0
    try:
        while s.now() < duration:
            for e in xm._read_buffer.get_events():
                if isinstance(e, readout_type):
                    s.step.append(int(getattr(e, 'timestep', len(s.step))))
                    s.spike.append(int(np.asarray(e.output_spikes).ravel()[0]))
                    s.vmem.append(int(np.asarray(e.output_v_mems).ravel()[0]))
            for e in xm._power_buf.get_events():
                rail = rail_of.get(int(e.channel))
                if rail:
                    s.power[rail].append(float(e.value))
                    if rail == 'io_power':
                        s.power_wall.append(s.now())
            if s.step:
                s.clock.append((s.now(), s.step[-1]))
            if s.now() - last_save > args.save_every:
                s.save(path)
                last_save = s.now()
                rate = len(s.step) / max(s.now(), 1e-9) * dep.dt
                print(f"  {s.now():6.0f} s  {len(s.step)} steps ({rate:.2f} per dt)  "
                      f"{sum(s.spike)} spikes  "
                      f"{sum(np.mean(v[-50:]) for v in s.power.values() if v) * 1e6:.0f} uW",
                      flush=True)
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("stopped by hand", flush=True)
    finally:
        xm._power_monitor.stop_auto_power_measurement()
        s.meta['ended'] = time.strftime('%Y-%m-%d %H:%M:%S')
        s.save(path)

    steps = np.asarray(s.step)
    gaps = int(np.sum(np.diff(steps) > 1)) if len(steps) > 1 else 0
    print(f"wrote {path}: {len(steps)} steps over {s.now():.0f} s"
          + (f", {gaps} gaps in the step count" if gaps else ""), flush=True)

    return path


def report(path, args):
    """Power, and agreement with the simulation for a played annotated recording."""
    import pandas as pd
    import evaluate_annotated as ev
    from birdcalledge import annotation

    d = np.load(path, allow_pickle=True)
    meta = json.loads(str(d['meta']))
    dt = meta['dt']
    events = meta.get('events', {})
    step = d['step'] - d['step'][0]
    t_chip = step * dt
    # map chip time onto wall time through the logged (wall, step) pairs
    clock = d['clock']
    wall_of_step = np.interp(d['step'], clock[:, 1], clock[:, 0]) if len(clock) > 1 else t_chip

    print(f"{path.name}: {meta['checkpoint']}, threshold {meta['threshold']}, "
          f"{len(step)} steps = {t_chip[-1]:.0f} s of chip time")
    print(f"  {np.sum(np.diff(d['step']) > 1)} gaps in the step count, "
          f"{np.sum(d['spike'])} output spikes")

    # power, per rail, before and during playback
    pw = d['power_wall']
    n = min(len(pw), *(len(d[k]) for k in RAILS))
    windows = {'whole session': (0, np.inf)}
    if 'play_start' in events:
        windows['before playback'] = (5.0, events['play_start'])
        windows['during playback'] = (events['play_start'], events.get('play_end', np.inf))
    rows = []
    for name, (a, b) in windows.items():
        sel = (pw[:n] >= a) & (pw[:n] < b)
        if sel.sum():
            r = {k: 1e6 * d[k][:n][sel].mean() for k in RAILS}
            rows.append({'window': name, 'samples': int(sel.sum()), **r,
                         'total_uW': sum(r.values())})
    if rows:
        print("\npower (uW):")
        print(pd.DataFrame(rows).set_index('window').round(1).to_string())

    play = meta.get('play')
    if not play or 'play_start' not in events:
        return

    # chip readout on the timeline of the played recording, offset by the wall
    # clock first and refined against the simulated readout of the same audio
    rec_t = wall_of_step - events['play_start'] + play['start_s']
    sim_file = ev.out_dir / f"annotated_{Path(meta['checkpoint']).stem}_trace.npz"
    anns = {a.filename: a for a in annotation.load_all(ev.data_dir / 'annotations')}
    if not sim_file.exists() or play['file'] not in anns:
        print("\n(no simulated trace or annotation for the played file; power only)")
        return
    sim = np.load(sim_file)[play['file']]
    t_sim = np.arange(len(sim)) * dt
    a0, a1 = play['start_s'], play['start_s'] + play['length_s']
    grid = np.arange(a0, a1, dt)
    s_sim = np.interp(grid, t_sim, sim)
    best = (-np.inf, 0.0)
    for lag in np.arange(-args.max_lag, args.max_lag + dt, dt):
        s_chip = np.interp(grid, rec_t + lag, d['readout'], left=np.nan, right=np.nan)
        ok = ~np.isnan(s_chip)
        if ok.sum() > 0.5 * len(grid):
            r = np.corrcoef(s_chip[ok], s_sim[ok])[0, 1]
            if r > best[0]:
                best = (r, lag)
    r, lag = best
    rec_t = rec_t + lag
    print(f"\naligned to the simulation: lag {lag:+.3f} s after the wall-clock estimate, "
          f"r = {r:.3f} between chip and simulated readout")

    # alarms: chip spikes merged like the simulation's threshold crossings
    t_spk = rec_t[d['spike'] > 0]
    t_spk = t_spk[(t_spk >= a0) & (t_spk < a1)]
    chip_onsets = [t for i, t in enumerate(t_spk) if i == 0 or t - t_spk[i - 1] >= args.merge]
    sim_onsets = ev.alarms(sim, dt, meta['threshold'], args.merge)[:, 0]
    sim_onsets = sim_onsets[(sim_onsets >= a0) & (sim_onsets < a1)]

    ann = anns[play['file']]
    calls = np.array(ann.call_periods()).reshape(-1, 2)
    calls = calls[(calls[:, 0] >= a0) & (calls[:, 1] <= a1)]
    unsure = np.array(ann.call_periods(labels=('uncertain',))).reshape(-1, 2)

    def tally(onsets):
        onsets = np.asarray(onsets)
        win = lambda w: ((onsets[:, None] >= w[None, :, 0] - 0.25) &
                         (onsets[:, None] <= w[None, :, 1] + 1.0)) if len(onsets) else \
            np.zeros((0, len(w)), bool)
        hit, near = win(calls), win(unsure).any(1)
        return {'alarms': len(onsets), 'calls': len(calls),
                'found': int(hit.any(0).sum()) if len(calls) else 0,
                'false_alarms': int((~hit.any(1) & ~near).sum())}

    df = pd.DataFrame([{'run': 'chip, real time', **tally(chip_onsets)},
                       {'run': 'simulation', **tally(sim_onsets)}]).set_index('run')
    df['per_h'] = df.false_alarms / ((a1 - a0) / 3600)
    print(f"\n{play['file']} {a0:.0f}-{a1:.0f} s at {play['gain_db']} dB:")
    print(df.round(1).to_string())

    if args.plot:
        plot(d, meta, rec_t, sim, t_sim, calls, a0, a1, chip_onsets, path)


def plot(d, meta, rec_t, sim, t_sim, calls, a0, a1, chip_onsets, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    th = meta['threshold']
    fig, axes = plt.subplots(3, 1, figsize=(14, 7), sharex=True,
                             gridspec_kw={'height_ratios': [1.3, 1.3, 1]})
    sel = (t_sim >= a0) & (t_sim < a1)
    axes[0].plot(t_sim[sel], sim[sel], color='#555555', lw=0.7)
    axes[0].set_ylabel('simulated\nreadout')
    sel = (rec_t >= a0) & (rec_t < a1)
    axes[1].plot(rec_t[sel], d['readout'][sel], color='k', lw=0.7)
    axes[1].set_ylabel('chip readout\n(resets at spikes)')
    for ax in axes[:2]:
        ax.axhline(th, color='#888888', ls='--', lw=0.8)
        for a, b in calls:
            ax.axvspan(a, b, color='#1b9e77', alpha=0.2, lw=0)
    axes[1].plot(chip_onsets, np.full(len(chip_onsets), th * 1.4), 'v', color='#d95f02')
    pw = d['power_wall']
    n = min(len(pw), *(len(d[k]) for k in RAILS))
    if n:
        p_rec = pw[:n] - meta['events']['play_start'] + meta['play']['start_s']
        total = sum(d[k][:n] for k in RAILS) * 1e6
        axes[2].plot(p_rec, total, color='k', lw=0.7)
    axes[2].set_ylabel('power (uW)')
    axes[2].set_xlabel('time in recording (s)')
    axes[2].set_xlim(a0, a1)
    axes[0].set_title(f"{meta['play']['file']}  ·  {meta['checkpoint']}  ·  "
                      f"green = annotated calls, orange = chip alarms", loc='left')
    fig.tight_layout()
    out = path.with_suffix('.png')
    fig.savefig(out, dpi=120)
    print(f"plot: {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', default=xd.CHECKPOINT)
    p.add_argument('--threshold', type=float, default=1.0)
    p.add_argument('--duration', type=float, default=120.0,
                   help='session length in s without --play')
    p.add_argument('--play', help='recording name (or path) to play through the speaker')
    p.add_argument('--start', type=float, default=0.0, help='s into the recording')
    p.add_argument('--length', type=float, help='s to play (default: to the end)')
    p.add_argument('--gain', type=float, default=0.0, help='playback gain in dB')
    p.add_argument('--lead', type=float, default=30.0,
                   help='s of quiet before playback (idle power, baseline alarms)')
    p.add_argument('--tail', type=float, default=10.0, help='s after playback')
    p.add_argument('--output-device', default=None,
                   help='sounddevice output device (index or name)')
    p.add_argument('--clock', type=float, default=50.0, help='chip main clock in MHz')
    p.add_argument('--no-dn', action='store_true', help='turn divisive normalisation off')
    p.add_argument('--power-frequency', type=float, default=20.0)
    p.add_argument('--warmup', type=float, default=5.0)
    p.add_argument('--save-every', type=float, default=30.0)
    p.add_argument('--note', default='', help='speaker, distance, volume, room...')
    p.add_argument('--tag')
    p.add_argument('--report', type=Path, help='analyse a session file instead of recording')
    p.add_argument('--merge', type=float, default=0.5)
    p.add_argument('--max-lag', type=float, default=2.0,
                   help='s either side of the wall-clock alignment to search')
    p.add_argument('--plot', action='store_true', help='with --report: save a figure')
    args = p.parse_args()
    warnings.filterwarnings('ignore', message='.*ported to the v2 API.*')

    if args.report:
        report(args.report, args)
    else:
        path = record(args)
        report(path, args)


if __name__ == '__main__':
    main()
