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

--report analyses one or more sessions: power per rail before and during
playback, and, for a played annotated recording, the chip's readout aligned
with the simulated readout of the same audio, alarms on each, and which
annotated calls the chip found:

    python scripts/xylo_realtime.py --report data/xylo/<session>.npz

Playback level
--------------
The network never sees absolute level: the front end's divisive
normalisation divides each channel by its own running background, as the
software front end did in training. What has to hold is that the played
recording, its own background noise included, stands well above the room and
the microphone's self-noise in the call band, and that nothing clips. Three
tools check this and put a number on it:

1. A calibration noise: pink noise band-limited to the call band (1.2-2.5 kHz)
   at a known level in the file, -20 dBFS by default.

       python scripts/xylo_realtime.py --make-cal data/xylo/cal_noise.wav

   Play it with everything as it will be for the sessions (speaker, distance,
   volume, output device) and read a sound level meter at the microphone:
   slow, Z or C weighting, Leq over 30 s. The room with nothing playing should
   read at least 10 dB lower. Pass the reading to every later session as
   --spl-cal; each played call's level at the microphone is then its band
   level in the file + gain + (spl_cal - cal_dbfs), and the report gives it
   per call.

2. The chip's own microphone as a level meter (--afe): instead of the network,
   record the front end's 16 channels of spikes. With divisive normalisation
   off (--afe --no-dn) a channel's spike rate grows with the sound level in
   its band, so playing the calibration noise shows how far each channel
   rises above the room -- no meter needed for the 10 dB criterion, and it is
   the chip's microphone that is measured, not one beside it:

       python scripts/xylo_realtime.py --afe --no-dn --play data/xylo/cal_noise.wav \\
           --length 30 --tag cal_afe

   With normalisation on (plain --afe) and an annotated recording played, the
   report compares the chip's front-end spikes with the software front end's
   raster of the same audio channel by channel: the direct check that the chip
   hears what the network was trained and simulated on.

   The rise is relative, not dB SPL: the microphone's sensitivity and the
   front end's gain are not calibrated, so the meter's reading stays the
   absolute number for the paper.

The system's audio settings -- output volume and mute, this program's stream
volume, the sound card's mixer -- are read before, during and after each
session (audio_state.py) and kept in the session's meta['audio']; anything
off is printed at the start and in the report. Our scripts set only the
digital --gain; everything after it is outside them.

3. A level sweep (--gains): the same playback at several gains, one session
   each, with a summary table across them -- detection (or front-end
   agreement, with --afe) against the level at the microphone.

       python scripts/xylo_realtime.py --play YACHOOP_20180606_060000.flac \\
           --start 400 --length 120 --gains -12 -6 0 6 --spl-cal 74
"""

import argparse
import json
import os
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import audio_state
import xylo_deploy as xd

RAILS = ('io_power', 'analog_power', 'digital_power')
CALL_BAND = (1200.0, 2500.0)     # birdcalledge.data.CALL_BAND
PLAYBACK_SR = 44100              # the field recordings' rate


def band_dbfs(audio, sr, band=CALL_BAND):
    """RMS level in the call band, dB re full scale (a full-scale sine is -3)."""
    from scipy.signal import butter, sosfiltfilt

    sos = butter(4, list(band), btype='band', fs=sr, output='sos')
    y = sosfiltfilt(sos, np.asarray(audio, np.float64))

    return 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12)


def cal_noise(dbfs=-20.0, seconds=60.0, sr=PLAYBACK_SR, band=CALL_BAND):
    """Pink noise in the call band at an RMS of dbfs, the same every time."""
    from scipy.signal import butter, sosfiltfilt

    n = int(seconds * sr)
    spec = np.fft.rfft(np.random.default_rng(0).standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / sr)
    spec[0] = 0
    spec[1:] /= np.sqrt(f[1:])
    x = np.fft.irfft(spec, n)
    x = sosfiltfilt(butter(8, list(band), btype='band', fs=sr, output='sos'), x)
    # scaled by its plain RMS, which is what a meter reads; band_dbfs() of the
    # file reads about 0.5 dB lower because its filter is gentler than this one
    x *= 10 ** (dbfs / 20) / np.sqrt(np.mean(x ** 2))
    ramp = np.linspace(0, 1, int(0.5 * sr))
    x[:len(ramp)] *= ramp
    x[-len(ramp):] *= ramp[::-1]
    if np.abs(x).max() >= 1:
        raise ValueError(f"{dbfs} dBFS clips; choose a lower level")

    return x


def make_cal(path, dbfs=-20.0, seconds=60.0, sr=PLAYBACK_SR, band=CALL_BAND):
    """Write the calibration noise to a file."""
    import soundfile as sf

    x = cal_noise(dbfs, seconds, sr, band)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x.astype(np.float32), int(sr), subtype='PCM_24')
    print(f"wrote {path}: {seconds:.0f} s of pink noise, {band[0]:.0f}-{band[1]:.0f} Hz, "
          f"{dbfs} dBFS RMS (peak {20 * np.log10(np.abs(x).max()):.1f} dBFS)")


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


def prepare(args):
    """Deployment, audio, session length, metadata and file name of a session."""
    dep = xd.deployment(args.checkpoint, args.threshold)
    play = load_playback(args.play, args.start, args.length, args.gain) if args.play else None
    duration = args.duration
    if play:
        duration = args.lead + len(play[1]) / play[2] + args.tail

    meta = dep.meta | {
        'mode': 'realtime', 'afe': args.afe, 'clock_mhz': args.clock,
        'dn_active': not args.no_dn,
        'power_frequency': args.power_frequency, 'duration_s': duration,
        'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'note': args.note,
        'spl_cal': None if args.spl_cal is None else
        {'spl_db': args.spl_cal, 'cal_dbfs': args.cal_dbfs, 'band_hz': CALL_BAND},
        'play': None if not play else {'file': play[0], 'start_s': args.start,
                                       'length_s': len(play[1]) / play[2],
                                       'gain_db': args.gain, 'lead_s': args.lead,
                                       'output_device': args.output_device},
    }
    if play:
        # a device that cannot play this fails here, not in the player thread
        # after the session has started
        meta['play']['player'] = audio_state.player_choice(args.player)
        meta['play']['output_device_name'] = audio_state.check_output(
            args.output_device, play[2], player=args.player)
        print(f"playing on {meta['play']['output_device_name']}", flush=True)
    meta['audio'] = {'before': audio_state.read()}
    print(f"audio: {audio_state.summary(meta['audio']['before'])}", flush=True)
    for w in audio_state.check(meta['audio']['before']) if play else []:
        print(f"  WARNING: {w}", flush=True)
    kind = 'afe' if args.afe else 'realtime'
    if args.tag:
        tag = args.tag
    elif play:
        tag = f"{kind}_{Path(play[0]).stem}_{int(args.start)}_g{args.gain:+g}"
    else:
        tag = f"{kind}_{xd.stamp()}"

    return dep, play, duration, meta, xd.out_dir / f"{tag}.npz"


def start_player(play, s, args):
    """Play the audio after --lead seconds, logging when it starts and ends."""
    if not play:
        return None
    def run():
        time.sleep(args.lead)
        s.events['play_start'] = s.now()
        try:
            playback = audio_state.Playback(play[1], play[2], args.output_device,
                                            args.player).start()
            time.sleep(0.5)
            s.meta['audio']['during'] = audio_state.read(playback.pid)
            playback.wait()
        except Exception as e:
            # kept in the session file, and loud: a session without its sound
            # must not pass for one with it
            s.events['play_error'] = repr(e)
            print(f"\n*** PLAYBACK FAILED, nothing is playing: {e!r}\n", flush=True)
        s.events['play_end'] = s.now()

    player = threading.Thread(target=run, daemon=True)
    player.start()

    return player


def record(args):
    import samna
    from rockpool.devices.xylo.syns65302 import XyloMonitor

    dep, play, duration, meta, path = prepare(args)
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
    start_player(play, s, args)

    last_save = 0.0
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
        try:
            xm._power_monitor.stop_auto_power_measurement()
        except Exception as e:           # the board gone: still save what we have
            print(f"could not stop the power measurement: {e!r}", flush=True)
        s.meta['ended'] = time.strftime('%Y-%m-%d %H:%M:%S')
        s.meta['audio']['after'] = audio_state.read()
        s.save(path)

    steps = np.asarray(s.step)
    gaps = int(np.sum(np.diff(steps) > 1)) if len(steps) > 1 else 0
    print(f"wrote {path}: {len(steps)} steps over {s.now():.0f} s"
          + (f", {gaps} gaps in the step count" if gaps else ""), flush=True)

    return path


def record_afe(args):
    """The front end alone: the microphone's audio as the 16 channels of spikes
    the SNN would receive, with the same configuration as the network sessions.
    The chip records for the whole session in one block (rockpool's AFESamna),
    so nothing is saved until it ends."""
    from rockpool.devices.xylo.syns65302 import AFESamna

    dep, play, duration, meta, path = prepare(args)
    n_steps = int(np.ceil(duration / dep.dt))
    print(f"front end only, normalisation {'off' if args.no_dn else 'on'}, clock "
          f"{args.clock} MHz; {duration:.0f} s -> {path}", flush=True)

    afe = AFESamna(xd.find_board(), config=dep.config(reset=True), dt=dep.dt,
                   main_clk_rate=args.clock, divisive_norm=not args.no_dn)
    time.sleep(args.warmup)

    s = Session(dep, meta)
    start_player(play, s, args)
    raster, _, _ = afe(np.zeros((1, n_steps, 0)))
    raster = np.asarray(raster)
    raster = raster[0] if raster.ndim == 3 else raster

    meta['ended'] = time.strftime('%Y-%m-%d %H:%M:%S')
    meta['audio']['after'] = audio_state.read()
    xd.save_npz(path, raster=raster.astype(np.int16),
                meta=json.dumps(meta | {'events': s.events}))
    print(f"wrote {path}: {len(raster)} steps x {raster.shape[1]} channels, "
          f"{int(raster.sum())} events", flush=True)

    return path


def call_levels(play, spl_cal, calls):
    """Each played call's level at the microphone in dB SPL, from its band
    level in the file, the playback gain and the calibration."""
    import soundfile as sf
    from birdcalledge import annotation
    from scipy.signal import butter, sosfiltfilt

    path = Path(play['file'])
    if not path.exists():
        path = annotation.recording_path(play['file'])
    a0 = play['start_s']
    audio, sr = sf.read(str(path), start=int(a0 * sf.info(str(path)).samplerate),
                        frames=int(play['length_s'] * sf.info(str(path)).samplerate),
                        dtype='float32', always_2d=True)
    sos = butter(4, list(spl_cal['band_hz']), btype='band', fs=sr, output='sos')
    y = sosfiltfilt(sos, audio[:, 0].astype(np.float64))
    offset = play['gain_db'] + spl_cal['spl_db'] - spl_cal['cal_dbfs']
    out = []
    for a, b in calls:
        seg = y[int((a - a0) * sr):max(int((b - a0) * sr), int((a - a0) * sr) + 1)]
        out.append(20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-12) + offset)

    return np.asarray(out)


def audio_report(meta):
    """The system audio settings the session played with, and what was off."""
    err = meta.get('events', {}).get('play_error')
    if err:
        print(f"  *** PLAYBACK FAILED: nothing was played ({err}); the session has no sound")
    audio = meta.get('audio')
    if not audio:
        print("  audio settings: not recorded (session from before audio_state.py)")
        return
    played = meta.get('play') is not None
    during = audio.get('during')
    print(f"  audio: {audio_state.summary(during or audio['before'])}")
    for w in audio_state.check(during or audio['before'], playing=during is not None) \
            if played else []:
        print(f"  audio WARNING: {w}")
    if 'after' in audio and audio_state.changed(audio['before'], audio['after']):
        print(f"  audio WARNING: output volume or mute changed during the session: "
              f"{audio_state.summary(audio['before'])} -> {audio_state.summary(audio['after'])}")


def report(path, args, per_call_out=None, trace_out=None):
    """Power, and agreement with the simulation for a played annotated recording.
    Returns a one-row summary for the sweep table. With per_call_out (a list),
    each played call's level and whether chip and simulation found it are
    appended to it as a table (used by fig_5_deployment.py). With trace_out (a
    dict), the chip's readout and spikes on the recording's timeline, aligned to
    the simulation, and both runs' alarm onsets are put in it."""
    d = np.load(path, allow_pickle=True)
    meta = json.loads(str(d['meta']))
    if meta.get('afe'):
        return report_afe(d, meta, path, args)

    import pandas as pd
    import evaluate_annotated as ev
    from birdcalledge import annotation

    dt = meta['dt']
    events = meta.get('events', {})
    play = meta.get('play')
    summary = {'session': path.stem, 'gain_db': play['gain_db'] if play else None}
    step = d['step'] - d['step'][0]
    t_chip = step * dt
    # map chip time onto wall time through the logged (wall, step) pairs
    clock = d['clock']
    wall_of_step = np.interp(d['step'], clock[:, 1], clock[:, 0]) if len(clock) > 1 else t_chip

    print(f"\n{path.name}: {meta['checkpoint']}, threshold {meta['threshold']}, "
          f"{len(step)} steps = {t_chip[-1]:.0f} s of chip time")
    audio_report(meta)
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
        summary['power_uW'] = rows[-1]['total_uW']

    if not play or 'play_start' not in events:
        return summary

    # chip readout on the timeline of the played recording, offset by the wall
    # clock first and refined against the simulated readout of the same audio
    rec_t = wall_of_step - events['play_start'] + play['start_s']
    sim_file = ev.out_dir / f"annotated_{Path(meta['checkpoint']).stem}_trace.npz"
    anns = {a.filename: a for a in annotation.load_all(ev.data_dir / 'annotations')}
    if not sim_file.exists() or play['file'] not in anns:
        print("\n(no simulated trace or annotation for the played file; power only)")
        return summary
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
    summary['readout_r'] = r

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
        found = hit.any(0) if len(calls) else np.zeros(0, bool)
        return found, {'alarms': len(onsets), 'calls': len(calls), 'found': int(found.sum()),
                       'false_alarms': int((~hit.any(1) & ~near).sum())}

    found_chip, t_chip_ = tally(chip_onsets)
    found_sim, t_sim_ = tally(sim_onsets)
    df = pd.DataFrame([{'run': 'chip, real time', **t_chip_},
                       {'run': 'simulation', **t_sim_}]).set_index('run')
    df['per_h'] = df.false_alarms / ((a1 - a0) / 3600)
    print(f"\n{play['file']} {a0:.0f}-{a1:.0f} s at {play['gain_db']} dB:")
    print(df.round(1).to_string())
    if trace_out is not None:
        trace_out.update(rec_t=rec_t, readout=d['readout'], spike=d['spike'], lag=lag,
                         chip_onsets=np.asarray(chip_onsets), sim_onsets=sim_onsets,
                         calls=calls, found_chip=found_chip, found_sim=found_sim)
    summary |= {'calls': len(calls), 'found_chip': t_chip_['found'],
                'found_sim': t_sim_['found'], 'false_alarms_chip': t_chip_['false_alarms'],
                'false_alarms_sim': t_sim_['false_alarms']}

    if meta.get('spl_cal') and len(calls):
        spl = call_levels(play, meta['spl_cal'], calls)
        per_call = pd.DataFrame({'start_s': calls[:, 0], 'dB_SPL': spl,
                                 'chip': found_chip, 'simulation': found_sim})
        print(f"\ncalls at the microphone (calibrated to {meta['spl_cal']['spl_db']} dB SPL "
              f"for {meta['spl_cal']['cal_dbfs']} dBFS):")
        print(per_call.round(1).to_string(index=False))
        if per_call_out is not None:
            per_call_out.append(per_call.assign(session=path.stem, file=play['file']))
        summary |= {'call_dB_SPL_median': float(np.median(spl)),
                    'call_dB_SPL_min': float(spl.min()), 'call_dB_SPL_max': float(spl.max())}

    if args.plot:
        plot(d, meta, rec_t, sim, t_sim, calls, a0, a1, chip_onsets, path)

    return summary


def report_afe(d, meta, path, args):
    """Front-end spike rates per channel before and during playback, and, with
    normalisation on and an annotated recording played, their agreement with
    the software front end's raster of the same audio."""
    import pandas as pd
    from scipy.ndimage import uniform_filter1d

    dt = meta['dt']
    raster = d['raster'].astype(float)
    events, play = meta.get('events', {}), meta.get('play')
    summary = {'session': path.stem, 'gain_db': play['gain_db'] if play else None}
    t = np.arange(len(raster)) * dt
    print(f"\n{path.name}: front end, normalisation {'on' if meta['dn_active'] else 'off'}, "
          f"{t[-1] + dt:.0f} s, {int(raster.sum())} events")
    audio_report(meta)
    if 'play_start' not in events:
        rate = raster.sum(0) / (t[-1] + dt)
        print("events per s per channel:", np.round(rate, 1))
        return summary

    p0, p1 = events['play_start'], events.get('play_end', t[-1])
    room = raster[(t >= 2.0) & (t < p0 - 1.0)]
    played = raster[(t >= p0 + 1.0) & (t < p1)]
    if not len(room) or not len(played):
        print("(too short before or during playback to compare)")
        return summary
    r_room, r_play = room.mean(0) / dt, played.mean(0) / dt
    floor = 1 / (len(room) * dt)
    rise = 20 * np.log10(np.maximum(r_play, floor) / np.maximum(r_room, floor))
    df = pd.DataFrame({'room_per_s': r_room, 'playback_per_s': r_play, 'rise_dB': rise})
    df.index.name = 'channel'
    print("\nevents per s, room against playback; rise is in amplitude dB, meaningful "
          "with normalisation off (approximate: assumes rate grows with amplitude)")
    print(df.round(1).to_string())
    summary['events_per_s_play'] = float(r_play.sum())
    summary['rise_dB_max'] = float(rise.max())

    if not meta['dn_active']:
        return summary
    import evaluate_annotated as ev
    import field_continuous
    from birdcalledge import annotation

    anns = {a.filename: a for a in annotation.load_all(ev.data_dir / 'annotations')}
    if play['file'] not in anns:
        print("\n(played file is not an annotated recording; no software raster to compare)")
        return summary
    soft = field_continuous.encode(play['file'], anns[play['file']].duration, dt)
    w = max(1, int(round(args.smooth / dt)))
    chip_s = uniform_filter1d(raster, w, axis=0) / dt
    soft_s = uniform_filter1d(soft.astype(float), w, axis=0) / dt
    rec_t = t - p0 + play['start_s']
    a0, a1 = play['start_s'], play['start_s'] + play['length_s']
    grid = np.arange(a0, a1, dt)
    idx = np.clip(np.round(grid / dt).astype(int), 0, len(soft_s) - 1)
    best = (-np.inf, 0.0)
    for lag in np.arange(-args.max_lag, args.max_lag + dt, dt):
        c = np.interp(grid, rec_t + lag, chip_s.sum(1), left=np.nan, right=np.nan)
        ok = ~np.isnan(c)
        if ok.sum() > 0.5 * len(grid):
            r = np.corrcoef(c[ok], soft_s[idx].sum(1)[ok])[0, 1]
            if r > best[0]:
                best = (r, lag)
    r_all, lag = best
    chip_g = np.stack([np.interp(grid, rec_t + lag, chip_s[:, k]) for k in range(raster.shape[1])], 1)
    soft_g = soft_s[idx]
    with np.errstate(invalid='ignore'):
        r_ch = np.array([np.corrcoef(chip_g[:, k], soft_g[:, k])[0, 1]
                         for k in range(raster.shape[1])])
    cmp = pd.DataFrame({'chip_per_s': chip_g.mean(0), 'software_per_s': soft_g.mean(0),
                        'r': r_ch})
    cmp.index.name = 'channel'
    active = soft_g.mean(0) > 0.05 * soft_g.mean(0).max()
    print(f"\nagainst the software front end ({args.smooth * 1e3:.0f} ms smoothing), lag "
          f"{lag:+.3f} s, r = {r_all:.3f} on the summed rate:")
    print(cmp.round(2).to_string())
    summary['afe_r_summed'] = r_all
    summary['afe_r_channels'] = float(np.nanmean(r_ch[active]))

    return summary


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


def sweep_table(summaries):
    import pandas as pd

    df = pd.DataFrame([s for s in summaries if s]).set_index('session')
    print("\nacross sessions:")
    print(df.round(2).to_string())

    return df


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', default=xd.CHECKPOINT)
    p.add_argument('--threshold', type=float, default=xd.THRESHOLD)
    p.add_argument('--duration', type=float, default=120.0,
                   help='session length in s without --play')
    p.add_argument('--play', help='recording name (or path) to play through the speaker')
    p.add_argument('--start', type=float, default=0.0, help='s into the recording')
    p.add_argument('--length', type=float, help='s to play (default: to the end)')
    p.add_argument('--gain', type=float, default=0.0, help='playback gain in dB')
    p.add_argument('--gains', type=float, nargs='+',
                   help='a level sweep: one session per gain in dB, then a summary')
    p.add_argument('--lead', type=float, default=30.0,
                   help='s of quiet before playback (idle power, baseline alarms)')
    p.add_argument('--tail', type=float, default=10.0, help='s after playback')
    p.add_argument('--player', choices=audio_state.PLAYERS, default='auto',
                   help="'auto': paplay on Linux (through the sound server, like the "
                        "system's own sounds), else sounddevice")
    p.add_argument('--output-device', default=None, type=audio_state.output_device,
                   help='with paplay: a sink name or number (play_level.py --list-devices); '
                        'with sounddevice: a device index or name')
    p.add_argument('--afe', action='store_true',
                   help='record the front end (microphone -> 16 spike channels) '
                        'instead of running the network')
    p.add_argument('--clock', type=float, default=50.0, help='chip main clock in MHz')
    p.add_argument('--no-dn', action='store_true', help='turn divisive normalisation off')
    p.add_argument('--power-frequency', type=float, default=20.0)
    p.add_argument('--warmup', type=float, default=5.0)
    p.add_argument('--save-every', type=float, default=30.0)
    p.add_argument('--note', default='', help='speaker, distance, volume, room...')
    p.add_argument('--tag')
    p.add_argument('--make-cal', type=Path, metavar='WAV',
                   help='write the calibration noise to this file and exit')
    p.add_argument('--cal-dbfs', type=float, default=-20.0,
                   help='level of the calibration noise in the call band')
    p.add_argument('--cal-seconds', type=float, default=60.0)
    p.add_argument('--spl-cal', type=float,
                   help='dB SPL the meter read at the microphone for the calibration noise')
    p.add_argument('--report', type=Path, nargs='+',
                   help='analyse session files instead of recording')
    p.add_argument('--merge', type=float, default=0.5)
    p.add_argument('--max-lag', type=float, default=2.0,
                   help='s either side of the wall-clock alignment to search')
    p.add_argument('--smooth', type=float, default=0.1,
                   help='s of smoothing for the front-end comparison')
    p.add_argument('--plot', action='store_true', help='with --report: save a figure')
    args = p.parse_args()
    warnings.filterwarnings('ignore', message='.*ported to the v2 API.*')

    if args.make_cal:
        return make_cal(args.make_cal, args.cal_dbfs, args.cal_seconds)
    if args.report:
        summaries = [report(path, args) for path in args.report]
        if len(summaries) > 1:
            sweep_table(summaries)
        return
    if args.gains and not args.play:
        p.error('--gains needs --play')
    if args.gains and args.tag:
        p.error('--gains names its sessions itself; leave out --tag')

    run = record_afe if args.afe else record
    summaries = []
    for gain in args.gains or [args.gain]:
        args.gain = gain
        summaries.append(report(run(args), args))
    if len(summaries) > 1:
        sweep_table(summaries)


if __name__ == '__main__':
    main()
