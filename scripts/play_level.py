"""
Play sound through the PC's audio output, with no board, to measure the level
at the dev kit's microphone with a sound level meter before real-time sessions.

What it plays is exactly what xylo_realtime.py plays: the same calibration
noise (pink noise in the call band, 1.2-2.5 kHz, at -20 dBFS RMS -- the same
samples as --make-cal writes) and the same recordings through the same loader
and gain. So a reading taken here is the --spl-cal of every later session, as
long as nothing between the PC and the air changes: output device, OS volume,
speaker volume knob, speaker position and distance, room.

1. Find the output device (the aux/headphone jack) and note its index:

       python scripts/play_level.py --list-devices

2. The room with nothing playing (meter: slow, Z or C weighting, Leq):

       python scripts/play_level.py --room 30

3. The calibration noise, meter at the microphone, Leq over 30 s. Pass the
   reading to xylo_realtime.py as --spl-cal; it should be at least 10 dB above
   the room:

       python scripts/play_level.py --output-device 3

4. Optionally a stretch of a field recording, to hear it and to read its
   level. With --spl-cal the script predicts what the meter should read in the
   call band, a check on the calibration:

       python scripts/play_level.py --play YACHOOP_20180606_060000.flac \\
           --start 400 --length 30 --gain -6 --spl-cal 74 --output-device 3

Ctrl-C stops playback. Each run appends a line to data/xylo/play_level_log.csv
(what was played, on which device, at what file level, and the system's output
volume, the stream's volume and mute as audio_state.py reads them before,
during and after playback); add the meter reading there by hand, or keep it in
the lab notebook with the --note text. The whole audio state, the sound card's
mixer included, goes to data/xylo/play_level_audio.jsonl under the same time.
Anything off -- output not at 100 %, muted, changed during playback -- is
printed before and after playing.
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import audio_state
import xylo_deploy as xd
from xylo_realtime import CALL_BAND, PLAYBACK_SR, band_dbfs, cal_noise, load_playback


def countdown(seconds, what):
    for left in range(int(seconds), 0, -1):
        print(f"\r{what} in {left} s ", end='', flush=True)
        time.sleep(1)
    print(f"\r{what} now{' ' * 10}", flush=True)


def play(audio, sr, device, player):
    """Play to the end, or until Ctrl-C. Returns the seconds played and the
    audio settings read half a second in, the playing stream included."""
    t0 = time.time()
    during = None
    playback = audio_state.Playback(audio, sr, device, player).start()
    try:
        time.sleep(0.5)
        during = audio_state.read(playback.pid)
        playback.wait()
    except KeyboardInterrupt:
        playback.stop()
        print("stopped")

    return time.time() - t0, during


def audio_check(state, playing, when):
    print(f"  audio {when}: {audio_state.summary(state)}")
    for w in audio_state.check(state, playing):
        print(f"  WARNING: {w}")


def log(row, audio):
    """A line in the CSV log, the whole audio state in the JSON-lines log."""
    path = xd.out_dir / 'play_level_log.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if path.exists():
        with open(path, newline='') as f:
            rows = list(csv.DictReader(f))
    fields = list(dict.fromkeys([k for r in rows for k in r] + list(row)))
    if rows and fields != list(rows[0]):
        # older lines lack the newer columns: write the file again with all
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows + [row])
    else:
        with open(path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if not rows:
                w.writeheader()
            w.writerow(row)
    with open(xd.out_dir / 'play_level_audio.jsonl', 'a') as f:
        f.write(json.dumps({'time': row['time'], **audio}) + '\n')
    print(f"logged to {path}")


def audio_columns(before, during, after):
    """The settings that decide the level, as CSV columns."""
    def pct(v):
        return '' if not v else '/'.join(str(p) for p in v['percent'])

    stream = (during or {}).get('stream') or {}
    warnings = audio_state.check(during or before, playing=during is not None)
    if audio_state.changed(before, after):
        warnings.append('output volume or mute changed during playback')

    return {'output_volume_pct': pct(before.get('sink_volume')),
            'output_mute': before.get('sink_mute', ''),
            'stream_volume_pct': pct(stream.get('volume')),
            'stream_mute': stream.get('mute', ''),
            'audio_warnings': '; '.join(warnings)}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--list-devices', action='store_true', help='list audio devices and exit')
    p.add_argument('--output-device', default=None, type=audio_state.output_device,
                   help='with paplay: a sink name or number from --list-devices; with '
                        'sounddevice: a device index or name (default: the system output)')
    p.add_argument('--player', choices=audio_state.PLAYERS, default='auto',
                   help="'auto': paplay on Linux (through the sound server, like the "
                        "system's own sounds), else sounddevice")
    p.add_argument('--room', type=float, metavar='S',
                   help='play nothing for S seconds: time a reading of the room')
    p.add_argument('--seconds', type=float, default=60.0,
                   help='length of the calibration noise')
    p.add_argument('--cal-dbfs', type=float, default=-20.0,
                   help='calibration noise level; keep the default that xylo_realtime.py uses')
    p.add_argument('--play', help='a recording name (or path) instead of the calibration noise')
    p.add_argument('--start', type=float, default=0.0, help='s into the recording')
    p.add_argument('--length', type=float, default=30.0, help='s of the recording to play')
    p.add_argument('--gain', type=float, default=0.0, help='playback gain in dB')
    p.add_argument('--spl-cal', type=float,
                   help='meter reading for the calibration noise: predicts the recording\'s level')
    p.add_argument('--countdown', type=float, default=5.0,
                   help='s to wait before playing, to get to the meter')
    p.add_argument('--note', default='', help='speaker, volume settings, distance, room...')
    args = p.parse_args()

    if args.list_devices:
        print(audio_state.list_outputs(args.player))
        return
    device = args.output_device
    dev = audio_state.check_output(device, PLAYBACK_SR, player=args.player)

    before = audio_state.read()
    if args.room:
        print(f"room: nothing plays for {args.room:.0f} s; read the meter (Leq)")
        countdown(args.countdown, 'quiet starts')
        countdown(args.room, 'quiet ends')
        after = audio_state.read()
        log({'time': datetime.now().isoformat(timespec='seconds'), 'what': 'room',
             'device': dev, 'gain_db': '', 'file_band_dbfs': '', 'seconds': args.room,
             'predicted_db_spl': '', 'note': args.note,
             **audio_columns(before, None, after)},
            {'before': before, 'after': after})
        return

    if args.play:
        name, audio, sr = load_playback(args.play, args.start, args.length, args.gain)
        what = f"{name} from {args.start:g} s, gain {args.gain:+g} dB"
    else:
        sr = PLAYBACK_SR
        audio = cal_noise(args.cal_dbfs, args.seconds, sr)
        what = f"calibration noise, {args.cal_dbfs:g} dBFS"
    level = band_dbfs(audio, sr)
    peak = 20 * np.log10(np.abs(audio).max() + 1e-12)
    print(f"playing {what}: {len(audio) / sr:.0f} s on {dev}")
    print(f"  {CALL_BAND[0]:.0f}-{CALL_BAND[1]:.0f} Hz band level in the file "
          f"{level:.1f} dBFS, peak {peak:.1f} dBFS")
    predicted = ''
    if args.play and args.spl_cal is not None:
        # the conversion xylo_realtime.call_levels() makes for each played call
        predicted = round(level + args.spl_cal - args.cal_dbfs, 1)
        print(f"  with --spl-cal {args.spl_cal:g}: the call band of this stretch should read "
              f"about {predicted} dB SPL at the microphone (band-limited; a broadband "
              f"meter adds the recording's sound outside the band)")
    else:
        print("  meter at the microphone: slow, Z or C weighting, Leq over the playback; "
              "that reading is --spl-cal")

    audio_check(before, False, 'before')

    countdown(args.countdown, 'playback starts')
    played, during = play(audio, sr, device, args.player)
    after = audio_state.read()
    print(f"played {played:.0f} s")
    if during is not None:
        audio_check(during, True, 'during')
    if audio_state.changed(before, after):
        print(f"  WARNING: output volume or mute changed during playback; now "
              f"{audio_state.summary(after)}. Measure again.")
    log({'time': datetime.now().isoformat(timespec='seconds'), 'what': what, 'device': dev,
         'gain_db': args.gain if args.play else '', 'file_band_dbfs': round(level, 2),
         'seconds': round(played, 1), 'predicted_db_spl': predicted, 'note': args.note,
         **audio_columns(before, during, after)},
        {'before': before, 'during': during, 'after': after})


if __name__ == '__main__':
    main()
