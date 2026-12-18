"""
The PC's audio output settings, read for the record when a sound is played.

Our scripts set only the digital gain of the samples they play; every later
volume stage is set elsewhere and can change between sessions without
anyone noticing: the system output volume and mute (volume keys, desktop
slider), the volume the sound server keeps for each application's stream,
and the sound card's own mixer. read() reads them on Linux through pactl
(PulseAudio, or PipeWire's PulseAudio interface) and amixer, so every
playback logs what they were, and check() names the ones that are off.

The recommended state: the output at 100 % (0 dB, no software gain above it,
which clips) and not muted, and the playing stream at 100 %. The level at the
microphone is then set by the speaker's own volume knob and checked with the
sound level meter.

A device that sounddevice opens directly on the hardware (ALSA 'hw:' names)
bypasses the sound server; then only the card's mixer (amixer) applies.

On Windows nothing is read (no command-line access to the mixer without extra
packages); the state says so.
"""

import platform
import re
import shutil
import subprocess

VOLUME = re.compile(r'(\d+)%\s*/\s*(-?[\d.]+|-inf) dB')


def run(*cmd):
    """A command's output, or None if it is missing or fails."""
    if not shutil.which(cmd[0]):
        return None
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout if out.returncode == 0 else None


def output_device(value):
    """An output device as given on the command line: a number is the device
    index; anything else is matched against device names by sounddevice. As
    a string, '0' would match every device with a 0 in its name."""
    return int(value) if str(value).strip().isdigit() else value


def check_output(device, samplerate, channels=1):
    """Fail now, before a session starts, if this device cannot play this."""
    import sounddevice as sd

    sd.check_output_settings(device=device, samplerate=samplerate, channels=channels)
    info = sd.query_devices(device, 'output')

    return f"{info['index']}: {info['name']}"


def parse_volume(text):
    """Per-channel percent and dB from a pactl 'Volume:' line."""
    if not text:
        return None
    m = VOLUME.findall(text.split('balance')[0])
    if not m:
        return None
    return {'percent': [int(p) for p, _ in m],
            'db': [None if d == '-inf' else float(d) for _, d in m]}   # None: silent


def parse_sink_inputs(text):
    """The streams playing now: their application, process id, volume and mute."""
    streams = []
    for block in re.split(r'^Sink Input #', text or '', flags=re.M)[1:]:
        prop = dict(re.findall(r'^\s*([\w.]+) = "(.*)"$', block, flags=re.M))
        vol = re.search(r'^\s*Volume: (.*(?:\n\s+balance.*)?)', block, flags=re.M)
        mute = re.search(r'^\s*Mute: (\w+)', block, flags=re.M)
        sink = re.search(r'^\s*Sink: (\S+)', block, flags=re.M)
        streams.append({'index': int(block.split('\n', 1)[0].strip()),
                        'application': prop.get('application.name'),
                        'pid': int(prop['application.process.id'])
                        if prop.get('application.process.id', '').isdigit() else None,
                        'sink': sink.group(1) if sink else None,
                        'volume': parse_volume(vol.group(1) if vol else None),
                        'mute': None if not mute else mute.group(1) == 'yes'})
    return streams


def read(pid=None):
    """The output settings now. With pid (a process playing at this moment),
    that process's stream volume as well."""
    state = {'platform': platform.system()}
    if state['platform'] != 'Linux':
        state['note'] = 'not read on this platform'
        return state

    info = run('pactl', 'info')
    if info is None:
        state['note'] = 'pactl not found or no sound server; only amixer read'
    else:
        server = re.search(r'^Server Name: (.*)$', info, flags=re.M)
        state['server'] = server.group(1).strip() if server else None
        state['default_sink'] = (run('pactl', 'get-default-sink') or '').strip() or None
        state['sink_volume'] = parse_volume(run('pactl', 'get-sink-volume', '@DEFAULT_SINK@'))
        mute = run('pactl', 'get-sink-mute', '@DEFAULT_SINK@')
        state['sink_mute'] = None if mute is None else 'yes' in mute
        if pid is not None:
            streams = [s for s in parse_sink_inputs(run('pactl', 'list', 'sink-inputs'))
                       if s['pid'] == pid]
            state['stream'] = streams[0] if streams else None
    # the card mixer, kept whole: what every control was set to
    state['amixer'] = run('amixer')

    return state


def check(state, playing=False):
    """What is off in a state read with read(): a list of plain sentences."""
    if state.get('platform') != 'Linux':
        return [f"output volume not read on {state.get('platform')}; note it by hand"]
    out = []
    if 'sink_volume' not in state:
        out.append(state.get('note', 'sound server not read'))
    else:
        v = state['sink_volume']
        if v is None:
            out.append('output volume not readable')
        elif any(p > 100 for p in v['percent']):
            out.append(f"output volume {v['percent']} % is above 100 %: software gain, can clip")
        elif any(p != 100 for p in v['percent']):
            out.append(f"output volume is {v['percent']} %, not 100 %")
        if state.get('sink_mute'):
            out.append('output is MUTED')
        if playing:
            s = state.get('stream')
            if s is None:
                out.append("this program's stream was not found (a direct hardware "
                           "device bypasses the sound server: then only amixer applies)")
            else:
                if s['volume'] and any(p != 100 for p in s['volume']['percent']):
                    out.append(f"this program's stream volume is {s['volume']['percent']} %, "
                               "not 100 % (pavucontrol, Playback tab)")
                if s['mute']:
                    out.append("this program's stream is MUTED")
    return out


def summary(state):
    """One line for the console and the logs."""
    if state.get('platform') != 'Linux':
        return f"audio settings not read on {state.get('platform')}"
    if 'sink_volume' not in state:
        return state.get('note', '')

    def pct(v):
        return '?' if not v else '/'.join(str(p) for p in sorted(set(v['percent']))) + ' %'

    text = (f"output {state.get('default_sink')}: {pct(state['sink_volume'])}"
            f"{' MUTED' if state.get('sink_mute') else ''}")
    if 'stream' in state:
        s = state['stream']
        text += (', stream not found' if s is None else
                 f", stream {pct(s['volume'])}{' MUTED' if s['mute'] else ''}")

    return text


def changed(before, after):
    """Whether the output volume or mute changed between two reads."""
    keys = ('default_sink', 'sink_volume', 'sink_mute')
    return any(before.get(k) != after.get(k) for k in keys)
