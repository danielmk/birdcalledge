# Playback volume on the Linux PC

Our scripts set only the digital `--gain` of the samples. Every later stage
(system output, the stream's volume, the sound card's mixer, the speaker's
knob) is set here and can change between sessions. `play_level.py` and
`xylo_realtime.py` log the system settings with every playback
(`scripts/audio_state.py`) and warn when they are off. These commands set
and check them by hand.

Target state: output at **100 %** (0 dB; above 100 % is software gain and can
clip), **not muted**, our stream at **100 %**. The level at the microphone is
then set with the speaker's own knob and checked with the sound level meter.

## Once: tools

```bash
sudo apt install pulseaudio-utils pavucontrol alsa-utils
```

`pactl` works with both PulseAudio and PipeWire (Ubuntu 22.10 and later run
PipeWire with a PulseAudio interface).

## Check

```bash
pactl info | grep -E "Server Name|Default Sink"   # sound server and the output in use
pactl list short sinks                            # all outputs, with names
pactl get-sink-volume @DEFAULT_SINK@              # e.g. "front-left: 65536 / 100% / 0.00 dB"
pactl get-sink-mute @DEFAULT_SINK@                # "Mute: no"
```

Which jack the output uses (headphone/aux vs. internal speaker):

```bash
pactl list sinks | grep -E "Name:|Active Port:"
```

## Set

```bash
pactl set-default-sink <name from 'pactl list short sinks'>
pactl set-sink-port @DEFAULT_SINK@ analog-output-headphones   # the aux jack, if not active
pactl set-sink-volume @DEFAULT_SINK@ 100%
pactl set-sink-mute @DEFAULT_SINK@ 0
```

## Which output device the scripts play on

On Linux the scripts play through `paplay`, the sound server's own client --
the path the system's own sounds take (`--player auto`, the default). The
Python audio library from conda-forge (`--player sounddevice`) brings its own
ALSA and on the dev kit's PC sees only the NVIDIA card's HDMI/DisplayPort
outputs: not the sound server, not the analog card with the aux jack.

`--output-device` is then a sink, by name or by the number `pactl` gives it;
without it, the default sink. Sink numbers can change when devices come and
go, names do not:

```bash
python scripts/play_level.py --list-devices      # the sinks, and the default
pactl set-default-sink <the analog output's name>
pactl set-sink-port @DEFAULT_SINK@ analog-output-headphones   # the aux jack
python scripts/play_level.py                     # plays on the default sink
python scripts/xylo_realtime.py ... --output-device <sink name>   # or pinned
```

The port name varies between cards; `pactl list sinks` lists them under
*Ports*. paplay plays at full stream volume (`--volume=65536`), so the level
is set by the output volume above and the speaker's knob. A device that does
not exist fails before a session starts.

## Our stream's volume

The sound server remembers a volume for each program, so Python's stream can
start below 100 % (paplay is started at 100 %, so this matters only with
`--player sounddevice`). While something is playing (e.g. `play_level.py`):

```bash
pactl list sink-inputs | grep -E "Sink Input|application.name|Volume:|Mute:"
pactl set-sink-input-volume <Sink Input number> 100%
```

or open `pavucontrol`, tab *Playback*, and drag the Python/PortAudio stream
to 100 % (0 dB).

## The sound card's mixer

The sound server normally drives the card's hardware controls itself from the
output volume above, so set the volume with `pactl`, and use `amixer` only to
see the result:

```bash
aplay -l                 # the cards
amixer -c 0              # every control of card 0 (Master, Headphone, PCM, ...)
alsamixer                # the same, interactive; F6 picks the card, M toggles mute
```

## Each session day

1. `pactl set-sink-volume @DEFAULT_SINK@ 100%` and
   `pactl set-sink-mute @DEFAULT_SINK@ 0`; check with the commands above.
2. Don't touch volume keys or the desktop slider afterwards.
3. Meter at the dev kit's microphone position:
   `python scripts/play_level.py --room 30`, then
   `python scripts/play_level.py --output-device <n>`; set the speaker knob
   until the calibration noise reads the target (e.g. 74 dB SPL).
4. Read the warnings `play_level.py` prints; the log has the settings.
5. Put the dev kit back in place and run the sessions with
   `--spl-cal <reading>`.
