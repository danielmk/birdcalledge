# -*- coding: utf-8 -*-
"""
Compare the Xylo hardware realtime output against the sound file that was
played into the microphone.

The hardware recording (npz `out`) is a binary detection train sampled at the
network `dt` (5 ms for synnetqatv3), lasting ~120 s. The sound file is a 10 min
stereo FLAC. Because the audio was played into the mic by hand, the time offset
between the two is unknown -> it has to be aligned manually.

This script shows the audio (log-mel spectrogram + broadband energy) with the
hardware detections overlaid, and gives you a slider to slide the detections
along the audio until they line up. A cross-correlation of the detection train
against the audio energy is used to pre-set the slider to a sensible guess.

The reported `offset` means:   audio_time = hardware_time + offset
i.e. a hardware detection at t seconds corresponds to the sound at t + offset.

Run with the project env that has soundfile/librosa, e.g.:
    conda run -n birdcalledge python scripts/compare_hardware_output_vs_audio.py

Useful flags:
    --offset 12.3     start the slider at this offset (seconds)
    --dt 0.005        network dt (default 5e-3, synnetqatv3)
    --no-autocorr     skip the cross-correlation guess (start at --offset)
    --save out.png    save a static figure at the current offset and exit
"""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, TextBox
from scipy.signal import correlate

DATA_DIR = Path(__file__).parent.parent / "data"
DEFAULT_NPZ = "realtime_deployment_synnetqatv3_from_checkpoint_2000_epoch_1500.npz"
DEFAULT_FLAC = "GESASHIOP_20180718_060000.flac"


def load_hardware_output(npz_path, dt):
    """Return (times, detection_signal) for the hardware detection train."""
    d = np.load(npz_path, allow_pickle=True)
    out = np.asarray(d["out"]).reshape(-1).astype(float)   # (T,) 0/1
    times = np.arange(out.size) * dt
    return times, out


def load_audio(flac_path):
    """Load the sound file, downmix to mono, return (y, sr)."""
    y, sr = sf.read(str(flac_path), always_2d=True)   # (n, ch)
    y = y.mean(axis=1)                                  # mono
    return y.astype(np.float32), sr


def compute_spectrogram(y, sr, dt):
    """Log-mel spectrogram. hop_length chosen ~ dt so columns map onto detections."""
    hop = max(1, int(round(dt * sr)))          # ~220 samples for 5 ms @ 44.1 kHz
    n_fft = 2048
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=64, fmax=sr / 2
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    spec_times = librosa.frames_to_time(np.arange(S_db.shape[1]), sr=sr, hop_length=hop)
    return S_db, spec_times, hop


def compute_band_energy(y, sr, hop, band_low, band_high):
    """Energy in the [band_low, band_high] Hz band at the spectrogram hop.

    The bird calls sit in ~1300-2500 Hz, so restricting the energy to that band
    makes the audio envelope track the calls (and the cross-correlation with the
    detections) far more cleanly than broadband energy.
    """
    n_fft = 2048
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop)) ** 2   # power
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    band = (freqs >= band_low) & (freqs <= band_high)
    energy = S[band, :].sum(axis=0)
    energy = np.sqrt(energy)                                        # -> amplitude
    env_times = librosa.frames_to_time(np.arange(energy.size), sr=sr, hop_length=hop)
    return energy, env_times


def guess_offset(det_signal, dt, energy, hop, sr):
    """Cross-correlate the detection train against audio energy to guess the offset.

    Returns the offset in seconds such that audio_time = hw_time + offset.
    """
    # Resample the detection train onto the energy time grid (same hop as the
    # spectrogram), then cross-correlate.
    energy_dt = hop / sr
    hw_times = np.arange(det_signal.size) * dt
    energy_times = np.arange(energy.size) * energy_dt
    det_resamp = np.interp(energy_times, hw_times, det_signal, left=0.0, right=0.0)

    d = det_resamp - det_resamp.mean()
    e = energy - energy.mean()
    if np.allclose(d, 0) or np.allclose(e, 0):
        return 0.0
    corr = correlate(e, d, mode="full")
    lags = np.arange(-d.size + 1, e.size)          # lag in energy-grid samples
    best = lags[np.argmax(corr)]
    return best * energy_dt


def make_figure(spec_db, spec_times, energy, env_times,
                hw_times, det_signal, dt, offset0, band_label=""):
    det_idx = np.flatnonzero(det_signal > 0)
    det_times = hw_times[det_idx]

    fig, (ax_spec, ax_sig) = plt.subplots(
        2, 1, figsize=(14, 7), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    plt.subplots_adjust(bottom=0.18, hspace=0.08)

    # --- spectrogram ---
    ax_spec.imshow(
        spec_db, origin="lower", aspect="auto", cmap="magma",
        extent=[spec_times[0], spec_times[-1], 0, spec_db.shape[0]],
    )
    ax_spec.set_ylabel("mel bin")
    ax_spec.set_title(
        "Audio spectrogram + hardware detections   "
        "(drag slider / type offset to align)"
    )
    # detection markers on the spectrogram (updated on offset change)
    det_marks = ax_spec.vlines(
        det_times + offset0, 0, spec_db.shape[0],
        color="cyan", alpha=0.6, linewidth=0.8,
    )

    # --- signals: audio energy (fixed) + detections (shift with offset) ---
    ax_sig.plot(env_times, energy / (energy.max() + 1e-12),
                color="0.4", linewidth=0.7, label=f"audio energy {band_label} (norm)")
    det_step, = ax_sig.plot(
        hw_times + offset0, det_signal, color="tab:red",
        linewidth=0.8, label="hardware detections",
    )
    ax_sig.set_xlabel("audio time (s)")
    ax_sig.set_ylabel("norm.")
    ax_sig.set_ylim(-0.05, 1.15)
    ax_sig.legend(loc="upper right", fontsize=8)
    ax_sig.set_xlim(spec_times[0], spec_times[-1])

    # --- offset slider + text box ---
    ax_slider = plt.axes([0.12, 0.06, 0.6, 0.03])
    span = spec_times[-1]
    slider = Slider(ax_slider, "offset (s)", -span, span,
                    valinit=offset0, valstep=dt)

    ax_text = plt.axes([0.82, 0.055, 0.1, 0.04])
    text = TextBox(ax_text, "", initial=f"{offset0:.3f}")

    def apply_offset(off):
        # move detection step line
        det_step.set_xdata(hw_times + off)
        # rebuild vlines on the spectrogram
        segs = [np.array([[t + off, 0], [t + off, spec_db.shape[0]]])
                for t in det_times]
        det_marks.set_segments(segs)
        fig.canvas.draw_idle()

    def on_slider(val):
        text.eventson = False
        text.set_val(f"{val:.3f}")
        text.eventson = True
        apply_offset(val)

    def on_text(txt):
        try:
            val = float(txt)
        except ValueError:
            return
        val = float(np.clip(val, -span, span))
        slider.eventson = False
        slider.set_val(val)
        slider.eventson = True
        apply_offset(val)

    slider.on_changed(on_slider)
    text.on_submit(on_text)

    # keyboard nudging: left/right arrows move by one dt, shift+arrow by 1 s
    def on_key(event):
        step = {"left": -dt, "right": dt,
                "shift+left": -1.0, "shift+right": 1.0}.get(event.key)
        if step is None:
            return
        slider.set_val(float(np.clip(slider.val + step, -span, span)))

    fig.canvas.mpl_connect("key_press_event", on_key)

    return fig, slider


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npz", default=str(DATA_DIR / DEFAULT_NPZ))
    p.add_argument("--flac", default=str(DATA_DIR / DEFAULT_FLAC))
    p.add_argument("--dt", type=float, default=5e-3,
                   help="network dt in seconds (synnetqatv3 = 5e-3)")
    p.add_argument("--offset", type=float, default=0.0,
                   help="initial offset (s); audio_time = hw_time + offset")
    p.add_argument("--band-low", type=float, default=1300.0,
                   help="low edge of the energy band in Hz (default 1300)")
    p.add_argument("--band-high", type=float, default=2500.0,
                   help="high edge of the energy band in Hz (default 2500)")
    p.add_argument("--no-autocorr", action="store_true",
                   help="do not use cross-correlation to guess the offset")
    p.add_argument("--save", default=None,
                   help="save a static PNG at the initial offset and exit")
    args = p.parse_args()

    print(f"Loading hardware output: {args.npz}")
    hw_times, det_signal = load_hardware_output(args.npz, args.dt)
    print(f"  {det_signal.size} steps, {int(det_signal.sum())} detections, "
          f"{hw_times[-1]:.1f} s at dt={args.dt*1e3:.1f} ms")

    print(f"Loading audio: {args.flac}")
    y, sr = load_audio(args.flac)
    print(f"  {y.size/sr:.1f} s @ {sr} Hz")

    print("Computing spectrogram...")
    spec_db, spec_times, hop = compute_spectrogram(y, sr, args.dt)
    band_label = f"{args.band_low:.0f}-{args.band_high:.0f} Hz"
    print(f"Computing band energy ({band_label})...")
    energy, env_times = compute_band_energy(y, sr, hop, args.band_low, args.band_high)

    offset0 = args.offset
    if not args.no_autocorr:
        print("Cross-correlating detections vs audio energy for an offset guess...")
        offset0 = guess_offset(det_signal, args.dt, energy, hop, sr)
        print(f"  suggested offset = {offset0:.3f} s "
              f"(audio_time = hw_time + offset)")
        if args.offset:
            offset0 = args.offset
            print(f"  overridden by --offset = {offset0:.3f} s")

    fig, slider = make_figure(spec_db, spec_times, energy, env_times,
                              hw_times, det_signal, args.dt, offset0, band_label)

    if args.save:
        fig.savefig(args.save, dpi=150, bbox_inches="tight")
        print(f"Saved {args.save} at offset {offset0:.3f} s")
        return

    print("\nAlign manually: drag the slider, type an offset, or use "
          "Left/Right (+/- one dt) and Shift+Left/Right (+/- 1 s).")
    print("Close the window when done; the final offset is shown on the slider.")
    plt.show()
    print(f"Final offset = {slider.val:.3f} s  (audio_time = hw_time + offset)")


if __name__ == "__main__":
    main()
