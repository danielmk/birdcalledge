# -*- coding: utf-8 -*-
"""
Figure: realtime bird-call detection on the Xylo hardware.

Shows the spectrogram of the sound file that was played into the microphone
together with the hardware's output spikes, cropped to the part of the audio
that was actually played to the device.

The hardware output (npz `out`) is a binary spike train at the network dt
(5 ms for synnetqatv3). The audio was played into the mic by hand, so the two
are related by a manually determined offset:

    audio_time = hardware_time + OFFSET      (OFFSET = -2.3 s here)

Run with the project env that has soundfile/librosa:
    conda run -n birdcalledge python scripts/plot_realtime_output.py
"""

from pathlib import Path

import numpy as np
import soundfile as sf
import librosa
import matplotlib.pyplot as plt

import birdcalledge

# Keep text as editable text (TrueType) in the PDF/PS output instead of the
# default Type 3 fonts, which vector editors render as outlines.
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["font.family"] = "Arial"

SPIKE_COLOR = birdcalledge.config.colors_oist[0]   # OIST red
BAND_COLOR = birdcalledge.config.colors_oist[-1]    # OIST blue

DATA_DIR = Path(__file__).parent.parent / "data"
NPZ = DATA_DIR / "realtime_deployment_synnetqatv3_from_checkpoint_2000_epoch_1500.npz"
FLAC = DATA_DIR / "GESASHIOP_20180718_060000.flac"

DT = 5e-3          # network dt (synnetqatv3), seconds per output step
OFFSET = -2.3      # audio_time = hardware_time + OFFSET (manual alignment)
FMAX_PLOT = 8000   # top of the spectrogram frequency axis (Hz)
BAND = (1300, 2500)  # bird-call band to highlight; set to None to hide
WINDOW = 2.5       # inference window length (s) for power reporting


def load_hardware_spikes(npz_path, dt):
    d = np.load(npz_path, allow_pickle=True)
    out = np.asarray(d["out"]).reshape(-1).astype(float)
    spike_times = np.flatnonzero(out > 0) * dt      # in hardware time
    duration = out.size * dt
    return spike_times, duration


def report_power(npz_path, window):
    """Print average power draw and the energy used in one `window`-second run."""
    d = np.load(npz_path, allow_pickle=True)
    rec = d["rec"].item()
    channels = ["io_power", "analog_power", "digital_power"]
    means = {k: float(np.mean(rec[k])) for k in channels if k in rec}
    total = sum(means.values())

    print(f"\nAverage power over the recording (energy per {window:.1f} s window):")
    for k, p in means.items():
        print(f"  {k:14s} {p*1e3:8.4f} mW   ->  {p*window*1e3:8.4f} mJ")
    print(f"  {'total':14s} {total*1e3:8.4f} mW   ->  {total*window*1e3:8.4f} mJ")
    return means, total


def load_audio(flac_path):
    y, sr = sf.read(str(flac_path), always_2d=True)
    return y.mean(axis=1).astype(np.float32), sr


def main():
    spike_times_hw, hw_duration = load_hardware_spikes(NPZ, DT)
    y, sr = load_audio(FLAC)
    audio_duration = y.size / sr

    # Portion of the audio actually played to the device (intersection of the
    # recording window, mapped into audio time, with the available audio).
    t0 = max(0.0, OFFSET)
    t1 = min(audio_duration, OFFSET + hw_duration)
    print(f"Played audio window: {t0:.2f} - {t1:.2f} s "
          f"(offset {OFFSET:+.2f} s, recording {hw_duration:.1f} s)")

    # Spikes in audio time, kept within the played window.
    spike_times = spike_times_hw + OFFSET
    spike_times = spike_times[(spike_times >= t0) & (spike_times <= t1)]
    print(f"{spike_times.size} spikes in the played window")

    report_power(NPZ, WINDOW)

    # Spectrogram of just the played portion.
    y_win = y[int(t0 * sr):int(t1 * sr)]
    hop = max(1, int(round(DT * sr)))
    n_fft = 2048
    S = np.abs(librosa.stft(y_win, n_fft=n_fft, hop_length=hop)) ** 2
    S_db = librosa.power_to_db(S, ref=np.max)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    fmask = freqs <= FMAX_PLOT

    # ---- figure ----
    fig, (ax_spec, ax_spk) = plt.subplots(
        2, 1, figsize=(11, 5), sharex=True,
        gridspec_kw={"height_ratios": [4, 1]},
    )
    fig.subplots_adjust(hspace=0.06, left=0.09, right=0.98, top=0.95, bottom=0.12)

    im = ax_spec.imshow(
        S_db[fmask, :], origin="lower", aspect="auto", cmap="magma",
        extent=[t0, t1, freqs[fmask][0] / 1000, freqs[fmask][-1] / 1000],
        vmin=-80, vmax=0,
    )
    ax_spec.set_ylabel("Frequency (kHz)")
    if BAND is not None:
        ax_spec.axhline(BAND[0] / 1000, color=BAND_COLOR, lw=0.9, ls="--", alpha=0.8)
        ax_spec.axhline(BAND[1] / 1000, color=BAND_COLOR, lw=0.9, ls="--", alpha=0.8)

    cbar = fig.colorbar(im, ax=ax_spec, pad=0.01)
    cbar.set_label("Power (dB)")

    ax_spk.eventplot(spike_times, colors=SPIKE_COLOR, lineoffsets=0.5,
                     linelengths=0.8, linewidths=0.8)
    ax_spk.set_ylim(0, 1)
    ax_spk.set_yticks([])
    ax_spk.set_ylabel("Spikes")
    ax_spk.set_xlabel("Time (s)")
    ax_spk.set_xlim(t0, t1)

    # align the spike-panel colorbar gutter with the spectrogram above it
    pos_spec = ax_spec.get_position()
    pos_spk = ax_spk.get_position()
    ax_spk.set_position([pos_spk.x0, pos_spk.y0, pos_spec.width, pos_spk.height])

    out_pdf = DATA_DIR / "realtime_output.pdf"
    out_png = DATA_DIR / "realtime_output.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=200)
    print(f"Saved {out_pdf}\nSaved {out_png}")
    plt.show()


if __name__ == "__main__":
    main()
