"""Regenerate the figures and numbers used in the Revised Model section of docs/main.tex.

Outputs (figures go next to main.tex, as the other figures do):
  docs/synth_stick_slip.png   simulated stick-slip motion at the bow (runs the cello simulation)
  docs/synth_spectra.png      spectra of the recorded (pressed) and synthesized cello A440

Printed tables (also used in the text):
  1. Pitch of each sound, measured over the part where the note is sounding
  2. Overtone levels relative to the fundamental (notebook Fourier method, whole file)
  3. Frequency and decay rate of each mode of the plucked cello string vs the analytical solution

Usage (from the project root):
  python src/make_writeup_figures.py
  python src/make_writeup_figures.py --skip-sim   # skip the cello simulation (stick-slip figure)
"""

import argparse
import os
import subprocess
import sys

import numpy as np
import scipy.signal
from scipy.io import wavfile

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(SRC, ".."))
DOCS = os.path.join(ROOT, "docs")
REC = os.path.join(ROOT, "audio", "wav", "recorded")
SYN = os.path.join(ROOT, "audio", "wav", "synthesized")

PRESSED = os.path.join(REC, "regular_A440_recorded.wav")
HARMONIC = os.path.join(REC, "harmonic_A440_recorded.wav")
CELLO = os.path.join(SYN, "cello_A440.wav")
PLUCK = os.path.join(SYN, "stiff_string.wav")

REC_COLOR, SYN_COLOR, INK, GRID = "#156082", "#E97132", "#191919", "#e4e4e4"


def load(path):
    fs, x = wavfile.read(path)
    if x.ndim == 2:
        x = x[:, 0]
    x = x.astype(float)
    return fs, x - x.mean()


def pitch(path, lo=400.0, hi=480.0):
    """Fundamental over the sounding part (RMS above 10% of max, 0.2 s trimmed at each end).

    Hann window, 8x zero padding and parabolic interpolation of the peak on a log scale.
    """
    fs, x = load(path)
    frame = int(0.05 * fs)
    rms = np.sqrt(np.convolve(x**2, np.ones(frame) / frame, "same"))
    on = np.where(rms > 0.1 * rms.max())[0]
    seg = x[on[0] + int(0.2 * fs): on[-1] - int(0.2 * fs)]
    seg = seg - seg.mean()
    n_fft = 8 * len(seg)
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n_fft))
    freqs = np.fft.rfftfreq(n_fft, 1 / fs)
    band = np.where((freqs > lo) & (freqs < hi))[0]
    i = band[np.argmax(spec[band])]
    a, b, c = np.log(spec[i - 1: i + 2])
    return (i + 0.5 * (a - c) / (a - 2 * b + c)) * fs / n_fft


def overtone_levels(path, f1, n_max=6):
    """Peak of dt*|rfft| (whole file) within +/-3% of n*f1, in dB relative to n = 1."""
    fs, x = load(path)
    amp = np.abs(np.fft.rfft(x)) / fs
    freqs = np.fft.rfftfreq(len(x), 1 / fs)
    peaks = [amp[(freqs > 0.97 * n * f1) & (freqs < 1.03 * n * f1)].max() for n in range(1, n_max + 1)]
    return [20 * np.log10(p / peaks[0]) for p in peaks]


def pluck_decay_rates(modes=range(1, 11)):
    """Frequency and decay rate of each mode of the plucked cello A string vs the analytical solution.

    Runs pluck_cello_string.py (the cello string, grid and scheme, without the bow) and analyses
    its full-precision bridge force. Each mode's frequency is a spectral peak (0.1-2.0 s) and its
    decay rate a straight-line fit to the first 20 dB of its level in a spectrogram.
    Returns (rows, missing): rows are (n, f_measured, f_analytical, sigma_measured,
    sigma_analytical); missing lists (n, level in dB) for modes too weak to measure.
    """
    import io, contextlib, runpy
    with contextlib.redirect_stdout(io.StringIO()):
        g = runpy.run_path(os.path.join(SRC, "pluck_cello_string.py"), run_name="__main__")
    x, fs = g["bridge_force"], g["fs"]
    L, c, kappa, s0, s1 = g["L"], g["c0"], g["kappa"], g["sigma0"], g["sigma1"]
    f, t, mag = scipy.signal.spectrogram(x, fs, window="hann", nperseg=8192, noverlap=6144, mode="magnitude")
    seg = x[int(0.1 * fs): int(2.0 * fs)]
    seg = seg - seg.mean()
    n_fft = 8 * len(seg)
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n_fft))
    freqs = np.fft.rfftfreq(n_fft, 1 / fs)
    rows, missing = [], []
    a1 = None
    for n in modes:
        k = n * np.pi / L
        sigma_th = s0 + s1 * k**2
        f_th = np.sqrt(c**2 * k**2 + kappa**2 * k**4 - sigma_th**2) / (2 * np.pi)
        w = np.where((freqs > 0.99 * f_th) & (freqs < 1.01 * f_th))[0]
        i = w[np.argmax(spec[w])]
        a1 = spec[i] if a1 is None else a1  # level of mode 1, the reference
        a, b, cc = np.log(spec[i - 1: i + 2])
        f_meas = (i + 0.5 * (a - cc) / (a - 2 * b + cc)) * fs / n_fft
        band = (f > 0.99 * f_th) & (f < 1.01 * f_th)
        track = 20 * np.log10(mag[band].max(axis=0) / mag.max() + 1e-30)
        k0 = int(np.argmax(track))
        below = np.where(track[k0:] < track[k0] - 20)[0]
        k1 = k0 + (below[0] if len(below) else len(track) - k0)
        if track[k0] < -110 or k1 - k0 < 6:  # mode not excited (node) or too weak
            missing.append((n, 20 * np.log10(spec[i] / a1)))
            continue
        slope = np.polyfit(t[k0:k1], track[k0:k1], 1)[0]
        rows.append((n, f_meas, f_th, -slope * np.log(10) / 20, sigma_th))
    return rows, missing


def spectra_figure(out, f1s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                         "font.size": 15, "axes.spines.top": False, "axes.spines.right": False})
    files = [("Recorded cello, A440", PRESSED, REC_COLOR), ("Synthesized cello, A440", CELLO, SYN_COLOR)]
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 4.9), sharex=True)
    for ax, (label, path, color) in zip(axes, files):
        fs, x = load(path)
        amp = np.abs(np.fft.rfft(x))
        freqs = np.fft.rfftfreq(len(x), 1 / fs)
        amp /= amp[(freqs > 400) & (freqs < 480)].max()  # scale to the fundamental
        band = freqs <= 4600
        ax.plot(freqs[band], amp[band], color=color, lw=0.9)
        for n in range(1, 11):
            ax.axvline(440 * n, color=GRID, lw=0.8, zorder=0)
        ax.set_ylim(0, 1.5)
        ax.set_yticks([0, 0.5, 1, 1.5])
        ax.text(0.99, 0.93, label, transform=ax.transAxes, ha="right", va="top", fontsize=15, color=INK)
    axes[0].set_xlim(0, 4600)
    top = axes[0].secondary_xaxis("top", functions=(lambda f: f / 440, lambda n: n * 440))
    top.set_xticks(range(1, 11))
    top.set_xlabel("Harmonic number n", fontsize=13)
    axes[-1].set_xlabel("Frequency (Hz)")
    fig.supylabel("Amplitude / fundamental", fontsize=15)
    fig.tight_layout()
    fig.savefig(out, dpi=250)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-sim", action="store_true", help="Do not rerun the cello simulation")
    args = parser.parse_args()

    if not args.skip_sim:
        subprocess.run([sys.executable, os.path.join(SRC, "plot_stick_slip.py"),
                        "--out", os.path.join(DOCS, "synth_stick_slip.png")], check=True)

    f1 = {name: pitch(path) for name, path in
          [("Pressed (recorded)", PRESSED), ("Harmonic (recorded)", HARMONIC), ("Synthesized", CELLO)]}
    spectra_figure(os.path.join(DOCS, "synth_spectra.png"), f1)
    print(f"Saved {os.path.join(DOCS, 'synth_spectra.png')}")

    print("\n1. Pitch over the sounding part")
    for name, f in f1.items():
        print(f"   {name:22s} {f:8.2f} Hz  ({1200 * np.log2(f / 440):+.1f} cents from 440 Hz)")
    print(f"   Pressed vs synthesized: {1200 * np.log2(f1['Pressed (recorded)'] / f1['Synthesized']):.1f} cents")

    print("\n2. Overtone levels, dB relative to the fundamental (n = 2..6)")
    for name, path in [("Pressed (recorded)", PRESSED), ("Synthesized", CELLO)]:
        levels = overtone_levels(path, f1[name])
        print(f"   {name:22s} " + "  ".join(f"{v:+.0f}" for v in levels[1:]))

    print("\n3. Plucked cello string: measured vs analytical frequency and decay rate (Table 3)")
    rows, missing = pluck_decay_rates()
    for n, f_m, f_th, s_m, s_th in rows:
        print(f"   n={n}  f {f_m:8.2f} vs {f_th:8.2f} Hz  sigma {s_m:6.3f} vs {s_th:6.3f} 1/s  "
              f"({100 * (s_m - s_th) / s_th:+.1f}%)")
    f_err = max(abs(f_m - f_th) / f_th for _, f_m, f_th, _, _ in rows)
    s_err = max(abs(s_m - s_th) / s_th for _, _, _, s_m, s_th in rows)
    print(f"   Largest error: frequency {100 * f_err:.3f}%, decay rate {100 * s_err:.2f}%")
    for n, level in missing:
        reason = "the pluck at L/5 is a node of this mode" if n % 5 == 0 else "too weak to measure"
        print(f"   n={n} not measured: level {level:.0f} dB relative to mode 1 ({reason})")


if __name__ == "__main__":
    main()
