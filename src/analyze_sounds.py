"""Script version of Violin.ipynb, run on several WAV files at once.

For each file it does exactly what the notebook does:
  1. Read the WAV, take the left channel if stereo, convert to float, remove DC
  2. Plot signal amplitude and intensity I = s^2 against time
  3. Fourier transform: |F_T(f_k)| ~ dt * |F_k^DFT| with f_k = k / (N dt), plotted 0-5000 Hz
  4. Find spectral peaks (scipy.signal.find_peaks), pick the fundamental closest
     to the guess, and tabulate frequency and amplitude ratios
  5. Build the representative spectrum and inverse-transform it to representative.wav

The only change from the notebook: the fundamental-frequency guess comes from the
command line instead of input(), so every file can be processed in one run.
The spectrum plots of all files are also drawn on the same axes in one figure,
and all the peak tables are collected into one CSV, so they can be compared.

Usage (from the project root):
  python src/analyze_sounds.py                     # harmonic + regular recordings and cello_A440, guess 440 Hz
  python src/analyze_sounds.py --f0 440            # set the guess for every file
  python src/analyze_sounds.py a.wav b.wav:220     # specific files; FILE:F0 sets that file's guess
  python src/analyze_sounds.py --show              # also open the figures in windows

Output goes to analysis/<file name>/ plus analysis/all_peaks.csv and
analysis/spectra_comparison.png.
"""

import argparse
import csv
import os

import numpy as np
import scipy.fft
import scipy.io.wavfile
import scipy.signal

PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
# Files analysed when none are given: the two recordings and the full cello model
DEFAULT_FILES = [
    os.path.join(PROJECT_ROOT, "audio", "wav", "recorded", "harmonic_A440_recorded.wav"),
    os.path.join(PROJECT_ROOT, "audio", "wav", "recorded", "regular_A440_recorded.wav"),
    os.path.join(PROJECT_ROOT, "audio", "wav", "synthesized", "cello_A440.wav"),
]

# Peak-finding settings from the notebook
MINIMUM_FREQUENCY = 100
MAXIMUM_FREQUENCY = 5000
RELATIVE_PROMINENCE = 0.02


def style_axes(ax):
    """Notebook style: major and minor ticks on all four sides, pointing in."""
    ax.minorticks_on()
    ax.tick_params(which="both", direction="in", top=True, right=True)


def analyze_file(path, fundamental_frequency_guess, out_dir, plt):
    # --- Read the WAV file (notebook cell 2) ---
    sample_rate, signal_amplitude = scipy.io.wavfile.read(path)

    # Use the left channel if the recording is stereo
    if signal_amplitude.ndim == 2:
        signal_amplitude = signal_amplitude[:, 0]

    # Convert to floating point to prevent integer overflow, remove the DC offset
    signal_amplitude = signal_amplitude.astype(float)
    signal_amplitude = signal_amplitude - np.mean(signal_amplitude)

    # Time axis in seconds and intensity with the proportionality constant set to 1
    sample_indices = np.arange(len(signal_amplitude))
    time = sample_indices / sample_rate
    intensity = signal_amplitude**2

    # --- Plot signal amplitude and intensity (notebook cell 4) ---
    fig, ax = plt.subplots()
    ax.plot(time, signal_amplitude, linestyle="-", marker=None, label="Signal amplitude")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Signal amplitude")
    style_axes(ax)
    ax.legend()
    ax.set_title(os.path.basename(path))
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "signal_amplitude.png"), dpi=150)

    fig, ax = plt.subplots()
    ax.plot(time, intensity, linestyle="-", marker=None, label="Intensity")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Intensity (AU)")
    style_axes(ax)
    ax.legend()
    ax.set_title(os.path.basename(path))
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "intensity.png"), dpi=150)

    # --- Fourier transform (notebook cell 6) ---
    number_of_samples = len(signal_amplitude)
    time_interval = 1 / sample_rate
    fourier_transform_of_signal_amplitude = scipy.fft.rfft(signal_amplitude)
    frequency = scipy.fft.rfftfreq(number_of_samples, d=time_interval)
    spectrum_amplitude = time_interval * np.abs(fourier_transform_of_signal_amplitude)

    # --- Plot the spectrum (notebook cell 8) ---
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(frequency, spectrum_amplitude, linestyle="-", marker=None, linewidth=0.8,
            label=f"{os.path.basename(path)} Fourier spectrum")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Spectral amplitude")
    ax.set_xlim(0, 5000)
    style_axes(ax)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "spectrum.png"), dpi=150)

    # --- Spectral analysis (notebook cell 10) ---
    minimum_peak_distance = fundamental_frequency_guess / 2
    analysis_range = (frequency >= MINIMUM_FREQUENCY) & (frequency <= MAXIMUM_FREQUENCY)
    frequency_spacing = frequency[1] - frequency[0]

    peak_indices, _ = scipy.signal.find_peaks(
        spectrum_amplitude,
        prominence=RELATIVE_PROMINENCE * np.max(spectrum_amplitude),
        distance=int(np.ceil(minimum_peak_distance / frequency_spacing)),
    )
    peak_indices = peak_indices[analysis_range[peak_indices]]
    peak_frequency = frequency[peak_indices]
    peak_spectral_amplitude = spectrum_amplitude[peak_indices]

    fundamental_peak_position = np.argmin(np.abs(peak_frequency - fundamental_frequency_guess))
    fundamental_frequency = peak_frequency[fundamental_peak_position]
    fundamental_spectral_amplitude = peak_spectral_amplitude[fundamental_peak_position]

    frequency_ratio = peak_frequency / fundamental_frequency
    amplitude_ratio = peak_spectral_amplitude / fundamental_spectral_amplitude

    # --- Output table (notebook cell 12) ---
    rows = [
        {
            "Peak": j + 1,
            "Array index k": int(peak_indices[j]),
            "Frequency (Hz)": f"{peak_frequency[j]:.2f}",
            "Spectral amplitude": f"{peak_spectral_amplitude[j]:.4e}",
            "Frequency / fundamental": f"{frequency_ratio[j]:.4f}",
            "Amplitude / fundamental": f"{amplitude_ratio[j]:.4f}",
        }
        for j in range(len(peak_indices))
    ]
    print(f"Fundamental frequency: {fundamental_frequency:.2f} Hz")
    print_table(rows)
    write_csv(os.path.join(out_dir, "peaks.csv"), rows)

    # --- Representative spectrum (notebook cell 14) ---
    representative_spectral_amplitude = np.zeros_like(spectrum_amplitude)
    harmonic_indices = np.round(
        fundamental_frequency * np.round(frequency_ratio) / frequency_spacing
    ).astype(int)
    representative_spectral_amplitude[harmonic_indices] = 3e8 * amplitude_ratio

    # --- Inverse transform (notebook cell 17) ---
    signal_amplitude_of_representative_spectral_amplitude = scipy.fft.irfft(
        representative_spectral_amplitude / time_interval, n=number_of_samples
    )

    # --- Save representative.wav as 32-bit PCM without normalization (notebook cell 20) ---
    wav_signal_amplitude = np.round(signal_amplitude_of_representative_spectral_amplitude)
    if np.min(wav_signal_amplitude) < -2147483648 or np.max(wav_signal_amplitude) > 2147483647:
        print("Signal exceeds the 32-bit PCM range; representative.wav not written.")
    else:
        scipy.io.wavfile.write(os.path.join(out_dir, "representative.wav"), sample_rate,
                               wav_signal_amplitude.astype(np.int32))
        print("Saved representative.wav without normalization")

    if not plt.isinteractive():
        plt.close("all")
    return frequency, spectrum_amplitude, fundamental_frequency, rows


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_table(rows):
    if not rows:
        print("(no peaks found)")
        return
    columns = list(rows[0].keys())
    widths = [max(len(c), *(len(str(r[c])) for r in rows)) for c in columns]
    print("  ".join(c.ljust(w) for c, w in zip(columns, widths)))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print("  ".join(str(r[c]).ljust(w) for c, w in zip(columns, widths)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*",
                        help="WAV files, optionally FILE:F0 (default: harmonic, regular and cello_A440)")
    parser.add_argument("--f0", type=float, default=440.0, help="Fundamental frequency guess in Hz (default 440)")
    parser.add_argument("--out", default=os.path.join(PROJECT_ROOT, "analysis"), help="Output directory")
    parser.add_argument("--show", action="store_true", help="Open the figures in windows as well")
    args = parser.parse_args()

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")  # Only save the figures; works without a display
    import matplotlib.pyplot as plt

    entries = args.files or DEFAULT_FILES
    jobs = []
    for entry in entries:
        head, sep, tail = entry.rpartition(":")
        if sep and tail.replace(".", "", 1).isdigit():  # FILE:F0
            jobs.append((head, float(tail)))
        else:
            jobs.append((entry, args.f0))

    os.makedirs(args.out, exist_ok=True)
    spectra, all_rows = [], []
    for path, guess in jobs:
        name = os.path.splitext(os.path.basename(path))[0]
        print(f"\n=== {name}  (fundamental guess {guess:g} Hz)")
        out_dir = os.path.join(args.out, name)
        os.makedirs(out_dir, exist_ok=True)
        frequency, spectrum_amplitude, f1, rows = analyze_file(path, guess, out_dir, plt)
        spectra.append((name, frequency, spectrum_amplitude, f1))
        all_rows += [{"File": name, **r} for r in rows]

    write_csv(os.path.join(args.out, "all_peaks.csv"), all_rows)

    # All spectra on the same frequency axis, one panel per file, for comparison
    fig, axes = plt.subplots(len(spectra), 1, figsize=(8, 1.8 * len(spectra) + 1), sharex=True, squeeze=False)
    for ax, (name, frequency, spectrum_amplitude, f1) in zip(axes[:, 0], spectra):
        ax.plot(frequency, spectrum_amplitude, linewidth=0.8, label=f"{name} (f1 = {f1:.2f} Hz)")
        ax.set_xlim(0, 5000)
        style_axes(ax)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1, 0].set_xlabel("Frequency (Hz)")
    fig.supylabel("Spectral amplitude")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "spectra_comparison.png"), dpi=150)

    print(f"\nFigures and tables written to {os.path.abspath(args.out)}/")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
