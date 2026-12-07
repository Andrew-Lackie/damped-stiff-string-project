"""Parameter tests behind Section 5.3 and Table 6 (effect of each parameter) of the report.

Each test reruns the bowed cello simulation (simulate() in
damped_stiff_string_equation_cello_nonlinear.py) with one parameter changed and
reports what changed:

  1. Bow force:          0.3 to 4 N -> slips per period, slip timing jitter, slip speed
  2. Stiffness (core):   0.4 mm vs 0.6 mm steel core -> regularity of the slips
  3. sigma_1:            0.003 vs 0.0006 m^2/s -> regularity of the slips
  4. Body filter:        overtone levels of the bridge force with and without the body
  5. Stretching:         pitch with and without the Kirchhoff-Carrier term
  6. Tuning:             bowed pitch with the untuned tension (145 N)

Usage (from the project root):
  python src/parameter_sweeps.py          # about 10 simulations, run in parallel
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import damped_stiff_string_equation_cello_nonlinear as cello
from damped_stiff_string_equation_numerical import measure_pitch

STEADY = (1.0, 3.5)  # seconds analysed, after the attack and before the release


def run(kwargs):
    """Run one simulation and return the numbers we need (picklable, small)."""
    r = cello.simulate(**kwargs)
    fs, f0 = r["fs"], r["f0"]
    a, b = int(STEADY[0] * fs), int(STEADY[1] * fs)
    stick = r["stick_state"][a:b]
    vel = r["bow_velocity"][a:b]
    period = fs / f0

    slipping = ~stick
    edges = np.diff(np.concatenate(([0], slipping.astype(int), [0])))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    main = (ends - starts) >= 0.02 * period  # ignore one- or two-sample micro-slips
    n_periods = len(stick) / period
    intervals = np.diff(starts[main])

    force = r["bridge_force"][a:b]
    audio = cello.to_audio(r)[int(STEADY[0] * cello.fs_out): int(STEADY[1] * cello.fs_out)]
    raw = cello.resample_poly(r["bridge_force"], 1, cello.OS)[int(STEADY[0] * cello.fs_out): int(STEADY[1] * cello.fs_out)]
    return {
        "slips": main.sum() / n_periods,
        "micro": (~main).sum() / n_periods,
        "jitter": intervals.std() if len(intervals) > 1 else np.nan,
        "period": period,
        "v_slip": np.median(vel[slipping]) if slipping.any() else np.nan,
        "pitch": measure_pitch(force, fs, f0),
        "levels_raw": overtone_levels(raw, cello.fs_out),
        "levels_body": overtone_levels(audio, cello.fs_out),
    }


def overtone_levels(x, fs, f1=440.0, n_max=6):
    """Peak level of overtones 2..n_max in dB relative to the fundamental."""
    x = x - x.mean()
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freqs = np.fft.rfftfreq(len(x), 1 / fs)
    peaks = [spec[(freqs > 0.97 * n * f1) & (freqs < 1.03 * n * f1)].max() for n in range(1, n_max + 1)]
    return [20 * np.log10(p / peaks[0]) for p in peaks[1:]]


def cents(f, ref):
    return 1200 * np.log2(f / ref)


def main():
    cases = {
        "default": {},
        "F=0.3": {"F_bow": 0.3}, "F=0.5": {"F_bow": 0.5}, "F=1.2": {"F_bow": 1.2},
        "F=3.0": {"F_bow": 3.0}, "F=4.0": {"F_bow": 4.0},
        "core 0.6 mm": {"r_core": 0.30e-3, "check_core": False},
        "sigma1=0.0006": {"sigma1": 0.0006},
        "no stretching": {"stretching": False},
        "untuned (145 N)": {"tuning": 1.0},
    }
    with ProcessPoolExecutor(max_workers=min(len(cases), os.cpu_count() or 1)) as pool:
        results = dict(zip(cases, pool.map(run, cases.values())))
    d = results["default"]

    def helmholtz(name):
        r = results[name]
        return (f"{r['slips']:.2f} slips/period (+{r['micro']:.2f} micro), "
                f"slip timing jitter +/-{r['jitter']:.1f} of {r['period']:.1f} samples, "
                f"median slip speed {r['v_slip']:+.2f} m/s")

    print("1. Bow force (Table 6, row 2)")
    for name in ["F=0.3", "F=0.5", "F=1.2", "default", "F=3.0", "F=4.0"]:
        label = "F=2.0 (used)" if name == "default" else name
        print(f"   {label:13s} {helmholtz(name)}")

    print("\n2. Stiffness: steel core diameter (Table 6, row 4)")
    print(f"   0.4 mm (used) {helmholtz('default')}")
    print(f"   0.6 mm        {helmholtz('core 0.6 mm')}")

    print("\n3. High-frequency damping sigma_1 (Table 6, row 5)")
    print(f"   0.003 (used)  {helmholtz('default')}")
    print(f"   0.0006        {helmholtz('sigma1=0.0006')}")

    print("\n4. Body filter: overtones 2-6 in dB relative to the fundamental (Table 6, row 3)")
    print("   bridge force (no body):   " + "  ".join(f"{v:+.0f}" for v in d["levels_raw"]))
    print("   after the body filter:    " + "  ".join(f"{v:+.0f}" for v in d["levels_body"]))

    print("\n5. Stretching (Kirchhoff-Carrier) (Section 5.4)")
    print(f"   with: {d['pitch']:.2f} Hz, without: {results['no stretching']['pitch']:.2f} Hz -> "
          f"stretching raises the pitch by {cents(d['pitch'], results['no stretching']['pitch']):+.1f} cents")

    print("\n6. Tuning (Section 5.3)")
    u = results["untuned (145 N)"]["pitch"]
    print(f"   untuned (145 N): {u:.2f} Hz ({cents(u, 440):+.1f} cents); "
          f"tuned (143.5 N, tuning factor {cello.tuning_factor}): {d['pitch']:.2f} Hz ({cents(d['pitch'], 440):+.1f} cents)")


if __name__ == "__main__":
    main()
