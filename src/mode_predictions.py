"""Predictions of the exact (analytical) solution of the damped stiff string.

For the linear equation

    u_tt = c^2 u_xx - kappa^2 u_xxxx - 2 sigma_0 u_t + 2 sigma_1 u_txx

with fixed (hinged) ends, separation of variables gives modes sin(n pi x / L) with

    omega_n^2 = c^2 (n pi / L)^2 + kappa^2 (n pi / L)^4 - sigma_n^2
    sigma_n   = sigma_0 + sigma_1 (n pi / L)^2

This script plugs in the cello A string values (the parameter table on slide 1)
and prints, for each mode n:
  * frequency f_n = omega_n / (2 pi)
  * how sharp it is relative to an exact multiple n * f_1, in cents
  * ring time T60 = 3 ln(10) / sigma_n (time to fade by 60 dB)

No simulation is involved: these are the formulas evaluated directly.

Usage (from the project root):
  python src/mode_predictions.py                  # modes 1, 2, 3, 5, 10
  python src/mode_predictions.py --modes 1 2 3 4  # choose the modes
Writes analysis/mode_predictions.csv as well.
"""

import argparse
import csv
import os

import numpy as np

PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# --- Cello A string, stopped at A4 (slide 1 parameter table) ---
L_SCALE = 0.690             # full cello string length, nut to bridge (m)
F_OPEN = 220.0              # open A string (Hz)
L = 0.345                   # vibrating length: finger at the midpoint (m)
T = 145.0                   # tension (N)
MU = T / (2 * L_SCALE * F_OPEN) ** 2  # mass per length from f = (1/2L) sqrt(T/mu) (kg/m)
C = np.sqrt(T / MU)         # wave speed (m/s)

E = 200e9                   # Young's modulus of steel (Pa)
R_CORE = 0.2e-3             # steel core radius, 0.4 mm diameter (m)
I = np.pi * R_CORE**4 / 4   # area moment of inertia of the core (m^4)
KAPPA = np.sqrt(E * I / MU) # stiffness coefficient (m^2/s)

SIGMA0 = 0.9                # frequency-independent damping (1/s)
SIGMA1 = 0.003              # frequency-dependent damping (m^2/s)


def mode(n):
    """Return (frequency in Hz, decay rate sigma_n in 1/s) for mode n."""
    k = n * np.pi / L                                  # wavenumber of mode n
    sigma_n = SIGMA0 + SIGMA1 * k**2                   # decay rate
    omega_sq = C**2 * k**2 + KAPPA**2 * k**4 - sigma_n**2
    return np.sqrt(omega_sq) / (2 * np.pi), sigma_n


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modes", type=int, nargs="+", default=[1, 2, 3, 5, 10], help="Mode numbers n")
    parser.add_argument("--out", default=os.path.join(PROJECT_ROOT, "analysis", "mode_predictions.csv"))
    args = parser.parse_args()

    print(f"L = {L} m, T = {T} N, mu = {MU * 1e3:.2f} g/m, c = {C:.1f} m/s, "
          f"kappa = {KAPPA:.2f} m^2/s, sigma_0 = {SIGMA0} 1/s, sigma_1 = {SIGMA1} m^2/s")
    B = np.pi**2 * KAPPA**2 / (C**2 * L**2)  # inharmonicity: f_n ~ n f_1 sqrt(1 + B n^2)
    print(f"Inharmonicity B = pi^2 kappa^2 / (c^2 L^2) = {B:.2e}\n")

    f1, _ = mode(1)
    rows = []
    for n in args.modes:
        fn, sigma_n = mode(n)
        cents = 1200 * np.log2(fn / (n * f1))
        t60 = 3 * np.log(10) / sigma_n
        rows.append({
            "Mode n": n,
            "Frequency (Hz)": f"{fn:.1f}",
            "Exact multiple n*f1 (Hz)": f"{n * f1:.1f}",
            "Sharp by (cents)": f"{cents:.1f}",
            "Decay rate sigma_n (1/s)": f"{sigma_n:.2f}",
            "Rings for, T60 (s)": f"{t60:.2f}",
        })

    columns = list(rows[0].keys())
    widths = [max(len(c), *(len(r[c]) if isinstance(r[c], str) else len(str(r[c])) for r in rows)) for c in columns]
    print("  ".join(c.ljust(w) for c, w in zip(columns, widths)))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print("  ".join(str(r[c]).ljust(w) for c, w in zip(columns, widths)))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
