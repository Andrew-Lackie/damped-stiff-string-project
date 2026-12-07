"""Plot the Helmholtz stick-slip motion from the cello simulation.

Runs the cello simulation (simulate() from damped_stiff_string_equation_cello_nonlinear.py,
with its default parameters), then plots the string velocity at the bow over three
periods once the note has settled:

  * orange line    - simulated string velocity at the bow (bow_velocity)
  * shaded bands   - time steps where the string is slipping (stick_state False)
  * dashed lines   - Helmholtz theory: stick at v_B, slip at -v_B (1 - beta) / beta

Usage (from the project root):
  python src/plot_stick_slip.py              # saves analysis/stick_slip.png
  python src/plot_stick_slip.py --start 2.0  # choose where the window starts (s)
  python src/plot_stick_slip.py --show       # also open the figure
"""

import argparse
import os

import numpy as np

from damped_stiff_string_equation_cello_nonlinear import simulate

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SRC_DIR, ".."))

SYNTH_COLOR = "#E97132"
INK = "#191919"
MUTED = "#666666"
GRID = "#e4e4e4"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=float, default=2.0, help="Window start time in seconds (default 2.0)")
    parser.add_argument("--periods", type=int, default=3, help="Number of periods to show (default 3)")
    parser.add_argument("--out", default=os.path.join(PROJECT_ROOT, "analysis", "stick_slip.png"))
    parser.add_argument("--show", action="store_true", help="Open the figure in a window as well")
    args = parser.parse_args()

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # --- Run the cello simulation and collect its bow diagnostics ---
    print("Running the cello simulation...")
    sim = simulate()
    fs = sim["fs"]                      # simulation sample rate (88.2 kHz)
    bow_velocity = sim["bow_velocity"]  # string velocity at the bow, every time step
    stick_state = sim["stick_state"]    # True while the string sticks to the bow
    beta = sim["bow"].beta              # bow position actually used on the grid
    f0 = sim["f0"]
    T_sim = sim["T_sim"]

    # Bow speed at the window start (the code varies it by +/-8% at 0.5 Hz)
    def bow_speed(t):
        return sim["v_bow_base"] * (1.0 + 0.08 * np.sin(2.0 * np.pi * 0.5 * t))

    # --- Choose the window: start a quarter period before the first slip after --start ---
    period = fs / f0
    i0 = int(args.start * fs)
    first_slip = int(np.argmax(~stick_state[i0 : i0 + int(period) + 5]))
    i0 = i0 + first_slip - int(0.25 * period)
    n = int(args.periods * period)
    t_ms = np.arange(n) / fs * 1e3
    v = bow_velocity[i0 : i0 + n]
    slipping = ~stick_state[i0 : i0 + n]

    v_b = bow_speed(i0 / fs)
    v_slip = -v_b * (1.0 - beta) / beta

    # --- Plot ---
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 15,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, ax = plt.subplots(figsize=(6.4, 3.6))

    edges = np.diff(np.concatenate(([0], slipping.astype(int), [0])))
    for a, b in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
        if b - a > 3:  # shade the main slips, not one-step micro-slips
            ax.axvspan(t_ms[a], t_ms[min(b, n - 1)], color=SYNTH_COLOR, alpha=0.12, lw=0)

    ax.axhline(v_b, color=MUTED, lw=1, ls="--")
    ax.axhline(v_slip, color=MUTED, lw=1, ls="--")
    ax.plot(t_ms, v, color=SYNTH_COLOR, lw=2)
    ax.text(t_ms[-1], v_b + 0.12, r"stick: $v = v_B$ = %.2f m/s" % v_b,
            ha="right", va="bottom", color=INK, fontsize=13)
    ax.text(t_ms[-1], v_slip - 0.14, r"slip (theory): $-v_B(1-\beta)/\beta$ = $-$%.2f m/s" % abs(v_slip),
            ha="right", va="top", color=INK, fontsize=13)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("String velocity at bow (m/s)")
    ax.set_ylim(-3.2, 1.0)
    ax.set_xlim(t_ms[0], t_ms[-1])
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=250)

    # --- Numbers behind the figure ---
    main_slips = [(a, b) for a, b in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]) if b - a > 3]
    print(f"\nWindow: {i0 / fs:.4f} s to {(i0 + n) / fs:.4f} s of a {T_sim:.1f} s note")
    print(f"Bow speed v_B = {v_b:.3f} m/s, bow position beta = {beta:.3f}")
    print(f"Helmholtz slip velocity -v_B(1-beta)/beta = {v_slip:.2f} m/s")
    print(f"Slips in window: {len(main_slips)} over {args.periods} periods")
    print(f"Median velocity during slips (this window): {np.median(v[slipping]):.2f} m/s "
          f"(the cello script reports the median over 1.0-3.5 s)")
    print(f"Saved {args.out}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
