"""Cello A string playing A4 = 440 Hz with a stick-slip bow (Helmholtz motion).

Built on:
  damped_stiff_string_equation_numerical.py      - base stiff-string scheme
  damped_stiff_string_equation_bowed_nonlinear.py - bow, friction, nonlinearity

This file only adds what is specific to the cello: real string parameters,
tuning, expressive bowing (force and speed envelopes) and the cello body filter.

Running this file simulates the cello with the parameters below, saves
audio/wav/synthesized/cello_A440.wav and prints Helmholtz and pitch diagnostics.
Other scripts (plot_stick_slip.py, parameter_sweeps.py) import simulate() to run
the same simulation with some parameters changed.
"""

import numpy as np
from scipy.signal import butter, iirpeak, resample_poly, sosfilt

from damped_stiff_string_equation_bowed_nonlinear import (
    Bow,
    HyperbolicFriction,
    helmholtz_report,
    kirchhoff_carrier_coefficient,
    schelleng_max_force,
    stretched_c_sq,
)
from damped_stiff_string_equation_numerical import StiffString, measure_pitch, save_wav

# --- 1. Cello Physical Parameters (A4 = 440 Hz on the A string) ---
# Cello A string (steel core, wound): open A3 = 220 Hz over the full scale length.
# A4 = 440 Hz is played by stopping the A string at its midpoint (octave position),
# so the vibrating length is half the scale length.
L_scale = 0.690  # Standard 4/4 cello vibrating string length, nut to bridge (m)
f_open = 220.0  # Open A string (A3)
T_open = 145.0  # Typical cello A string tension (N)
mu = T_open / (2.0 * L_scale * f_open) ** 2  # Linear mass density (~1.57e-3 kg/m)

f0 = 440.0  # A4 fundamental frequency (Hz)
L = L_scale * f_open / f0  # Stopped vibrating length (0.345 m)

# Tuning: the bowed note does not sound exactly at c/(2L). Mode-locked Helmholtz
# motion on a stiff string plays sharp (the upper partials are stretched), while the
# bow and the grid pull it slightly flat; net about +8 cents. A cellist tunes by ear,
# so the tension is lowered slightly (mass unchanged) to make the bowed pitch 440 Hz.
# Re-measure (see "Measured pitch" printout) if you change the string or bow settings.
# The value was set from an earlier version (442.28 Hz untuned); parameter_sweeps.py
# now measures 442.10 Hz untuned and 439.75 Hz with this factor.
tuning_factor = 0.99484

# Steel core bending stiffness: E = 200 GPa, core diameter 0.4 mm.
# Consistency check: a solid steel string with this mu would be 0.505 mm thick, so a
# wound A string's core must be thinner; a 0.4 mm core carries ~63% of the mass and
# the winding the rest (the winding adds mass but almost no bending stiffness).
E_steel = 200e9  # Young's modulus (Pa)
rho_steel = 7850.0  # Density of steel (kg/m^3)
r_core = 0.20e-3  # Core radius (m)

sigma0 = 0.9  # Frequency-independent damping (1/s)
sigma1 = 0.003  # High-frequency damping (m^2/s): T60 ~6 s at 440 Hz, ~1 s at 2 kHz, ~0.2 s at 5 kHz

# Cello bowing parameters (inside the Schelleng playable region)
beta = 0.10  # Relative bow position x_bow / L (~3.5 cm from the bridge)
v_bow_base = 0.25  # Bow speed (m/s)
F_bow_base = 2.0  # Normal bow force (N): between Schelleng's minimum and maximum force
friction = HyperbolicFriction(mu_s=0.8, mu_d=0.3, v0=0.1)  # Rosin

# --- 2. Time & Grid ---
T_sim = 4.0  # Duration (s)
fs_out = 44100  # Output audio sample rate (Hz)
OS = 2  # Oversampling factor for the simulation
fs = fs_out * OS  # Simulation sample rate (Hz)
dt = 1.0 / fs
Nt = int(T_sim * fs)

# Grid chosen so the Courant number lambda = c0*dt/dx sits just below 1.
# At lambda = 1 the explicit wave update (theta = 0) is exact (no numerical
# dispersion), which keeps the travelling Helmholtz corner sharp and gives the bow
# the physically correct string admittance. The 2% margin leaves room for the
# Kirchhoff-Carrier tension rise, which increases c during the note.
lambda_target = 0.98


def simulate(F_bow=F_bow_base, r_core=r_core, sigma1=sigma1, stretching=True,
             tuning=tuning_factor, check_core=True):
    """Run the bowed cello simulation and return its results as a dict.

    The defaults are the parameters above; pass other values to test their effect.
    stretching=False removes the Kirchhoff-Carrier tension rise (K = 0).
    check_core=False allows a core heavier than the string (used only as a stiffness test).
    """
    c0 = 2.0 * L * f0 * tuning  # Transverse wave speed (~302.0 m/s)
    T_string = mu * c0**2  # Tuned tension (~143.5 N)

    A_core = np.pi * r_core**2  # Core cross-section (m^2)
    I_core = np.pi * r_core**4 / 4.0  # Area moment of inertia (m^4)
    kappa = np.sqrt(E_steel * I_core / mu)  # Stiffness coefficient sqrt(EI/mu) (~0.40 m^2/s)
    if check_core:
        assert rho_steel * A_core < mu, "Core alone would be heavier than the whole string"
    K_nl = kirchhoff_carrier_coefficient(E_steel, A_core, L, mu) if stretching else 0.0  # EA/(2 L mu)

    Nx = int(np.floor(lambda_target * L / (c0 * dt)))
    string = StiffString(L, Nx, c0, kappa, sigma0, sigma1, mu, dt, theta=0.0)
    bow = Bow(string, beta * L, friction)  # Point contact

    # --- 3. Time-Stepping Loop with Expressive Bowing ---
    bridge_force = np.zeros(Nt)
    bow_velocity = np.zeros(Nt)  # String velocity at the bow (diagnostic)
    stick_state = np.zeros(Nt, dtype=bool)  # True while the string sticks to the bow
    max_courant = 0.0

    for n in range(Nt):
        t = n * dt

        # Expressive bow force envelope (120 ms attack, swell, 200 ms release)
        attack = min(1.0, t / 0.12)
        release = min(1.0, max(0.0, (T_sim - t) / 0.20))
        swell = 1.0 + 0.15 * np.sin(2.0 * np.pi * 0.4 * t)
        F_curr = F_bow * attack * release * swell

        # Subtle bow speed modulation
        v_curr = v_bow_base * (1.0 + 0.08 * np.sin(2.0 * np.pi * 0.5 * t))

        # Nonlinear Kirchhoff-Carrier stretch
        c_eff_sq = stretched_c_sq(string, c0**2, K_nl)
        max_courant = max(max_courant, string.courant(np.sqrt(c_eff_sq)))

        # String step without the bow, then the implicit stick-slip bow correction
        u_next = bow.apply(string.predict(c_sq=c_eff_sq), F_curr, v_curr)
        bow_velocity[n], stick_state[n] = bow.velocity, bow.sticking

        # Transverse force on the bridge (x = 0) drives the body
        bridge_force[n] = string.end_force(u_next, tension=mu * c_eff_sq)

        string.advance(u_next)

    if max_courant > 1.0:
        raise RuntimeError("Courant number exceeded 1: simulation is unstable")

    return {
        "fs": fs, "f0": f0, "T_sim": T_sim, "v_bow_base": v_bow_base, "F_bow": F_bow,
        "c0": c0, "T_string": T_string, "kappa": kappa, "K_nl": K_nl, "Nx": Nx,
        "string": string, "bow": bow, "max_courant": max_courant,
        "bridge_force": bridge_force, "bow_velocity": bow_velocity, "stick_state": stick_state,
    }


# --- 4. Acoustic Cello Body Resonator (Modal Formant Filter) ---
def apply_cello_body(signal, fs):
    # Remove DC offset
    sig = signal - np.mean(signal)

    # Key cello corpus resonances: (Frequency Hz, Q-factor, Linear Gain)
    # The three modes below the 440 Hz note only receive bow noise and transients,
    # so their gains are kept low: with larger gains they amplified that noise into
    # sub-octave content (e.g. 220 Hz) about 20 dB stronger than in the recordings.
    resonances = [
        (100.0, 12.0, 0.22),  # A0: Helmholtz air cavity resonance
        (175.0, 14.0, 0.18),  # B1-: Main corpus wood mode (wolf-note region)
        (220.0, 15.0, 0.20),  # B1+: Upper corpus wood mode
        (590.0, 10.0, 1.1),  # Mid-range body formant
        (1800.0, 8.0, 1.8),  # Bridge hill (lower and weaker than violin)
        (3000.0, 10.0, 0.8),  # Upper brilliance
    ]

    # Sum parallel bandpass body modes with direct bridge radiation
    body_out = 0.25 * sig
    for freq, q_val, gain in resonances:
        b, a = iirpeak(freq, q_val, fs=fs)
        # Convert single biquad to SOS for numerical stability
        sos_mode = np.array([[b[0], b[1], b[2], a[0], a[1], a[2]]])
        body_out += gain * sosfilt(sos_mode, sig)

    # Gentle low-pass roll-off above 5 kHz to tame digital bow grit
    sos_lp = butter(4, 5000.0, btype="low", fs=fs, output="sos")
    body_out = sosfilt(sos_lp, body_out)
    return body_out


def to_audio(result):
    """Downsample the oversampled bridge force to the audio rate and apply the body filter."""
    bridge_force_out = resample_poly(result["bridge_force"], 1, OS)
    return apply_cello_body(bridge_force_out, fs_out)


if __name__ == "__main__":
    result = simulate()

    # --- 5. Normalize & Save to WAV ---
    save_wav(to_audio(result), "cello_A440.wav", fs_out)

    # --- 6. Helmholtz Motion & Pitch Diagnostics ---
    string, bow = result["string"], result["bow"]
    steady = slice(int(1.0 * fs), int(3.5 * fs))
    Z0 = np.sqrt(result["T_string"] * mu)
    print(f"Grid: Nx = {result['Nx']}, Courant = {string.courant():.3f} "
          f"(max during run {result['max_courant']:.3f}), bow at beta = {bow.beta:.3f}")
    print(f"Bow force {F_bow_base} N vs Schelleng max "
          f"{schelleng_max_force(Z0, v_bow_base, bow.beta, friction):.2f} N")
    print(f"Bow admittance Y = {bow.Y:.3f} m/s/N  (ideal string 1/(2 Z0) = {1 / (2 * Z0):.3f})")
    print(f"Kirchhoff-Carrier coefficient EA/(2 L mu) = {result['K_nl']:.2e} m/s^2")
    helmholtz_report(result["stick_state"][steady], result["bow_velocity"][steady], fs, f0,
                     bow.beta, v_bow_base)
    f_meas = measure_pitch(result["bridge_force"][steady], fs, f0)
    print(f"Measured pitch: {f_meas:.2f} Hz ({1200 * np.log2(f_meas / f0):+.1f} cents from "
          f"{f0:.0f} Hz), tension {result['T_string']:.1f} N")
