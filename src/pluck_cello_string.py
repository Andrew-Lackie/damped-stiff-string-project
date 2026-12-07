"""Plucked cello A string: the linear damped stiff string with the cello's exact setup.

Everything matches damped_stiff_string_equation_cello_nonlinear.py except the
excitation and the nonlinearity:
  * same string: L = 0.345 m, tuned tension, mu, 0.4 mm steel core (kappa), sigma0, sigma1
  * same numerics: explicit tension term (theta = 0) just under the Courant limit,
    88.2 kHz (2x oversampling), same grid
  * same output: force on the bridge, downsampled to 44.1 kHz, same six-resonance body filter
  * different: a pluck instead of the bow, and no Kirchhoff-Carrier stretching (linear)

Output: audio/wav/synthesized/stiff_string_cello.wav
"""

import numpy as np
from scipy.signal import butter, iirpeak, resample_poly, sosfilt

from damped_stiff_string_equation_numerical import StiffString, measure_pitch, save_wav

# --- 1. Cello A string, stopped at A4 (identical to the cello script) ---
L_scale = 0.690
f_open = 220.0
T_open = 145.0
mu = T_open / (2.0 * L_scale * f_open) ** 2
f0 = 440.0
L = L_scale * f_open / f0
tuning_factor = 0.99484  # same tuned tension as the bowed cello
c0 = 2.0 * L * f0 * tuning_factor
T_string = mu * c0**2

E_steel = 200e9
r_core = 0.20e-3
I_core = np.pi * r_core**4 / 4.0
kappa = np.sqrt(E_steel * I_core / mu)

sigma0 = 0.9
sigma1 = 0.003

# --- 2. Time & grid (identical to the cello script) ---
T_sim = 4.0
fs_out = 44100
OS = 2
fs = fs_out * OS
dt = 1.0 / fs
Nt = int(T_sim * fs)
lambda_target = 0.98
Nx = int(np.floor(lambda_target * L / (c0 * dt)))

string = StiffString(L, Nx, c0, kappa, sigma0, sigma1, mu, dt, theta=0.0)

# --- 3. Pluck: same shape as the base pluck (2 ms half-sine, Gaussian width 1.5 cm at L/5) ---
x_pluck = 0.2 * L
spatial_profile = np.exp(-((string.x - x_pluck) ** 2) / (2 * 0.015**2))
pluck_steps = int(0.002 * fs)

bridge_force = np.zeros(Nt)
for n in range(Nt):
    force = 50.0 * np.sin(np.pi * n / pluck_steps) * spatial_profile if n < pluck_steps else None
    u_next = string.step(force_density=force)
    bridge_force[n] = string.end_force(u_next, tension=T_string)


# --- 4. Same cello body filter as the bowed cello ---
def apply_cello_body(signal, fs):
    sig = signal - np.mean(signal)
    resonances = [
        (100.0, 12.0, 0.22),
        (175.0, 14.0, 0.18),
        (220.0, 15.0, 0.20),
        (590.0, 10.0, 1.1),
        (1800.0, 8.0, 1.8),
        (3000.0, 10.0, 0.8),
    ]
    body_out = 0.25 * sig
    for freq, q_val, gain in resonances:
        b, a = iirpeak(freq, q_val, fs=fs)
        body_out += gain * sosfilt(np.array([[b[0], b[1], b[2], a[0], a[1], a[2]]]), sig)
    sos_lp = butter(4, 5000.0, btype="low", fs=fs, output="sos")
    return sosfilt(sos_lp, body_out)


bridge_force_out = resample_poly(bridge_force, 1, OS)
audio = apply_cello_body(bridge_force_out, fs_out)
save_wav(audio, "stiff_string_cello.wav", fs_out)

# --- 5. Check ---
f_meas = measure_pitch(bridge_force[int(0.1 * fs):int(2.0 * fs)], fs, f0)
print(f"Grid: Nx = {Nx}, Courant = {string.courant():.3f}, tension {T_string:.1f} N, kappa {kappa:.2f} m^2/s")
print(f"Measured pitch: {f_meas:.2f} Hz ({1200 * np.log2(f_meas / f0):+.1f} cents from 440 Hz)")
