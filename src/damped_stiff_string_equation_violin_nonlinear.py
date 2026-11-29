import numpy as np
from scipy.io.wavfile import write
from scipy.signal import butter, iirpeak, sosfilt
from scipy.sparse import diags, eye
from scipy.sparse.linalg import splu

# --- 1. Violin Physical & Grid Parameters (D4 String = 293.66 Hz) ---
L = 0.325  # Standard violin vibrating string length (m)
T_sim = 3.0  # Duration (s)
fs = 44100  # Sample rate (Hz)
dt = 1.0 / fs
Nt = int(T_sim * fs)

f0 = 293.66  # D4 fundamental frequency (Hz)
c0 = 2.0 * L * f0  # Wave speed (~190.88 m/s)
kappa = 0.45  # Low stiffness for thin gut/synthetic violin string (m^2/s)
sigma0 = 1.1  # Frequency-independent damping (1/s)
sigma1 = 0.0008  # High-frequency damping (m^2/s)
mu = 0.00075  # Linear mass density of a violin D string (kg/m)
K_nl = 1.2e7  # Kirchhoff-Carrier nonlinearity (m/s^2)

# Violin bowing parameters (sweet spot in Schelleng diagram)
x_bow = 0.11 * L  # Bow distance from bridge (~3.6 cm)
v_bow_base = 0.32  # Bow speed (m/s)
F_bow_base = 0.65  # Normal bow force (N) — lighter than cello
a_fric = 120.0  # Rosin stick-slip steepness (s^2/m^2)

Nx = 100
dx = L / Nx
N_int = Nx - 1
bow_idx = int(round(x_bow / dx)) - 1

# --- 2. Build Sparse Spatial Operators ---
Dxx = diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(N_int, N_int), format="csc") / (dx**2)

Dxxxx_lil = diags(
    [1.0, -4.0, 6.0, -4.0, 1.0], [-2, -1, 0, 1, 2], shape=(N_int, N_int), format="lil"
) / (dx**4)
Dxxxx_lil[0, 0] -= 1.0 / (dx**4)
Dxxxx_lil[-1, -1] -= 1.0 / (dx**4)
Dxxxx = Dxxxx_lil.tocsc()

I = eye(N_int, format="csc")

alpha_A = (c0**2 * dt**2) / 2.0 + sigma1 * dt
beta_A = (kappa**2 * dt**2) / 2.0
A = (1.0 + sigma0 * dt) * I - alpha_A * Dxx + beta_A * Dxxxx

solve_A = splu(A).solve

# Distributed 3-point bow hair profile (reduces harsh high-frequency scratch)
e_bow = np.zeros(N_int)
e_bow[bow_idx - 1 : bow_idx + 2] = [0.25, 0.5, 0.25]
h_bow = solve_A(e_bow)
g_bow = np.dot(e_bow, h_bow) * (dt**2 / (mu * dx))

# --- 3. Rosin Friction Solver ---
sqrt_2a_exp = np.sqrt(2.0 * a_fric) * np.exp(0.5)


def phi_and_dphi(v_rel):
    exp_term = np.exp(-a_fric * v_rel**2)
    phi = sqrt_2a_exp * v_rel * exp_term
    dphi = sqrt_2a_exp * (1.0 - 2.0 * a_fric * v_rel**2) * exp_term
    return phi, dphi


def solve_bow_velocity(v_free, F_b, v_b):
    rhs_val = v_free - v_b
    coeff = (g_bow / (2.0 * dt)) * F_b
    v_rel = rhs_val
    for _ in range(15):
        phi, dphi = phi_and_dphi(v_rel)
        res = v_rel + coeff * phi - rhs_val
        if abs(res) < 1e-11:
            break
        v_rel -= res / (1.0 + coeff * dphi)
    return v_rel


# --- 4. Time-Stepping Loop with Vibrato & Expressive Bowing ---
u_prev = np.zeros(N_int)
u_curr = np.zeros(N_int)
bridge_force = np.zeros(Nt)

C_base = -(1.0 - sigma0 * dt) * I - sigma1 * dt * Dxx - (kappa**2 * dt**2 / 2.0) * Dxxxx

for n in range(Nt):
    t = n * dt

    # Expressive bow force envelope (120 ms attack, swell, 200 ms release)
    attack = min(1.0, t / 0.12)
    release = min(1.0, max(0.0, (T_sim - t) / 0.20))
    swell = 1.0 + 0.15 * np.sin(2.0 * np.pi * 0.4 * t)
    F_curr = F_bow_base * attack * release * swell

    # Subtle bow speed modulation
    v_curr = v_bow_base * (1.0 + 0.08 * np.sin(2.0 * np.pi * 0.5 * t))

    # Vibrato (5.5 Hz pitch oscillation kicking in after 0.35 s)
    vib_depth = min(1.0, max(0.0, (t - 0.35) / 0.4)) * 0.012
    c_vib_sq = (c0 * (1.0 + vib_depth * np.sin(2.0 * np.pi * 5.5 * t))) ** 2

    # Nonlinear Kirchhoff-Carrier stretch
    u_full = np.concatenate(([0.0], u_curr, [0.0]))
    du_dx = np.diff(u_full) / dx
    c_eff_sq = c_vib_sq + K_nl * (np.sum(du_dx**2) * dx)
    delta_c_sq = c_eff_sq - c0**2

    # Linear PDE step
    rhs = (
        2.0 * u_curr
        + (dt**2 * delta_c_sq) * (Dxx @ u_curr)
        + (c0**2 * dt**2 / 2.0) * (Dxx @ u_prev)
        + (C_base @ u_prev)
    )
    u_star = solve_A(rhs)

    # Implicit bow coupling
    if F_curr > 0.0:
        v_free = np.dot(e_bow, (u_star - u_prev) / (2.0 * dt))
        v_rel = solve_bow_velocity(v_free, F_curr, v_curr)
        phi_val, _ = phi_and_dphi(v_rel)
        f_bow = -F_curr * phi_val
        u_next = u_star + (dt**2 / (mu * dx)) * f_bow * h_bow
    else:
        u_next = u_star

    # Extract transverse force at the bridge (x = 0)
    # F_bridge ~ T * du/dx|_0 - EI * d^3u/dx^3|_0
    T_eff = mu * c_eff_sq
    EI = mu * (kappa**2)
    du_dx_0 = u_next[0] / dx
    d3u_dx3_0 = (u_next[1] - 2.0 * u_next[0]) / (dx**3)
    bridge_force[n] = T_eff * du_dx_0 - EI * d3u_dx3_0

    u_prev = u_curr
    u_curr = u_next


# --- 5. Acoustic Violin Body Resonator (Modal Formant Filter) ---
def apply_violin_body(signal, fs):
    # Remove DC offset
    sig = signal - np.mean(signal)

    # Key violin corpus resonances: (Frequency Hz, Q-factor, Linear Gain)
    resonances = [
        (275.0, 12.0, 2.2),  # A0: Helmholtz air cavity resonance
        (460.0, 14.0, 1.8),  # B1-: Main corpus wood mode
        (550.0, 15.0, 2.0),  # B1+: Upper corpus wood mode
        (1100.0, 10.0, 1.1),  # Mid-range nasal formant
        (2450.0, 8.0, 2.4),  # Bridge hill (gives violin its singing brilliance)
        (3800.0, 10.0, 1.2),  # Upper brilliance
    ]

    # Sum parallel bandpass body modes with direct bridge radiation
    body_out = 0.25 * sig
    for freq, q_val, gain in resonances:
        b, a = iirpeak(freq, q_val, fs=fs)
        # Convert single biquad to SOS for numerical stability
        sos_mode = np.array([[b[0], b[1], b[2], a[0], a[1], a[2]]])
        body_out += gain * sosfilt(sos_mode, sig)

    # Gentle low-pass roll-off above 6.5 kHz to tame digital bow grit
    sos_lp = butter(4, 6500.0, btype="low", fs=fs, output="sos")
    body_out = sosfilt(sos_lp, body_out)
    return body_out


violin_audio = apply_violin_body(bridge_force, fs)

# --- 6. Normalize & Save to WAV ---
violin_audio -= np.mean(violin_audio)
max_val = np.max(np.abs(violin_audio))
if max_val > 0:
    violin_audio = 0.9 * (violin_audio / max_val)

write("violin_simulation.wav", fs, np.int16(violin_audio * 32767))
print("Saved violin_simulation.wav!")
