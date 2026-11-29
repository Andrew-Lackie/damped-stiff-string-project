import numpy as np
from scipy.io.wavfile import write
from scipy.sparse import csc_matrix, diags, eye
from scipy.sparse.linalg import splu

# 1. Physical & Grid Parameters
L = 0.65  # Length (m)
T_sim = 2.5  # Duration (s)
fs = 44100  # Sample rate (Hz)
dt = 1.0 / fs
Nt = int(T_sim * fs)

c0 = 286.0  # Linear wave speed (~220 Hz, A3)
kappa = 0.5  # Stiffness parameter (m^2/s)
sigma0 = 0.8  # Frequency-independent damping (1/s)
sigma1 = 0.0015  # Frequency-dependent damping (m^2/s)
mu = 0.005  # Linear mass density (kg/m)

# Geometric nonlinearity parameter: K_nl = E / (2 * rho * L)
# Typical steel string: E ~ 2e11 Pa, rho ~ 7850 kg/m^3 -> E/(2*rho*L) ~ 1.96e7
K_nl = 1.8e7  # Nonlinear tension coupling coefficient (m/s^2)

# Bowing parameters
x_bow = 0.12 * L  # Bow position (sul tasto to sul ponticello: 0.08 to 0.18)
v_bow = 0.25  # Bow speed (m/s)
F_bow = 1.8  # Normal bow force (N)
a_fric = 100.0  # Friction curve steepness (s^2/m^2)

Nx = 120
dx = L / Nx
x = np.linspace(0, L, Nx + 1)
N_int = Nx - 1
bow_idx = int(round(x_bow / dx)) - 1
pickup_idx = int(0.82 * N_int)

# 2. Build Sparse Spatial Operators
Dxx = diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(N_int, N_int), format="csc") / (dx**2)

Dxxxx_lil = diags(
    [1.0, -4.0, 6.0, -4.0, 1.0], [-2, -1, 0, 1, 2], shape=(N_int, N_int), format="lil"
) / (dx**4)
# Hinged boundary conditions
Dxxxx_lil[0, 0] -= 1.0 / (dx**4)
Dxxxx_lil[-1, -1] -= 1.0 / (dx**4)
Dxxxx = Dxxxx_lil.tocsc()

I = eye(N_int, format="csc")

# Constant implicit matrix A (using linear c0^2 for unconditional stability)
alpha_A = (c0**2 * dt**2) / 2.0 + sigma1 * dt
beta_A = (kappa**2 * dt**2) / 2.0
A = (1.0 + sigma0 * dt) * I - alpha_A * Dxx + beta_A * Dxxxx

# Pre-factorize A once for O(N) solves
solve_A = splu(A).solve

# Precompute impulse response vector h = A^{-1} e_{bow_idx} for exact scalar coupling
e_bow = np.zeros(N_int)
e_bow[bow_idx] = 1.0
h_bow = solve_A(e_bow)
g_bow = h_bow[bow_idx] * (dt**2 / (mu * dx))

# 3. Friction Law & Scalar Newton Solver
sqrt_2a_exp = np.sqrt(2.0 * a_fric) * np.exp(0.5)


def phi_and_dphi(v_rel):
    exp_term = np.exp(-a_fric * v_rel**2)
    phi = sqrt_2a_exp * v_rel * exp_term
    dphi = sqrt_2a_exp * (1.0 - 2.0 * a_fric * v_rel**2) * exp_term
    return phi, dphi


def solve_bow_velocity(v_free, F_b, v_b):
    """Solve v_rel + (g_bow / (2*dt)) * F_b * phi(v_rel) = v_free - v_b via Newton-Raphson."""
    rhs_val = v_free - v_b
    coeff = (g_bow / (2.0 * dt)) * F_b
    v_rel = rhs_val  # Initial guess

    for _ in range(15):
        phi, dphi = phi_and_dphi(v_rel)
        res = v_rel + coeff * phi - rhs_val
        if abs(res) < 1e-11:
            break
        jac = 1.0 + coeff * dphi
        v_rel -= res / jac
    return v_rel


# 4. Time-Stepping Loop
u_prev = np.zeros(N_int)
u_curr = np.zeros(N_int)
output_signal = np.zeros(Nt)

# Common terms for explicit side
C_base = -(1.0 - sigma0 * dt) * I - sigma1 * dt * Dxx - (kappa**2 * dt**2 / 2.0) * Dxxxx

for n in range(Nt):
    t = n * dt

    # Smooth bow envelope (ramp up over 50 ms, release near end)
    env = min(1.0, t / 0.05) * min(1.0, max(0.0, (T_sim - t) / 0.1))
    F_curr = F_bow * env

    # 1. Compute nonlinear wave speed squared c_eff^2 from current string stretch
    u_full = np.concatenate(([0.0], u_curr, [0.0]))
    du_dx = np.diff(u_full) / dx
    stretch_integral = np.sum(du_dx**2) * dx
    c_eff_sq = c0**2 + K_nl * stretch_integral

    # 2. Compute unforced prediction u_star
    # Semi-implicit split: c0^2 averaged, nonlinear delta_c^2 evaluated at step n
    delta_c_sq = c_eff_sq - c0**2
    rhs = (
        2.0 * u_curr
        + (dt**2 * delta_c_sq) * (Dxx @ u_curr)
        + (c0**2 * dt**2 / 2.0) * (Dxx @ u_prev)
        + (C_base @ u_prev)
    )

    u_star = solve_A(rhs)

    # 3. Solve nonlinear stick-slip friction at the bow point
    if F_curr > 0.0:
        v_free = (u_star[bow_idx] - u_prev[bow_idx]) / (2.0 * dt)
        v_rel = solve_bow_velocity(v_free, F_curr, v_bow)
        phi_val, _ = phi_and_dphi(v_rel)
        f_bow_force = -F_curr * phi_val

        # Rank-1 update to full string
        u_next = u_star + (dt**2 / (mu * dx)) * f_bow_force * h_bow
    else:
        u_next = u_star

    # Record string velocity at pickup (sounds closer to acoustic/magnetic output)
    output_signal[n] = (u_next[pickup_idx] - u_prev[pickup_idx]) / (2.0 * dt)

    u_prev = u_curr
    u_curr = u_next

# 5. Normalize & Save to WAV
audio = output_signal - np.mean(output_signal)
max_val = np.max(np.abs(audio))
if max_val > 0:
    audio = 0.9 * (audio / max_val)

write("bowed_nonlinear_string.wav", fs, np.int16(audio * 32767))
