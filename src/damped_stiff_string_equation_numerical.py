import numpy as np
from scipy.io.wavfile import write
from scipy.linalg import solve_banded

# 1. Physical & Grid Parameters
L = 0.55  # Length (m)
T_sim = 4.0  # Duration in seconds (increased to hear decay)
fs = 44100  # Audio sample rate (Hz)
dt = 1.0 / fs
Nt = int(T_sim * fs)  # Total number of time steps

c = 286.0  # Wave speed -> √(T/μ)
kappa = 1.6  # Stiffness (adds metallic inharmonicity)  κ = √(EI/μ)
sigma0 = 1.2  # Overall decay rate (1/s) (damping for all harmonics)
sigma1 = (
    0.002  # High-frequency damping (m^2/s) (extra damping that grows with frequency)
)
mu = 0.010  # Linear mass density (kg/m)

Nx = 120
dx = L / Nx
x = np.linspace(0, L, Nx + 1)
N_int = Nx - 1

# 2. Build Spatial Operators & System Matrices
Dxx = (
    np.diag(np.full(N_int, -2.0))
    + np.diag(np.full(N_int - 1, 1.0), k=1)
    + np.diag(np.full(N_int - 1, 1.0), k=-1)
) / (dx**2)

Dxxxx = (
    np.diag(np.full(N_int, 6.0))
    + np.diag(np.full(N_int - 1, -4.0), k=1)
    + np.diag(np.full(N_int - 1, -4.0), k=-1)
    + np.diag(np.full(N_int - 2, 1.0), k=2)
    + np.diag(np.full(N_int - 2, 1.0), k=-2)
) / (dx**4)

Dxxxx[0, 0] -= 1.0 / (dx**4)
Dxxxx[-1, -1] -= 1.0 / (dx**4)

I = np.eye(N_int)
alpha_A = (c**2 * dt**2) / 2.0 + sigma1 * dt
beta_A = (kappa**2 * dt**2) / 2.0
A = (1.0 + sigma0 * dt) * I - alpha_A * Dxx + beta_A * Dxxxx

alpha_C = (c**2 * dt**2) / 2.0 - sigma1 * dt
beta_C = (kappa**2 * dt**2) / 2.0
C = -(1.0 - sigma0 * dt) * I + alpha_C * Dxx - beta_C * Dxxxx

ab = np.zeros((5, N_int))
ab[0, 2:] = np.diag(A, k=2)
ab[1, 1:] = np.diag(A, k=1)
ab[2, :] = np.diag(A, k=0)
ab[3, :-1] = np.diag(A, k=-1)
ab[4, :-2] = np.diag(A, k=-2)

# 3. Pluck Excitation
x_pluck = 0.2 * L
spatial_profile = np.exp(-((x[1:-1] - x_pluck) ** 2) / (2 * (0.015**2)))


def force_at_time(t):
    if t < 0.002:
        return 50.0 * np.sin(np.pi * t / 0.002) * spatial_profile
    return np.zeros(N_int)


# 4. Simulation Loop
u_prev = np.zeros(N_int)
u_curr = np.zeros(N_int)
pickup_idx = int(0.8 * N_int)
output_signal = np.zeros(Nt)

for n in range(Nt):
    f_n = force_at_time(n * dt)
    rhs = 2.0 * u_curr + (C @ u_prev) + (dt**2 / mu) * f_n
    u_next = solve_banded((2, 2), ab, rhs)

    output_signal[n] = u_next[pickup_idx]
    u_prev = u_curr
    u_curr = u_next

# 5. Normalize & Save to WAV
# Remove any DC offset and scale peak amplitude to 0.9
audio = output_signal - np.mean(output_signal)
max_val = np.max(np.abs(audio))
if max_val > 0:
    audio = 0.9 * (audio / max_val)

# Convert to 16 bit PCM integer format for universal playback
audio_int16 = np.int16(audio * 32767)
write("stiff_string.wav", fs, audio_int16)
