"""Base model: damped stiff string solved with finite differences.

    u_tt = c^2 u_xx - kappa^2 u_xxxx - 2 sigma0 u_t + 2 sigma1 u_txx + f / mu

with simply supported (hinged) ends: u = u_xx = 0 at x = 0 and x = L.

This file is the foundation every other model imports from:
  * build_operators  - finite-difference second and fourth derivative matrices
  * StiffString      - the time-stepping scheme for the PDE above
  * save_wav         - normalize and write audio to audio/wav/synthesized/
  * measure_pitch    - spectral-peak pitch estimate of a signal

Running this file directly simulates the original plucked stiff string.
"""

import os

import numpy as np
from scipy.io.wavfile import write
from scipy.sparse import diags, eye
from scipy.sparse.linalg import splu

AUDIO_DIR = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "audio", "wav", "synthesized")
)


def build_operators(N_int, dx):
    """Second and fourth spatial difference matrices on the interior nodes.

    With hinged ends the ghost nodes are u_{-1} = -u_1, which makes the
    fourth difference exactly Dxx @ Dxx (corner entries 5 instead of 6).
    """
    Dxx = diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(N_int, N_int), format="csc") / (dx**2)
    Dxxxx = (Dxx @ Dxx).tocsc()
    return Dxx, Dxxxx


class StiffString:
    """Finite-difference stiff string with a theta-weighted wave term.

    Discretization (u = u^n, u+ = u^{n+1}, u- = u^{n-1}):

        (u+ - 2u + u-)/dt^2 = c^2 Dxx [ theta (u+ + u-)/2 + (1 - theta) u ]
                              - kappa^2 Dxxxx (u+ + u-)/2
                              - 2 sigma0 (u+ - u-)/(2 dt)
                              + 2 sigma1 Dxx (u+ - u-)/(2 dt)
                              + f / mu

    theta = 1: wave term fully implicit. Stable for any dt, but numerical
               dispersion flattens high partials and nothing above fs/4 exists.
    theta = 0: wave term explicit. Needs Courant number c*dt/dx <= 1; at
               exactly 1 the wave part is dispersion-free (best for bowing).
    Stiffness and damping are always implicit (centred), so they never
    restrict the time step.
    """

    def __init__(self, L, Nx, c, kappa, sigma0, sigma1, mu, dt, theta=1.0):
        self.L, self.Nx, self.c, self.kappa = L, Nx, c, kappa
        self.sigma0, self.sigma1, self.mu, self.dt, self.theta = sigma0, sigma1, mu, dt, theta

        self.dx = L / Nx
        self.N_int = Nx - 1
        self.x = np.linspace(0.0, L, Nx + 1)[1:-1]  # Interior node positions

        self.Dxx, self.Dxxxx = build_operators(self.N_int, self.dx)
        I = eye(self.N_int, format="csc")

        wave = theta * c**2 * dt**2 / 2.0
        stiff = kappa**2 * dt**2 / 2.0
        self.A = (1.0 + sigma0 * dt) * I - (wave + sigma1 * dt) * self.Dxx + stiff * self.Dxxxx
        self.C = -(1.0 - sigma0 * dt) * I + (wave - sigma1 * dt) * self.Dxx - stiff * self.Dxxxx
        self.solve = splu(self.A.tocsc()).solve  # Factorize once; each solve is O(N)

        self.u_prev = np.zeros(self.N_int)
        self.u_curr = np.zeros(self.N_int)

    def courant(self, c=None):
        """Courant number c*dt/dx (explicit scheme needs <= 1)."""
        return (self.c if c is None else c) * self.dt / self.dx

    def predict(self, force_density=None, c_sq=None):
        """Return u^{n+1} for the given forcing without advancing the state.

        force_density : external force per unit length on interior nodes (N/m)
        c_sq          : current wave speed squared, if it differs from c^2
                        (e.g. tension modulation); the difference is explicit.
        """
        c_sq_explicit = (self.c**2 if c_sq is None else c_sq) - self.theta * self.c**2
        rhs = 2.0 * self.u_curr + (self.C @ self.u_prev)
        if c_sq_explicit != 0.0:
            rhs += (self.dt**2 * c_sq_explicit) * (self.Dxx @ self.u_curr)
        if force_density is not None:
            rhs += (self.dt**2 / self.mu) * force_density
        return self.solve(rhs)

    def advance(self, u_next):
        """Shift the time levels: u^{n-1} <- u^n, u^n <- u^{n+1}."""
        self.u_prev, self.u_curr = self.u_curr, u_next

    def step(self, force_density=None, c_sq=None):
        """predict() then advance(); returns the new displacement."""
        u_next = self.predict(force_density, c_sq)
        self.advance(u_next)
        return u_next

    def end_force(self, u, tension):
        """Transverse force the string exerts on the support at x = 0 (the bridge).

        F = T u_x(0) - EI u_xxx(0), using the hinged ghost nodes for u_xxx.
        """
        EI = self.mu * self.kappa**2
        return tension * u[0] / self.dx - EI * (u[1] - 2.0 * u[0]) / self.dx**3


def save_wav(signal, filename, fs):
    """Remove DC, normalize the peak to 0.9 and write 16-bit audio to AUDIO_DIR."""
    audio = signal - np.mean(signal)
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = 0.9 * (audio / max_val)
    path = os.path.join(AUDIO_DIR, filename)
    write(path, fs, np.int16(audio * 32767))
    print(f"Saved {path}")
    return path


def measure_pitch(signal, fs, f_expected):
    """Frequency of the strongest spectral peak within ±10% of f_expected (Hz)."""
    seg = signal - np.mean(signal)
    n_fft = 8 * len(seg)  # Zero-padding for a finer frequency grid
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n_fft))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / fs)
    band = (freqs > 0.9 * f_expected) & (freqs < 1.1 * f_expected)
    return freqs[band][np.argmax(spec[band])]


if __name__ == "__main__":
    # --- Plucked stiff string (the original simple model) ---

    # 1. Physical & Grid Parameters
    L = 0.55  # Length (m)
    T_sim = 4.0  # Duration in seconds (increased to hear decay)
    fs = 44100  # Audio sample rate (Hz)
    dt = 1.0 / fs
    Nt = int(T_sim * fs)  # Total number of time steps

    c = 286.0  # Wave speed -> sqrt(T/mu)
    kappa = 1.6  # Stiffness (adds metallic inharmonicity)  kappa = sqrt(EI/mu)
    sigma0 = 1.2  # Overall decay rate (1/s) (damping for all harmonics)
    sigma1 = 0.002  # High-frequency damping (m^2/s) (extra damping that grows with frequency)
    mu = 0.010  # Linear mass density (kg/m)
    Nx = 120

    # 2. Fully implicit scheme (theta = 1): unconditionally stable
    string = StiffString(L, Nx, c, kappa, sigma0, sigma1, mu, dt, theta=1.0)

    # 3. Pluck Excitation: 2 ms half-sine push with a Gaussian spatial profile
    x_pluck = 0.2 * L
    spatial_profile = np.exp(-((string.x - x_pluck) ** 2) / (2 * (0.015**2)))

    def force_at_time(t):
        if t < 0.002:
            return 50.0 * np.sin(np.pi * t / 0.002) * spatial_profile
        return None

    # 4. Simulation Loop
    pickup_idx = int(0.8 * string.N_int)
    output_signal = np.zeros(Nt)
    for n in range(Nt):
        u_next = string.step(force_density=force_at_time(n * dt))
        output_signal[n] = u_next[pickup_idx]

    # 5. Normalize & Save to WAV
    save_wav(output_signal, "stiff_string.wav", fs)
