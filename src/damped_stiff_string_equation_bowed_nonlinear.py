"""Bowed, nonlinear stiff string, built on the base model in
damped_stiff_string_equation_numerical.py.

Adds two things to the base PDE:
  * Kirchhoff-Carrier geometric nonlinearity: the tension rises with the
    string's stretch, c^2 -> c^2 + K_nl * integral(u_x^2 dx)
  * A stick-slip bow at one point, which produces Helmholtz motion

Everything bow-specific lives here:
  * kirchhoff_carrier_coefficient, stretched_c_sq - the nonlinearity
  * HyperbolicFriction - rosin friction law
  * Bow                - stick-slip contact coupled implicitly to a StiffString
  * schelleng_max_force, helmholtz_report - playability checks

Running this file directly simulates a generic bowed string (A3, 220 Hz).
"""

import numpy as np

from damped_stiff_string_equation_numerical import StiffString, measure_pitch, save_wav


# --- Kirchhoff-Carrier geometric nonlinearity ---
def kirchhoff_carrier_coefficient(E, A_cross, L, mu):
    """K_nl = E A / (2 L mu) (m/s^2) for the stretch-dependent wave speed."""
    return E * A_cross / (2.0 * L * mu)


def stretched_c_sq(string, c_sq_base, K_nl):
    """Wave speed squared including the stretch of the current displacement."""
    u_full = np.concatenate(([0.0], string.u_curr, [0.0]))
    du_dx = np.diff(u_full) / string.dx
    return c_sq_base + K_nl * np.sum(du_dx**2) * string.dx


# --- Rosin friction ---
class HyperbolicFriction:
    """Stick-slip friction law (Smith & Woodhouse style).

    sticking : string moves with the bow while |friction| <= mu_s * F
    slipping : mu(v) = mu_d + (mu_s - mu_d) * v0 / (v0 + |v_rel|)
    """

    def __init__(self, mu_s=0.8, mu_d=0.3, v0=0.1):
        self.mu_s, self.mu_d, self.v0 = mu_s, mu_d, v0

    def __call__(self, w):
        """Sliding friction coefficient for slip speed w = |v_rel| >= 0."""
        return self.mu_d + (self.mu_s - self.mu_d) * self.v0 / (self.v0 + w)

    def slope_term(self, w):
        """-d(mu)/dw, used by the Newton iteration."""
        return (self.mu_s - self.mu_d) * self.v0 / (self.v0 + w) ** 2


# --- Stick-slip bow ---
class Bow:
    """A bow touching a StiffString at x_bow, coupled implicitly each step.

    The bow-point velocity is linear in the friction force over one step:
        v_string = v_free + Y * f_bow
    where v_free is the velocity without the bow and Y is the string's
    (numerical) point admittance at the bow.
    """

    def __init__(self, string, x_bow, friction, weights=(1.0,)):
        self.string = string
        self.friction = friction

        # Contact profile centred on the nearest grid node (weights sum to 1)
        self.idx = int(round(x_bow / string.dx)) - 1  # Node i sits at x = (i+1)*dx
        self.beta = (self.idx + 1) / string.Nx  # Bow position actually used
        half = len(weights) // 2
        self.e = np.zeros(string.N_int)
        self.e[self.idx - half : self.idx + half + 1] = weights

        dt, mu, dx = string.dt, string.mu, string.dx
        self.h = string.solve(self.e)  # Response of u^{n+1} to a unit bow force
        self.Y = np.dot(self.e, self.h) * dt / (2.0 * mu * dx)  # Admittance (m/s per N)

        self.sticking = True
        self.velocity = 0.0  # String velocity at the bow (last step)

    def _slip_speed(self, r_abs, F):
        """Largest root w > 0 of  w - r_abs + Y F mu(w) = 0, or None.

        h(w) is convex, so Newton started from w = r_abs (where h > 0) descends
        monotonically onto the largest root. Taking the largest root keeps the
        string slipping as long as possible (Friedlander hysteresis).
        """
        fr, YF = self.friction, self.Y * F
        h = lambda w: w - r_abs + YF * fr(w)
        w_min = max(0.0, np.sqrt(YF * (fr.mu_s - fr.mu_d) * fr.v0) - fr.v0)  # Minimum of h
        if h(w_min) > 0.0:
            return None
        w = r_abs
        for _ in range(50):
            hw = h(w)
            if abs(hw) < 1e-13:
                break
            w -= hw / (1.0 - YF * fr.slope_term(w))
        return w

    def friction_force(self, v_free, F, v_bow):
        """Friction force on the string; updates the stick/slip state."""
        r = v_free - v_bow  # Relative velocity if the bow exerted no force
        f_stick = -r / self.Y  # Force needed to move with the bow
        if self.sticking and abs(f_stick) <= self.friction.mu_s * F:
            return f_stick

        w = self._slip_speed(abs(r), F)
        if w is None:  # No sliding solution: the bow recaptures the string
            self.sticking = True
            return f_stick
        self.sticking = False
        return -np.sign(r) * F * self.friction(w)

    def apply(self, u_star, F, v_bow):
        """Add the bow's effect to the bow-free prediction u_star; return u^{n+1}."""
        s = self.string
        v_free = np.dot(self.e, u_star - s.u_prev) / (2.0 * s.dt)
        if F <= 0.0:
            self.sticking = False
            self.velocity = v_free
            return u_star
        f_bow = self.friction_force(v_free, F, v_bow)
        self.velocity = v_free + self.Y * f_bow
        return u_star + (s.dt**2 / (s.mu * s.dx)) * f_bow * self.h


# --- Playability checks ---
def schelleng_max_force(Z0, v_bow, beta, friction):
    """Maximum bow force for Helmholtz motion: 2 Z0 v_b / (beta (mu_s - mu_d))."""
    return 2.0 * Z0 * v_bow / (beta * (friction.mu_s - friction.mu_d))


def helmholtz_report(stick_state, bow_velocity, fs, f0, beta, v_bow):
    """Compare the bow-point motion with ideal Helmholtz motion and print it.

    Ideal: one slip per period lasting beta*T, sticking at v_b, slipping at
    -v_b (1 - beta) / beta.
    """
    slipping = ~stick_state
    edges = np.diff(np.concatenate(([0], slipping.astype(int), [0])))
    slip_lengths = np.where(edges == -1)[0] - np.where(edges == 1)[0]
    period = fs / f0
    n_periods = len(slipping) / period
    main = slip_lengths >= 0.02 * period  # Ignore one- or two-sample micro-slips
    if not main.any():
        print("No slips found: the string is not in Helmholtz motion")
        return
    print(f"Slips per period: {main.sum() / n_periods:.2f}  (+{(~main).sum() / n_periods:.2f} "
          f"micro-slips)  (Helmholtz: 1)")
    print(f"Slip duration: {slip_lengths[main].mean() / period:.3f} of a period  "
          f"(Helmholtz: beta = {beta:.3f})")
    print(f"Slip velocity: {np.median(bow_velocity[slipping]):+.2f} m/s  "
          f"(Helmholtz: {-v_bow * (1 - beta) / beta:+.2f} m/s)")


if __name__ == "__main__":
    # --- Generic bowed nonlinear string (A3 = 220 Hz) ---

    # 1. Physical & Grid Parameters
    L = 0.65  # Length (m)
    T_sim = 2.5  # Duration (s)
    fs = 44100  # Sample rate (Hz)
    dt = 1.0 / fs
    Nt = int(T_sim * fs)

    c0 = 286.0  # Linear wave speed (~220 Hz, A3)
    kappa = 0.5  # Stiffness parameter (m^2/s)
    sigma0 = 0.8  # Frequency-independent damping (1/s)
    sigma1 = 0.003  # Frequency-dependent damping (m^2/s): suppresses stiffness precursor ripples
    mu = 0.005  # Linear mass density (kg/m)
    f0 = c0 / (2.0 * L)

    # Geometric nonlinearity: K_nl = E / (2 rho L) for a solid steel string
    K_nl = 1.8e7  # Nonlinear tension coupling coefficient (m/s^2)

    # Bowing parameters
    beta = 0.12  # Bow position x_bow / L (sul tasto to sul ponticello: 0.08 to 0.18)
    v_bow = 0.25  # Bow speed (m/s)
    F_bow = 8.0  # Normal bow force (N): heavy string (Z0 = 1.43 kg/s) needs a large minimum force
    friction = HyperbolicFriction(mu_s=0.8, mu_d=0.3, v0=0.1)

    # 2. Explicit wave term just under the Courant limit (sharp Helmholtz corner);
    #    the 2% margin leaves room for the nonlinear tension rise.
    Nx = int(np.floor(0.98 * L / (c0 * dt)))
    string = StiffString(L, Nx, c0, kappa, sigma0, sigma1, mu, dt, theta=0.0)
    bow = Bow(string, beta * L, friction)
    pickup_idx = int(0.82 * string.N_int)

    # 3. Time-Stepping Loop
    output_signal = np.zeros(Nt)
    stick_state = np.zeros(Nt, dtype=bool)
    bow_velocity = np.zeros(Nt)
    max_courant = 0.0
    for n in range(Nt):
        t = n * dt
        # Smooth bow envelope (ramp up over 50 ms, release near end)
        env = min(1.0, t / 0.05) * min(1.0, max(0.0, (T_sim - t) / 0.1))

        c_sq = stretched_c_sq(string, c0**2, K_nl)
        max_courant = max(max_courant, string.courant(np.sqrt(c_sq)))
        u_next = bow.apply(string.predict(c_sq=c_sq), F_bow * env, v_bow)

        # Record string velocity at pickup (sounds closer to acoustic/magnetic output)
        output_signal[n] = (u_next[pickup_idx] - string.u_prev[pickup_idx]) / (2.0 * dt)
        stick_state[n], bow_velocity[n] = bow.sticking, bow.velocity
        string.advance(u_next)

    # 4. Save & Diagnostics
    save_wav(output_signal, "bowed_nonlinear_string.wav", fs)
    steady = slice(int(0.5 * fs), int(2.2 * fs))
    Z0 = mu * c0
    print(f"Grid: Nx = {Nx}, Courant = {string.courant():.3f} (max {max_courant:.3f}), "
          f"bow at beta = {bow.beta:.3f}")
    print(f"Bow force {F_bow} N vs Schelleng max "
          f"{schelleng_max_force(Z0, v_bow, bow.beta, friction):.2f} N")
    helmholtz_report(stick_state[steady], bow_velocity[steady], fs, f0, bow.beta, v_bow)
    print(f"Measured pitch: {measure_pitch(output_signal[steady], fs, f0):.2f} Hz "
          f"(string fundamental {f0:.2f} Hz)")
    if max_courant > 1.0:
        raise RuntimeError("Courant number exceeded 1: simulation is unstable")
