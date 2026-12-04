"""Full-force Cowell orbit propagator and batch weighted least-squares dynamic arc fit (Bug #2 fix).

Cleanly separated from clarity_anchor.orbit (J2-only RK4) so rounds 1-4 remain bit-for-bit unchanged.

Forces modeled in ECI (J2000):
  - Earth gravity: point-mass + zonal J2, J3, J4 + rotating-Earth tesseral C22, S22
  - Third-body gravity: Moon + Sun via Battin's cancellation-free formulation
  - Solar Radiation Pressure (SRP): cannonball with cylindrical Earth shadow
  - Thermospheric drag: co-rotating atmosphere with arbitrary density field (e.g. NRLMSIS 2.0 TruthField)

Batch dynamic arc fit:
  Estimates [r0(3), v0(3), alpha] over noisy kinematic POD positions r(t_i) across single or multi-orbit
  arcs via damped Gauss-Newton / WLS, replacing noisy 2-point inertial J2 endpoint delta-E.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np
from scipy.integrate import simpson, solve_ivp

from . import atmosphere as atm
from . import orbit

# Earth & gravity constants (EGM2008 unnormalized low-degree harmonics)
MU = orbit.MU
R_E = orbit.R_E
OMEGA_E = orbit.OMEGA_E
J2 = orbit.J2
J3 = -2.532656485e-6
J4 = -1.61962159e-6
C22 = 1.57453604e-6
S22 = -9.03868073e-7

# Third-body gravitational parameters (m^3/s^2)
MU_MOON = 4.902800066e12
MU_SUN = 1.32712440018e20
SIN_SUN_RADIUS = 6.957e8 / orbit.AU  # solar angular half-width (~0.266 deg) for C1 conical penumbra

VALID_METHODS = ("DOP853", "RK45")


def _check_finite_float(name: str, v, *, positive: bool = False, nonneg: bool = False) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not math.isfinite(v):
        raise ValueError(f"{name} must be a finite number, got {v!r}")
    fv = float(v)
    if positive and fv <= 0.0:
        raise ValueError(f"{name} must be > 0, got {v!r}")
    if nonneg and fv < 0.0:
        raise ValueError(f"{name} must be >= 0, got {v!r}")
    return fv


# ============================================================================================
# Low-precision Astronomical Almanac ephemerides (ECI J2000, meters)
# ============================================================================================
def sun_position(t: float, epoch_jd: float = orbit.EPOCH_JD) -> tuple[float, float, float]:
    """Geocentric Sun position in ECI (m) at t seconds past epoch_jd."""
    n = (epoch_jd - 2451545.0) + t / 86400.0
    L = math.radians((280.460 + 0.9856474 * n) % 360.0)
    g = math.radians((357.528 + 0.9856003 * n) % 360.0)
    lam = L + math.radians(1.915) * math.sin(g) + math.radians(0.020) * math.sin(2.0 * g)
    eps = math.radians(23.439 - 4.0e-7 * n)
    r_au = 1.00014 - 0.01671 * math.cos(g) - 0.00014 * math.cos(2.0 * g)
    dist = r_au * orbit.AU
    sl = math.sin(lam)
    return (dist * math.cos(lam), dist * math.cos(eps) * sl, dist * math.sin(eps) * sl)


def moon_position(t: float, epoch_jd: float = orbit.EPOCH_JD) -> tuple[float, float, float]:
    """Geocentric Moon position in ECI (m) at t seconds past epoch_jd (Astronomical Almanac)."""
    T = ((epoch_jd - 2451545.0) + t / 86400.0) / 36525.0
    lam = math.radians(
        218.316 + 481267.881 * T
        + 6.289 * math.sin(math.radians(134.963 + 477198.867 * T))
        - 1.274 * math.sin(math.radians(259.2 - 413335.36 * T))
        + 0.658 * math.sin(math.radians(235.7 + 890534.22 * T))
        + 0.214 * math.sin(math.radians(269.9 + 954397.70 * T))
        - 0.186 * math.sin(math.radians(357.5 + 35999.05 * T))
    )
    beta = math.radians(
        5.128 * math.sin(math.radians(93.272 + 483202.018 * T))
        + 0.281 * math.sin(math.radians(228.2 + 960400.87 * T))
        - 0.278 * math.sin(math.radians(318.3 + 6003.18 * T))
        - 0.173 * math.sin(math.radians(217.6 - 407332.20 * T))
    )
    pi_par = math.radians(
        0.9508
        + 0.0518 * math.cos(math.radians(134.963 + 477198.867 * T))
        + 0.0095 * math.cos(math.radians(259.2 - 413335.36 * T))
        + 0.0078 * math.cos(math.radians(235.7 + 890534.22 * T))
        + 0.0028 * math.cos(math.radians(269.9 + 954397.70 * T))
    )
    dist = R_E / math.sin(pi_par)
    eps = math.radians(23.439291 - 0.0130042 * T)
    cb, sb = math.cos(beta), math.sin(beta)
    ux = cb * math.cos(lam)
    uy = cb * math.sin(lam)
    uz = sb
    ce, se = math.cos(eps), math.sin(eps)
    return (dist * ux, dist * (ce * uy - se * uz), dist * (se * uy + ce * uz))


def _gmst_scalar(t: float, epoch_jd: float = orbit.EPOCH_JD) -> float:
    d = epoch_jd - 2451545.0
    th0 = math.radians((280.46061837 + 360.98564736629 * d) % 360.0)
    return th0 + OMEGA_E * t


# ============================================================================================
# Gravity potential & Jacobi integral
# ============================================================================================
def gravity_potential(
    t,
    r: np.ndarray,
    *,
    j2: float = J2,
    j3: float = J3,
    j4: float = J4,
    c22: float = C22,
    s22: float = S22,
    mu: float = MU,
) -> np.ndarray:
    """Earth gravitational potential U(t, r) (J/kg, a = -grad U) for point mass + J2..J4 + C22/S22."""
    r = np.atleast_2d(np.asarray(r, dtype=float))
    if r.shape[1] != 3 or not np.all(np.isfinite(r)):
        raise ValueError("r must be finite with shape (..., 3)")
    rn2 = np.sum(r * r, axis=1)
    if np.any(rn2 <= 0.0):
        raise ValueError("r must have strictly positive norm")
    rn = np.sqrt(rn2)
    z = r[:, 2]
    s = z / rn
    s2 = s * s
    u = -mu / rn
    re_r = R_E / rn
    if j2 != 0.0:
        u = u + mu / rn * j2 * (re_r ** 2) * 0.5 * (3.0 * s2 - 1.0)
    if j3 != 0.0:
        u = u + mu / rn * j3 * (re_r ** 3) * 0.5 * s * (5.0 * s2 - 3.0)
    if j4 != 0.0:
        u = u + mu / rn * j4 * (re_r ** 4) * 0.125 * (35.0 * s2 * s2 - 30.0 * s2 + 3.0)
    if c22 != 0.0 or s22 != 0.0:
        th = atm.gmst(np.broadcast_to(np.asarray(t, dtype=float), (len(r),)))
        ct, st = np.cos(th), np.sin(th)
        xf = ct * r[:, 0] + st * r[:, 1]
        yf = -st * r[:, 0] + ct * r[:, 1]
        q22 = c22 * (xf * xf - yf * yf) + 2.0 * s22 * xf * yf
        u = u - 3.0 * mu * (R_E ** 2) * q22 / (rn2 * rn2 * rn)
    return u


def jacobi_energy(
    t,
    r: np.ndarray,
    v: np.ndarray,
    *,
    j2: float = J2,
    j3: float = J3,
    j4: float = J4,
    c22: float = C22,
    s22: float = S22,
    mu: float = MU,
    omega_e: float = OMEGA_E,
) -> np.ndarray:
    """Rotating-Earth Jacobi integral J = |v|^2/2 + U(t, r) - omega_E * (x*vy - y*vx)."""
    r = np.atleast_2d(np.asarray(r, dtype=float))
    v = np.atleast_2d(np.asarray(v, dtype=float))
    u = gravity_potential(t, r, j2=j2, j3=j3, j4=j4, c22=c22, s22=s22, mu=mu)
    ke = 0.5 * np.sum(v * v, axis=1)
    lz = r[:, 0] * v[:, 1] - r[:, 1] * v[:, 0]
    return ke + u - omega_e * lz


# ============================================================================================
# Optional Higher-Degree Spherical Harmonic Earth Gravity (Cunningham recurrence, EGM96/EGM2008)
# ============================================================================================
class SphericalHarmonicGravity:
    """Arbitrary degree/order Earth gravity model using unnormalized Cunningham Cartesian recurrence.

    Supports loading standard ICGEM `.gfc` files (e.g. NASA/NIMA EGM96s) up to degree <= 40 with zero
    polar singularity and vectorized batch evaluation over (K,) trajectories simultaneously.
    """

    def __init__(self, mu: float, r_ref: float, C: np.ndarray, S: np.ndarray):
        self.mu = _check_finite_float("mu", mu, positive=True)
        self.r_ref = _check_finite_float("r_ref", r_ref, positive=True)
        C = np.asarray(C, dtype=float)
        S = np.asarray(S, dtype=float)
        if C.ndim != 2 or C.shape != S.shape or C.shape[0] != C.shape[1] or C.shape[0] < 2:
            raise ValueError("C and S must be square 2-D arrays of equal shape (>= 2x2)")
        if not (np.all(np.isfinite(C)) and np.all(np.isfinite(S))):
            raise ValueError("C and S must be finite")
        self.nmax = C.shape[0] - 1
        if self.nmax > 40:
            raise ValueError(f"Unnormalized Cunningham recurrence supports nmax <= 40, got {self.nmax}")
        self.C = C.copy()
        self.S = S.copy()
        # Precompute index masks and recurrence weights for fast vectorized evaluation
        n_idx, m_idx = np.tril_indices(self.nmax + 1)
        m0 = m_idx == 0
        m1 = ~m0
        self._n0 = n_idx[m0]
        self._c0 = self.C[self._n0, 0]
        self._n1 = n_idx[m1]
        self._m1 = m_idx[m1]
        self._c1 = self.C[self._n1, self._m1]
        self._s1 = self.S[self._n1, self._m1]
        self._f1 = ((self._n1 - self._m1 + 2) * (self._n1 - self._m1 + 1)).astype(float)
        self._z1 = (self._n1 - self._m1 + 1).astype(float)

    @classmethod
    def from_gfc(cls, path, max_degree: int = 24) -> "SphericalHarmonicGravity":
        """Load fully-normalized ICGEM `.gfc` gravity file and unnormalize to degree `max_degree`."""
        from pathlib import Path

        if isinstance(max_degree, bool) or not isinstance(max_degree, (int, np.integer)) or not (2 <= int(max_degree) <= 40):
            raise ValueError(f"max_degree must be an integer in [2, 40], got {max_degree!r}")
        nmax = int(max_degree)
        C = np.zeros((nmax + 1, nmax + 1), dtype=float)
        S = np.zeros((nmax + 1, nmax + 1), dtype=float)
        C[0, 0] = 1.0
        mu, r_ref = MU, R_E
        for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if not parts:
                continue
            head = parts[0]
            if head == "earth_gravity_constant":
                mu = float(parts[1].replace("D", "E"))
            elif head == "radius":
                r_ref = float(parts[1].replace("D", "E"))
            elif head == "gfc":
                n, m = int(parts[1]), int(parts[2])
                if n <= nmax and m <= n:
                    cnm = float(parts[3].replace("D", "E"))
                    snm = float(parts[4].replace("D", "E"))
                    k = 1.0 if m == 0 else 2.0
                    fac = math.exp(0.5 * (math.log(k * (2 * n + 1)) + math.lgamma(n - m + 1) - math.lgamma(n + m + 1)))
                    C[n, m] = cnm * fac
                    S[n, m] = snm * fac
        return cls(mu, r_ref, C, S)

    def accel_ecef_batch(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """ECEF gravitational acceleration (ax, ay, az) for vectorized (K,) positions."""
        nmax = self.nmax
        re = self.r_ref
        k_cols = x.shape[0]
        r2 = x * x + y * y + z * z
        r = np.sqrt(r2)
        xi = re * x / r2
        eta = re * y / r2
        zeta = re * z / r2
        rho = (re * re) / r2

        V = np.zeros((nmax + 2, nmax + 2, k_cols), dtype=float)
        W = np.zeros((nmax + 2, nmax + 2, k_cols), dtype=float)
        V[0, 0] = re / r
        for m in range(1, nmax + 2):
            f = 2 * m - 1
            V[m, m] = f * (xi * V[m - 1, m - 1] - eta * W[m - 1, m - 1])
            W[m, m] = f * (xi * W[m - 1, m - 1] + eta * V[m - 1, m - 1])
        for m in range(0, nmax + 2):
            for n in range(m + 1, nmax + 2):
                inv_nm = 1.0 / (n - m)
                c1 = (2 * n - 1) * inv_nm
                if n >= m + 2:
                    c2 = (n + m - 1) * inv_nm
                    V[n, m] = c1 * zeta * V[n - 1, m] - c2 * rho * V[n - 2, m]
                    W[n, m] = c1 * zeta * W[n - 1, m] - c2 * rho * W[n - 2, m]
                else:
                    V[n, m] = c1 * zeta * V[n - 1, m]
                    W[n, m] = c1 * zeta * W[n - 1, m]

        # Vectorized zonal (m = 0) and tesseral/sectorial (m >= 1) sums
        n0 = self._n0
        ax = -np.sum(self._c0[:, None] * V[n0 + 1, 1], axis=0)
        ay = -np.sum(self._c0[:, None] * W[n0 + 1, 1], axis=0)
        az = -np.sum(((n0 + 1) * self._c0)[:, None] * V[n0 + 1, 0], axis=0)

        n1, m1 = self._n1, self._m1
        c1, s1 = self._c1[:, None], self._s1[:, None]
        f1 = self._f1[:, None]
        vp = V[n1 + 1, m1 + 1]
        wp = W[n1 + 1, m1 + 1]
        vm = V[n1 + 1, m1 - 1]
        wm = W[n1 + 1, m1 - 1]
        v0 = V[n1 + 1, m1]
        w0 = W[n1 + 1, m1]

        ax = ax + 0.5 * np.sum((-c1 * vp - s1 * wp) + f1 * (c1 * vm + s1 * wm), axis=0)
        ay = ay + 0.5 * np.sum((-c1 * wp + s1 * vp) + f1 * (-c1 * wm + s1 * vm), axis=0)
        az = az + np.sum(self._z1[:, None] * (-c1 * v0 - s1 * w0), axis=0)

        scale = self.mu / (re * re)
        return scale * ax, scale * ay, scale * az


# ============================================================================================
# Full-Force Model (supports scalar state (6,) and vectorized batch (6, K))
# ============================================================================================
@dataclass
class FullForceModel:
    mu: float = MU
    j2: float = J2
    j3: float = J3
    j4: float = J4
    c22: float = C22
    s22: float = S22
    third_body_moon: bool = True
    third_body_sun: bool = True
    srp: bool = True
    cr: float = orbit.C_R
    area: float = orbit.AREA
    mass: float = orbit.MASS
    B: float = 0.0  # C_D * A / m (m^2/kg); 0 disables drag
    omega_atm: float = OMEGA_E
    density: Callable[[float, float, float, float], float] | None = None
    density_scale: float = 1.0
    epoch_jd: float = orbit.EPOCH_JD
    gravity_model: SphericalHarmonicGravity | None = None

    def __post_init__(self):
        self.mu = _check_finite_float("mu", self.mu, positive=True)
        self.j2 = _check_finite_float("j2", self.j2)
        self.j3 = _check_finite_float("j3", self.j3)
        self.j4 = _check_finite_float("j4", self.j4)
        self.c22 = _check_finite_float("c22", self.c22)
        self.s22 = _check_finite_float("s22", self.s22)
        self.cr = _check_finite_float("cr", self.cr, nonneg=True)
        self.area = _check_finite_float("area", self.area, nonneg=True)
        self.mass = _check_finite_float("mass", self.mass, positive=True)
        self.B = _check_finite_float("B", self.B, nonneg=True)
        self.omega_atm = _check_finite_float("omega_atm", self.omega_atm)
        self.density_scale = _check_finite_float("density_scale", self.density_scale)
        self.epoch_jd = _check_finite_float("epoch_jd", self.epoch_jd, positive=True)

    def _third_body_batch(self, x, y, z, rb: tuple[float, float, float], mu_b: float):
        """Battin's cancellation-free third-body acceleration for vectorized (K,) positions."""
        rbx, rby, rbz = rb
        rb2 = rbx * rbx + rby * rby + rbz * rbz
        dx = x - rbx
        dy = y - rby
        dz = z - rbz
        d2 = dx * dx + dy * dy + dz * dz
        d3 = d2 * np.sqrt(d2)
        # q = r . (r - 2*rb) / |rb|^2
        q = (x * (x - 2.0 * rbx) + y * (y - 2.0 * rby) + z * (z - 2.0 * rbz)) / rb2
        fq = q * (3.0 + 3.0 * q + q * q) / (1.0 + (1.0 + q) ** 1.5)
        k = -mu_b / d3
        return k * (x + fq * rbx), k * (y + fq * rby), k * (z + fq * rbz)

    def accel_batch(
        self,
        t: float,
        states: np.ndarray,
        alpha_vec: np.ndarray | None = None,
        cr_vec: np.ndarray | None = None,
    ) -> np.ndarray:
        """Vectorized acceleration for states of shape (6, K). Returns (3, K)."""
        x, y, z = states[0], states[1], states[2]
        vx, vy, vz = states[3], states[4], states[5]
        r2 = x * x + y * y + z * z
        r = np.sqrt(r2)
        inv_r2 = 1.0 / r2
        mr3 = self.mu / (r2 * r)
        re2 = R_E * R_E

        if self.gravity_model is not None:
            th = _gmst_scalar(t, self.epoch_jd)
            ct, st = math.cos(th), math.sin(th)
            xf = ct * x + st * y
            yf = -st * x + ct * y
            axf, ayf, azf = self.gravity_model.accel_ecef_batch(xf, yf, z)
            ax = ct * axf - st * ayf
            ay = st * axf + ct * ayf
            az = azf
        else:
            # Point mass
            ax = -mr3 * x
            ay = -mr3 * y
            az = -mr3 * z

            s = z / r
            s2 = s * s

            # J2
            if self.j2 != 0.0:
                f2 = 1.5 * self.j2 * re2 * inv_r2
                cxy = f2 * (1.0 - 5.0 * s2)
                cz = f2 * (3.0 - 5.0 * s2)
                ax = ax - mr3 * x * cxy
                ay = ay - mr3 * y * cxy
                az = az - mr3 * z * cz

            # J3
            if self.j3 != 0.0:
                re3 = re2 * R_E
                k3 = 0.5 * self.mu * self.j3 * re3 / (r2 * r2 * r)
                k3xy = 5.0 * k3 * s * (7.0 * s2 - 3.0) / r
                ax = ax + k3xy * x
                ay = ay + k3xy * y
                az = az + k3 * (35.0 * s2 * s2 - 30.0 * s2 + 3.0)

            # J4
            if self.j4 != 0.0:
                re4 = re2 * re2
                k4 = 0.625 * self.mu * self.j4 * re4 / (r2 * r2 * r2 * r)
                k4xy = 3.0 * k4 * (21.0 * s2 * s2 - 14.0 * s2 + 1.0)
                k4z = k4 * (63.0 * s2 * s2 - 70.0 * s2 + 15.0)
                ax = ax + k4xy * x
                ay = ay + k4xy * y
                az = az + k4z * z

            # Rotating-Earth C22, S22
            if self.c22 != 0.0 or self.s22 != 0.0:
                th = _gmst_scalar(t, self.epoch_jd)
                ct, st = math.cos(th), math.sin(th)
                xf = ct * x + st * y
                yf = -st * x + ct * y
                zf = z
                q22 = self.c22 * (xf * xf - yf * yf) + 2.0 * self.s22 * xf * yf
                k22 = 3.0 * self.mu * re2 / (r2 * r2 * r)
                five_q_r2 = 5.0 * q22 * inv_r2
                axf = k22 * (2.0 * self.c22 * xf + 2.0 * self.s22 * yf - five_q_r2 * xf)
                ayf = k22 * (-2.0 * self.c22 * yf + 2.0 * self.s22 * xf - five_q_r2 * yf)
                azf = k22 * (-five_q_r2 * zf)
                ax = ax + (ct * axf - st * ayf)
                ay = ay + (st * axf + ct * ayf)
                az = az + azf

        # Third-body Moon
        if self.third_body_moon:
            amx, amy, amz = self._third_body_batch(x, y, z, moon_position(t, self.epoch_jd), MU_MOON)
            ax = ax + amx
            ay = ay + amy
            az = az + amz

        # Third-body Sun & SRP (share solar position)
        rsun = sun_position(t, self.epoch_jd) if (self.third_body_sun or self.srp) else None
        if self.third_body_sun and rsun is not None:
            asx, asy, asz = self._third_body_batch(x, y, z, rsun, MU_SUN)
            ax = ax + asx
            ay = ay + asy
            az = az + asz

        if self.srp and rsun is not None and self.cr > 0.0 and self.area > 0.0:
            rs_mag = math.sqrt(rsun[0] * rsun[0] + rsun[1] * rsun[1] + rsun[2] * rsun[2])
            sx, sy, sz = rsun[0] / rs_mag, rsun[1] / rs_mag, rsun[2] / rs_mag
            proj = x * sx + y * sy + z * sz
            perp = np.sqrt(np.maximum(r2 - proj * proj, 0.0))
            # Physical C1 conical penumbra transition across the solar angular disk (avoids hard-step ODE kinks)
            w_pen = np.maximum(-proj * SIN_SUN_RADIUS, 1.0)
            u_pen = np.clip((perp - (R_E - w_pen)) / (2.0 * w_pen), 0.0, 1.0)
            nu_pen = u_pen * u_pen * (3.0 - 2.0 * u_pen)
            nu = np.where(proj < 0.0, nu_pen, 1.0)
            cr_eff = self.cr if cr_vec is None else (self.cr * cr_vec)
            ksrp = orbit.P_SUN * cr_eff * self.area / self.mass
            srp_m = -ksrp * nu
            ax = ax + srp_m * sx
            ay = ay + srp_m * sy
            az = az + srp_m * sz

        # Thermospheric drag
        if self.B > 0.0 and self.density is not None:
            dens = self.density
            k_cols = x.shape[0]
            rho = np.array([dens(t, float(x[j]), float(y[j]), float(z[j])) for j in range(k_cols)], dtype=float)
            scale = self.density_scale if alpha_vec is None else alpha_vec
            vrx = vx + self.omega_atm * y
            vry = vy - self.omega_atm * x
            vrz = vz
            vr = np.sqrt(vrx * vrx + vry * vry + vrz * vrz)
            kd = -0.5 * self.B * scale * rho * vr
            ax = ax + kd * vrx
            ay = ay + kd * vry
            az = az + kd * vrz

        return np.vstack((ax, ay, az))

    def accel(self, t: float, state: np.ndarray) -> np.ndarray:
        """Acceleration (3,) for a single 6-element ECI state [x, y, z, vx, vy, vz]."""
        st = np.asarray(state, dtype=float)
        if st.shape != (6,) or not np.all(np.isfinite(st)):
            raise ValueError("state must be a finite 6-element vector")
        return self.accel_batch(float(t), st[:, None])[:, 0]


# ============================================================================================
# Propagator (Cowell DOP853 / RK45)
# ============================================================================================
def _validate_state_and_times(state0, t_eval):
    s0 = np.asarray(state0, dtype=float)
    if s0.shape != (6,) or not np.all(np.isfinite(s0)):
        raise ValueError("state0 must be a finite 6-element ECI state vector [r(3), v(3)]")
    if float(np.linalg.norm(s0[:3])) <= R_E:
        raise ValueError("initial position |r0| must lie above Earth radius R_E")
    te = np.asarray(t_eval, dtype=float)
    if te.ndim != 1 or len(te) < 2 or not np.all(np.isfinite(te)) or np.any(np.diff(te) <= 0.0):
        raise ValueError("t_eval must be a finite, strictly increasing 1-D array with at least 2 points")
    return s0, te


def propagate(
    state0,
    t_eval,
    fm: FullForceModel,
    *,
    method: str = "DOP853",
    rtol: float = 1e-11,
    atol: float = 1e-11,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate a single ECI state over t_eval using scipy.integrate.solve_ivp (DOP853 or RK45)."""
    if method not in VALID_METHODS:
        raise ValueError(f"method must be one of {VALID_METHODS}, got {method!r}")
    s0, te = _validate_state_and_times(state0, t_eval)
    rtol = _check_finite_float("rtol", rtol, positive=True)
    atol = _check_finite_float("atol", atol, positive=True)

    def rhs(t, y):
        a = fm.accel_batch(t, y[:, None])[:, 0]
        return np.array([y[3], y[4], y[5], a[0], a[1], a[2]], dtype=float)

    max_step = 30.0 if fm.srp else np.inf
    sol = solve_ivp(rhs, (float(te[0]), float(te[-1])), s0, method=method, t_eval=te,
                    rtol=rtol, atol=atol, max_step=max_step)
    if not sol.success:
        raise RuntimeError(f"Orbit propagation failed: {sol.message}")
    return te.copy(), sol.y.T.copy()


def _propagate_bundle(
    states0_6xK: np.ndarray,
    alpha_vec: np.ndarray,
    t_eval: np.ndarray,
    fm: FullForceModel,
    *,
    cr_vec: np.ndarray | None = None,
    method: str = "DOP853",
    rtol: float = 1e-10,
    atol: float = 1e-10,
) -> np.ndarray:
    """Simultaneously propagate K trajectories (nominal + 7 or 8 finite-difference columns) in one solve_ivp call.

    Returns array of shape (len(t_eval), 6, K).
    """
    k_cols = states0_6xK.shape[1]
    y0 = states0_6xK.reshape(-1)

    def rhs(t, y):
        mat = y.reshape(6, k_cols)
        acc = fm.accel_batch(t, mat, alpha_vec=alpha_vec, cr_vec=cr_vec)
        out = np.empty_like(mat)
        out[:3] = mat[3:]
        out[3:] = acc
        return out.reshape(-1)

    max_step = 30.0 if fm.srp else np.inf
    sol = solve_ivp(rhs, (float(t_eval[0]), float(t_eval[-1])), y0, method=method, t_eval=t_eval,
                    rtol=rtol, atol=atol, max_step=max_step)
    if not sol.success:
        raise RuntimeError(f"Bundle propagation failed: {sol.message}")
    return sol.y.reshape(6, k_cols, len(t_eval)).transpose(2, 0, 1)


# ============================================================================================
# Batch Weighted Least-Squares Dynamic Arc Fit
# ============================================================================================
@dataclass
class ArcFitResult:
    alpha_hat: float
    sigma_alpha: float
    rho_arc_hat: float
    sigma_rho_arc: float
    state0_hat: np.ndarray
    rms_pos_m: float
    chi2_red: float
    n_iter: int
    converged: bool
    cov: np.ndarray
    cr_scale_hat: float = 1.0
    sigma_cr_scale: float = 0.0


def _initial_state_from_positions(t_obs: np.ndarray, r_obs: np.ndarray, v_obs=None) -> np.ndarray:
    """Estimate initial ECI [r0, v0] at t_obs[0] via local polynomial fit to kinematic POD positions."""
    if v_obs is not None:
        return np.concatenate([r_obs[0], v_obs[0]])
    k = min(7, len(t_obs))
    dt = t_obs[:k] - t_obs[0]
    deg = min(3, k - 1)
    r0 = np.empty(3)
    v0 = np.empty(3)
    for axis in range(3):
        coef = np.polyfit(dt, r_obs[:k, axis], deg)
        r0[axis] = coef[-1]
        v0[axis] = coef[-2]
    return np.concatenate([r0, v0])


def fit_arc(
    t_obs,
    r_obs,
    fm_est: FullForceModel,
    *,
    sigma_r: float = 0.05,
    v_obs=None,
    sigma_v: float | None = None,
    state0_init=None,
    alpha_init: float = 1.0,
    fit_cr: bool = False,
    cr_scale_init: float = 1.0,
    method: str = "DOP853",
    rtol: float = 1e-11,
    atol: float = 1e-11,
    max_iter: int = 10,
    tol: float = 1e-5,
) -> ArcFitResult:
    """Batch WLS dynamic arc fit estimating [r0(3), v0(3), alpha] (or + [cr_scale] when fit_cr=True)
    over kinematic POD positions.

    fm_est must have drag enabled (B > 0 and density callable). alpha scales fm_est.density linearly:
        rho_model(t, r) = alpha * fm_est.density(t, x, y, z).
    When fit_cr=True (recommended at 500-600 km Solar Min where SRP >= drag), also co-estimates
    cr_scale multiplying fm_est.cr to remove SRP model-error bias cleanly.

    DbC (daemon zone): fail fast on non-finite, shape mismatch, sigma_r <= 0, drag disabled, or < 4 epochs.
    """
    if method not in VALID_METHODS:
        raise ValueError(f"method must be one of {VALID_METHODS}, got {method!r}")
    sigma_r = _check_finite_float("sigma_r", sigma_r, positive=True)
    alpha_init = _check_finite_float("alpha_init", alpha_init)
    cr_scale_init = _check_finite_float("cr_scale_init", cr_scale_init)
    rtol = _check_finite_float("rtol", rtol, positive=True)
    atol = _check_finite_float("atol", atol, positive=True)
    if fm_est.B <= 0.0 or fm_est.density is None:
        raise ValueError("fm_est must have drag enabled (B > 0 and density callable) to estimate density scale")
    if fit_cr and (not fm_est.srp or fm_est.cr <= 0.0 or fm_est.area <= 0.0):
        raise ValueError("fit_cr=True requires SRP enabled with cr > 0 and area > 0")

    t_obs = np.asarray(t_obs, dtype=float)
    r_obs = np.asarray(r_obs, dtype=float)
    if t_obs.ndim != 1 or len(t_obs) < 4 or not np.all(np.isfinite(t_obs)) or np.any(np.diff(t_obs) <= 0.0):
        raise ValueError("t_obs must be a finite, strictly increasing 1-D array with at least 4 epochs")
    if r_obs.ndim != 2 or r_obs.shape != (len(t_obs), 3) or not np.all(np.isfinite(r_obs)):
        raise ValueError("r_obs must be finite with shape (len(t_obs), 3)")
    if np.any(np.linalg.norm(r_obs, axis=1) <= R_E):
        raise ValueError("r_obs positions must lie above Earth radius R_E")

    use_vel = v_obs is not None and sigma_v is not None
    if v_obs is not None:
        v_obs = np.asarray(v_obs, dtype=float)
        if v_obs.shape != (len(t_obs), 3) or not np.all(np.isfinite(v_obs)):
            raise ValueError("v_obs must be finite with shape (len(t_obs), 3)")
    if sigma_v is not None:
        sigma_v = _check_finite_float("sigma_v", sigma_v, positive=True)

    if state0_init is not None:
        s_cur = np.asarray(state0_init, dtype=float).copy()
        if s_cur.shape != (6,) or not np.all(np.isfinite(s_cur)):
            raise ValueError("state0_init must be a finite 6-element vector")
    else:
        s_cur = _initial_state_from_positions(t_obs, r_obs, v_obs=v_obs)

    alpha_cur = float(alpha_init)
    cr_cur = float(cr_scale_init)
    n_par = 8 if fit_cr else 7

    # Perturbation steps chosen large enough to sit >> integrator tolerance yet well within linear regime
    sr_step = 10.0     # 10 m
    sv_step = 1.0e-2   # 1 cm/s
    sa_scale = max(abs(alpha_cur), 1.0)
    scr_scale = max(abs(cr_cur), 1.0)

    def _eval_resid_and_jac(s_vec: np.ndarray, a_val: float, cr_val: float):
        da = max(0.05 * abs(a_val), 0.05 * sa_scale)
        dcr = max(0.05 * abs(cr_val), 0.05 * scr_scale)
        steps = np.array(
            [sr_step, sr_step, sr_step, sv_step, sv_step, sv_step, da] + ([dcr] if fit_cr else []),
            dtype=float,
        )
        k_cols = n_par + 1
        states0 = np.repeat(s_vec[:, None], k_cols, axis=1)
        for j in range(6):
            states0[j, j + 1] += steps[j]
        a_vec = np.full(k_cols, a_val, dtype=float)
        a_vec[7] += da
        cr_vec = None
        if fit_cr:
            cr_vec = np.full(k_cols, cr_val, dtype=float)
            cr_vec[8] += dcr

        traj = _propagate_bundle(
            states0, a_vec, t_obs, fm_est, cr_vec=cr_vec, method=method, rtol=rtol, atol=atol
        )
        nom = traj[:, :, 0]
        res_r = (r_obs - nom[:, :3]).reshape(-1) / sigma_r

        col_scales = np.array(
            [1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3, sa_scale] + ([scr_scale] if fit_cr else []),
            dtype=float,
        )
        jac_r = np.empty((3 * len(t_obs), n_par), dtype=float)
        for j in range(n_par):
            jac_r[:, j] = ((traj[:, :3, j + 1] - nom[:, :3]).reshape(-1) / steps[j]) * (col_scales[j] / sigma_r)

        if use_vel:
            res_v = (v_obs - nom[:, 3:]).reshape(-1) / sigma_v
            jac_v = np.empty((3 * len(t_obs), n_par), dtype=float)
            for j in range(n_par):
                jac_v[:, j] = ((traj[:, 3:, j + 1] - nom[:, 3:]).reshape(-1) / steps[j]) * (col_scales[j] / sigma_v)
            return nom, np.concatenate([res_r, res_v]), np.vstack([jac_r, jac_v]), col_scales
        return nom, res_r, jac_r, col_scales

    converged = False
    n_iter = 0
    nom, res, jac, col_scales = _eval_resid_and_jac(s_cur, alpha_cur, cr_cur)
    cost = float(np.dot(res, res))

    for it in range(1, max_iter + 1):
        n_iter = it
        du, _, _, _ = np.linalg.lstsq(jac, res, rcond=None)
        dx = du * col_scales

        raw_step_norm = max(
            float(np.linalg.norm(dx[:3])) / 1.0,
            float(np.linalg.norm(dx[3:6])) / 1e-3,
            abs(dx[6]) / max(abs(alpha_cur), 1e-6),
            (abs(dx[7]) / max(abs(cr_cur), 1e-6)) if fit_cr else 0.0,
        )
        if raw_step_norm < tol:
            converged = True
            break

        # Backtracking line search using consistent bundle residual at candidate
        lam = 1.0
        accepted = False
        prev_cost = cost
        while lam >= 1.0 / 64.0:
            s_try = s_cur + lam * dx[:6]
            a_try = alpha_cur + lam * dx[6]
            cr_try = cr_cur + (lam * dx[7] if fit_cr else 0.0)
            nom_try, res_try, jac_try, cs_try = _eval_resid_and_jac(s_try, a_try, cr_try)
            cost_try = float(np.dot(res_try, res_try))
            if cost_try <= prev_cost * (1.0 + 1e-9) + 1e-12:
                s_cur = s_try
                alpha_cur = a_try
                cr_cur = cr_try
                nom, res, jac, col_scales = nom_try, res_try, jac_try, cs_try
                cost = cost_try
                accepted = True
                break
            lam *= 0.5

        if not accepted:
            # Already at the numerical minimum (step is below 1e-3 normalized scale after prior descent)
            if it > 1 and raw_step_norm < 1e-3:
                converged = True
            break

        step_norm = lam * raw_step_norm
        rel_cost_drop = abs(prev_cost - cost) / max(prev_cost, 1e-12)
        if step_norm < tol or (it > 1 and rel_cost_drop < 1e-8 and step_norm < 1e-3):
            converged = True
            break

    # Formal covariance P = S (J^T J)^{-1} S via SVD
    _, svals, vt = np.linalg.svd(jac, full_matrices=False)
    inv_s2 = np.where(svals > 1e-12 * svals[0], 1.0 / (svals * svals), 0.0)
    cov_u = (vt.T * inv_s2) @ vt
    cov = (col_scales[:, None] * cov_u) * col_scales[None, :]
    sigma_alpha = float(math.sqrt(max(cov[6, 6], 0.0)))
    sigma_cr = float(math.sqrt(max(cov[7, 7], 0.0))) if fit_cr else 0.0

    pos_err = r_obs - nom[:, :3]
    rms_pos_m = float(np.sqrt(np.mean(pos_err * pos_err)))
    dof = max(len(res) - n_par, 1)
    chi2_red = float(cost / dof)

    # Compute drag-kernel-weighted arc-mean nominal density along fitted trajectory
    r_fit, v_fit = nom[:, :3], nom[:, 3:]
    vrel = v_fit - np.cross(np.array([0.0, 0.0, fm_est.omega_atm]), r_fit)
    w = np.linalg.norm(vrel, axis=1) * np.sum(vrel * v_fit, axis=1)
    rho_nom = np.array(
        [fm_est.density(float(t_obs[i]), float(r_fit[i, 0]), float(r_fit[i, 1]), float(r_fit[i, 2]))
         for i in range(len(t_obs))],
        dtype=float,
    )
    rho_nom_mean = float(simpson(rho_nom * w, x=t_obs) / simpson(w, x=t_obs))
    rho_arc_hat = float(alpha_cur * rho_nom_mean)
    sigma_rho_arc = float(sigma_alpha * rho_nom_mean)

    return ArcFitResult(
        alpha_hat=float(alpha_cur),
        sigma_alpha=sigma_alpha,
        rho_arc_hat=rho_arc_hat,
        sigma_rho_arc=sigma_rho_arc,
        state0_hat=s_cur,
        rms_pos_m=rms_pos_m,
        chi2_red=chi2_red,
        n_iter=n_iter,
        converged=converged,
        cov=cov,
        cr_scale_hat=float(cr_cur),
        sigma_cr_scale=sigma_cr,
    )


# ============================================================================================
# Head-to-head benchmark: Legacy J2 endpoint dE vs Full-Force Batch Dynamic Arc Fit
# ============================================================================================
def benchmark_endpoint_vs_batch(
    h_km: float,
    *,
    storm_mult: float = 1.0,
    n_orb: int = 1,
    n_arcs: int = 6,
    sigma_r: float = 0.05,
    sigma_v: float = 0.05e-3,
    srp_err: float = 0.10,
    f107: float = 150.0,
    seed: int = 42,
    use_gauge_shape: bool = True,
) -> dict:
    """Head-to-head comparison of legacy J2 endpoint dE vs full-force batch dynamic arc fit.

    Propagates full-force truth (J2+J3+J4+C22/S22 + Moon + Sun + true SRP + NRLMSIS 2.0 drag,
    with optional storm_mult x density step) over n_arcs contiguous arcs of n_orb orbits each,
    plus a matched J2-only truth to separate POD-noise error from unmodeled-gravity error.

    When use_gauge_shape=True, the estimator fits alpha multiplying the true temporal density profile
    (modeling an orbit-anchored gauge with unknown constant gain K = 1/alpha); when False, it fits
    an arc-constant mean density.
    """
    from . import anchor

    h_m = float(h_km) * 1e3
    T_orb = orbit.kepler_period(h_m)
    arc_len = round(n_orb * T_orb / 10.0) * 10.0  # exact multiple of 10 s POD cadence
    t_total = n_arcs * arc_len
    t_pod = np.arange(0.0, t_total + 0.5, 10.0)
    B = orbit.b_true(h_m)
    s0 = orbit.circular_state(h_m, inc_deg=87.0)

    # Build tabulated NRLMSIS 2.0 field along a reference full-force drag-free orbit
    fm_ref = FullForceModel(B=0.0, srp=True)
    _, s_ref = propagate(s0, t_pod, fm_ref, rtol=1e-10, atol=1e-10)
    field = atm.TruthField.from_reference(t_pod, s_ref[:, :3], T_orb=T_orb, seed=1, f107=f107)

    # Optional mid-run storm envelope (smooth 5x step peaking in the middle of arc n_arcs//2)
    t_storm = (n_arcs // 2 + 0.5) * arc_len
    storm_w = 0.4 * arc_len

    def true_density(t, x, y, z):
        base = field.density_scalar(t, x, y, z)
        if storm_mult == 1.0:
            return base
        bump = 1.0 + (storm_mult - 1.0) * math.exp(-(((t - t_storm) / storm_w) ** 2))
        return base * bump

    # 1. Propagate FULL-FORCE truth
    fm_true = FullForceModel(B=B, density=true_density, srp=True, cr=orbit.C_R)
    _, s_full = propagate(s0, t_pod, fm_true, rtol=1e-11, atol=1e-11)

    # 2. Propagate J2-only truth (same atmosphere & SRP) to isolate pure POD velocity noise
    fm_j2 = FullForceModel(
        j3=0.0, j4=0.0, c22=0.0, s22=0.0,
        third_body_moon=False, third_body_sun=False,
        B=B, density=true_density, srp=True, cr=orbit.C_R,
    )
    _, s_j2 = propagate(s0, t_pod, fm_j2, rtol=1e-11, atol=1e-11)

    rng = np.random.default_rng(seed)
    dr_noise = rng.normal(0.0, sigma_r, size=s_full[:, :3].shape)
    dv_noise = rng.normal(0.0, sigma_v, size=s_full[:, 3:].shape)

    r_full_obs = s_full[:, :3] + dr_noise
    v_full_obs = s_full[:, 3:] + dv_noise
    r_j2_obs = s_j2[:, :3] + dr_noise
    v_j2_obs = s_j2[:, 3:] + dv_noise

    # 1 Hz truth density along full-force and J2 trajectories for anchor.compute
    t1 = np.arange(0.0, t_total + 0.5, 1.0)
    r1_full, v1_full = orbit.hermite(t_pod, s_full[:, :3], s_full[:, 3:], t1)
    r1_j2, _ = orbit.hermite(t_pod, s_j2[:, :3], s_j2[:, 3:], t1)
    rho1_full = np.array([true_density(float(t1[i]), float(r1_full[i, 0]), float(r1_full[i, 1]), float(r1_full[i, 2]))
                          for i in range(len(t1))], dtype=float)
    rho1_j2 = np.array([true_density(float(t1[i]), float(r1_j2[i, 0]), float(r1_j2[i, 1]), float(r1_j2[i, 2]))
                        for i in range(len(t1))], dtype=float)

    cr_est = orbit.C_R * (1.0 + srp_err)

    # Legacy J2 endpoint dE on FULL-FORCE truth (exposes Bug #2: C22 + J3/J4 + Moon/Sun tides + POD vel noise)
    a_leg_full = anchor.compute(t1, rho1_full, t_pod, r_full_obs, v_full_obs, arc_len, B, cr_est)
    err_leg_full = a_leg_full["z_inv"] - 1.0

    # Legacy J2 endpoint dE on J2-only truth (exposes POD velocity noise + 10% SRP error only)
    a_leg_j2 = anchor.compute(t1, rho1_j2, t_pod, r_j2_obs, v_j2_obs, arc_len, B, cr_est)
    err_leg_j2 = a_leg_j2["z_inv"] - 1.0

    # Full-force batch dynamic arc fit on FULL-FORCE truth (position-only kinematic POD + 10% SRP error)
    step_arc = int(round(arc_len / 10.0))
    batch_errs = []
    batch_formal_sig = []
    batch_rms_m = []
    rho_arc_trues = []
    for k in range(n_arcs):
        i0 = k * step_arc
        i1 = (k + 1) * step_arc
        tk = t_pod[i0 : i1 + 1]
        rk = r_full_obs[i0 : i1 + 1]
        # True drag-kernel-weighted arc-mean density
        rt_k, vt_k = s_full[i0 : i1 + 1, :3], s_full[i0 : i1 + 1, 3:]
        wk = anchor.kernel(rt_k, vt_k)
        rhok = np.array([true_density(float(tk[j]), float(rt_k[j, 0]), float(rt_k[j, 1]), float(rt_k[j, 2]))
                         for j in range(len(tk))], dtype=float)
        rho_true_mean = float(simpson(rhok * wk, x=tk) / simpson(wk, x=tk))
        rho_arc_trues.append(rho_true_mean)

        if use_gauge_shape:
            # Gauge measures true profile shape (up to unknown scalar K); fit alpha = 1/K (truth alpha = 1.0)
            fm_est = FullForceModel(B=B, density=true_density, srp=True, cr=cr_est)
            res = fit_arc(tk, rk, fm_est, sigma_r=sigma_r, alpha_init=1.15)
            batch_errs.append(res.alpha_hat - 1.0)
            batch_formal_sig.append(res.sigma_alpha)
        else:
            # Pure POD arc-mean constant density fit (no gauge shape)
            rho0_guess = rho_true_mean
            fm_est = FullForceModel(B=B, density=lambda t, x, y, z, r0=rho0_guess: r0, srp=True, cr=cr_est)
            res = fit_arc(tk, rk, fm_est, sigma_r=sigma_r, alpha_init=1.15)
            batch_errs.append(res.rho_arc_hat / rho_true_mean - 1.0)
            batch_formal_sig.append(res.sigma_rho_arc / rho_true_mean)
        batch_rms_m.append(res.rms_pos_m)

    batch_errs = np.array(batch_errs, dtype=float)
    batch_formal_sig = np.array(batch_formal_sig, dtype=float)

    def _stats(e):
        return {
            "acc_abs_mean": float(abs(np.mean(e))),
            "mean": float(np.mean(e)),
            "prec_std": float(np.std(e, ddof=1)) if len(e) > 1 else 0.0,
            "rms": float(np.sqrt(np.mean(e * e))),
            "max_abs": float(np.max(np.abs(e))),
        }

    return {
        "h_km": float(h_km),
        "storm_mult": float(storm_mult),
        "n_orb": int(n_orb),
        "n_arcs": int(n_arcs),
        "sigma_r_m": float(sigma_r),
        "sigma_v_mm_s": float(sigma_v * 1e3),
        "srp_err": float(srp_err),
        "f107": float(f107),
        "use_gauge_shape": bool(use_gauge_shape),
        "rho_arc_mean_kg_m3": float(np.mean(rho_arc_trues)),
        "legacy_j2_endpoint_on_full_force": _stats(err_leg_full),
        "legacy_j2_endpoint_on_j2_only": _stats(err_leg_j2),
        "batch_dynamic_arc_fit": {
            **_stats(batch_errs),
            "median_formal_sigma_rel": float(np.median(batch_formal_sig)),
            "mean_postfit_rms_pos_m": float(np.mean(batch_rms_m)),
        },
    }
