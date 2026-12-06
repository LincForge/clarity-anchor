"""Scalar Kalman filter on y = 1/K_eff (default inverse estimator) or K_eff (ratio mode); see spec §4."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .gauge import DRIFT_SIGMA_WEEK, WEEK

X0 = 1.0  # ground-calibration prior: nominal gain
P0 = 0.3**2  # prior variance (generous: ±30 % calibration, plus unknown g and eps_B)
Q_REL = DRIFT_SIGMA_WEEK**2 / WEEK  # relative random-walk variance per second

# Round 4: innovation gate. An update whose normalised innovation |nis| = |z - x| / sqrt(P + R) exceeds the gate is
# an anomaly (storm-time gauge non-linearity, a gain step, a bad arc). It is always flagged; the action decides what
# the filter does with it:
#   "flag"    - use the measurement as usual (estimates identical to the ungated filter), only tag it
#   "inflate" - use it with R inflated so that the normalised innovation equals the gate
#   "hold"    - skip the update (state and variance keep their predicted values)
GATE_ACTIONS = ("flag", "inflate", "hold")
NIS_GATE = 3.0  # the round-4 stress runs use |nis| > 3


@dataclass
class KFResult:
    t: np.ndarray  # update times
    x: np.ndarray  # posterior estimate after each update
    P: np.ndarray  # posterior variance
    nis: np.ndarray | None = None  # round 4: normalised innovation of each update (prior state, prior variance + R)
    degraded: np.ndarray | None = None  # round 4: True where the innovation gate fired (None: gate off)

    def degraded_at(self, tq):
        """Causal degraded flag: that of the latest update with time <= tq (False before the first, or gate off)."""
        tq = np.asarray(tq, float)
        if self.degraded is None or len(self.t) == 0:
            return np.zeros(tq.shape, bool)
        i = np.searchsorted(self.t, tq, side="right") - 1
        return np.where(i >= 0, self.degraded[np.clip(i, 0, None)], False)

    def at(self, tq):
        """Causal estimate: latest posterior with update time <= tq (prior X0 before the first)."""
        tq = np.asarray(tq, float)
        if len(self.t) == 0:
            return np.full(tq.shape, X0, float)
        i = np.searchsorted(self.t, tq, side="right") - 1
        return np.where(i >= 0, self.x[np.clip(i, 0, None)], X0)

    def sigma_at(self, tq):
        tq = np.asarray(tq, float)
        if len(self.t) == 0:
            return np.full(tq.shape, math.sqrt(P0), float)
        i = np.searchsorted(self.t, tq, side="right") - 1
        return np.sqrt(np.where(i >= 0, self.P[np.clip(i, 0, None)], P0))


def _check_gate(nis_gate, gate_action):
    """DbC (daemon zone): fail fast on a hostile gate. Returns the gate as a float, or None when it is off."""
    if gate_action not in GATE_ACTIONS:
        raise ValueError(f"gate_action must be one of {GATE_ACTIONS}, got {gate_action!r}")
    if nis_gate is None:
        return None
    if isinstance(nis_gate, bool) or not isinstance(nis_gate, (int, float, np.integer, np.floating)) or not (
            math.isfinite(nis_gate) and nis_gate > 0.0):
        raise ValueError(f"nis_gate must be a finite number > 0 or None, got {nis_gate!r}")
    return float(nis_gate)


def _check_finite_scalar(name: str, val, *, non_negative: bool = False) -> float:
    """DbC (daemon zone): convert a scalar parameter to float and reject bool / non-finite / negative values."""
    cond = "finite and >= 0" if non_negative else "finite"
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)) or not (
        math.isfinite(val) and (not non_negative or val >= 0.0)
    ):
        raise ValueError(f"run: {name} must be {cond}, got {val!r}")
    return float(val)


def _check_run_inputs(t_meas, z, R, x0, p0, q_rel, t0):
    """DbC (daemon zone): fail fast on hostile floats, negative variance/noise, or non-monotonic timestamps."""
    t_arr = np.asarray(t_meas, dtype=float)
    z_arr = np.asarray(z, dtype=float)
    if t_arr.ndim != 1 or z_arr.ndim != 1 or len(t_arr) != len(z_arr):
        raise ValueError(
            f"run: t_meas and z must be 1-D sequences of equal length, got shapes {t_arr.shape} and {z_arr.shape}"
        )
    if not np.all(np.isfinite(t_arr)):
        raise ValueError("run: t_meas must contain only finite timestamps")
    if not np.all(np.isfinite(z_arr)):
        raise ValueError("run: measurements z must be finite")
    R_f = _check_finite_scalar("R", R, non_negative=True)
    x0_f = _check_finite_scalar("x0", x0)
    p0_f = _check_finite_scalar("p0", p0, non_negative=True)
    q_rel_f = _check_finite_scalar("q_rel", q_rel, non_negative=True)
    t0_f = _check_finite_scalar("t0", t0)
    if len(t_arr) > 0:
        dt0 = float(t_arr[0]) - t0_f
        if not math.isfinite(dt0) or dt0 < 0.0:
            raise ValueError(f"run: t_meas[0] ({t_arr[0]}) must be >= t0 ({t0_f}) with finite dt")
        if len(t_arr) > 1:
            dts = np.diff(t_arr)
            if not np.all(np.isfinite(dts)) or np.any(dts < 0.0):
                raise ValueError("run: t_meas must be non-decreasing with finite dt")
    return t_arr, z_arr, R_f, x0_f, p0_f, q_rel_f, t0_f


def _nis(nu: float, S: float) -> float:
    """Normalised innovation nu / sqrt(S); a zero-variance innovation is 0 when it is exactly met, else infinite."""
    if S > 0.0:
        return nu / math.sqrt(S)
    return 0.0 if nu == 0.0 else math.copysign(math.inf, nu)


def run(t_meas, z, R, x0=X0, p0=P0, q_rel=Q_REL, t0=0.0, nis_gate=None, gate_action="flag") -> KFResult:
    """Scalar random-walk Kalman filter. nis_gate=None (default) is the round-2 filter bit for bit.

    Round 4: with nis_gate set, an update with |nis| > nis_gate is flagged in KFResult.degraded and handled
    according to gate_action (see GATE_ACTIONS). KFResult.nis is filled in either case.
    """
    gate = _check_gate(nis_gate, gate_action)
    t_arr, z_arr, R, x, P, q_rel, tp = _check_run_inputs(t_meas, z, R, x0, p0, q_rel, t0)
    n = len(z_arr)
    xs, Ps, nis = np.empty(n), np.empty(n), np.empty(n)
    degraded = None if gate is None else np.zeros(n, bool)
    for k, (tk, zk) in enumerate(zip(t_arr, z_arr)):
        P += q_rel * x * x * (tk - tp)  # random-walk predict (state unchanged)
        nu = zk - x
        nis[k] = _nis(nu, P + R)
        Rk = R
        fired = gate is not None and abs(nis[k]) > gate
        if fired:
            degraded[k] = True
            if gate_action == "inflate":
                Rk = max(R, nu * nu / (gate * gate) - P)  # >= R: makes |nu| / sqrt(P + Rk) equal to the gate
        S = P + Rk
        if S > 0.0 and not (fired and gate_action == "hold"):  # S = 0 (P = R = 0): nothing to weigh, keep the state
            G = P / S
            x += G * (zk - x)
            P *= 1.0 - G
        tp = tk
        xs[k], Ps[k] = x, P
    return KFResult(t_arr, xs, Ps, nis, degraded)


# ---------------------------------------------------------------------------------------------
# Round 3, variant C (stretch): 2-state filter x = [y, d] on z_inv = y - d * q_k
#   I_gauge = (1/y) I_true + c * W  =>  z_inv = I_pod / I_gauge = y - (y c / rho_s) * (rho_s W / I_gauge)
#   d = y c / rho_s (dimensionless), q_k = rho_s W_k / I_gauge,k, rho_s an estimator-known density scale.
# ---------------------------------------------------------------------------------------------
D0 = 0.0  # prior offset: none
PD0 = 0.3**2  # prior variance of d: offset up to ~30 % of the typical measured density


@dataclass
class KF2Result:
    t: np.ndarray  # update times
    x: np.ndarray  # (n, 2) posterior [y, d]
    P: np.ndarray  # (n, 2, 2) posterior covariance

    @property
    def corr(self):
        return self.P[:, 0, 1] / np.sqrt(self.P[:, 0, 0] * self.P[:, 1, 1])

    def at(self, tq):
        """Causal [y, d] at tq (prior before the first update)."""
        tq = np.asarray(tq, float)
        i = np.searchsorted(self.t, tq, side="right") - 1
        prior = np.array([X0, D0])
        return np.where((i >= 0)[:, None], self.x[np.clip(i, 0, None)], prior)


def run2(t_meas, z, q, R, x0=X0, d0=D0, p0=P0, pd0=PD0, q_rel=Q_REL, t0=0.0) -> KF2Result:
    z = np.asarray(z, float)
    q = np.asarray(q, float)
    if not (np.all(np.isfinite(z)) and np.all(np.isfinite(q)) and np.isfinite(R) and R >= 0):
        raise ValueError("run2: measurements, regressors and R must be finite (R >= 0)")
    x = np.array([float(x0), float(d0)])
    P = np.diag([float(p0), float(pd0)])
    tp = float(t0)
    xs, Ps = np.empty((len(z), 2)), np.empty((len(z), 2, 2))
    for k, (tk, zk, qk) in enumerate(zip(t_meas, z, q)):
        dt = tk - tp
        P = P + np.diag([q_rel * x[0] * x[0] * dt, q_rel * dt])  # random walk on both states
        H = np.array([1.0, -qk])
        S = H @ P @ H + R
        G = P @ H / S
        x = x + G * (zk - H @ x)
        P = P - np.outer(G, H @ P)
        P = 0.5 * (P + P.T)
        tp = tk
        xs[k], Ps[k] = x, P
    return KF2Result(np.asarray(t_meas, float), xs, Ps)
