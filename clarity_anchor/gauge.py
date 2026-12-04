"""Cheap in-situ density gauge model (spec §2 'Gauge')."""
from __future__ import annotations

import math

import numpy as np

from .atmosphere import SPECIES

SENSITIVITY = {"N2": 1.00, "O2": 1.00, "O": 0.80, "He": 0.18, "H": 0.45}
DRIFT_SIGMA_WEEK = 0.03
NOISE_REL = 0.02
NOISE_FLOOR = 1e-14  # kg/m^3
WEEK = 7 * 86400.0
TAU_B = 300.0  # round 3: wall-heating time constant of the sunlit offset term (assumption)
T_ZERO = 300.0  # round 3: shutter zero-read period (variant B), 1 s closed per period


def draw_k0(rng) -> float:
    return float(rng.uniform(0.7, 1.3))


def k_random_walk(t, k0: float, sigma_week: float, rng):
    """Multiplicative random walk: ln K diffuses with std sigma_week per sqrt(week)."""
    t = np.asarray(t, float)
    dt = np.diff(t)
    steps = rng.standard_normal(len(dt)) * sigma_week * np.sqrt(dt / WEEK)
    return k0 * np.exp(np.concatenate([[0.0], np.cumsum(steps)]))


def composition_factor(mass_frac, sens: dict | None = None):
    """g(t) = sum_i s_i rho_i / sum_i rho_i, normalised to 1 at the first sample."""
    sens = SENSITIVITY if sens is None else sens
    s = np.array([sens[k] for k in SPECIES])
    mf = np.atleast_2d(mass_frac)
    raw = (mf @ s) / mf.sum(axis=1)
    return raw / raw[0]


# ---------------------------------------------------------------------------------------------
# Round 4: Knudsen effusion chamber response, gauge non-linearity, orifice transmission
# ---------------------------------------------------------------------------------------------
def _check_mass_frac(mass_frac):
    mf = np.atleast_2d(np.asarray(mass_frac, float))
    if mf.shape[1] != len(SPECIES) or not np.all(np.isfinite(mf)) or np.any(mf < 0.0) or np.any(mf.sum(axis=1) <= 0.0):
        raise ValueError(f"mass_frac must be finite, >= 0, with {len(SPECIES)} columns and a positive sum per row")
    return mf


KB = 1.380649e-23  # J/K (Boltzmann constant)
T_WALL_DEFAULT = 300.0  # K (default Knudsen chamber wall temperature)


def _check_positive_scalar(name: str, v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not (
            math.isfinite(v) and v > 0.0):
        raise ValueError(f"{name} must be a finite number > 0, got {v!r}")
    return float(v)


def _check_nonneg_scalar(name: str, v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not (
            math.isfinite(v) and v >= 0.0):
        raise ValueError(f"{name} must be a finite number >= 0, got {v!r}")
    return float(v)


def orifice_conductance_l_s(d_mm: float, species: str = "N2", T_wall: float = T_WALL_DEFAULT,
                            clausing: float = 1.0) -> float:
    """Free-molecular conductance C_o = (1/4) A_o v_bar W in L/s for a circular orifice of diameter d_mm.

    DbC (daemon zone): d_mm > 0, T_wall > 0, 0 < clausing <= 1, species in SPECIES.
    """
    from .atmosphere import SPECIES_MASS

    d_mm = _check_positive_scalar("d_mm", d_mm)
    T_wall = _check_positive_scalar("T_wall", T_wall)
    clausing = _check_positive_scalar("clausing", clausing)
    if clausing > 1.0:
        raise ValueError(f"clausing must be in (0, 1], got {clausing!r}")
    if species not in SPECIES_MASS:
        raise ValueError(f"species must be one of {SPECIES}, got {species!r}")
    A_m2 = 0.25 * math.pi * (d_mm * 1e-3) ** 2
    v_bar = math.sqrt(8.0 * KB * T_wall / (math.pi * SPECIES_MASS[species]))
    return 0.25 * A_m2 * v_bar * clausing * 1e3


def pumping_depression(C_o, S_g, noble_ratio: float = 1.0) -> np.ndarray:
    """Species pumping depression factor D_j = C_{o,j} / (C_{o,j} + S_{g,j}) for SPECIES.

    C_o: positive finite scalar N2 conductance in L/s (scaled by sqrt(m_N2/m_j) per species),
         or a mapping {species: C_o_j} covering all SPECIES.
    S_g: non-negative finite scalar active-gas pumping speed (L/s), 1-D array S_g(t) of pumping
         speeds over time, or mapping {species: S_g_j} covering all SPECIES.
    noble_ratio: multiplier applied to S_g for noble/light gases (He, H) when S_g is scalar/1-D.

    Returns shape (5,) for scalar/dict S_g, or (N, 5) for 1-D array S_g.
    DbC (daemon zone): fail fast on non-finite, negative, zero C_o, bool, or missing species.
    """
    from .atmosphere import SPECIES_MASS

    noble_ratio = _check_nonneg_scalar("noble_ratio", noble_ratio)
    m_rel = np.array([SPECIES_MASS[k] / SPECIES_MASS["N2"] for k in SPECIES], dtype=float)

    if isinstance(C_o, dict):
        if any(k not in C_o for k in SPECIES):
            raise ValueError(f"C_o dict must contain all species {SPECIES}")
        c_vec = np.array([_check_positive_scalar(f"C_o[{k}]", C_o[k]) for k in SPECIES], dtype=float)
    else:
        c_n2 = _check_positive_scalar("C_o", C_o)
        c_vec = c_n2 / np.sqrt(m_rel)

    if isinstance(S_g, dict):
        if any(k not in S_g for k in SPECIES):
            raise ValueError(f"S_g dict must contain all species {SPECIES}")
        s_vec = np.array([_check_nonneg_scalar(f"S_g[{k}]", S_g[k]) for k in SPECIES], dtype=float)
        return c_vec / (c_vec + s_vec)

    if isinstance(S_g, bool):
        raise ValueError(f"S_g must be a finite number >= 0, got {S_g!r}")
    s_arr = np.asarray(S_g, dtype=float)
    if s_arr.ndim > 1 or not np.all(np.isfinite(s_arr)) or np.any(s_arr < 0.0):
        raise ValueError("S_g must be finite and >= 0 (scalar, 1-D array, or species dict)")

    mult = np.array([noble_ratio if k in ("He", "H") else 1.0 for k in SPECIES], dtype=float)
    if s_arr.ndim == 0:
        s_vec = float(s_arr) * mult
        return c_vec / (c_vec + s_vec)
    # 1-D time series (N,) -> (N, 5)
    s_mat = s_arr[:, None] * mult[None, :]
    return c_vec[None, :] / (c_vec[None, :] + s_mat)


def _has_nonzero_pumping(S_g) -> bool:
    if isinstance(S_g, dict):
        return any(float(v) != 0.0 for v in S_g.values())
    if isinstance(S_g, bool):
        raise ValueError(f"S_g must be a finite number >= 0, got {S_g!r}")
    arr = np.asarray(S_g, dtype=float)
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("S_g must be finite and >= 0")
    return bool(np.any(arr > 0.0))


def effusion_gain(mass_frac, gamma=0.0, sens: dict | None = None, C_o=None, S_g=0.0, noble_ratio: float = 1.0):
    """Gauge reading per unit ambient mass density, relative to pure N2, for a ram-fed Knudsen chamber.

    Each species enters with the ram flux Phi_j = rho_j v / m_j and leaves by thermal effusion at a rate
    proportional to n_j / sqrt(m_j), so the chamber number density is n_j ∝ Phi_j sqrt(m_j) ∝ rho_j / sqrt(m_j).
    A fraction gamma of the atomic oxygen recombines on the wall and is read as O2 (mass conserved).
    When orifice conductance C_o (L/s) and gauge pumping speed S_g (L/s) are provided, each species channel
    is further attenuated by its pumping depression factor D_j = C_{o,j} / (C_{o,j} + S_{g,j}).
    The reading is sum_j s_j D_j n_j with per-particle sensitivities s_j (SENSITIVITY by default); pure N2
    with S_g = 0 gives exactly 1.

    This differs from composition_factor, which weights the sensitivities by mass fraction and so leaves out the
    1 / sqrt(m_j) effusion term. gamma: scalar or one value per row, each in [0, 1].
    DbC (daemon zone): fail fast on hostile inputs.
    """
    from .atmosphere import SPECIES_MASS

    sens = SENSITIVITY if sens is None else sens
    mf = _check_mass_frac(mass_frac)
    g = np.asarray(gamma, float)
    if g.ndim > 1 or (g.ndim == 1 and len(g) != len(mf)) or not np.all(np.isfinite(g)) or np.any((g < 0) | (g > 1)):
        raise ValueError("gamma must be a scalar or one value per row, finite and within [0, 1]")
    s = np.array([sens[k] for k in SPECIES])
    m = np.array([SPECIES_MASS[k] for k in SPECIES]) / SPECIES_MASS["N2"]
    frac = mf / mf.sum(axis=1, keepdims=True)
    if C_o is None:
        if _has_nonzero_pumping(S_g):
            raise ValueError("C_o must be provided when S_g is non-zero")
        D = np.ones((1, len(SPECIES)), dtype=float)
    else:
        dep = pumping_depression(C_o, S_g, noble_ratio=noble_ratio)
        if dep.ndim == 1:
            D = dep[None, :]
        else:
            if len(dep) != len(mf):
                raise ValueError(f"S_g time series length ({len(dep)}) must match mass_frac rows ({len(mf)})")
            D = dep
    resp = frac / np.sqrt(m) * s * D
    i_o, i_o2 = SPECIES.index("O"), SPECIES.index("O2")
    oxy = frac[:, i_o]
    resp[:, i_o] = (
        oxy / np.sqrt(m[i_o]) * s[i_o] * D[:, i_o] * (1.0 - g)
        + oxy / np.sqrt(m[i_o2]) * s[i_o2] * D[:, i_o2] * g
    )
    return resp.sum(axis=1)


def effusion_composition_factor(mass_frac, gamma=0.0, sens: dict | None = None,
                                C_o=None, S_g=0.0, noble_ratio: float = 1.0):
    """Drop-in for composition_factor with the effusion model: effusion_gain normalised to 1 at the first sample."""
    raw = effusion_gain(mass_frac, gamma, sens, C_o=C_o, S_g=S_g, noble_ratio=noble_ratio)
    return raw / raw[0]


def nonlinear_response(x, rho_ref: float, n: float):
    """Cold-cathode style non-linearity: reading = rho_ref (x / rho_ref)^n, exact at x = rho_ref. n = 1 returns x.

    DbC (daemon zone): rho_ref finite > 0, n finite > 0, x finite >= 0.
    """
    for name, v in (("rho_ref", rho_ref), ("n", n)):
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not (
                math.isfinite(v) and v > 0.0):
            raise ValueError(f"{name} must be a finite number > 0, got {v!r}")
    x = np.asarray(x, float)
    if not np.all(np.isfinite(x)) or np.any(x < 0.0):
        raise ValueError("x must be finite and >= 0")
    if n == 1.0:
        return x
    return rho_ref * (x / rho_ref) ** n


def orifice_transmission(theta, l_over_d: float = 0.0):
    """Hyperthermal ram transmission of the gauge orifice at angle of attack theta (rad), relative to theta = 0:
    T = cos(theta) * max(0, 1 - (L/D) |tan theta|). L/D = 0 is a thin orifice (pure cosine).

    DbC (daemon zone): theta finite within (-pi/2, pi/2), l_over_d finite >= 0.
    """
    if isinstance(l_over_d, bool) or not isinstance(l_over_d, (int, float, np.integer, np.floating)) or not (
            math.isfinite(l_over_d) and l_over_d >= 0.0):
        raise ValueError(f"l_over_d must be a finite number >= 0, got {l_over_d!r}")
    th = np.abs(np.asarray(theta, float))
    if not np.all(np.isfinite(th)) or np.any(th >= math.pi / 2):
        raise ValueError("theta must be finite and within (-pi/2, pi/2) rad")
    return np.cos(th) * np.maximum(0.0, 1.0 - l_over_d * np.tan(th))


def measure(rho_true, K, g, rng, noise: bool = True, rel=NOISE_REL, floor=NOISE_FLOOR, b=None):
    """rho_meas = K g rho_true + b + n,  n ~ N(0, (rel*rho_true + floor)^2).

    b (round 3) is the additive chamber background; b=None is the round-2 model. The noise draw is
    identical with or without b, so b = 0 reproduces round 2 bit for bit.
    """
    out = K * g * rho_true
    if b is not None:
        out = out + b
    if noise:
        out = out + rng.standard_normal(np.shape(rho_true)) * (rel * rho_true + floor)
    return out


def bin_mean(t, x, width: float = 30.0, skip=None, min_valid=None):
    """Average samples into contiguous bins of `width` seconds; returns bin centres and means (full bins only).

    skip (round 3): boolean mask of samples left out of the bin mean (shutter zero-read seconds). The bin
    time stamp stays the mean of all sample times in the bin.
    min_valid (round 3b): bins with fewer than min_valid non-skipped samples are gaps (NaN). None = round 3.
    """
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    n_per = int(round(width / (t[1] - t[0])))
    nb = len(t) // n_per
    tb = t[: nb * n_per].reshape(nb, n_per).mean(axis=1)
    xr = x[: nb * n_per].reshape(nb, n_per)
    if skip is None:
        xb = xr.mean(axis=1)
    else:
        keep = ~np.asarray(skip, bool)[: nb * n_per].reshape(nb, n_per)
        nk = keep.sum(axis=1)
        if min_valid is None:
            xb = np.sum(np.where(keep, xr, 0.0), axis=1) / nk
        else:
            ok = nk >= min_valid
            xb = np.full(nb, np.nan)
            xb[ok] = np.sum(np.where(keep, xr, 0.0), axis=1)[ok] / nk[ok]
    return tb, xb


# ---------------------------------------------------------------------------------------------
# Round 3: additive, sun-correlated chamber background and the shutter zero-read
# ---------------------------------------------------------------------------------------------
def sunlit_lag(t, nu, tau: float = TAU_B):
    """First-order lag s of the sunlit indicator nu (exact for a piecewise-constant input on a uniform grid).

    s[0] = nu[0] (the wall starts in equilibrium with the instantaneous illumination).
    """
    from scipy.signal import lfilter

    t = np.asarray(t, float)
    nu = np.asarray(nu, float)
    a = float(np.exp(-(t[1] - t[0]) / tau))
    s, _ = lfilter([1.0 - a], [1.0, -a], nu, zi=[a * nu[0]])
    return s


def offset(s, rho_ref: float, beta0: float, beta1: float):
    """b(t) = rho_ref * (beta0 + beta1 * s(t)). DbC (daemon zone): fail fast on hostile parameters."""
    for name, v in (("beta0", beta0), ("beta1", beta1)):
        if not (isinstance(v, (int, float, np.floating)) and math.isfinite(v) and v >= 0.0):
            raise ValueError(f"{name} must be finite and >= 0, got {v!r}")
    if not (isinstance(rho_ref, (int, float, np.floating)) and math.isfinite(rho_ref) and rho_ref > 0.0):
        raise ValueError(f"rho_ref must be finite and > 0, got {rho_ref!r}")
    s = np.asarray(s, float)
    if not np.all(np.isfinite(s)):
        raise ValueError("sunlit indicator s(t) contains non-finite values")
    return rho_ref * (beta0 + beta1 * s)


ZR_MODES = ("interp", "hold", "fit")  # round 3b: b_hat estimators (interp = round 3, non-causal reference)
MIN_VALID = 15  # round 3b: a 30 s product bin with fewer valid (non-shutter) samples is a gap (NaN)
FIT_MIN_SPREAD = 0.1  # round 3b: "fit" holds until the std of the read regressors s_model reaches this (rank guard)


def _check_n_zero(n_zero, t_zero):
    """DbC (daemon zone): n_zero must be an int (not bool) with 1 <= n_zero < t_zero."""
    if isinstance(n_zero, bool) or not isinstance(n_zero, (int, np.integer)) or not (1 <= n_zero < t_zero):
        raise ValueError(f"n_zero must be an int with 1 <= n_zero < t_zero ({t_zero!r}), got {n_zero!r}")
    return int(n_zero)


def zero_read_mask(t, t_zero: float = T_ZERO, n_zero: int = 1):
    """Shutter-closed seconds t in [k t_zero, k t_zero + n_zero), k >= 1 (none at t = 0).

    n_zero = 1 is the round 3 mask (t = t_zero, 2 t_zero, ...)."""
    n_zero = _check_n_zero(n_zero, t_zero)
    t = np.asarray(t, float)
    if n_zero == 1:
        k = np.round(t / t_zero)
        return (k >= 1) & (np.abs(t - k * t_zero) < 1e-6)
    k = np.floor((t + 1e-6) / t_zero)
    d = t - k * t_zero
    return (k >= 1) & (d > -1e-6) & (d < n_zero - 1e-6)


def _windows(t, t_zero, n_zero):
    """Per closed second: its window index k; plus the complete windows (all n_zero seconds inside the series)."""
    m = zero_read_mask(t, t_zero, n_zero)
    tm = np.asarray(t, float)[m]
    k = np.floor((tm + 1e-6) / t_zero).astype(np.int64)
    ks, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
    return m, ks, inv, cnt


def zero_read(t, b, rng, t_zero: float = T_ZERO, noise: bool = True, rel=NOISE_REL, floor=NOISE_FLOOR,
              n_zero: int = 1, return_avail: bool = False):
    """One read per complete window: b_meas = mean over its n_zero closed seconds of b(t) + n_z(t),
    n_z ~ N(0, (rel*b(t) + floor)^2) drawn per second in time order. Time stamp = window centre,
    k t_zero + (n_zero - 1)/2. A window cut by the series end gives no read. n_zero = 1 is round 3 bit for bit.

    return_avail: also return the time each read becomes available, k t_zero + n_zero (after its last closed second).
    """
    n_zero = _check_n_zero(n_zero, t_zero)
    m, ks, inv, cnt = _windows(t, t_zero, n_zero)
    tm = np.asarray(t, float)[m]
    bm = np.asarray(b, float)[m]
    if noise:
        bm = bm + rng.standard_normal(len(bm)) * (rel * bm + floor)
    full = cnt == n_zero
    tz = (np.bincount(inv, weights=tm) / cnt)[full]
    bz = (np.bincount(inv, weights=bm) / cnt)[full]
    if return_avail:
        return tz, bz, ks[full] * t_zero + n_zero
    return tz, bz


def _bhat_causal(t, tz, bz, t_avail, mode, s_model, t_zero, n_zero):
    """Causal b_hat: 'hold' = last completed read (0 before the first); 'fit' = OLS of the reads on the window-mean
    s_model, refit on all completed reads, b_hat = c0 + c1 s_model(t); hold until two reads with regressor std >=
    FIT_MIN_SPREAD exist."""
    j = np.searchsorted(t_avail, t, side="right") - 1  # latest read available at t (-1: none yet)
    have = j >= 0
    jj = np.where(have, j, 0)
    if len(bz) == 0:
        return np.zeros_like(t)
    held = np.where(have, bz[jj], 0.0)
    if mode == "hold":
        return held
    m, ks, inv, cnt = _windows(t, t_zero, n_zero)
    x = (np.bincount(inv, weights=s_model[m]) / cnt)[cnt == n_zero]  # regressor: window mean of s_model
    n = np.arange(1, len(bz) + 1, dtype=float)
    mx, my = np.cumsum(x) / n, np.cumsum(bz) / n
    var = np.cumsum(x * x) / n - mx * mx
    cov = np.cumsum(x * bz) / n - mx * my
    ok = (n >= 2) & (np.sqrt(np.maximum(var, 0.0)) >= FIT_MIN_SPREAD)
    c1 = np.where(ok, cov / np.where(ok, var, 1.0), 0.0)
    c0 = my - c1 * mx
    fitted = c0[jj] + c1[jj] * s_model
    return np.where(have & ok[jj], fitted, held)


def subtract_zero_reads(t, meas, b, rng, t_zero: float = T_ZERO, noise: bool = True, n_zero: int = 1,
                        mode: str = "interp", s_model=None, return_bhat: bool = False):
    """Variant B: rho_corr = rho_meas - b_hat.

    mode "interp" (round 3): b_hat linear between reads (held outside them), non-causal.
    mode "hold" / "fit" (round 3b, causal): see _bhat_causal; "fit" needs s_model (finite, same length as t), the
    lagged sunlit indicator the flight software computes with an assumed lag.

    Returns (rho_corr, skip[, b_hat]). At the skipped (shutter-closed) seconds rho_corr is filled by linear
    interpolation of its neighbours so the anchor integral stays on the 1 Hz Simpson grid; the 30 s
    product leaves those samples out (bin_mean(..., skip=skip)). n_zero = 1, mode = "interp" is round 3 bit for bit.
    """
    if mode not in ZR_MODES:
        raise ValueError(f"mode must be one of {ZR_MODES}, got {mode!r}")
    t = np.asarray(t, float)
    if mode == "fit":
        if s_model is None:
            raise ValueError("mode 'fit' needs s_model (the flight-software lagged sunlit indicator)")
        s_model = np.asarray(s_model, float)
        if s_model.shape != t.shape or not np.all(np.isfinite(s_model)):
            raise ValueError("s_model must be finite and the same length as t")
    tz, bz, t_avail = zero_read(t, b, rng, t_zero, noise=noise, n_zero=n_zero, return_avail=True)
    skip = zero_read_mask(t, t_zero, n_zero)
    bhat = np.interp(t, tz, bz) if mode == "interp" else _bhat_causal(t, tz, bz, t_avail, mode, s_model, t_zero, n_zero)
    rho_corr = np.asarray(meas, float) - bhat
    ok = ~skip
    rho_corr[skip] = np.interp(t[skip], t[ok], rho_corr[ok])
    if return_bhat:
        return rho_corr, skip, bhat
    return rho_corr, skip
