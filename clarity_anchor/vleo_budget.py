"""VLEO error-channel compensators and a fractional density uncertainty budget.

The three dominant error channels come from the 2026-12-03 adversarial Monte Carlo (W2-A, 400 km, 14 days):

1. Cold-cathode gauge power-law non-linearity, I = k p^gamma. With gamma = 1.15 read as linear, quiet-time precision
   is 5.5 % and storm-day precision 10.2 % (fails the 10 % benchmark). The error scales as d_gamma * ln(p / p_ref).
2. Post-eclipse thermal outgassing burst, dp(t) = A0 exp(-t / tau) after sunlit entry. A burst with a peak equal to
   ambient density gives 27 % error in the 10 min after eclipse exit.
3. Host drag area under attitude jitter, A(theta) = cos|theta| + r_s |sin theta|. Uncorrected, 5 deg jitter biases
   accuracy by +13 % to +39 % at r_s = 3. Corrected with 0.5 deg knowledge, every case passes.

This module is self-contained: it does not change the anchor, filter or gauge pipeline. It gives
- the forward and inverse power-law gauge response with first-order uncertainty propagation,
- the outgassing transient model, the science-mask duration for a bias ceiling, and an opt-in fit-and-subtract
  estimator,
- drag-area and ram-angle moments under Gaussian attitude jitter and knowledge error,
- a structured RSS + worst-case budget (UncertaintyBudget) over named channels.

Units: pressures, currents and densities may be in any consistent unit; every result is a ratio or a fraction.
Angles are radians, times seconds.

DbC (daemon zone): every public function fails fast with ValueError on non-finite, non-positive or out-of-range
inputs, and on a non-finite result. The drag-area formula mirrors orbit.drag_area_factor in the round 4 PR (#3); it is
duplicated here so this module stands alone.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

GAMMA_MIN_EXCLUSIVE = 0.0
GAMMA_MAX = 3.0  # cold-cathode exponents are 1.0-1.4; beyond 3 the power-law model is not a gauge model
GAMMA_NOMINAL = 1.15  # the W2-A stress value (arXiv 2006.03263 gives m = 1-1.4 for inverted magnetrons)
THETA_MAX = math.radians(80.0)  # same clip as the round 4 attitude model: the box-area model stops making sense
SIGMA_THETA_MAX = math.radians(30.0)
QUAD_NODES = 2001  # 1-D quadrature nodes over +-QUAD_SPAN sigma (the |sin| kink needs a dense uniform grid)
QUAD_SPAN = 7.0
COVERAGE_K = 3.0  # worst-case coverage factor on each random term
MIN_LOG_DROP = 1e-6  # outgassing fit: the burst must fall by > this in ln(excess) across the fit window


# ---------------------------------------------------------------------------------------------------------------
# Contract helpers
# ---------------------------------------------------------------------------------------------------------------
def _is_real(v) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float, np.integer, np.floating))


def _scalar(name: str, v, *, lo: float | None = None, lo_open: bool = False, hi: float | None = None) -> float:
    """A finite real scalar inside [lo, hi] (lo exclusive when lo_open)."""
    if not _is_real(v) or not math.isfinite(float(v)):
        raise ValueError(f"{name} must be a finite real number, got {v!r}")
    x = float(v)
    if lo is not None and (x <= lo if lo_open else x < lo):
        raise ValueError(f"{name} must be {'>' if lo_open else '>='} {lo}, got {x!r}")
    if hi is not None and x > hi:
        raise ValueError(f"{name} must be <= {hi}, got {x!r}")
    return x


def _array(name: str, v, *, positive: bool = False) -> np.ndarray:
    try:
        a = np.asarray(v, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric, got {v!r}") from exc
    if a.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains non-finite values")
    if positive and not np.all(a > 0.0):
        raise ValueError(f"{name} must be > 0 everywhere")
    return a


def _gamma(gamma) -> float:
    return _scalar("gamma", gamma, lo=GAMMA_MIN_EXCLUSIVE, lo_open=True, hi=GAMMA_MAX)


def _finite_result(name: str, x):
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} is not finite for these inputs (overflow or underflow)")
    return x


def _out(a: np.ndarray, like):
    """Return a Python float for scalar input, an array otherwise."""
    return float(a) if np.ndim(like) == 0 else a


# ---------------------------------------------------------------------------------------------------------------
# Channel 1: cold-cathode gauge power-law non-linearity
# ---------------------------------------------------------------------------------------------------------------
def gauge_forward(p, k: float, gamma: float = GAMMA_NOMINAL):
    """Gauge current I = k p^gamma for pressure p > 0."""
    p_arr = _array("p", p, positive=True)
    k = _scalar("k", k, lo=0.0, lo_open=True)
    g = _gamma(gamma)
    with np.errstate(over="ignore", under="ignore"):
        i = k * np.power(p_arr, g)
    _finite_result("gauge current", i)
    if not np.all(i > 0.0):
        raise ValueError("gauge current underflowed to 0 for these inputs")
    return _out(i, p)


def gauge_invert(i, k: float, gamma: float = GAMMA_NOMINAL):
    """Pressure p = (I / k)^(1/gamma) for current I > 0: the exact inverse of gauge_forward."""
    i_arr = _array("i", i, positive=True)
    k = _scalar("k", k, lo=0.0, lo_open=True)
    g = _gamma(gamma)
    with np.errstate(over="ignore", under="ignore"):
        p = np.power(i_arr / k, 1.0 / g)
    _finite_result("pressure", p)
    if not np.all(p > 0.0):
        raise ValueError("pressure underflowed to 0 for these inputs")
    return _out(p, i)


def calibrate_k(i_ref: float, p_ref: float, gamma: float = GAMMA_NOMINAL) -> float:
    """Gain k from one reference point: k = I_ref / p_ref^gamma."""
    i_ref = _scalar("i_ref", i_ref, lo=0.0, lo_open=True)
    p_ref = _scalar("p_ref", p_ref, lo=0.0, lo_open=True)
    g = _gamma(gamma)
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        k = i_ref / p_ref**g
    if not (math.isfinite(k) and k > 0.0):
        raise ValueError("calibrated k is not finite and positive for these inputs")
    return float(k)


def linearised_bias(p_ratio, gamma_true: float, gamma_assumed: float = 1.0):
    """Fractional pressure bias when a gauge with exponent gamma_true is inverted with gamma_assumed.

    Calibrated at p_ref: p_hat / p = (p / p_ref)^(gamma_true / gamma_assumed - 1), so the bias is that minus 1.
    p_ratio = p / p_ref. Zero at the reference point and when the exponents agree.
    """
    r = _array("p_ratio", p_ratio, positive=True)
    gt, ga = _gamma(gamma_true), _gamma(gamma_assumed)
    with np.errstate(over="ignore", under="ignore"):
        b = np.power(r, gt / ga - 1.0) - 1.0
    _finite_result("linearised bias", b)
    return _out(b, p_ratio)


@dataclass(frozen=True)
class PowerLawSigma:
    """First-order fractional 1-sigma terms of an inverted power-law reading (all >= 0)."""

    from_gamma: float
    from_reference: float
    from_current: float

    @property
    def total(self) -> float:
        return math.sqrt(self.from_gamma**2 + self.from_reference**2 + self.from_current**2)


def power_law_sigma(p_ratio: float, gamma: float = GAMMA_NOMINAL, sigma_gamma: float = 0.02,
                    sigma_ref_rel: float = 0.0, sigma_current_rel: float = 0.0) -> PowerLawSigma:
    """Fractional sigma of p = p_ref (I / I_ref)^(1/gamma), independent first-order terms.

    d ln p / d gamma = -ln(p / p_ref) / gamma, so a calibration-exponent uncertainty sigma_gamma costs
    |ln(p / p_ref)| sigma_gamma / gamma; it vanishes at the reference point and grows with dynamic range.
    A reference-pressure drift sigma_ref_rel passes straight through; a current noise sigma_current_rel is divided by
    gamma.
    """
    r = _scalar("p_ratio", p_ratio, lo=0.0, lo_open=True)
    g = _gamma(gamma)
    sg = _scalar("sigma_gamma", sigma_gamma, lo=0.0)
    sr = _scalar("sigma_ref_rel", sigma_ref_rel, lo=0.0)
    si = _scalar("sigma_current_rel", sigma_current_rel, lo=0.0)
    out = PowerLawSigma(from_gamma=abs(math.log(r)) * sg / g, from_reference=sr, from_current=si / g)
    _finite_result("power-law sigma", out.total)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Channel 2: post-eclipse thermal outgassing transient
# ---------------------------------------------------------------------------------------------------------------
def outgassing_excess(t, a0: float, tau: float):
    """Burst dp(t) = A0 exp(-t / tau) for t >= 0 s after sunlit entry; 0 before entry (t < 0)."""
    t_arr = _array("t", t)
    a0 = _scalar("a0", a0, lo=0.0)
    tau = _scalar("tau", tau, lo=0.0, lo_open=True)
    with np.errstate(under="ignore"):
        dp = np.where(t_arr >= 0.0, a0 * np.exp(-np.maximum(t_arr, 0.0) / tau), 0.0)
    return _out(dp, t)


def mask_duration(a0: float, tau: float, p_ambient: float, max_frac_bias: float = 0.02) -> float:
    """Shortest science mask after sunlit entry that keeps the burst bias below max_frac_bias of ambient.

    t_mask = tau ln(A0 / (eps p_ambient)), clamped at 0 when the burst never exceeds the ceiling.
    """
    a0 = _scalar("a0", a0, lo=0.0)
    tau = _scalar("tau", tau, lo=0.0, lo_open=True)
    pa = _scalar("p_ambient", p_ambient, lo=0.0, lo_open=True)
    eps = _scalar("max_frac_bias", max_frac_bias, lo=0.0, lo_open=True, hi=1.0)
    if a0 <= eps * pa:
        return 0.0
    t = tau * math.log(a0 / (eps * pa))
    return float(_finite_result("mask duration", t))


@dataclass(frozen=True)
class OutgassingFit:
    """Log-linear least-squares fit of dp = A0 exp(-t / tau)."""

    a0: float
    tau: float
    sigma_ln_a0: float  # 1-sigma of ln A0 (fractional sigma of A0 to first order)
    sigma_tau: float  # 1-sigma of tau (s)
    n_used: int
    n_dropped: int  # samples with excess <= 0 (no log); counted, never fatal on their own

    def excess(self, t):
        return outgassing_excess(t, self.a0, self.tau)

    def residual_sigma(self, t):
        """First-order 1-sigma of the subtracted burst at t: dp(t) sqrt(sigma_lnA0^2 + (t sigma_tau / tau^2)^2)."""
        t_arr = _array("t", t)
        dp = np.asarray(self.excess(t_arr), float)
        rel = np.sqrt(self.sigma_ln_a0**2 + (np.maximum(t_arr, 0.0) * self.sigma_tau / self.tau**2) ** 2)
        return _out(dp * rel, t)


def fit_outgassing_transient(t, excess) -> OutgassingFit:
    """Fit A0 and tau to the measured excess (p_meas - p_ambient estimate) after sunlit entry.

    Uses ln(excess) = ln A0 - t / tau on the samples with excess > 0 and t >= 0. Needs at least 3 of them (one
    residual degree of freedom) and a decaying slope; otherwise ValueError. Opt-in: the caller subtracts the fit
    with subtract_outgassing only when it trusts the burst model.
    """
    t_arr = _array("t", t)
    e_arr = _array("excess", excess)
    if t_arr.shape != e_arr.shape or t_arr.ndim != 1:
        raise ValueError("t and excess must be 1-D arrays of the same length")
    keep = (e_arr > 0.0) & (t_arr >= 0.0)
    n = int(keep.sum())
    if n < 3:
        raise ValueError(f"need >= 3 samples with excess > 0 and t >= 0, got {n}")
    x, y = t_arr[keep], np.log(e_arr[keep])
    if np.ptp(x) <= 0.0:
        raise ValueError("fit samples need distinct times")
    design = np.column_stack([np.ones(n), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    ln_a0, slope = float(coef[0]), float(coef[1])
    # A flat excess fits a slope of +-1e-18 from rounding alone (platform-dependent), which would give tau ~ 1e18 s.
    # Require the fitted burst to fall by at least MIN_LOG_DROP in ln across the fit window.
    if not -slope * float(np.ptp(x)) > MIN_LOG_DROP:
        raise ValueError(f"excess does not decay (slope {slope!r} over {np.ptp(x)!r} s): no outgassing transient")
    resid = y - design @ coef
    s2 = float(resid @ resid) / (n - 2) if n > 2 else 0.0
    cov = s2 * np.linalg.inv(design.T @ design)
    tau = -1.0 / slope
    sigma_tau = math.sqrt(max(cov[1, 1], 0.0)) * tau**2  # d tau / d slope = 1 / slope^2 = tau^2
    out = OutgassingFit(a0=math.exp(ln_a0), tau=tau, sigma_ln_a0=math.sqrt(max(cov[0, 0], 0.0)),
                        sigma_tau=sigma_tau, n_used=n, n_dropped=int(t_arr.size - n))
    _finite_result("outgassing fit", np.array([out.a0, out.tau, out.sigma_ln_a0, out.sigma_tau]))
    return out


def subtract_outgassing(t, p_meas, fit: OutgassingFit):
    """Opt-in compensation: p_meas - A0 exp(-t / tau) (0 before sunlit entry)."""
    if not isinstance(fit, OutgassingFit):
        raise TypeError("fit must be an OutgassingFit")
    t_arr = _array("t", t)
    p_arr = _array("p_meas", p_meas)
    if t_arr.shape != p_arr.shape:
        raise ValueError("t and p_meas must have the same shape")
    return _out(p_arr - np.asarray(fit.excess(t_arr), float), p_meas)


# ---------------------------------------------------------------------------------------------------------------
# Channel 3: host drag area B(theta) and gauge ram angle under attitude jitter
# ---------------------------------------------------------------------------------------------------------------
def area_factor(theta, side_ratio: float = 1.0):
    """Host drag area relative to its front face: A(theta) / A_front = cos|theta| + r_s |sin theta| (theta = 0 -> 1)."""
    th = _array("theta", theta)
    r_s = _scalar("side_ratio", side_ratio, lo=0.0)
    a = np.cos(np.abs(th)) + r_s * np.abs(np.sin(th))
    return _out(a, theta)


def _attitude_args(theta0, sigma_theta, sigma_knowledge=0.0):
    """theta0 inside +-THETA_MAX, sigmas inside [0, SIGMA_THETA_MAX], and the quadrature span below 90 deg.

    The span guard keeps every evaluated angle inside the box-area / cosine-ram model, where both are > 0.
    """
    th0 = _scalar("theta0", theta0, lo=-THETA_MAX, hi=THETA_MAX)
    st = _scalar("sigma_theta", sigma_theta, lo=0.0, hi=SIGMA_THETA_MAX)
    sk = _scalar("sigma_knowledge", sigma_knowledge, lo=0.0, hi=SIGMA_THETA_MAX)
    if abs(th0) + QUAD_SPAN * (st + sk) >= math.pi / 2:
        raise ValueError(f"|theta0| + {QUAD_SPAN:g} (sigma_theta + sigma_knowledge) reaches 90 deg: outside the "
                         "attitude model")
    return th0, st, sk


def _gauss_grid(sigma: float):
    """Nodes and normalised weights of a zero-mean normal with std sigma (a single node when sigma = 0)."""
    if sigma == 0.0:
        return np.zeros(1), np.ones(1)
    u = np.linspace(-QUAD_SPAN, QUAD_SPAN, QUAD_NODES)
    w = np.exp(-0.5 * u * u)
    return u * sigma, w / w.sum()


def area_moments(theta0: float, sigma_theta: float, side_ratio: float = 1.0) -> tuple[float, float]:
    """Mean and std of A(theta0 + j), j ~ N(0, sigma_theta^2): the uncorrected drag-area bias is mean - 1."""
    th0, st, _ = _attitude_args(theta0, sigma_theta)
    r_s = _scalar("side_ratio", side_ratio, lo=0.0)
    x, w = _gauss_grid(st)
    a = np.asarray(area_factor(th0 + x, r_s), float)
    mean = float(w @ a)
    std = math.sqrt(max(float(w @ (a - mean) ** 2), 0.0))
    return mean, std


def _knowledge_stats(f, theta0: float, sigma_theta: float, sigma_knowledge: float) -> tuple[float, float]:
    """Mean and std of f(theta_hat) / f(theta) - 1, theta = theta0 + jitter, theta_hat = theta + knowledge error."""
    if sigma_knowledge == 0.0:
        return 0.0, 0.0
    xj, wj = _gauss_grid(sigma_theta)
    xk, wk = _gauss_grid(sigma_knowledge)
    # Subsample the 2-D grid: 401 x 401 keeps the |sin| kink resolved to ~sigma/30 at 160k evaluations.
    if xj.size > 1:
        xj, wj = xj[::5], wj[::5] / wj[::5].sum()
    xk, wk = xk[::5], wk[::5] / wk[::5].sum()
    th = theta0 + xj[:, None]
    ratio = f(th + xk[None, :]) / f(th) - 1.0
    mean = float(wj @ ratio @ wk)
    var = float(wj @ ((ratio - mean) ** 2) @ wk)
    _finite_result("knowledge residual", np.array([mean, var]))
    return mean, math.sqrt(max(var, 0.0))


def area_knowledge_residual(theta0: float, sigma_theta: float, sigma_knowledge: float,
                            side_ratio: float = 1.0) -> tuple[float, float]:
    """(bias, std) of the fractional drag-area error left after correcting B(theta) with an attitude known to
    sigma_knowledge. Both are per attitude sample; the anchor averages the std over each arc."""
    th0, st, sk = _attitude_args(theta0, sigma_theta, sigma_knowledge)
    r_s = _scalar("side_ratio", side_ratio, lo=0.0)
    return _knowledge_stats(lambda th: np.cos(np.abs(th)) + r_s * np.abs(np.sin(th)), th0, st, sk)


def ram_angle_residual(theta0: float, sigma_theta: float, sigma_knowledge: float) -> tuple[float, float]:
    """(bias, std) of the fractional error of the gauge ram factor cos(theta) after correction with a known angle.

    This one acts on every gauge sample, so nothing averages it."""
    th0, st, sk = _attitude_args(theta0, sigma_theta, sigma_knowledge)
    return _knowledge_stats(np.cos, th0, st, sk)


# ---------------------------------------------------------------------------------------------------------------
# The budget
# ---------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class BudgetTerm:
    """One error channel: a random 1-sigma part and a systematic bias magnitude, both fractional of density."""

    name: str
    sigma: float
    bias: float = 0.0
    note: str = ""

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("BudgetTerm.name must be a non-empty string")
        _scalar(f"{self.name}.sigma", self.sigma, lo=0.0)
        _scalar(f"{self.name}.bias", self.bias, lo=0.0)

    @property
    def combined(self) -> float:
        """sqrt(sigma^2 + bias^2): the term's RMS contribution."""
        return math.hypot(self.sigma, self.bias)

    def worst_case(self, k: float = COVERAGE_K) -> float:
        return self.bias + k * self.sigma


@dataclass(frozen=True)
class UncertaintyBudget:
    """RSS and worst-case fractional density uncertainty over named, independent channels."""

    terms: tuple[BudgetTerm, ...]
    coverage_k: float = COVERAGE_K
    meta: dict = field(default_factory=dict, compare=False)

    def __post_init__(self):
        if not self.terms:
            raise ValueError("UncertaintyBudget needs at least one term")
        if not all(isinstance(t, BudgetTerm) for t in self.terms):
            raise ValueError("UncertaintyBudget.terms must all be BudgetTerm")
        names = [t.name for t in self.terms]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate budget term names: {names}")
        _scalar("coverage_k", self.coverage_k, lo=1.0)

    @property
    def rss_sigma(self) -> float:
        """Random part, 1-sigma: sqrt(sum sigma_i^2). Compare with the precision benchmark."""
        return math.sqrt(sum(t.sigma**2 for t in self.terms))

    @property
    def rss_bias(self) -> float:
        """Systematic part combined as independent: sqrt(sum bias_i^2)."""
        return math.sqrt(sum(t.bias**2 for t in self.terms))

    @property
    def rss_total(self) -> float:
        """sqrt(sum sigma_i^2 + bias_i^2)."""
        return math.hypot(self.rss_sigma, self.rss_bias)

    @property
    def worst_case(self) -> float:
        """Linear sum of bias_i + k sigma_i: every channel at its bound with the same sign."""
        return sum(t.worst_case(self.coverage_k) for t in self.terms)

    def dominant(self) -> BudgetTerm:
        return max(self.terms, key=lambda t: t.combined)

    def passes(self, accuracy_limit: float = 0.20, precision_limit: float = 0.10) -> dict:
        """Against the OCC in-situ targets: bias vs accuracy (RSS and worst-case), sigma vs precision."""
        acc = _scalar("accuracy_limit", accuracy_limit, lo=0.0, lo_open=True)
        prec = _scalar("precision_limit", precision_limit, lo=0.0, lo_open=True)
        worst_bias = sum(t.bias for t in self.terms)
        return {"accuracy_rss": self.rss_bias <= acc, "accuracy_worst_case": worst_bias <= acc,
                "precision": self.rss_sigma <= prec}

    def as_dict(self) -> dict:
        return {"terms": [{"name": t.name, "sigma": t.sigma, "bias": t.bias, "combined": t.combined,
                           "worst_case": t.worst_case(self.coverage_k), "note": t.note} for t in self.terms],
                "rss_sigma": self.rss_sigma, "rss_bias": self.rss_bias, "rss_total": self.rss_total,
                "worst_case": self.worst_case, "coverage_k": self.coverage_k, "dominant": self.dominant().name,
                "meta": dict(self.meta)}

    def to_markdown(self) -> str:
        rows = ["| Channel | 1-sigma | Bias | RSS | Worst case | Note |", "|---|---|---|---|---|---|"]
        for t in self.terms:
            rows.append(f"| {t.name} | {100 * t.sigma:.2f} % | {100 * t.bias:.2f} % | {100 * t.combined:.2f} % "
                        f"| {100 * t.worst_case(self.coverage_k):.2f} % | {t.note} |")
        rows.append(f"| **Total** | **{100 * self.rss_sigma:.2f} %** | **{100 * self.rss_bias:.2f} %** "
                    f"| **{100 * self.rss_total:.2f} %** | **{100 * self.worst_case:.2f} %** "
                    f"| worst case = sum(bias + {self.coverage_k:g} sigma) |")
        return "\n".join(rows)


@dataclass(frozen=True)
class VleoBudgetInputs:
    """Inputs of build_budget. Defaults are the W2-A stress settings (assumptions, not measured flight values)."""

    # Gauge non-linearity
    gamma: float = GAMMA_NOMINAL
    gamma_assumed: float | None = None  # None: inverted with the bench-fitted gamma (no model bias)
    sigma_gamma: float = 0.02  # bench-fit exponent uncertainty (W2-A mitigation 1)
    p_ratio_max: float = 5.0  # in-orbit dynamic range p / p_ref (the W2-A 5x storm)
    sigma_ref_rel: float = 0.01  # reference-pressure drift
    sigma_current_rel: float = 0.0
    # Outgassing
    burst_peak_rel: float = 1.0  # A0 / p_ambient (W2-A worst stressed case)
    burst_tau_s: float = 30.0  # ASSUMED: a 90 s burst ~ 3 tau
    max_mask_bias: float = 0.02  # science mask ends when the burst falls below this fraction of ambient
    outgassing_fit: OutgassingFit | None = None  # opt-in subtraction instead of the mask-edge residual
    # Host drag area and ram angle
    theta0: float = 0.0
    sigma_theta: float = math.radians(5.0)
    sigma_knowledge: float = math.radians(0.5)
    side_ratio: float = 3.0
    area_corrected: bool = True
    attitude_samples_per_arc: int = 1  # effective independent attitude samples per anchor arc; 1 = no averaging
    # (upper bound). Host area enters only the arc-averaged POD drag work, so its random part shrinks as 1/sqrt(n);
    # a 5400 s arc with 60 s jitter correlation gives n ~ 45.
    sigma_cd_rel: float = 0.0  # C_D model uncertainty excluding accommodation (passes straight through)
    sigma_accommodation_rel: float = 0.0  # accommodation-driven C_D uncertainty
    coverage_k: float = COVERAGE_K


def build_budget(inp: VleoBudgetInputs | None = None) -> UncertaintyBudget:
    """Combine the gauge, outgassing, drag-area and ram/accommodation channels into one UncertaintyBudget."""
    inp = VleoBudgetInputs() if inp is None else inp
    if not isinstance(inp, VleoBudgetInputs):
        raise TypeError("inp must be a VleoBudgetInputs")

    pls = power_law_sigma(inp.p_ratio_max, inp.gamma, inp.sigma_gamma, inp.sigma_ref_rel, inp.sigma_current_rel)
    g_bias = 0.0 if inp.gamma_assumed is None else abs(linearised_bias(inp.p_ratio_max, inp.gamma, inp.gamma_assumed))
    gauge = BudgetTerm("gauge non-linearity", pls.total, g_bias,
                       note=f"gamma {inp.gamma:g} +- {inp.sigma_gamma:g}, p/p_ref {inp.p_ratio_max:g}")

    pa = 1.0  # outgassing terms are relative to ambient
    a0 = _scalar("burst_peak_rel", inp.burst_peak_rel, lo=0.0)
    t_mask = mask_duration(a0, inp.burst_tau_s, pa, inp.max_mask_bias)
    edge = float(outgassing_excess(t_mask, a0, inp.burst_tau_s)) / pa
    if inp.outgassing_fit is None:
        out = BudgetTerm("outgassing residual", 0.0, edge, note=f"mask {t_mask:.0f} s after sunlit entry")
    else:
        if not isinstance(inp.outgassing_fit, OutgassingFit):
            raise TypeError("outgassing_fit must be an OutgassingFit")
        sig = float(inp.outgassing_fit.residual_sigma(t_mask)) / pa
        out = BudgetTerm("outgassing residual", sig, 0.0, note=f"fit-subtracted from {t_mask:.0f} s")

    n_att = inp.attitude_samples_per_arc
    if isinstance(n_att, bool) or not isinstance(n_att, (int, np.integer)) or n_att < 1:
        raise ValueError(f"attitude_samples_per_arc must be an int >= 1, got {n_att!r}")
    if inp.area_corrected:
        a_mean, a_std = area_knowledge_residual(inp.theta0, inp.sigma_theta, inp.sigma_knowledge, inp.side_ratio)
        a_bias = abs(a_mean)
    else:
        mean, a_std = area_moments(inp.theta0, inp.sigma_theta, inp.side_ratio)
        a_bias = abs(mean - 1.0)  # density reads off by the unmodelled mean area change (to first order)
    cd = _scalar("sigma_cd_rel", inp.sigma_cd_rel, lo=0.0)
    drag = BudgetTerm("host drag area B(theta)", math.hypot(a_std / math.sqrt(n_att), cd), a_bias,
                      note=f"r_s {inp.side_ratio:g}, jitter {math.degrees(inp.sigma_theta):.1f} deg, "
                           f"{'corrected' if inp.area_corrected else 'uncorrected'}, n/arc {n_att}")

    r_mean, r_std = ram_angle_residual(inp.theta0, inp.sigma_theta, inp.sigma_knowledge)
    acc = _scalar("sigma_accommodation_rel", inp.sigma_accommodation_rel, lo=0.0)
    ramt = BudgetTerm("ram angle / accommodation", math.hypot(r_std, acc), abs(r_mean),
                      note=f"knowledge {math.degrees(inp.sigma_knowledge):.1f} deg")

    return UncertaintyBudget((gauge, out, drag, ramt), coverage_k=inp.coverage_k,
                             meta={"t_mask_s": t_mask, "gauge_terms": pls})
