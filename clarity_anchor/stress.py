"""Round 4: adversarial stress scenarios (docs/round4-stress-spec.md).

Rounds 1-3 test the estimator against the error sources it was designed for. This module injects four that it was
not designed for and measures the 30 s product against the density the atmosphere actually has:

  (a) geomagnetic storm + gauge non-linearity: an extra density step (1 h rise, 12 h decay) starting mid-arc, read
      by a gauge whose reading goes as (signal)^n, n > 1 (cold-cathode behaviour)
  (b) eclipse-exit outgassing burst: a short additive chamber background after every eclipse exit (rise 20 s,
      decay 90 s) that the shutter zero-read model does not contain, optionally with ram signal leaking past the
      closed shutter
  (c) atomic-oxygen recombination drift: the wall recombination fraction gamma changes with time, through the
      Knudsen effusion chamber response (gauge.effusion_gain)
  (d) host attitude jitter: pitch/yaw offset + AR(1) jitter changes the host drag area (orbit.drag_area_factor)
      and the orifice transmission (gauge.orifice_transmission), uncorrected or corrected with noisy knowledge

The truth orbit is not re-propagated. Extra drag from an injected density, area or C_D change is applied to the POD
drag work arc by arc: I_pod *= ∫ f rho w dt / ∫ rho w dt with the truth kernel (first order).

Usage: python -m clarity_anchor.stress [--days 14] [--h-km 400] [--out results/R4.json]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import simpson

from . import anchor, gauge, orbit, pod, scenarios
from . import filter as kf

DAY = 86400.0
NOISE_SEED = 777  # gauge noise stream of the stress runs (separate from the round 1-3 streams)
JITTER_SEED = 5
KNOWLEDGE_SEED = 6
THETA_MAX = math.radians(80.0)  # jitter is clipped here: beyond it the box-area and orifice models stop making sense


def _positive(name, v):
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not (
            math.isfinite(v) and v > 0.0):
        raise ValueError(f"{name} must be a finite number > 0, got {v!r}")
    return float(v)


def _non_negative(name, v):
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not (
            math.isfinite(v) and v >= 0.0):
        raise ValueError(f"{name} must be a finite number >= 0, got {v!r}")
    return float(v)


def _times(t):
    t = np.asarray(t, float)
    if t.ndim != 1 or len(t) < 2 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0.0):
        raise ValueError("t must be a finite, strictly increasing 1-D array with at least two samples")
    return t


# ============================================================================================ injections
def storm_envelope(t, onset_s: float, rise_s: float = 1200.0, decay_s: float = 12 * 3600.0):
    """Storm time profile, 0 before onset_s and normalised to a peak of 1: (1 - e^(-dt/rise)) e^(-dt/decay).

    All zeros when the onset is at or after the last sample. DbC (daemon zone): fail fast on hostile inputs.
    """
    t = _times(t)
    if not (isinstance(onset_s, (int, float, np.integer, np.floating)) and math.isfinite(onset_s)):
        raise ValueError(f"onset_s must be finite, got {onset_s!r}")
    rise_s, decay_s = _positive("rise_s", rise_s), _positive("decay_s", decay_s)
    dt = np.maximum(t - onset_s, 0.0)
    shape = (1.0 - np.exp(-dt / rise_s)) * np.exp(-dt / decay_s)
    peak = float(shape.max())
    return shape / peak if peak > 0.0 else shape


def eclipse_exits(nu):
    """Indices of the first sunlit sample after each eclipse (shadow function nu rising through 0.5)."""
    nu = np.asarray(nu, float)
    if nu.ndim != 1 or not np.all(np.isfinite(nu)):
        raise ValueError("nu must be a finite 1-D array")
    return np.flatnonzero(np.diff((nu > 0.5).astype(int)) == 1) + 1


def outgassing_burst(t, nu, rise_s: float = 20.0, decay_s: float = 90.0, span_s: float = 1200.0):
    """Additive burst after every eclipse exit, e^(-d/decay) - e^(-d/rise) over span_s, normalised to a peak of 1.

    All zeros when the series has no eclipse exit. DbC (daemon zone): rise_s < decay_s, all finite and > 0.
    """
    t = _times(t)
    rise_s, decay_s, span_s = _positive("rise_s", rise_s), _positive("decay_s", decay_s), _positive("span_s", span_s)
    if rise_s >= decay_s:
        raise ValueError(f"rise_s must be shorter than decay_s, got {rise_s!r} >= {decay_s!r}")
    if np.shape(nu) != t.shape:
        raise ValueError("nu must be the same length as t")
    burst = np.zeros_like(t)
    for i in eclipse_exits(nu):
        j = int(np.searchsorted(t, t[i] + span_s))
        d = t[i:j] - t[i]
        burst[i:j] += np.exp(-d / decay_s) - np.exp(-d / rise_s)
    peak = float(burst.max())
    return burst / peak if peak > 0.0 else burst


def attitude_jitter(t, sigma_deg: float, tau_s: float = 60.0, offset_deg: float = 0.0, rng=None):
    """Angle of attack theta(t) in rad: a fixed offset plus AR(1) jitter with std sigma_deg and correlation time
    tau_s (exact discretisation on the grid of t), clipped to +-THETA_MAX. sigma_deg = 0 is the constant offset.

    DbC (daemon zone): sigma_deg finite >= 0, tau_s finite > 0, offset_deg finite and within +-80 deg.
    """
    from scipy.signal import lfilter

    t = _times(t)
    sigma = math.radians(_non_negative("sigma_deg", sigma_deg))
    tau_s = _positive("tau_s", tau_s)
    if not (isinstance(offset_deg, (int, float, np.integer, np.floating)) and math.isfinite(offset_deg)
            and abs(offset_deg) <= 80.0):
        raise ValueError(f"offset_deg must be finite and within +-80 deg, got {offset_deg!r}")
    theta = np.full(len(t), math.radians(offset_deg))
    if sigma > 0.0:
        rng = np.random.default_rng(JITTER_SEED) if rng is None else rng
        a = math.exp(-float(t[1] - t[0]) / tau_s)
        e = rng.standard_normal(len(t)) * sigma * math.sqrt(1.0 - a * a)
        e[0] = rng.standard_normal() * sigma  # start in the stationary distribution
        theta = theta + lfilter([1.0], [1.0, -a], e)
    return np.clip(theta, -THETA_MAX, THETA_MAX)


# ============================================================================================ pipeline
class Context:
    """Truth, gauge gain path, POD and measurement variance shared by the scenarios of one altitude."""

    def __init__(self, h_km: float = 400.0, days: float = 14.0, grade: str = "good", n_orb: int = 1,
                 mc_draws: int = scenarios.MC_DRAWS, use_cache: bool = True):
        self.days = float(days)
        self.truth = tr = scenarios.build_truth(h_km, days=days, use_cache=use_cache)
        self.t1, self.rho1 = tr.t1, tr.rho1
        rng_g = np.random.default_rng(scenarios.GAUGE_SEED)
        self.K1 = gauge.k_random_walk(self.t1, gauge.draw_k0(rng_g), gauge.DRIFT_SIGMA_WEEK, rng_g)
        self.g_repo = gauge.composition_factor(tr.frac1)
        self.tp, self.rp, self.vp = pod.observe(tr.t, tr.states, grade,
                                                np.random.default_rng(scenarios.POD_SEED[grade]))
        self.B_model = tr.B_true
        self.cr_model = orbit.C_R * (1 + scenarios.SRP_MODEL_ERR)
        self.arc_len = n_orb * tr.T_orb
        r1, v1 = orbit.hermite(tr.t, tr.states[:, :3], tr.states[:, 3:], self.t1)
        self.w1 = anchor.kernel(r1, v1)
        self.nu1 = orbit.shadow_nu(r1, orbit.sun_unit_array(self.t1))
        first = self.t1 < min(DAY, self.t1[-1])
        self.rho_ref = float(np.median(self.rho1[first]))  # reference level of the first day
        self.sig_ref = float(np.median((self.K1 * self.g_repo)[first])) * self.rho_ref
        r_std, _ = anchor.monte_carlo_R(tr, self.K1 * self.g_repo, self.arc_len, grade, self.B_model, self.cr_model,
                                        n=mc_draws, seed=scenarios.MC_SEED, which="z_inv")
        self.R = r_std**2

    def mid_arc(self, day: float) -> float:
        """The middle of the arc that contains `day` (s): an onset there cannot line up with an arc boundary."""
        return (math.floor(day * DAY / self.arc_len) + 0.5) * self.arc_len

    def run(self, gain1, rho_eff1=None, drag_f1=None, add1=None, zr=None, trans_est1=None, area_factor1=None,
            reading=None, nis_gate=None, gate_action="flag", noise=True):
        """One pass gauge -> anchor -> filter -> 30 s product.

        gain1: noiseless multiplicative gauge response relative to the true density (K g T ...).
        rho_eff1: the density the atmosphere actually has (default: truth).
        drag_f1: extra drag factor on the POD work (density x C_D x area relative to truth).
        add1: additive chamber background.  zr: shutter zero-read settings {b_read, n_zero, mode, s_model}.
        reading: maps the noiseless signal to the gauge reading (non-linearity); default is the identity.
        trans_est1 / area_factor1: the estimator's attitude corrections (reading / T_est, anchor area factor).
        nis_gate / gate_action: innovation gate of filter.run.
        """
        t1 = self.t1
        rho = self.rho1 if rho_eff1 is None else rho_eff1
        sig = gain1 * rho
        meas = sig if reading is None else reading(sig)
        if add1 is not None:
            meas = meas + add1
        if noise:
            rng = np.random.default_rng(NOISE_SEED)
            meas = meas + rng.standard_normal(len(t1)) * (gauge.NOISE_REL * rho + gauge.NOISE_FLOOR)
        dens, skip = meas, None
        if zr is not None:
            dens, skip = gauge.subtract_zero_reads(t1, meas, zr["b_read"], np.random.default_rng(scenarios.ZR_SEED),
                                                   noise=noise, n_zero=zr.get("n_zero", 10),
                                                   mode=zr.get("mode", "fit"), s_model=zr.get("s_model"))
        if trans_est1 is not None:
            dens = dens / trans_est1
        a = anchor.compute(t1, dens, self.tp, self.rp, self.vp, self.arc_len, self.B_model, self.cr_model,
                           area_factor1=area_factor1)
        L = round(float(a["t_end"][0] - a["t_start"][0]))
        idx = (np.arange(len(a["t_end"])) * L)[:, None] + np.arange(L + 1)[None, :]
        I_pod = a["I_pod"].copy()
        if drag_f1 is not None:
            I_pod *= simpson((drag_f1 * self.rho1 * self.w1)[idx], dx=1.0, axis=1) / simpson(
                (self.rho1 * self.w1)[idx], dx=1.0, axis=1)
        res = kf.run(a["t_end"], I_pod / a["I_gauge"], self.R, nis_gate=nis_gate, gate_action=gate_action)
        tb, mb = gauge.bin_mean(t1, dens, 30.0, skip=skip, min_valid=None if skip is None else gauge.MIN_VALID)
        _, rb = gauge.bin_mean(t1, rho, 30.0)
        return {"tb": tb, "e": mb * res.at(tb) / rb - 1.0, "t_arc": a["t_end"], "nis": res.nis, "yhat": res.x,
                "degraded": res.degraded, "degraded_b": res.degraded_at(tb)}


def window_stats(o, d0: float, d1: float, mask=None):
    """Product error over days [d0, d1): accuracy |mean|, precision (std), largest and 99th-percentile |error|."""
    m = (o["tb"] >= d0 * DAY) & (o["tb"] < d1 * DAY) & np.isfinite(o["e"])
    if mask is not None:
        m &= mask
    e = o["e"][m]
    if len(e) < 2:
        return {"n": len(e), "acc": float("nan"), "mean": float("nan"), "prec": float("nan"),
                "max_abs": float("nan"), "p99_abs": float("nan")}
    return {"n": len(e), "acc": float(abs(np.mean(e))), "mean": float(np.mean(e)), "prec": float(np.std(e)),
            "max_abs": float(np.max(np.abs(e))), "p99_abs": float(np.percentile(np.abs(e), 99))}


def nis_stats(o, d0: float, d1: float, gate: float = kf.NIS_GATE):
    """Arcs ending in days [d0, d1): how many, how many beyond the gate, and the largest |nis|."""
    v = np.abs(o["nis"][(o["t_arc"] >= d0 * DAY) & (o["t_arc"] < d1 * DAY)])
    return {"n": len(v), "n_over_gate": int(np.sum(v > gate)),
            "max_abs_nis": float(v.max()) if len(v) else float("nan")}


# ============================================================================================ scenarios
def storm_nonlinear(ctx: Context, amp: float = 5.0, n_exp: float = 1.15, onset_day: float | None = None,
                    nis_gate=None, gate_action="flag"):
    """(a) Extra density step of `amp` at mid-arc, read by a gauge with reading ∝ signal^n_exp.

    n_exp = 1 is the linear gauge: the step is then invisible to z_inv = I_pod / I_gauge, which is a ratio.
    """
    amp, n_exp = _positive("amp", amp), _positive("n_exp", n_exp)
    ts = ctx.mid_arc(ctx.days / 2.0 if onset_day is None else onset_day)
    M = 1.0 + (amp - 1.0) * storm_envelope(ctx.t1, ts)
    o = ctx.run(ctx.K1 * ctx.g_repo, rho_eff1=ctx.rho1 * M, drag_f1=M,
                reading=None if n_exp == 1.0 else (lambda s: gauge.nonlinear_response(s, ctx.sig_ref, n_exp)),
                nis_gate=nis_gate, gate_action=gate_action)
    d = ts / DAY
    quiet_from = min(1.0, 0.25 * d)
    return {"onset_day": d, "amp": amp, "n_exp": n_exp, "nis_gate": nis_gate, "gate_action": gate_action,
            "pre": window_stats(o, quiet_from, d), "storm": window_stats(o, d, d + 1.0),
            "recovery": window_stats(o, d + 1.0, d + 3.0),
            "nis_quiet": nis_stats(o, quiet_from, d - 0.1), "nis_storm": nis_stats(o, d - 0.1, d + 1.0),
            "degraded_bin_frac_storm": float(np.mean(o["degraded_b"][(o["tb"] >= ts) & (o["tb"] < ts + DAY)])),
            "degraded_bin_frac_pre": float(np.mean(o["degraded_b"][(o["tb"] >= quiet_from * DAY) & (o["tb"] < ts)])),
            "series": o}


def eclipse_burst(ctx: Context, peak: float = 1.0, leak: float = 0.0, mode: str = "fit", beta=(0.3, 0.3),
                  n_zero: int = 10, shutter: bool = True, from_day: float | None = None):
    """(b) Round-3 sunlit background beta plus an outgassing burst of `peak` x rho_ref after every eclipse exit.

    leak: fraction of the ram signal that reaches the gauge while the shutter is closed (it corrupts the zero-read).
    shutter=False is the no-mitigation reference (variant A).
    """
    peak, leak = _non_negative("peak", peak), _non_negative("leak", leak)
    t1 = ctx.t1
    s1 = gauge.sunlit_lag(t1, ctx.nu1, gauge.TAU_B)
    add = gauge.offset(s1, ctx.rho_ref, beta[0], beta[1]) + peak * ctx.rho_ref * outgassing_burst(t1, ctx.nu1)
    gain = ctx.K1 * ctx.g_repo
    zr = {"b_read": add + leak * gain * ctx.rho1, "n_zero": n_zero, "mode": mode, "s_model": s1} if shutter else None
    o = ctx.run(gain, add1=add, zr=zr)
    post_exit = np.zeros(len(t1))
    exits = eclipse_exits(ctx.nu1)
    for i in exits:
        post_exit[i:i + 600] = 1.0
    _, pe_b = gauge.bin_mean(t1, post_exit, 30.0)
    d0 = min(2.0, 0.25 * ctx.days) if from_day is None else from_day
    return {"peak": peak, "leak": leak, "mode": mode if shutter else None, "n_eclipse_exits": len(exits),
            "all": window_stats(o, d0, ctx.days), "post_exit_10min": window_stats(o, d0, ctx.days, mask=pe_b > 0.5),
            "series": o}


def recombination_drift(ctx: Context, gamma0: float = 0.2, gamma1: float = 0.9, profile: str = "ramp",
                        step_day: float | None = None, nis_gate=None, gate_action="flag"):
    """(c) Wall recombination fraction gamma0 -> gamma1 through the effusion response: "const" (gamma0 throughout),
    "ramp" (linear over the run) or "step" (within one sample at step_day, default mid-run)."""
    if profile not in ("const", "ramp", "step"):
        raise ValueError(f"profile must be 'const', 'ramp' or 'step', got {profile!r}")
    t1 = ctx.t1
    sd = ctx.days / 2.0 if step_day is None else step_day
    if profile == "const":
        gam = np.full(len(t1), float(gamma0))
    elif profile == "ramp":
        gam = gamma0 + (gamma1 - gamma0) * t1 / t1[-1]
    else:
        gam = np.where(t1 < sd * DAY, float(gamma0), float(gamma1))
    g = gauge.effusion_composition_factor(ctx.truth.frac1, gam)
    o = ctx.run(ctx.K1 * g, nis_gate=nis_gate, gate_action=gate_action)
    d0 = min(2.0, 0.25 * ctx.days)
    out = {"profile": profile, "gamma0": gamma0, "gamma1": gamma1, "gain_change_total": float(g[-1] / g[0] - 1.0),
           "all": window_stats(o, d0, ctx.days), "nis": nis_stats(o, d0, ctx.days), "series": o}
    if profile == "step":
        out.update({"step_day": sd, "after_step_1d": window_stats(o, sd, sd + 1.0),
                    "later": window_stats(o, sd + 1.0, ctx.days), "nis_step": nis_stats(o, sd - 0.1, sd + 0.6)})
    return out


def attitude(ctx: Context, sigma_deg: float = 5.0, offset_deg: float = 0.0, side_ratio: float = 3.0,
             l_over_d: float = 0.0, corrected: bool = False, knowledge_deg: float = 0.5, tau_s: float = 60.0):
    """(d) Pitch/yaw offset + jitter. The drag sees the area factor A(theta) and the gauge the orifice transmission
    T(theta). corrected=True divides the reading by T and weights the anchor integral by A, both evaluated at the
    attitude known to knowledge_deg (white error); corrected=False is the round 1-3 estimator, unaware of attitude.
    """
    theta = attitude_jitter(ctx.t1, sigma_deg, tau_s, offset_deg)
    f_true = orbit.drag_area_factor(theta, side_ratio)
    t_true = gauge.orifice_transmission(theta, l_over_d)
    kw = {}
    if corrected:
        err = np.random.default_rng(KNOWLEDGE_SEED).standard_normal(len(theta)) * math.radians(
            _non_negative("knowledge_deg", knowledge_deg))
        th_est = np.clip(theta + err, -THETA_MAX, THETA_MAX)
        kw = {"trans_est1": gauge.orifice_transmission(th_est, l_over_d),
              "area_factor1": orbit.drag_area_factor(th_est, side_ratio)}
    o = ctx.run(ctx.K1 * ctx.g_repo * t_true, drag_f1=f_true, **kw)
    d0 = min(2.0, 0.25 * ctx.days)
    return {"sigma_deg": sigma_deg, "offset_deg": offset_deg, "side_ratio": side_ratio, "l_over_d": l_over_d,
            "corrected": corrected, "knowledge_deg": knowledge_deg if corrected else None,
            "mean_area_factor": float(np.mean(f_true)), "mean_transmission": float(np.mean(t_true)),
            "all": window_stats(o, d0, ctx.days), "series": o}


# ============================================================================================ sweep + CLI
def _strip(d):
    return {k: v for k, v in d.items() if k != "series"}


def run_all(h_km: float = 400.0, days: float = 14.0, mc_draws: int = scenarios.MC_DRAWS, use_cache: bool = True):
    """The round-4 table: every scenario at one altitude, with and without the innovation gate where it applies."""
    ctx = Context(h_km, days=days, mc_draws=mc_draws, use_cache=use_cache)
    out = {"h_km": h_km, "days": days, "R_std": math.sqrt(ctx.R), "nis_gate": kf.NIS_GATE, "storm": {},
           "burst": {}, "recombination": {}, "attitude": {}}
    for name, kw in (("baseline", {"amp": 1.0, "n_exp": 1.0}), ("x5_linear", {"amp": 5.0, "n_exp": 1.0}),
                     ("x3_n1.15", {"amp": 3.0}), ("x5_n1.15", {"amp": 5.0})):
        for action in (None,) + kf.GATE_ACTIONS:
            key = name if action is None else f"{name}|gate={action}"
            out["storm"][key] = _strip(storm_nonlinear(
                ctx, nis_gate=None if action is None else kf.NIS_GATE, gate_action=action or "flag", **kw))
    for mode in ("fit", "hold"):
        for peak in (0.0, 0.5, 1.0):
            out["burst"][f"{mode}|peak={peak}"] = _strip(eclipse_burst(ctx, peak=peak, mode=mode))
    out["burst"]["fit|peak=0.0|leak=0.22"] = _strip(eclipse_burst(ctx, peak=0.0, leak=0.22))
    out["burst"]["no_shutter|peak=1.0"] = _strip(eclipse_burst(ctx, peak=1.0, shutter=False))
    for gam in (0.0, 0.2, 0.5, 0.9):
        out["recombination"][f"const|gamma={gam}"] = _strip(recombination_drift(ctx, gam, gam, "const"))
    out["recombination"]["ramp|0.2->0.9"] = _strip(recombination_drift(ctx, profile="ramp"))
    out["recombination"]["step|0.2->0.9"] = _strip(recombination_drift(ctx, profile="step", nis_gate=kf.NIS_GATE))
    for sigma in (2.0, 5.0):
        for rs in (1.0, 3.0):
            for corrected in (False, True):
                key = f"sigma={sigma}|side_ratio={rs}|{'corrected' if corrected else 'uncorrected'}"
                out["attitude"][key] = _strip(attitude(ctx, sigma_deg=sigma, side_ratio=rs, corrected=corrected))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Round 4 adversarial stress scenarios")
    ap.add_argument("--h-km", type=float, default=400.0)
    ap.add_argument("--days", type=float, default=14.0)
    ap.add_argument("--mc-draws", type=int, default=scenarios.MC_DRAWS)
    ap.add_argument("--out", type=Path, default=None, help="write the table as JSON (default: print only)")
    args = ap.parse_args(argv)
    out = run_all(args.h_km, args.days, args.mc_draws)
    text = json.dumps(out, indent=1, sort_keys=True)
    if args.out is not None:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
