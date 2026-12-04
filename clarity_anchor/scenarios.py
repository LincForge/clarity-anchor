"""Truth construction and scenario runners (spec §5)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import atmosphere as atm
from . import orbit

CACHE = Path(__file__).resolve().parent.parent / "cache"
DT_TRUTH = 5.0
DT_TAB = 10.0
INC_DEG = 87.0


@dataclass
class Truth:
    h_km: float
    days: float
    t: np.ndarray  # 5 s
    states: np.ndarray  # (N,6)
    field: atm.TruthField
    B_true: float
    T_orb: float
    max_ref_offset_m: float
    t1: np.ndarray  # 1 Hz
    rho1: np.ndarray  # truth density at 1 Hz along the truth orbit
    frac1: np.ndarray  # species mass fractions at 1 Hz (N,5)


def _field_from(t, s, T_orb, f107: float = atm.F107, f107a: float | None = None, ap: float = atm.AP):
    step = max(1, int(round(DT_TAB / (t[1] - t[0]))))
    return atm.TruthField.from_reference(t[::step], s[::step, :3], T_orb=T_orb, seed=1,
                                         f107=f107, f107a=f107a, ap=ap)


def build_truth(h_km: float, days: float = 14.0, iterations: int = 2, use_cache: bool = True,
                srp: bool = True, dt: float = DT_TRUTH,
                f107: float = atm.F107, f107a: float | None = None, ap: float = atm.AP) -> Truth:
    """Propagate the truth orbit with a self-consistent tabulated MSIS field.

    pass 0: drag-free reference -> field_0; pass k: drag with field_{k-1} -> traj_k -> field_k.
    The final truth is propagated with field_n whose reference is traj_n (converged to << H).
    """
    default_sw = (f107 == atm.F107 and f107a is None and ap == atm.AP)
    fa = f107 if f107a is None else f107a
    sw_tag = "" if default_sw else f"_f{f107:g}_fa{fa:g}_ap{ap:g}"
    path = CACHE / f"truth_h{int(h_km)}_d{days:g}_srp{int(srp)}_dt{dt:g}{sw_tag}.npz"
    h = h_km * 1e3
    T_orb = orbit.kepler_period(h)
    B = orbit.b_true(h)
    s0 = orbit.circular_state(h, INC_DEG)
    t_end = days * 86400.0
    if use_cache and path.exists():
        z = np.load(path)
        t, s = z["t"], z["s"]
        field = atm.TruthField(float(z["t0"]), float(z["dt"]), z["log_rho"], z["H"], z["rnorm"],
                               z["mass_frac"], float(z["T_orb"]), float(z["phi1"]), float(z["phi2"]))
        off = float(z["off"])
    else:
        t, s = orbit.propagate(s0, t_end, dt, orbit.ForceModel(B=0.0, srp=srp))
        field = _field_from(t, s, T_orb, f107=f107, f107a=f107a, ap=ap)
        for _ in range(iterations):
            fm = orbit.ForceModel(B=B, density=field.density_scalar, srp=srp)
            t, s = orbit.propagate(s0, t_end, dt, fm)
            field = _field_from(t, s, T_orb, f107=f107, f107a=f107a, ap=ap)
        fm = orbit.ForceModel(B=B, density=field.density_scalar, srp=srp)
        t, s = orbit.propagate(s0, t_end, dt, fm)
        stp = max(1, int(round(DT_TAB / dt)))
        off = float(np.max(np.abs(np.linalg.norm(s[::stp, :3], axis=1) - field.rnorm)))
        if use_cache:
            CACHE.mkdir(exist_ok=True)
            np.savez(path, t=t, s=s, t0=field.t0, dt=field.dt, log_rho=field.log_rho, H=field.H,
                     rnorm=field.rnorm, mass_frac=field.mass_frac, T_orb=field.T_orb, phi1=field.phi1,
                     phi2=field.phi2, off=off)
    t1 = np.arange(0.0, t_end + 0.5, 1.0)
    r1, _ = orbit.hermite(t, s[:, :3], s[:, 3:], t1)
    rho1 = field.density(t1, r1)
    frac1 = field.mass_fractions(t1)
    return Truth(h_km, days, t, s, field, B, T_orb, off, t1, rho1, frac1)


# ---------------------------------------------------------------------------------------------
# Scenario cells
# ---------------------------------------------------------------------------------------------
GAUGE_SEED = 10  # K(0) = 1.274, the farthest from 1 among seeds 1-10 (round 2, headline honesty)
POD_SEED = {"good": 11, "cots": 12, "perfect": 13}
MC_SEED = 101
MC_DRAWS = 200
SRP_MODEL_ERR = 0.10
ZR_SEED = 31  # round 3: zero-read noise stream, separate so the gauge noise stream is unchanged
VARIANTS = ("A", "B", "C")  # round 3: A = no mitigation, B = shutter zero-read, C = 2-state [y, c] (stretch)


def _truth_kernel(truth):
    from .anchor import kernel

    r1, v1 = orbit.hermite(truth.t, truth.states[:, :3], truth.states[:, 3:], truth.t1)
    return kernel(r1, v1)


def run_cell(h_km, grade, eps_B=0.0, n_orb=1, days=14.0, use_cache=True, mc_draws=MC_DRAWS,
             composition=True, gauge_seed=GAUGE_SEED, keep_series=False, k_path=None, noise_seed=None,
             pod_seed=None, estimator="inv", beta=None, variant="A", zero_noise=True, n_zero=1, zr_mode="interp",
             tau_model=None, nis_gate=None, gate_action="flag",
             use_effusion: bool = False, recomb_gamma=0.0,
             pumping_C_o=None, pumping_S_g=0.0, pumping_noble_ratio: float = 1.0,
             f107: float = atm.F107, f107a: float | None = None, ap: float = atm.AP):
    """One scenario cell: truth -> gauge -> POD -> anchor -> KF -> metrics.

    estimator="inv" (default, round 2): KF state y = 1/K_eff, measurement z_inv = I_pod/I_gauge,
    rho_cal = rho_meas * y_hat. estimator="ratio" (round 1): state K_eff, measurement z = I_gauge/I_pod.

    Round 3 (docs/round3-offset-spec.md): beta=(beta0, beta1) adds the chamber background
    b(t) = rho_ref (beta0 + beta1 s(t)) to the gauge; variant "A" runs the round-2 estimator unchanged,
    variant "B" subtracts a shutter zero-read b_hat before the anchor and the 30 s product.
    beta=None is the round-2 cell (no new output keys).

    Round 3b (docs/round3b-zero-read-spec.md), variant B only: n_zero closed seconds averaged per zero-read and the
    b_hat estimator zr_mode in gauge.ZR_MODES ("interp" = round 3, "hold", "fit"); "fit" uses the lagged sunlit
    indicator with the ASSUMED lag tau_model (None = gauge.TAU_B, matched to truth). 30 s bins with fewer than
    gauge.MIN_VALID valid samples are gaps (NaN) and are excluded from every metric. n_zero=1, zr_mode="interp"
    reproduces round 3 bit for bit.

    Round 4: nis_gate / gate_action switch on the innovation gate of the scalar filter (filter.run); arcs whose
    normalised innovation exceeds the gate are flagged and the 30 s bins after them are tagged degraded.
    nis_gate=None is the ungated cell (no new output keys). Not available with variant "C" (2-state filter).

    v2 (opt-in, preserves rounds 1-4 bit for bit when defaults are kept):
    use_effusion=True wires gauge.effusion_composition_factor (1/sqrt(m_j) Knudsen chamber physics) with wall
    recombination fraction recomb_gamma and optional orifice conductance pumping_C_o (L/s) + gauge pumping speed
    pumping_S_g (L/s, scalar, dict, or 1-D series). f107/f107a/ap set NRLMSIS 2.0 solar/geomagnetic drivers.
    """
    from scipy.integrate import simpson

    from . import anchor, gauge, metrics, pod
    from . import filter as kf

    if zr_mode not in gauge_modes():
        raise ValueError(f"zr_mode must be one of {gauge_modes()}, got {zr_mode!r}")
    if nis_gate is not None and beta is not None and variant == "C":
        raise ValueError("nis_gate is not available with variant 'C' (the 2-state filter has no innovation gate)")
    v2_active = (use_effusion or pumping_C_o is not None or f107 != atm.F107 or f107a is not None or ap != atm.AP)
    truth = build_truth(h_km, days=days, use_cache=use_cache, f107=f107, f107a=f107a, ap=ap)
    t1, rho1 = truth.t1, truth.rho1
    rng_g = np.random.default_rng(gauge_seed)
    if k_path is None:
        K0 = gauge.draw_k0(rng_g)
        K1 = gauge.k_random_walk(t1, K0, gauge.DRIFT_SIGMA_WEEK, rng_g)
    else:  # shared lot-level K path (F5)
        K1 = np.asarray(k_path)
        K0 = float(K1[0])
    if noise_seed is not None:
        rng_g = np.random.default_rng(noise_seed)
    raw_gain = None
    pumping_dep_mean = None
    if composition:
        if use_effusion:
            raw_gain = gauge.effusion_gain(truth.frac1, gamma=recomb_gamma,
                                           C_o=pumping_C_o, S_g=pumping_S_g, noble_ratio=pumping_noble_ratio)
            g1 = raw_gain / raw_gain[0]
            if pumping_C_o is not None:
                raw_nopump = gauge.effusion_gain(truth.frac1, gamma=recomb_gamma)
                pumping_dep_mean = float(np.mean(raw_gain / raw_nopump))
        else:
            if pumping_C_o is not None:
                raise ValueError("pumping_C_o requires use_effusion=True")
            g1 = gauge.composition_factor(truth.frac1)
            if v2_active:
                s_vec = np.array([gauge.SENSITIVITY[k] for k in atm.SPECIES])
                raw_gain = (truth.frac1 @ s_vec) / truth.frac1.sum(axis=1)
    else:
        g1 = np.ones_like(t1)
    off = None
    if beta is not None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        off = _offset_truth(truth, beta)
    meas1 = gauge.measure(rho1, K1, g1, rng_g, b=None if off is None else off["b1"])
    dens1, skip, bhat1 = meas1, None, None  # what the estimator integrates and bins
    tau_m = gauge.TAU_B if tau_model is None else float(tau_model)
    if off is not None and variant == "B":
        s_model = gauge.sunlit_lag(t1, off["nu1"], tau_m) if zr_mode == "fit" else None
        dens1, skip, bhat1 = gauge.subtract_zero_reads(t1, meas1, off["b1"], np.random.default_rng(ZR_SEED),
                                                       noise=zero_noise, n_zero=n_zero, mode=zr_mode,
                                                       s_model=s_model, return_bhat=True)
    tp, rp, vp = pod.observe(truth.t, truth.states, grade,
                             np.random.default_rng(POD_SEED[grade] if pod_seed is None else pod_seed))
    B_model = truth.B_true * (1 + eps_B)
    cr_model = orbit.C_R * (1 + SRP_MODEL_ERR)
    arc_len = n_orb * truth.T_orb
    a = anchor.compute(t1, dens1, tp, rp, vp, arc_len, B_model, cr_model)
    inv = estimator == "inv"
    zkey = "z_inv" if inv else "z"
    r_std, r_mean = anchor.monte_carlo_R(truth, K1 * g1, arc_len, grade, B_model, cr_model,
                                         n=mc_draws, seed=MC_SEED, which=zkey)
    R = r_std**2
    res2 = None
    if off is not None and variant == "C":
        # 2-state [y, d]: z_inv = y - d q_k, q_k = rho_s W_k / I_gauge,k, rho_s = median rho_meas over the first arc
        rho_s = float(np.median(meas1[t1 <= a["t_end"][0]]))
        q_reg = rho_s * a["W_kernel"] / a["I_gauge"]
        res2 = kf.run2(a["t_end"], a["z_inv"], q_reg, R)
        res_kf = kf.KFResult(res2.t, res2.x[:, 0], res2.P[:, 0, 0])
    else:
        res_kf = kf.run(a["t_end"], a[zkey], R, nis_gate=nis_gate, gate_action=gate_action)

    # truth K_eff per arc: kernel-weighted K*g over the arc, times (1+eps_B)
    w1 = _truth_kernel(truth)
    L = int(round((a["t_end"][0] - a["t_start"][0])))
    idx = (np.arange(len(a["z"])) * L)[:, None] + np.arange(L + 1)[None, :]
    den = simpson((rho1 * w1)[idx], dx=1.0, axis=1)
    keff_true = simpson((K1 * g1 * rho1 * w1)[idx], dx=1.0, axis=1) / den * (1 + eps_B)
    gbar = simpson((g1 * rho1 * w1)[idx], dx=1.0, axis=1) / den

    # 30 s products
    tb, meas_b = gauge.bin_mean(t1, dens1, 30.0, skip=skip, min_valid=None if skip is None else gauge.MIN_VALID)
    valid = np.isfinite(meas_b)  # round 3b: gap bins (fewer than MIN_VALID valid samples) are excluded everywhere
    _, rho_b = gauge.bin_mean(t1, rho1, 30.0)
    xhat_b = res_kf.at(tb)
    rho_cal = meas_b * xhat_b if inv else meas_b / xhat_b
    if res2 is not None:
        rho_cal = rho_cal - res2.at(tb)[:, 1] * rho_s  # y_hat (rho_meas - c_hat) = y_hat rho_meas - d_hat rho_s
    e_rho = rho_cal / rho_b - 1.0
    in_arcs = tb < a["t_end"][-1]
    arc_of_bin = np.clip(np.searchsorted(a["t_start"], tb, side="right") - 1, 0, len(a["z"]) - 1)
    # calibration-factor error: y_hat*K_eff,true - 1 (inv) or K_hat/K_eff,true - 1 (ratio)
    e_k = xhat_b * keff_true[arc_of_bin] - 1.0 if inv else xhat_b / keff_true[arc_of_bin] - 1.0
    t_conv = metrics.convergence_time(tb[in_arcs], e_k[in_arcs], metrics.CONV_TOL)
    converged = not np.isnan(t_conv)
    t_from = t_conv if converged else (days - 7.0) * 86400.0
    acc, prec, nwin = metrics.acc_prec(tb[valid], e_rho[valid], t_from)
    win = (tb >= t_from) & valid
    mean_err = float(np.mean(e_rho[win]))
    acc_uncal = float(abs(np.mean((meas_b / rho_b - 1.0)[win])))  # ground calibration only (K_hat = 1)
    out = {
        "h_km": h_km, "grade": grade, "eps_B": eps_B, "n_orb": n_orb, "days": days,
        "K0": K0, "R_std": r_std, "R_mc_mean": r_mean, "n_arcs": int(len(a["z"])),
        "conv_days": t_conv / 86400.0 if converged else float("nan"), "converged": converged,
        "window_from_days": t_from / 86400.0,
        "accuracy": acc, "precision": prec, "mean_err": mean_err, "n_bins": nwin,
        "resolution_s": float(np.median(np.diff(tb))),
        "estimator": estimator,
        "z_rel_noise_vs_truth": float(np.std(a["z_inv"] * keff_true - 1) if inv else np.std(a["z"] / keff_true - 1)),
        "z_mean_bias": float(np.mean(a["z_inv"] * keff_true - 1) if inv else np.mean(a["z"] / keff_true - 1)),
        "gbar_min": float(gbar.min()), "gbar_max": float(gbar.max()),
        "gbar_max_rate_per_day": float(np.max(np.abs(np.diff(gbar))) / (L / 86400.0)) if len(gbar) > 1 else float("nan"),
        "khat_final_err": float(e_k[in_arcs][-1]),
        "acc_uncal": acc_uncal,
        "ksig_final_rel": float(np.sqrt(res_kf.P[-1]) / res_kf.x[-1]),
    }
    if v2_active:
        out.update({
            "use_effusion": bool(use_effusion),
            "recomb_gamma": float(np.mean(recomb_gamma)) if np.ndim(recomb_gamma) > 0 else float(recomb_gamma),
            "f107": float(f107),
            "f107a": float(f107 if f107a is None else f107a),
            "ap": float(ap),
        })
        if raw_gain is not None:
            out.update({
                "raw_gain_mean": float(np.mean(raw_gain)),
                "raw_gain_min": float(np.min(raw_gain)),
                "raw_gain_max": float(np.max(raw_gain)),
            })
        if pumping_dep_mean is not None:
            out["pumping_depression_mean"] = pumping_dep_mean
    if nis_gate is not None:
        degraded_b = res_kf.degraded_at(tb)
        out.update({"nis_gate": float(nis_gate), "gate_action": gate_action,
                    "n_gated": int(np.sum(res_kf.degraded)), "max_abs_nis": float(np.max(np.abs(res_kf.nis))),
                    "degraded_bin_frac": float(np.mean(degraded_b[valid]))})
    if off is not None:
        out.update(_offset_metrics(t1, tb, e_rho, rho_b, t_from, off, beta, variant, meas1, dens1, skip, valid))
        if variant == "B":
            d1 = (t1 >= 86400.0) & ~skip
            r = ((bhat1 - off["b1"]) / off["rho_ref"])[d1]
            out.update({"n_zero": int(n_zero), "zr_mode": zr_mode, "tau_model": tau_m,
                        "gap_frac": float(np.mean(~valid)),
                        "bhat_rms_rel_d1_14": float(np.sqrt(np.mean(r * r))) if len(r) else float("nan")})
    if res2 is not None:
        c_true = simpson((off["b1"] * w1)[idx], dx=1.0, axis=1) / simpson(w1[idx], dx=1.0, axis=1)
        half = len(res2.t) // 2
        out.update({"c_post_corr_final": float(res2.corr[-1]),
                    "c_post_corr_median_2nd_half": float(np.median(res2.corr[half:])),
                    "c_hat_final_over_rho_ref": float(res2.x[-1, 1] / res2.x[-1, 0] * rho_s / off["rho_ref"]),
                    "c_true_over_rho_ref_mean": float(np.mean(c_true) / off["rho_ref"]),
                    "c_sigma_final_over_rho_ref": float(np.sqrt(res2.P[-1, 1, 1]) / res2.x[-1, 0] * rho_s / off["rho_ref"]),
                    "q_reg_rel_std": float(np.std(q_reg) / np.mean(q_reg))})
    if keep_series:
        out["series"] = {"tb": tb, "e_rho": e_rho, "e_k": e_k, "in_arcs": in_arcs, "rho_b": rho_b,
                         "rho_cal": rho_cal, "meas_b": meas_b, "t_arc": a["t_end"], "z": a["z"], "z_inv": a["z_inv"],
                         "keff_true": keff_true, "gbar": gbar,
                         "khat": 1.0 / res_kf.x if inv else res_kf.x, "ksig": np.sqrt(res_kf.P)}
        if nis_gate is not None:
            out["series"].update({"nis": res_kf.nis, "degraded": res_kf.degraded, "degraded_b": degraded_b})
        if off is not None:
            out["series"].update({"t1": t1, "rho1": rho1, "meas1": meas1, "b1": off["b1"], "nu1": off["nu1"],
                                  "s1": off["s1"]})
            if bhat1 is not None:
                out["series"].update({"bhat1": bhat1, "skip1": skip, "rho_ref": off["rho_ref"]})
    return out


def gauge_modes():
    from . import gauge

    return gauge.ZR_MODES


def _offset_truth(truth, beta):
    """Round 3 truth: sunlit indicator nu (cylindrical shadow) along the 1 Hz truth orbit, its 300 s lag s,
    rho_ref = median rho_true over day 0-1, and b = rho_ref (beta0 + beta1 s)."""
    from . import gauge

    t1 = truth.t1
    r1, _ = orbit.hermite(truth.t, truth.states[:, :3], truth.states[:, 3:], t1)
    nu1 = orbit.shadow_nu(r1, orbit.sun_unit_array(t1))
    s1 = gauge.sunlit_lag(t1, nu1, gauge.TAU_B)
    rho_ref = float(np.median(truth.rho1[t1 < 86400.0]))
    b1 = gauge.offset(s1, rho_ref, float(beta[0]), float(beta[1]))
    return {"nu1": nu1, "s1": s1, "rho_ref": rho_ref, "b1": b1}


def _offset_metrics(t1, tb, e_rho, rho_b, t_from, off, beta, variant, meas1, dens1, skip, valid=None):
    """Round 3 per-cell metrics (spec §4) over the post-convergence window (round 3b: gap bins excluded)."""
    from . import gauge

    _, s_b = gauge.bin_mean(t1, off["s1"], 30.0)
    _, b_b = gauge.bin_mean(t1, off["b1"], 30.0)
    post = tb >= t_from
    if valid is not None:
        post = post & valid
    e, sb, frac = e_rho[post], s_b[post], (b_b / rho_b)[post]
    rp = rho_b[post]

    def am(mask):
        return (float(abs(np.mean(e[mask]))), float(np.std(e[mask]))) if mask.sum() > 1 else (float("nan"),) * 2

    acc_sun, prec_sun = am(sb > 0.5)
    acc_ecl, prec_ecl = am(sb < 0.5)
    q25, q75 = np.quantile(rp, [0.25, 0.75])
    acc_lo, prec_lo = am(rp <= q25)
    acc_hi, prec_hi = am(rp >= q75)
    corr = float(np.corrcoef(e, frac)[0, 1]) if np.std(frac) > 0 else float("nan")
    out = {
        "beta0": float(beta[0]), "beta1": float(beta[1]), "variant": variant, "rho_ref": off["rho_ref"],
        "sunlit_frac": float(np.mean(off["nu1"])),
        "b_over_rho_mean": float(np.mean(frac)), "b_over_rho_max": float(np.max(frac)),
        "acc_sunlit": acc_sun, "prec_sunlit": prec_sun, "acc_eclipse": acc_ecl, "prec_eclipse": prec_ecl,
        "offset_corr": corr,
        "acc_lowrho_q": acc_lo, "prec_lowrho_q": prec_lo, "acc_highrho_q": acc_hi, "prec_highrho_q": prec_hi,
        "mean_err_lowrho_q": float(np.mean(e[rp <= q25])), "mean_err_highrho_q": float(np.mean(e[rp >= q75])),
    }
    if variant == "B":
        bhat1 = meas1 - dens1  # b_hat at every non-skipped second
        _, bhat_b = gauge.bin_mean(t1, bhat1, 30.0, skip=skip, min_valid=gauge.MIN_VALID)
        d = ((bhat_b - b_b) / rho_b)[post]
        out.update({"bhat_err_rel_mean": float(np.mean(d)), "bhat_err_rel_std": float(np.std(d)),
                    "skipped_frac": float(np.mean(skip))})
    return out
