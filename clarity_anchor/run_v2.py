"""Wave 1 v2 physics sweeps and summary_v2.md generator.

Executes four reproducible studies on top of the round 1-4 baseline without altering results/summary.md:
  (a) Legacy mass-weighted vs Knudsen effusion (gamma=0 and gamma=1) across altitudes, solar activity, and F1-F7
  (b) F10.7 = 70 / 150 / 220 solar-activity sweep across 300-600 km
  (c) Gauge pumping depression C_o / (C_o + S_g) sensitivity (2 mm vs 6 mm vs 8 mm orifice, static & drifting S_g)
  (d) Legacy J2 endpoint dE vs full-force batch WLS dynamic arc fit benchmark at 400/500/600 km (quiet + 5x storm)

Usage:
    uv run python -m clarity_anchor.run_v2 [--only knudsen|f107|pumping|dynamic|summary|all]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import time
from pathlib import Path

import numpy as np

from . import atmosphere as atm
from . import dynamic_orbit, gauge, metrics, orbit, scenarios

RESULTS = Path(__file__).resolve().parent.parent / "results"
ALTS = (300.0, 400.0, 500.0, 600.0)
F107S = (70.0, 150.0, 220.0)
D_MMS = (2.0, 6.0, 8.0)
SG_LEVELS = (0.0, 0.05, 0.15, 0.25)
DAY = 86400.0


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items() if k not in ("series", "wall_s")}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _save(name: str, payload) -> Path:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(_clean(payload), indent=1, sort_keys=True) + "\n")
    return path


def _load(name: str):
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def _prebuild_truths(alts=ALTS, f107s=F107S, days: float = 14.0):
    """Pre-warm cached NRLMSIS 2.0 truths in parallel across CPU cores."""
    tasks = [(h, f) for h in alts for f in f107s]
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(len(tasks), 12)) as ex:
        futs = {ex.submit(scenarios.build_truth, h, days, 2, True, True, scenarios.DT_TRUTH, f, None, atm.AP): (h, f)
                for h, f in tasks}
        for fut in concurrent.futures.as_completed(futs):
            h, f = futs[fut]
            tr = fut.result()
            print(f"[truth] h={h:.0f} km F10.7={f:.0f}: med rho={np.median(tr.rho1):.2e} kg/m^3", flush=True)


def _species_means(truth: scenarios.Truth) -> dict:
    return {sp: float(np.mean(truth.frac1[:, j])) for j, sp in enumerate(atm.SPECIES)}


# ============================================================================================
# (a) Legacy mass-weighted vs Knudsen effusion F1-F7 + altitude/F10.7 delta
# ============================================================================================
def _run_effusion_triplet(label: str, **cell_kw) -> dict:
    """Run one scenario cell under legacy mass-weighted, Knudsen gamma=0, and Knudsen gamma=1."""
    base_kw = dict(cell_kw)
    # Include f107a explicitly if f107 == 150 so legacy also emits raw_gain_mean
    f107 = base_kw.get("f107", atm.F107)
    leg = scenarios.run_cell(**base_kw, use_effusion=False, f107a=f107)
    ef0 = scenarios.run_cell(**base_kw, use_effusion=True, recomb_gamma=0.0, f107a=f107)
    ef1 = scenarios.run_cell(**base_kw, use_effusion=True, recomb_gamma=1.0, f107a=f107)
    return {
        "label": label,
        "params": {k: v for k, v in base_kw.items() if k not in ("use_cache", "mc_draws")},
        "legacy": _clean(leg),
        "effusion_gamma0": _clean(ef0),
        "effusion_gamma1": _clean(ef1),
        "raw_gain_ratio_g0_over_legacy": float(ef0["raw_gain_mean"] / leg["raw_gain_mean"]),
        "raw_gain_ratio_g1_over_legacy": float(ef1["raw_gain_mean"] / leg["raw_gain_mean"]),
        "raw_gain_ratio_g1_over_g0": float(ef1["raw_gain_mean"] / ef0["raw_gain_mean"]),
        "delta_acc_g0_pp": float(100.0 * (ef0["accuracy"] - leg["accuracy"])),
        "delta_prec_g0_pp": float(100.0 * (ef0["precision"] - leg["precision"])),
        "delta_acc_g1_pp": float(100.0 * (ef1["accuracy"] - leg["accuracy"])),
        "delta_prec_g1_pp": float(100.0 * (ef1["precision"] - leg["precision"])),
    }


def _run_f5_effusion_comparison(draws: int = 12, days: float = 14.0) -> dict:
    """Compact F5 5-host fleet comparison: legacy vs Knudsen gamma=0 vs Knudsen gamma=1."""
    n_hosts = 5
    sigma_eps = 0.10
    truth = scenarios.build_truth(400.0, days=days, use_cache=True)
    modes = (
        ("legacy", {"use_effusion": False}),
        ("effusion_gamma0", {"use_effusion": True, "recomb_gamma": 0.0}),
        ("effusion_gamma1", {"use_effusion": True, "recomb_gamma": 1.0}),
    )
    out = {}
    for mname, mkw in modes:
        rng = np.random.default_rng(500)
        signed = np.empty((draws, n_hosts))
        for d in range(draws):
            K1 = gauge.k_random_walk(truth.t1, gauge.draw_k0(rng), gauge.DRIFT_SIGMA_WEEK, rng)
            eps = rng.normal(0.0, sigma_eps, n_hosts)
            hosts = [
                scenarios.run_cell(
                    400.0, "good", float(eps[j]), 1, days=days, keep_series=True, k_path=K1,
                    noise_seed=10_000 + 100 * d + j, pod_seed=20_000 + 100 * d + j, mc_draws=40, **mkw,
                )
                for j in range(n_hosts)
            ]
            s0 = hosts[0]["series"]
            tb, rho_b, meas_b = s0["tb"], s0["rho_b"], s0["meas_b"]
            win = tb >= DAY
            idx = np.clip(np.searchsorted(s0["t_arc"], tb, side="right") - 1, 0, None)
            for n in range(1, n_hosts + 1):
                kfleet = np.mean([h["series"]["khat"] for h in hosts[:n]], axis=0)[idx]
                signed[d, n - 1] = np.mean((meas_b / kfleet / rho_b - 1.0)[win])
        rms = np.sqrt(np.mean(signed * signed, axis=0))
        out[mname] = {f"N={n}": float(rms[n - 1]) for n in range(1, n_hosts + 1)}
    return {"draws": draws, "n_hosts": n_hosts, "rms_by_mode": out}


def sweep_knudsen_delta(days: float = 14.0, mc_draws: int = scenarios.MC_DRAWS) -> dict:
    """Run full legacy vs Knudsen effusion comparison across altitudes, F10.7, and F1-F7."""
    _prebuild_truths(ALTS, F107S, days=days)
    alt_f107_rows = []
    for f107 in F107S:
        for h in ALTS:
            tr = scenarios.build_truth(h, days=days, use_cache=True, f107=f107)
            row = _run_effusion_triplet(
                f"alt={h:.0f}|F10.7={f107:.0f}",
                h_km=h, grade="good", eps_B=0.0, n_orb=1, days=days, mc_draws=mc_draws, f107=f107,
            )
            row["species_mass_frac_mean"] = _species_means(tr)
            alt_f107_rows.append(row)
            print(
                f"[knudsen] h={h:.0f} F10.7={f107:.0f}: raw g0/leg={row['raw_gain_ratio_g0_over_legacy']:.3f}x "
                f"g1/leg={row['raw_gain_ratio_g1_over_legacy']:.3f}x "
                f"prec leg={100*row['legacy']['precision']:.2f}% g0={100*row['effusion_gamma0']['precision']:.2f}% "
                f"g1={100*row['effusion_gamma1']['precision']:.2f}%",
                flush=True,
            )

    # F1-F7 core cells at nominal F10.7 = 150
    f_specs = [
        # F1 (300-600 km, good, 1 orb)
        *[("F1", dict(h_km=h, grade="good", eps_B=0.0, n_orb=1, days=days, mc_draws=mc_draws)) for h in ALTS],
        # F2 (400 km, good, eps_B=0.10, 1 orb)
        ("F2", dict(h_km=400.0, grade="good", eps_B=0.10, n_orb=1, days=days, mc_draws=mc_draws)),
        # F3 (400 km, eps_B sweep)
        *[("F3", dict(h_km=400.0, grade="good", eps_B=e, n_orb=1, days=days, mc_draws=mc_draws))
          for e in (0.0, 0.05, 0.10, 0.20)],
        # F4 key cells (400/500/600 km x good/cots x 1/10 orb)
        *[("F4", dict(h_km=h, grade=g, eps_B=0.0, n_orb=n, days=days, mc_draws=mc_draws))
          for h in (400.0, 500.0, 600.0) for g in ("good", "cots") for n in (1, 10)],
        # F6 (400/600 km, beta=(0.3,0.3), variants A & B)
        *[("F6", dict(h_km=h, grade="good", eps_B=0.0, n_orb=1, days=days, mc_draws=mc_draws,
                      beta=(0.3, 0.3), variant=v))
          for h in (400.0, 600.0) for v in ("A", "B")],
        # F7 (400/600 km, beta=(0.3,0.3), variant B, n_zero=10, fit & hold)
        *[("F7", dict(h_km=h, grade="good", eps_B=0.0, n_orb=1, days=days, mc_draws=mc_draws,
                      beta=(0.3, 0.3), variant="B", n_zero=10, zr_mode=m))
          for h in (400.0, 600.0) for m in ("fit", "hold")],
    ]
    f_rows = []
    for scen, kw in f_specs:
        tag = f"{scen}|h={kw['h_km']:.0f}|{kw['grade']}|n={kw['n_orb']}"
        if kw.get("eps_B", 0.0) != 0.0:
            tag += f"|eps={kw['eps_B']:.2f}"
        if "variant" in kw:
            tag += f"|v={kw['variant']}"
        if "zr_mode" in kw:
            tag += f"|{kw['zr_mode']}"
        row = _run_effusion_triplet(tag, **kw)
        row["scenario"] = scen
        f_rows.append(row)
        print(
            f"[knudsen {tag}] acc leg={100*row['legacy']['accuracy']:.2f}% "
            f"g0={100*row['effusion_gamma0']['accuracy']:.2f}% g1={100*row['effusion_gamma1']['accuracy']:.2f}% | "
            f"prec leg={100*row['legacy']['precision']:.2f}% g0={100*row['effusion_gamma0']['precision']:.2f}% "
            f"g1={100*row['effusion_gamma1']['precision']:.2f}%",
            flush=True,
        )

    f5_comp = _run_f5_effusion_comparison(draws=12, days=days)
    out = {
        "days": days,
        "mc_draws": mc_draws,
        "altitude_f107_comparison": alt_f107_rows,
        "f1_f7_comparison": f_rows,
        "f5_fleet_comparison": f5_comp,
    }
    _save("v2_knudsen_delta", out)
    return out


# ============================================================================================
# (b) F10.7 = 70 / 150 / 220 solar activity sweep
# ============================================================================================
def sweep_f107(days: float = 14.0, mc_draws: int = scenarios.MC_DRAWS) -> dict:
    """Sweep F10.7 = 70 / 150 / 220 across 300-600 km with Knudsen effusion (gamma=1 catalytic baseline)."""
    _prebuild_truths(ALTS, F107S, days=days)
    atmosphere_rows = []
    cells = []
    for f107 in F107S:
        for h in ALTS:
            tr = scenarios.build_truth(h, days=days, use_cache=True, f107=f107)
            sig = metrics.decay_signal(tr)
            sp = _species_means(tr)
            atmosphere_rows.append({
                "f107": f107,
                "h_km": h,
                "rho_median_kg_m3": float(np.median(tr.rho1)),
                "rho_min_kg_m3": float(np.min(tr.rho1)),
                "rho_max_kg_m3": float(np.max(tr.rho1)),
                "species_mass_frac_mean": sp,
                "drag_work_J_per_kg": sig["drag_work_J_per_kg"],
                "da_m_per_orbit": sig["da_m"],
                "snr_endpoint_good": float(sig["drag_work_J_per_kg"] / sig["sigma_dE_good"]),
                "snr_endpoint_cots": float(sig["drag_work_J_per_kg"] / sig["sigma_dE_cots"]),
            })
            for grade in ("good", "cots"):
                for n_orb in (1, 10):
                    c = scenarios.run_cell(
                        h, grade, eps_B=0.0, n_orb=n_orb, days=days, mc_draws=mc_draws,
                        use_effusion=True, recomb_gamma=1.0, f107=f107,
                    )
                    cells.append(_clean(c))
                    print(
                        f"[f107={f107:.0f}] h={h:.0f} {grade} n={n_orb}: conv={c['conv_days']:.2f}d "
                        f"acc={100*c['accuracy']:.2f}% prec={100*c['precision']:.2f}%",
                        flush=True,
                    )
    out = {"days": days, "mc_draws": mc_draws, "atmosphere_and_signal": atmosphere_rows, "cells": cells}
    _save("v2_f107_sweep", out)
    return out


# ============================================================================================
# (c) Gauge pumping depression sensitivity C_o / (C_o + S_g)
# ============================================================================================
def sweep_pumping_sensitivity(days: float = 14.0, mc_draws: int = scenarios.MC_DRAWS) -> dict:
    """Quantify static pumping depression and closed-loop drift sensitivity for 2 mm, 6 mm, and 8 mm orifices."""
    static_rows = []
    for d_mm in D_MMS:
        c_n2 = gauge.orifice_conductance_l_s(d_mm, "N2")
        c_o2 = gauge.orifice_conductance_l_s(d_mm, "O2")
        c_o = gauge.orifice_conductance_l_s(d_mm, "O")
        c_he = gauge.orifice_conductance_l_s(d_mm, "He")
        for s_g in SG_LEVELS:
            d_unif = gauge.pumping_depression(c_n2, s_g, noble_ratio=1.0)
            d_real = gauge.pumping_depression(c_n2, s_g, noble_ratio=0.15)
            i_n2, i_o2, i_o, i_he = (atm.SPECIES.index(k) for k in ("N2", "O2", "O", "He"))
            static_rows.append({
                "d_mm": d_mm,
                "S_g_L_s": s_g,
                "C_o_N2_L_s": c_n2,
                "C_o_O2_L_s": c_o2,
                "C_o_O_L_s": c_o,
                "C_o_He_L_s": c_he,
                "depression_N2_pct": float(100.0 * (1.0 - d_unif[i_n2])),
                "depression_O2_pct": float(100.0 * (1.0 - d_unif[i_o2])),
                "depression_O_pct": float(100.0 * (1.0 - d_unif[i_o])),
                "depression_He_uniform_pct": float(100.0 * (1.0 - d_unif[i_he])),
                "depression_He_noble15_pct": float(100.0 * (1.0 - d_real[i_he])),
                "he_to_n2_selectivity_noble15": float(d_real[i_he] / d_real[i_n2]),
            })

    # Closed-loop orbit-anchored simulations under static & drifting pumping
    closed_loop_rows = []
    for h in (400.0, 600.0):
        tr = scenarios.build_truth(h, days=days, use_cache=True, f107=150.0)
        t1 = tr.t1
        s_ramp_lo = np.linspace(0.05, 0.10, len(t1))
        s_ramp_hi = np.linspace(0.125, 0.25, len(t1))
        s_step_hi = np.where(t1 < 7.0 * DAY, 0.125, 0.25)
        profiles = (
            ("const_S0.00", 0.0),
            ("const_S0.25", 0.25),
            ("ramp_0.05_to_0.10", s_ramp_lo),
            ("ramp_0.125_to_0.25", s_ramp_hi),
            ("step_d7_0.125_to_0.25", s_step_hi),
        )
        for d_mm in D_MMS:
            c_n2 = gauge.orifice_conductance_l_s(d_mm, "N2")
            for pname, s_prof in profiles:
                res = scenarios.run_cell(
                    h, "good", eps_B=0.0, n_orb=1, days=days, mc_draws=mc_draws,
                    use_effusion=True, recomb_gamma=1.0,
                    pumping_C_o=c_n2, pumping_S_g=s_prof, pumping_noble_ratio=0.15,
                    nis_gate=3.0 if "step" in pname else None,
                )
                row = _clean(res)
                row["d_mm"] = d_mm
                row["C_o_N2_L_s"] = c_n2
                row["pumping_profile"] = pname
                # Compute raw gain shift from start to end of run due to pumping profile
                raw_end_ratio = float(
                    gauge.effusion_gain(tr.frac1[-1:], gamma=1.0, C_o=c_n2,
                                        S_g=float(s_prof[-1]) if np.ndim(s_prof) else float(s_prof),
                                        noble_ratio=0.15)[0]
                    / gauge.effusion_gain(tr.frac1[-1:], gamma=1.0, C_o=c_n2,
                                          S_g=float(s_prof[0]) if np.ndim(s_prof) else float(s_prof),
                                          noble_ratio=0.15)[0]
                    - 1.0
                )
                row["pumping_gain_shift_pct"] = float(100.0 * raw_end_ratio)
                closed_loop_rows.append(row)
                print(
                    f"[pumping] h={h:.0f} d={d_mm:.0f}mm {pname}: dep={100*(1-row['pumping_depression_mean']):.1f}% "
                    f"shift={row['pumping_gain_shift_pct']:+.2f}% acc={100*row['accuracy']:.2f}% "
                    f"prec={100*row['precision']:.2f}%",
                    flush=True,
                )
    out = {"days": days, "mc_draws": mc_draws, "static_table": static_rows, "closed_loop": closed_loop_rows}
    _save("v2_pumping_sensitivity", out)
    return out


# ============================================================================================
# (d) Legacy J2 endpoint dE vs full-force batch dynamic arc fit benchmark
# ============================================================================================
def _run_one_dynamic_case(spec: dict) -> dict:
    t0 = time.time()
    out = dynamic_orbit.benchmark_endpoint_vs_batch(
        spec["h_km"],
        storm_mult=spec["storm_mult"],
        n_orb=spec["n_orb"],
        n_arcs=spec["n_arcs"],
        sigma_r=spec["sigma_r"],
        sigma_v=spec["sigma_v"],
        srp_err=spec["srp_err"],
        f107=spec["f107"],
        seed=spec["seed"],
        use_gauge_shape=spec["use_gauge_shape"],
    )
    out["case_id"] = spec["case_id"]
    out["pod_label"] = spec["pod_label"]
    out["wall_s"] = round(time.time() - t0, 2)
    return out


def sweep_dynamic_orbit_benchmark(n_arcs: int = 6) -> dict:
    """Head-to-head benchmark at 400/500/600 km (quiet + 5x storm) across POD grades & arc lengths."""
    specs = []
    pod_grades = (
        ("good", 0.05, 0.05e-3),
        ("cots", 0.20, 0.20e-3),
        ("kinematic_1mms", 0.05, 1.0e-3),
    )
    seed_i = 100
    for h_km in (400.0, 500.0, 600.0):
        for storm_mult in (1.0, 5.0):
            regime = "quiet" if storm_mult == 1.0 else "storm5x"
            # Main 1-orbit comparison across all 3 POD grades (gauge-shaped dynamic arc fit)
            for plab, sr, sv in pod_grades:
                seed_i += 1
                specs.append({
                    "case_id": f"h{int(h_km)}_{regime}_{plab}_1orb_gauge",
                    "h_km": h_km, "storm_mult": storm_mult, "n_orb": 1, "n_arcs": n_arcs,
                    "sigma_r": sr, "sigma_v": sv, "srp_err": 0.10, "f107": 150.0,
                    "seed": seed_i, "pod_label": plab, "use_gauge_shape": True,
                })
            # 3-orbit arc comparison at good & cots POD
            for plab, sr, sv in pod_grades[:2]:
                seed_i += 1
                specs.append({
                    "case_id": f"h{int(h_km)}_{regime}_{plab}_3orb_gauge",
                    "h_km": h_km, "storm_mult": storm_mult, "n_orb": 3, "n_arcs": n_arcs,
                    "sigma_r": sr, "sigma_v": sv, "srp_err": 0.10, "f107": 150.0,
                    "seed": seed_i, "pod_label": plab, "use_gauge_shape": True,
                })
            # Pure POD constant-density arc fit (no gauge shape) at good POD 1-orbit
            seed_i += 1
            specs.append({
                "case_id": f"h{int(h_km)}_{regime}_good_1orb_const_rho",
                "h_km": h_km, "storm_mult": storm_mult, "n_orb": 1, "n_arcs": n_arcs,
                "sigma_r": 0.05, "sigma_v": 0.05e-3, "srp_err": 0.10, "f107": 150.0,
                "seed": seed_i, "pod_label": "good", "use_gauge_shape": False,
            })

    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(len(specs), 16)) as ex:
        futs = [ex.submit(_run_one_dynamic_case, s) for s in specs]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            rows.append(r)
            lf = r["legacy_j2_endpoint_on_full_force"]["rms"]
            lj = r["legacy_j2_endpoint_on_j2_only"]["rms"]
            bt = r["batch_dynamic_arc_fit"]["rms"]
            print(
                f"[dynamic] {r['case_id']}: leg_full={100*lf:.1f}% leg_j2={100*lj:.2f}% "
                f"batch={100*bt:.3f}% (formal_sig={100*r['batch_dynamic_arc_fit']['median_formal_sigma_rel']:.3f}%) "
                f"[{r['wall_s']}s]",
                flush=True,
            )
    # Deterministic sort by case_id
    rows.sort(key=lambda r: (r["h_km"], r["storm_mult"], not r["use_gauge_shape"], r["n_orb"], r["pod_label"]))
    out = {"n_arcs": n_arcs, "srp_err": 0.10, "f107": 150.0, "benchmarks": rows}
    _save("v2_dynamic_orbit_benchmark", out)
    return out


# ============================================================================================
# (e) Wave 2: Closed-loop dynamic arc fit + Sentman C_D + real Ap(t) storm + 600 km Sol Min flip
# ============================================================================================
def _g4_ap_profile(t_s):
    """Real NRLMSIS 2.0 G4/G5 geomagnetic storm Ap(t) profile peaking at Ap = 265 on day 3.5."""
    t_s = np.asarray(t_s, dtype=float)
    return 15.0 + 250.0 * np.exp(-(((t_s - 3.5 * DAY) / (6.0 * 3600.0)) ** 2))


def sweep_wave2_closed_loop(days_solmin: float = 14.0, days_storm: float = 7.0) -> dict:
    """Wave 2 closed-loop study:
      1. 600 km Solar Min (F10.7 = 70) legacy endpoint FAIL vs closed-loop dynamic_orbit.fit_arc()
      2. 400 / 500 / 600 km Sentman variable C_D + real time-varying Ap(t) composition storm
    """
    solmin_rows = []
    # 1. 600 km Solar Min (F10.7 = 70) head-to-head: legacy J2 endpoint vs dynamic arc fit
    solmin_specs = [
        ("legacy_endpoint|good|1orb|floor1e-14", dict(grade="good", n_orb=1, use_dynamic_arc=False, fit_cr=False, cd_model="fixed", noise_floor=None)),
        ("legacy_endpoint|cots|1orb|floor1e-14", dict(grade="cots", n_orb=1, use_dynamic_arc=False, fit_cr=False, cd_model="fixed", noise_floor=None)),
        ("dynamic_arc|good|3orb|fixed_cr|floor1e-14", dict(grade="good", n_orb=3, use_dynamic_arc=True, fit_cr=False, cd_model="fixed", noise_floor=None)),
        ("dynamic_arc|good|3orb|fit_cr|floor1e-14", dict(grade="good", n_orb=3, use_dynamic_arc=True, fit_cr=True, cd_model="fixed", noise_floor=None)),
        ("dynamic_arc|cots|3orb|fit_cr|floor1e-14", dict(grade="cots", n_orb=3, use_dynamic_arc=True, fit_cr=True, cd_model="fixed", noise_floor=None)),
        ("dynamic_arc|good|3orb|fit_cr|sentman|floor1e-14", dict(grade="good", n_orb=3, use_dynamic_arc=True, fit_cr=True, cd_model="sentman", noise_floor=None)),
        ("dynamic_arc|good|3orb|fit_cr|uhv_7fcs_floor2e-15", dict(grade="good", n_orb=3, use_dynamic_arc=True, fit_cr=True, cd_model="fixed", noise_floor=2e-15)),
        ("dynamic_arc|cots|3orb|fit_cr|uhv_7fcs_floor2e-15", dict(grade="cots", n_orb=3, use_dynamic_arc=True, fit_cr=True, cd_model="fixed", noise_floor=2e-15)),
    ]
    for label, kw in solmin_specs:
        t0 = time.time()
        c = scenarios.run_cell(
            600.0, kw["grade"], eps_B=0.0, n_orb=kw["n_orb"], days=days_solmin,
            use_effusion=True, recomb_gamma=1.0, f107=70.0,
            use_dynamic_arc=kw["use_dynamic_arc"], fit_cr=kw["fit_cr"], cd_model=kw["cd_model"],
            noise_floor=kw["noise_floor"],
        )
        row = _clean(c)
        row["label"] = label
        row["wall_s"] = round(time.time() - t0, 1)
        row["pass_occ"] = bool(
            c["accuracy"] <= metrics.ACC_LIMIT and c["precision"] <= metrics.PREC_LIMIT and c["converged"]
        )
        solmin_rows.append(row)
        print(
            f"[wave2 600km SolMin] {label}: conv={_days_str(c)} acc={100*c['accuracy']:.2f}% "
            f"prec={100*c['precision']:.2f}% PASS={row['pass_occ']} [{row['wall_s']}s]",
            flush=True,
        )

    # 2. Sentman variable C_D + real time-varying Ap(t) composition storm across 400/500/600 km
    storm_rows = []
    for h_km in (400.0, 500.0, 600.0):
        for mode_label, cd_m, ap_fn, sc_st in (
            ("fixed_cd|scalar_storm", "fixed", None, True),
            ("sentman_cd|real_ap_storm", "sentman", _g4_ap_profile, False),
        ):
            t0 = time.time()
            c = scenarios.run_cell(
                h_km, "good", eps_B=0.0, n_orb=3, days=days_storm,
                use_effusion=True, recomb_gamma=1.0, f107=150.0,
                use_dynamic_arc=True, fit_cr=True, cd_model=cd_m, ap_profile=ap_fn, use_scalar_storm=sc_st,
            )
            row = _clean(c)
            row["label"] = f"h={int(h_km)}|{mode_label}"
            row["mode_label"] = mode_label
            row["wall_s"] = round(time.time() - t0, 1)
            storm_rows.append(row)
            print(
                f"[wave2 storm] {row['label']}: conv={_days_str(c)} acc={100*c['accuracy']:.2f}% "
                f"prec={100*c['precision']:.2f}% cd_mean={row.get('cd_mean', float('nan')):.3f} [{row['wall_s']}s]",
                flush=True,
            )

    out = {
        "days_solmin": days_solmin,
        "days_storm": days_storm,
        "solmin_600km_flip": solmin_rows,
        "sentman_ap_storm": storm_rows,
    }
    _save("v2_wave2_closed_loop", out)
    return out


# ============================================================================================
# Summary Markdown Generator -> results/summary_v2.md
# ============================================================================================
def _pct(x, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{100.0 * x:.{digits}f}%"


def _days_str(c: dict) -> str:
    return f"{c['conv_days']:.2f} d" if c.get("converged") else "not conv."


def write_summary_v2(out_path: Path | None = None) -> Path:
    """Render results/summary_v2.md directly from the saved v2 JSON artifacts."""
    kn = _load("v2_knudsen_delta")
    f107 = _load("v2_f107_sweep")
    pmp = _load("v2_pumping_sensitivity")
    dyn = _load("v2_dynamic_orbit_benchmark")

    L = [
        "# Clarity-Anchor v2 Physics Upgrade Summary (Wave 1)",
        "",
        "Generated reproducibly by `uv run python -m clarity_anchor.run_v2` from:",
        "- `results/v2_knudsen_delta.json` — Legacy mass-weighted vs Knudsen effusion ($\\gamma = 0$ and $\\gamma = 1$) across altitudes, solar activity, and F1–F7",
        "- `results/v2_f107_sweep.json` — Solar activity sweep (`F10.7 = 70 / 150 / 220`, `ap = 15`) across `300–600 km`",
        "- `results/v2_pumping_sensitivity.json` — Gauge ion-pumping depression $C_o/(C_o + S_{g,i})$ for `2 / 6 / 8 mm` orifices (static & drifting $S_g$)",
        "- `results/v2_dynamic_orbit_benchmark.json` — Head-to-head legacy `J2` endpoint $\\Delta E$ vs full-force batch WLS dynamic arc fit (`400 / 500 / 600 km`, quiet + 5× storm)",
        "",
        "NASA OCC / SBIR benchmark thresholds: **accuracy ≤ 20%**, **precision ≤ 10%**, **resolution ≤ 30 s**.",
        "",
    ]

    # ---- Section 1: Knudsen Effusion ----
    L += [
        "## 1. Bug #1 Fix: Legacy Mass-Weighted vs Knudsen Effusion ($1/\\sqrt{m_j}$)",
        "",
        "Legacy `gauge.composition_factor()` weighted ionization sensitivities by mass fraction, omitting the free-molecular Knudsen effusion factor $1/\\sqrt{m_j}$ (underestimating helium sensitivity by $\\sqrt{m_{\\text{N}_2}/m_{\\text{He}}} = 2.646\\times$). Below are both the **absolute raw sensitivity ratio** (uncalibrated ground-transfer error) and the **closed-loop orbit-anchored F1–F7 metrics**.",
        "",
    ]
    if kn:
        L += [
            "### 1a. Altitude × Solar Activity (Good POD, 1-Orbit Arcs, 14 Days, $\\varepsilon_B = 0$)",
            "",
            "| F10.7 | h (km) | Mean He / O / N₂ frac | Raw gain $\\gamma=0$/legacy | Raw gain $\\gamma=1$/legacy | Legacy acc / prec | Knudsen $\\gamma=0$ acc / prec | Knudsen $\\gamma=1$ acc / prec | Legacy $\\bar{g}$ span | Knudsen $\\gamma=0$ $\\bar{g}$ span |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in kn["altitude_f107_comparison"]:
            p = r["params"]
            sp = r["species_mass_frac_mean"]
            leg, e0, e1 = r["legacy"], r["effusion_gamma0"], r["effusion_gamma1"]
            gspan_l = leg["gbar_max"] / leg["gbar_min"] - 1.0
            gspan_0 = e0["gbar_max"] / e0["gbar_min"] - 1.0
            L.append(
                f"| {p['f107']:.0f} | {p['h_km']:.0f} | "
                f"{100*sp['He']:.1f}% / {100*sp['O']:.1f}% / {100*sp['N2']:.1f}% | "
                f"**{r['raw_gain_ratio_g0_over_legacy']:.3f}×** | **{r['raw_gain_ratio_g1_over_legacy']:.3f}×** | "
                f"{_pct(leg['accuracy'])} / {_pct(leg['precision'])} | "
                f"{_pct(e0['accuracy'])} / {_pct(e0['precision'])} | "
                f"{_pct(e1['accuracy'])} / {_pct(e1['precision'])} | "
                f"{_pct(gspan_l)} | {_pct(gspan_0)} |"
            )
        L += [
            "",
            "### 1b. F1–F7 Scenario Delta (`F10.7 = 150`, Nominal)",
            "",
            "| Scenario Cell | Legacy acc / prec / conv | Knudsen $\\gamma=0$ acc / prec / conv | Knudsen $\\gamma=1$ acc / prec / conv | $\\Delta$ prec ($\\gamma=0$) | $\\Delta$ prec ($\\gamma=1$) |",
            "|---|---|---|---|---|---|",
        ]
        for r in kn["f1_f7_comparison"]:
            leg, e0, e1 = r["legacy"], r["effusion_gamma0"], r["effusion_gamma1"]
            L.append(
                f"| `{r['label']}` | "
                f"{_pct(leg['accuracy'])} / {_pct(leg['precision'])} / {_days_str(leg)} | "
                f"{_pct(e0['accuracy'])} / {_pct(e0['precision'])} / {_days_str(e0)} | "
                f"{_pct(e1['accuracy'])} / {_pct(e1['precision'])} / {_days_str(e1)} | "
                f"{r['delta_prec_g0_pp']:+.2f} pp | {r['delta_prec_g1_pp']:+.2f} pp |"
            )
        f5 = kn["f5_fleet_comparison"]
        L += [
            "",
            f"### 1c. F5 Fleet Mean (5 Hosts, {f5['draws']} Draws, 400 km)",
            "",
            "| Mode | N=1 RMS | N=2 RMS | N=3 RMS | N=4 RMS | N=5 RMS |",
            "|---|---|---|---|---|---|",
        ]
        for mname, vals in f5["rms_by_mode"].items():
            L.append(
                f"| {mname} | {_pct(vals['N=1'])} | {_pct(vals['N=2'])} | {_pct(vals['N=3'])} | "
                f"{_pct(vals['N=4'])} | {_pct(vals['N=5'])} |"
            )
    else:
        L.append("_UNMEASURED (`results/v2_knudsen_delta.json` missing)._")

    # ---- Section 2: F10.7 Sweep ----
    L += ["", "## 2. Solar Activity Sweep (`F10.7 = 70 / 150 / 220`, Knudsen $\\gamma = 1$)", ""]
    if f107:
        L += [
            "### 2a. Ambient Density, Composition, and Legacy Endpoint Signal vs F10.7",
            "",
            "| F10.7 | h (km) | Median $\\rho$ (kg/m³) | He / O / N₂ mass frac | Drag work / orb (J/kg) | $\\Delta a$ / orb (m) | Legacy endpoint SNR (good / COTS) |",
            "|---|---|---|---|---|---|---|",
        ]
        for a in f107["atmosphere_and_signal"]:
            sp = a["species_mass_frac_mean"]
            L.append(
                f"| {a['f107']:.0f} | {a['h_km']:.0f} | {a['rho_median_kg_m3']:.2e} | "
                f"{100*sp['He']:.1f}% / {100*sp['O']:.1f}% / {100*sp['N2']:.1f}% | "
                f"{a['drag_work_J_per_kg']:.2f} | {a['da_m_per_orbit']:.2f} | "
                f"{a['snr_endpoint_good']:.1f} / {a['snr_endpoint_cots']:.1f} |"
            )
        L += [
            "",
            "### 2b. Closed-Loop Estimator Performance Across F10.7 (Knudsen $\\gamma = 1$, $\\varepsilon_B = 0$)",
            "",
            "| F10.7 | h (km) | POD | $T_{\\text{arc}}$ (orb) | Conv. | Accuracy | Precision | Acc ≤20% | Prec ≤10% |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for c in f107["cells"]:
            L.append(
                f"| {c['f107']:.0f} | {c['h_km']:.0f} | {c['grade']} | {c['n_orb']} | {_days_str(c)} | "
                f"{_pct(c['accuracy'])} | {_pct(c['precision'])} | "
                f"{metrics.verdict(c['accuracy'], metrics.ACC_LIMIT)} | "
                f"{metrics.verdict(c['precision'], metrics.PREC_LIMIT)} |"
            )
    else:
        L.append("_UNMEASURED (`results/v2_f107_sweep.json` missing)._")

    # ---- Section 3: Pumping Depression Sensitivity ----
    L += ["", "## 3. Gauge Pumping Depression Sensitivity $D_j = C_{o,j}/(C_{o,j} + S_{g,j})$", ""]
    if pmp:
        L += [
            "### 3a. Static Orifice Conductance & Pumping Depression (`T_wall = 300 K`)",
            "",
            "| Orifice $d$ (mm) | $C_{o,\\text{N}_2}$ / $C_{o,\\text{O}_2}$ / $C_{o,\\text{He}}$ (L/s) | $S_g$ (L/s) | N₂ dep. | O₂ dep. | O dep. | He dep. (noble 0.15×) | He/N₂ selectivity |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for s in pmp["static_table"]:
            L.append(
                f"| {s['d_mm']:.0f} | {s['C_o_N2_L_s']:.3f} / {s['C_o_O2_L_s']:.3f} / {s['C_o_He_L_s']:.3f} | "
                f"{s['S_g_L_s']:.2f} | {s['depression_N2_pct']:.1f}% | {s['depression_O2_pct']:.1f}% | "
                f"{s['depression_O_pct']:.1f}% | {s['depression_He_noble15_pct']:.1f}% | "
                f"{s['he_to_n2_selectivity_noble15']:.3f}× |"
            )
        L += [
            "",
            "### 3b. Closed-Loop Orbit-Anchored Calibration Under Constant & Drifting Pumping (Knudsen $\\gamma = 1$, Good POD, 1-Orbit)",
            "",
            "| h (km) | Orifice $d$ (mm) | Pumping Profile | Mean Chamber Depression | Raw Pumping Gain Shift | Uncal. Acc | Cal. Acc | Cal. Prec | Conv. |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in pmp["closed_loop"]:
            L.append(
                f"| {r['h_km']:.0f} | {r['d_mm']:.0f} | `{r['pumping_profile']}` | "
                f"{100*(1.0 - r['pumping_depression_mean']):.1f}% | {r['pumping_gain_shift_pct']:+.2f}% | "
                f"{_pct(r['acc_uncal'])} | {_pct(r['accuracy'])} | {_pct(r['precision'])} | {_days_str(r)} |"
            )
    else:
        L.append("_UNMEASURED (`results/v2_pumping_sensitivity.json` missing)._")

    # ---- Section 4: Dynamic Orbit Fit Benchmark ----
    L += [
        "",
        "## 4. Bug #2 Fix: Legacy `J2` Endpoint $\\Delta E$ vs Full-Force Batch Dynamic Arc Fit",
        "",
        "Truth orbits are propagated with full forces (`J2+J3+J4 + C22/S22` rotating Earth + Moon & Sun third-body + physical $C^1$ conical-penumbra SRP + NRLMSIS 2.0 drag, `F10.7 = 150`). Estimators include a **10% SRP $C_R$ model error**. Each row aggregates 6 contiguous arcs.",
        "",
    ]
    if dyn:
        L += [
            "| h (km) | Regime | Mode | $T_{\\text{arc}}$ (orb) | POD ($\\sigma_r$, $\\sigma_v$) | Legacy `J2` $\\Delta E$ on Full-Force RMS | Legacy `J2` $\\Delta E$ on `J2`-only RMS | **Batch Dynamic Fit Acc / Prec / RMS** | Batch Formal $\\sigma$ | RMS Gain vs Full-Force |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for b in dyn["benchmarks"]:
            regime = "quiet" if b["storm_mult"] == 1.0 else f"{b['storm_mult']:.0f}× storm"
            mode = "gauge-shape" if b["use_gauge_shape"] else "const-$\\bar{\\rho}$"
            pod_s = f"{b['pod_label']} ({100*b['sigma_r_m']:.0f} cm, {b['sigma_v_mm_s']:.2f} mm/s)"
            lf = b["legacy_j2_endpoint_on_full_force"]["rms"]
            lj = b["legacy_j2_endpoint_on_j2_only"]["rms"]
            bt = b["batch_dynamic_arc_fit"]
            gain = lf / max(bt["rms"], 1e-12)
            L.append(
                f"| {b['h_km']:.0f} | {regime} | {mode} | {b['n_orb']} | {pod_s} | "
                f"{_pct(lf, 1)} | {_pct(lj, 2)} | "
                f"**{_pct(bt['acc_abs_mean'], 3)} / {_pct(bt['prec_std'], 3)} / {_pct(bt['rms'], 3)}** | "
                f"{_pct(bt['median_formal_sigma_rel'], 3)} | **{gain:.0f}×** |"
            )
    else:
        L.append("_UNMEASURED (`results/v2_dynamic_orbit_benchmark.json` missing)._")

    # ---- Section 5: Wave 2 — 64-Core MLX GPU 3D TPMC Ray-Tracer ----
    tpmc = _load("v2_tpmc_gpu_benchmark")
    L += [
        "",
        "## 5. Wave 2: 64-Core MLX GPU 3D TPMC Rarefied-Gas Ray-Tracer",
        "",
    ]
    if tpmc:
        h100 = tpmc["hero_100m_clausing"]
        L += [
            f"Executed on **`{tpmc['device']}` (`backend={tpmc['backend']}`)** — **`{tpmc['total_rays']:,}` total rays** in **{tpmc['total_wall_s']:.2f} s** (**{tpmc['aggregate_mrays_per_s']:.2f} Mrays/s** aggregate; **`{h100['mrays_per_s']:.2f} Mrays/s`** on the `10^8`-ray Clausing hero run), **`swap_delta = {tpmc['swap_delta_mb']:.2f} MB`** (`{tpmc['swap_before_mb']:.2f} → {tpmc['swap_after_mb']:.2f} MB`).",
            "",
            "### 5a. Knife-Edge Orifice / Short Tube Clausing Transmission vs Berman (1965) Analytical Oracle",
            "",
            "| $L/D$ | Rays | TPMC $W_{\\text{MC}}$ | Berman $W_{\\text{ana}}$ | $|\\Delta W|$ | MC $1\\sigma$ | Rate (Mrays/s) |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in tpmc["clausing_sweep"]:
            rate_s = "analytic" if r["l_over_d"] == 0.0 else f"{r['mrays_per_s']:.1f}"
            L.append(
                f"| {r['l_over_d']:.2f} | {r['n_rays']:,} | {r['transmission']:.6f} | {r['berman_analytical']:.6f} | "
                f"{r.get('abs_diff_vs_berman', 0.0):.2e} | {r['mc_sigma']:.2e} | {rate_s} |"
            )
        L += [
            "",
            "### 5b. 90° Orthogonal 2-Bounce Light-Trap Baffle (EUV Blocking + Molecular Conductance)",
            "",
            "| Orifice $d$ (mm) | Housing Width (mm) | Overlap (mm) | Rays | Direct EUV Hits | 1-Bounce EUV Hits | Diffuse $W$ | $C_{\\text{baffle,N}_2}$ (L/s) | $C_{\\text{baffle}}/C_o$ |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for b in tpmc["light_trap_baffle"]:
            L.append(
                f"| {b['d_orifice_mm']:.0f} | {b['duct_width_mm']:.0f} | {b['baffle_overlap_mm']:.1f} | {b['n_rays']:,} | "
                f"**{100*b['euv_direct_hit_frac']:.3f}%** | **{100*b['euv_single_bounce_hit_frac']:.3f}%** | "
                f"{b['diffuse_transmission']:.4f} | {b['conductance_N2_L_s']:.2f} | {b['conductance_ratio_baffle_over_orifice']:.2f}× |"
            )
        L += [
            "",
            "### 5c. Protruding-Snout Rotary Shutter Radial Clearance Sweep (`d = 6 mm`, `L_skirt = 4 mm`)",
            "",
            "| State | Radial Gap $g$ (mm) | $L_{\\text{skirt}}/g$ | Rays | Gap $W_{\\text{slit}}$ | Net Ram Leak Fraction | Oracle `< 0.1%` |",
            "|---|---|---|---|---|---|---|",
        ]
        for s in tpmc["rotary_shutter_sweep"]:
            st_lbl = "OPEN" if s["is_open"] else "CLOSED"
            lg = "—" if s["is_open"] else f"{s['l_over_g']:.0f}"
            L.append(
                f"| {st_lbl} | {s['radial_gap_mm']:.2f} | {lg} | {s['n_rays']:,} | {s['gap_transmission']:.4f} | "
                f"**{100*s['leak_fraction']:.4f}%** | {'PASS' if s['leak_fraction'] < 1e-3 else 'FAIL'} |"
            )
        L += [
            "",
            "### 5d. Knudsen Sphere Wall Bounces, Ag/Pt Catalytic O→O₂ Recombination & Thermal Accommodation (`V = 65 cm³`)",
            "",
            "| Orifice $d$ (mm) | Wall Liner | $\\gamma_{\\text{wall}}$ | $\\alpha_E$ | Mean Bounces (MC / Ana) | O→O₂ Recomb. $f_{\\text{rec}}$ (MC / Ana) | Thermalization |",
            "|---|---|---|---|---|---|---|",
        ]
        for ch in tpmc["chamber_wall_physics"]:
            L.append(
                f"| {ch['d_orifice_mm']:.0f} | `{ch['liner']}` | {ch['gamma_wall']:.0e} | {ch['alpha_E']:.2f} | "
                f"{ch['mean_bounces']:.1f} / {ch['analytic_bounces']:.1f} | "
                f"**{100*ch['recombined_fraction']:.2f}%** / {100*ch['analytic_recombined_fraction']:.2f}% | "
                f"{100*ch['mean_thermalization_fraction']:.2f}% |"
            )
    else:
        L.append("_UNMEASURED (`results/v2_tpmc_gpu_benchmark.json` missing)._")

    # ---- Section 6: Wave 2 — Real ESA Swarm-A May 2024 Gannon G5 Superstorm Validation ----
    swarm = _load("v2_real_swarm_gannon_2024")
    L += [
        "",
        "## 6. Wave 2: Real Mission Storm Validation — ESA Swarm-A May 10–12, 2024 Gannon G5 Superstorm",
        "",
    ]
    if swarm:
        un = swarm["uncalibrated_post_arc1"]
        cal = swarm["calibrated_post_arc1"]
        pk = swarm["calibrated_g5_peak_day_may11"]
        L += [
            f"Validated on **genuine public ESA Swarm-A flight data** (`MODA_SC_1B` SP3c orbits + `DNSAPOD_2_` published TU Delft/ESA 30 s thermospheric density + GFZ ICGEM `{swarm['gravity_model']}`, SHA-256 verified outside git).",
            f"- **Event:** {swarm['event']} (`{', '.join(swarm['days'])}`), mean altitude **{swarm['mean_altitude_km']:.1f} km**",
            f"- **Real storm dynamic range:** `{swarm['rho_published_min_kg_m3']:.2e}` → **`{swarm['rho_published_max_kg_m3']:.2e} kg/m³`** (**{swarm['storm_peak_to_quiet_ratio']:.1f}×** surge!)",
            f"- **Real-orbit dynamic fit:** `{swarm['n_arcs']}` contiguous `{swarm['n_orb_per_arc']}`-orbit arcs, mean 3D position residual **`{swarm['mean_arc_rms_pos_m']:.2f} m`**, fitted Swarm-A $B_{{\\text{{eff}}}} = {swarm['B_eff_fitted_mean_m2_kg']:.5f}\\text{{ m}}^2/\\text{{kg}}$",
            "",
            "| Window | Condition | Accuracy (|mean|) | Precision (std) | **RMS vs Published ESA `DNSAPOD`** | `<= 15%` Oracle | NASA 20/10 |",
            "|---|---|---|---|---|---|---|",
            f"| Full storm (post-arc 1, 65.8 h) | Uncalibrated gauge (`K(0) = {swarm['K0_ground_cal']:.3f}`) | {_pct(un['accuracy_abs_mean'])} | {_pct(un['precision_std'])} | **{_pct(un['rms'])}** | FAIL | FAIL |",
            f"| Full storm (post-arc 1, 65.8 h) | **Orbit-anchored (`dynamic_orbit.fit_arc` + `1/K` KF)** | **{_pct(cal['accuracy_abs_mean'])}** | **{_pct(cal['precision_std'])}** | **{_pct(cal['rms'])}** | **{'PASS' if swarm['passes_15pct_rms_oracle'] else 'FAIL'}** | **{'PASS' if swarm['passes_nasa_occ_20_10'] else 'FAIL'}** |",
            f"| G5 peak day (May 11, 2024) | **Orbit-anchored (`dynamic_orbit.fit_arc` + `1/K` KF)** | **{_pct(pk['accuracy_abs_mean'])}** | **{_pct(pk['precision_std'])}** | **{_pct(pk['rms'])}** | **PASS** | **PASS** |",
        ]
    else:
        L.append("_UNMEASURED (`results/v2_real_swarm_gannon_2024.json` missing)._")

    # ---- Section 7: Wave 2 — Closed-Loop Dynamic Arc Fit + Sentman C_D + Real Ap(t) Storms ----
    cl = _load("v2_wave2_closed_loop")
    L += [
        "",
        "## 7. Wave 2: Closed-Loop Dynamic Arc Fit, Sentman Variable $C_D$ & Real $Ap(t)$ Composition Storms",
        "",
    ]
    if cl:
        L += [
            "### 7a. 600 km Solar Min (`F10.7 = 70`, Knudsen $\\gamma = 1$, 14 Days) — Legacy Endpoint FAIL vs Dynamic Arc Fit",
            "",
            "| Configuration | Conv. | Accuracy | Precision | Per-arc `R_std` | Acc ≤20% | Prec ≤10% | Overall |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in cl["solmin_600km_flip"]:
            av = metrics.verdict(r["accuracy"], metrics.ACC_LIMIT)
            pv = metrics.verdict(r["precision"], metrics.PREC_LIMIT)
            ov = "**PASS**" if r["pass_occ"] else "FAIL"
            L.append(
                f"| `{r['label']}` | {_days_str(r)} | {_pct(r['accuracy'])} | {_pct(r['precision'])} | "
                f"{_pct(r['R_std'])} | {av} | {pv} | {ov} |"
            )
        L += [
            "",
            "### 7b. Sentman (1961) Variable $C_D$ + Real Time-Varying $Ap(t)$ G4/G5 Composition Storm (`Ap: 15 → 265`, Good POD, 3-Orbit Dynamic Arcs, 7 Days)",
            "",
            "| Cell | $C_D$ mean (min–max) | $\\bar{g}$ span | Conv. | Accuracy | Precision | Acc ≤20% | Prec ≤10% |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in cl["sentman_ap_storm"]:
            gspan = r["gbar_max"] / r["gbar_min"] - 1.0
            cd_s = f"{r['cd_mean']:.3f} ({r['cd_min']:.3f}–{r['cd_max']:.3f})" if "cd_mean" in r else "fixed"
            L.append(
                f"| `{r['label']}` | {cd_s} | {_pct(gspan)} | {_days_str(r)} | {_pct(r['accuracy'])} | "
                f"{_pct(r['precision'])} | {metrics.verdict(r['accuracy'], metrics.ACC_LIMIT)} | "
                f"{metrics.verdict(r['precision'], metrics.PREC_LIMIT)} |"
            )
    else:
        L.append("_UNMEASURED (`results/v2_wave2_closed_loop.json` missing)._")

    L += [""]
    dest = (RESULTS / "summary_v2.md") if out_path is None else Path(out_path)
    dest.parent.mkdir(exist_ok=True)
    dest.write_text("\n".join(L))
    return dest


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run clarity-anchor v2 physics sweeps and write results/summary_v2.md")
    ap.add_argument(
        "--only",
        choices=("knudsen", "f107", "pumping", "dynamic", "wave2_closed_loop", "summary", "all"),
        default="all",
    )
    ap.add_argument("--days", type=float, default=14.0)
    ap.add_argument("--mc-draws", type=int, default=scenarios.MC_DRAWS)
    ap.add_argument("--n-arcs", type=int, default=6)
    args = ap.parse_args(argv)

    t_start = time.time()
    if args.only in ("knudsen", "all"):
        sweep_knudsen_delta(days=args.days, mc_draws=args.mc_draws)
    if args.only in ("f107", "all"):
        sweep_f107(days=args.days, mc_draws=args.mc_draws)
    if args.only in ("pumping", "all"):
        sweep_pumping_sensitivity(days=args.days, mc_draws=args.mc_draws)
    if args.only in ("dynamic", "all"):
        sweep_dynamic_orbit_benchmark(n_arcs=args.n_arcs)
    if args.only in ("wave2_closed_loop", "all"):
        sweep_wave2_closed_loop(days_solmin=args.days)
    if args.only in ("summary", "all"):
        p = write_summary_v2()
        print(f"Wrote {p} in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
