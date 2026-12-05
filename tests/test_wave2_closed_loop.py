"""Wave 2 tests for closed-loop dynamic arc fit, Sentman variable C_D, and time-varying Ap(t) composition storms."""
from __future__ import annotations

import math

import numpy as np
import pytest

from clarity_anchor import atmosphere as atm
from clarity_anchor import orbit, scenarios


# ============================================================================================
# [contract] Sentman (1961) variable free-molecular drag coefficient C_D
# ============================================================================================
def test_contract_sentman_cd_physics_and_limits():
    """[contract] Sentman C_D approaches 2 in cold hyperthermal limit and increases with lower mass / lower alpha_E."""
    m_o = atm.SPECIES_MASS["O"]
    m_he = atm.SPECIES_MASS["He"]
    # Cold hyperthermal limit: v=20 km/s, T_inf=100 K, alpha_E=1, T_w=10 K -> C_D -> 2.0
    cd_lim = orbit.sentman_cd(20_000.0, 100.0, m_o, alpha_E=1.0, T_wall=10.0)
    assert cd_lim == pytest.approx(2.0, abs=0.05)

    # Typical 400 km O-dominated vs 600 km He-rich
    cd_400 = orbit.sentman_cd(7670.0, 950.0, m_o, alpha_E=0.90, T_wall=300.0)
    cd_he = orbit.sentman_cd(7560.0, 950.0, m_he, alpha_E=0.90, T_wall=300.0)
    cd_low_a = orbit.sentman_cd(7670.0, 950.0, m_o, alpha_E=0.50, T_wall=300.0)
    assert 2.1 < cd_400 < 2.8
    assert cd_he > cd_400  # lower speed ratio s -> higher C_D
    assert cd_low_a > cd_400  # lower thermal accommodation -> hotter reflected molecules -> higher C_D

    # Vectorized inputs work identically
    arr = orbit.sentman_cd(np.array([7670.0, 7560.0]), np.array([950.0, 950.0]), np.array([m_o, m_he]))
    assert np.allclose(arr, [cd_400, cd_he], rtol=1e-14)


@pytest.mark.parametrize(
    "kw",
    [
        {"v_rel": 0.0, "T_inf": 900.0, "mean_mass_kg": atm.SPECIES_MASS["O"]},
        {"v_rel": float("nan"), "T_inf": 900.0, "mean_mass_kg": atm.SPECIES_MASS["O"]},
        {"v_rel": 7600.0, "T_inf": -100.0, "mean_mass_kg": atm.SPECIES_MASS["O"]},
        {"v_rel": 7600.0, "T_inf": 900.0, "mean_mass_kg": 0.0},
        {"v_rel": 7600.0, "T_inf": 900.0, "mean_mass_kg": atm.SPECIES_MASS["O"], "alpha_E": 0.0},
        {"v_rel": 7600.0, "T_inf": 900.0, "mean_mass_kg": atm.SPECIES_MASS["O"], "alpha_E": 1.2},
        {"v_rel": 7600.0, "T_inf": 900.0, "mean_mass_kg": atm.SPECIES_MASS["O"], "T_wall": float("inf")},
    ],
)
def test_contract_sentman_cd_rejects_hostile_inputs(kw):
    with pytest.raises(ValueError):
        orbit.sentman_cd(**kw)


# ============================================================================================
# [contract] Time-varying Ap(t) real NRLMSIS 2.0 composition storm
# ============================================================================================
def test_contract_msis_ap_profile_drives_real_composition_and_temperature_storm():
    """[contract] Time-varying Ap(t) raises density, T_inf, and N2/O mass ratio in NRLMSIS 2.0."""
    r = np.tile(np.array([[orbit.R_E + 400e3, 0.0, 0.0]]), (3, 1))
    t = np.array([0.0, 0.0, 0.0])
    ap_storm = np.array([10.0, 250.0, 10.0])
    rho, sp, temp = atm.msis_eval(t, r, f107=150.0, ap_profile=ap_storm, return_temp=True)
    assert rho[1] > 1.3 * rho[0]
    assert temp[1] > temp[0] + 50.0
    # Real storm composition: N2/O ratio increases during geomagnetic heating at 400 km
    n2_over_o = (sp["N2"] * atm.SPECIES_MASS["N2"]) / (sp["O"] * atm.SPECIES_MASS["O"])
    assert n2_over_o[1] > n2_over_o[0]

    # Hostile negative or NaN Ap profile fails fast
    with pytest.raises(ValueError):
        atm.msis_eval(t, r, ap_profile=np.array([10.0, -5.0, 10.0]))
    with pytest.raises(ValueError):
        atm.msis_eval(t, r, ap_profile=np.array([10.0, float("nan"), 10.0]))


# ============================================================================================
# [contract] Closed-loop use_dynamic_arc + Sentman C_D + real Ap(t) storm in scenarios.run_cell
# ============================================================================================
def test_contract_run_cell_closed_loop_dynamic_arc_and_sentman_cd():
    """[contract] Closed-loop dynamic_orbit.fit_arc + Sentman C_D + Ap(t) storm converges cleanly in run_cell."""
    def storm_ap(t_s):
        t_s = np.asarray(t_s, dtype=float)
        return 12.0 + 220.0 * np.exp(-(((t_s - 0.5 * 86400.0) / 10800.0) ** 2))

    res = scenarios.run_cell(
        400.0, "good", eps_B=0.0, n_orb=1, days=0.6, use_cache=False, mc_draws=10,
        use_effusion=True, recomb_gamma=1.0,
        use_dynamic_arc=True, cd_model="sentman", ap_profile=storm_ap, use_scalar_storm=False,
    )
    assert res["use_dynamic_arc"] is True
    assert res["cd_model"] == "sentman"
    assert 2.0 < res["cd_mean"] < 3.2
    assert res["cd_max"] > res["cd_min"]  # Sentman C_D actually varied over orbit & storm!
    assert res["converged"] is True
    assert res["accuracy"] < 0.05
    assert res["precision"] < 0.05

    with pytest.raises(ValueError, match="cd_model"):
        scenarios.run_cell(400.0, "good", days=0.2, use_cache=False, cd_model="bogus")


def test_contract_fit_cr_eliminates_srp_model_bias_at_600km_solmin():
    """[contract] Co-estimating cr_scale with fit_cr=True removes 10% SRP bias at 600 km Solar Min."""
    from clarity_anchor import dynamic_orbit

    h_m = 600e3
    rho_solmin = 2.2e-14
    B = orbit.b_true(h_m)
    s0 = orbit.circular_state(h_m, inc_deg=87.0)
    T = orbit.kepler_period(h_m)
    t_obs = np.arange(0.0, 3.0 * T + 0.5, 10.0)

    fm_true = dynamic_orbit.FullForceModel(B=B, density=lambda t, x, y, z: rho_solmin, srp=True, cr=orbit.C_R)
    _, states = dynamic_orbit.propagate(s0, t_obs, fm_true, rtol=1e-11, atol=1e-11)

    # Estimator has 10% wrong C_R and 25% wrong initial alpha
    fm_est = dynamic_orbit.FullForceModel(B=B, density=lambda t, x, y, z: rho_solmin, srp=True, cr=orbit.C_R * 1.10)
    res_co = dynamic_orbit.fit_arc(t_obs, states[:, :3], fm_est, sigma_r=0.05, alpha_init=1.25, fit_cr=True)
    assert res_co.converged is True
    assert res_co.alpha_hat == pytest.approx(1.0, rel=5e-3)
    assert res_co.cr_scale_hat == pytest.approx(1.0 / 1.10, rel=5e-3)

