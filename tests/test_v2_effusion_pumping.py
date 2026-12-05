"""Wave 1 v2 tests: Knudsen effusion wiring in scenarios, pumping depression, and F10.7 sweeps.

Follows LINC Design by Contract: [contract] tests for physics/numerical invariants,
hostile-input rejection (NaN/±Inf/negative/out-of-range), and Hypothesis property tests.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from clarity_anchor import atmosphere as atm
from clarity_anchor import gauge, scenarios
from clarity_anchor.atmosphere import SPECIES, SPECIES_MASS


def _pure(species: str) -> np.ndarray:
    return np.array([[1.0 if s == species else 0.0 for s in SPECIES]])


# ============================================================================================
# [contract] Orifice conductance and pumping depression C_o / (C_o + S_g)
# ============================================================================================
def test_contract_orifice_conductance_scales_with_area_and_inv_sqrt_mass():
    """[contract] C_o = (1/4) A_o v_bar W scales as d^2, sqrt(T), W, and 1/sqrt(m_j)."""
    c2_n2 = gauge.orifice_conductance_l_s(2.0, "N2", T_wall=300.0)
    c6_n2 = gauge.orifice_conductance_l_s(6.0, "N2", T_wall=300.0)
    c8_n2 = gauge.orifice_conductance_l_s(8.0, "N2", T_wall=300.0)
    c2_o2 = gauge.orifice_conductance_l_s(2.0, "O2", T_wall=300.0)
    c2_he = gauge.orifice_conductance_l_s(2.0, "He", T_wall=300.0)

    # Matches 4-model audit values: 2 mm orifice -> C_N2 ~ 0.374 L/s, C_O2 ~ 0.350 L/s
    assert c2_n2 == pytest.approx(0.374, rel=0.01)
    assert c2_o2 == pytest.approx(0.350, rel=0.01)
    assert c6_n2 == pytest.approx(9.0 * c2_n2, rel=1e-12)
    assert c8_n2 == pytest.approx(16.0 * c2_n2, rel=1e-12)
    assert c2_he / c2_n2 == pytest.approx(math.sqrt(SPECIES_MASS["N2"] / SPECIES_MASS["He"]), rel=1e-12)
    assert gauge.orifice_conductance_l_s(2.0, "N2", T_wall=600.0) == pytest.approx(math.sqrt(2.0) * c2_n2, rel=1e-12)
    assert gauge.orifice_conductance_l_s(2.0, "N2", clausing=0.5) == pytest.approx(0.5 * c2_n2, rel=1e-12)


@pytest.mark.parametrize(
    "kw",
    [
        {"d_mm": 0.0},
        {"d_mm": -2.0},
        {"d_mm": float("nan")},
        {"d_mm": float("inf")},
        {"d_mm": True},
        {"d_mm": 2.0, "species": "Ar"},
        {"d_mm": 2.0, "T_wall": 0.0},
        {"d_mm": 2.0, "T_wall": float("nan")},
        {"d_mm": 2.0, "clausing": 0.0},
        {"d_mm": 2.0, "clausing": 1.05},
        {"d_mm": 2.0, "clausing": float("nan")},
    ],
)
def test_contract_orifice_conductance_rejects_hostile_inputs(kw):
    """[contract] Hostile orifice conductance arguments fail fast with ValueError."""
    with pytest.raises(ValueError):
        gauge.orifice_conductance_l_s(**kw)


def test_contract_pumping_depression_exact_formula():
    """[contract] Pumping depression is D_j = C_{o,j} / (C_{o,j} + S_{g,j}) with C_{o,j} = C_o * sqrt(m_N2/m_j)."""
    c_o = 0.374  # L/s N2 (2 mm orifice)
    s_g = 0.25   # L/s
    d = gauge.pumping_depression(c_o, s_g, noble_ratio=1.0)
    assert d.shape == (len(SPECIES),)
    for j, sp in enumerate(SPECIES):
        c_j = c_o * math.sqrt(SPECIES_MASS["N2"] / SPECIES_MASS[sp])
        assert d[j] == pytest.approx(c_j / (c_j + s_g), rel=1e-14)
    # 2 mm orifice with S_g=0.25 L/s gives ~40% N2 depression (D_N2 ~ 0.599)
    assert 0.55 < d[SPECIES.index("N2")] < 0.65

    # Zero pumping -> exactly 1 for all species
    assert np.all(gauge.pumping_depression(c_o, 0.0) == 1.0)

    # With noble_ratio=0.15, He has much less pumping depression than N2
    d_noble = gauge.pumping_depression(c_o, s_g, noble_ratio=0.15)
    c_he = c_o * math.sqrt(SPECIES_MASS["N2"] / SPECIES_MASS["He"])
    assert d_noble[SPECIES.index("He")] == pytest.approx(c_he / (c_he + 0.15 * s_g), rel=1e-14)
    assert d_noble[SPECIES.index("He")] > d[SPECIES.index("He")]


def test_contract_pumping_depression_dict_and_time_series():
    """[contract] pumping_depression supports species dicts and 1-D time series S_g(t)."""
    c_dict = {sp: gauge.orifice_conductance_l_s(6.0, sp) for sp in SPECIES}
    s_dict = {sp: (0.02 if sp in ("He", "H") else 0.10) for sp in SPECIES}
    d = gauge.pumping_depression(c_dict, s_dict)
    for j, sp in enumerate(SPECIES):
        assert d[j] == pytest.approx(c_dict[sp] / (c_dict[sp] + s_dict[sp]), rel=1e-14)

    s_series = np.array([0.0, 0.05, 0.25])
    d_ts = gauge.pumping_depression(0.374, s_series)
    assert d_ts.shape == (3, len(SPECIES))
    assert np.all(d_ts[0] == 1.0)
    assert np.all(d_ts[1] > d_ts[2])


@pytest.mark.parametrize(
    "c_o,s_g,noble_ratio",
    [
        (0.0, 0.1, 1.0),
        (-1.0, 0.1, 1.0),
        (float("nan"), 0.1, 1.0),
        (float("inf"), 0.1, 1.0),
        (True, 0.1, 1.0),
        (1.0, -0.01, 1.0),
        (1.0, float("nan"), 1.0),
        (1.0, float("inf"), 1.0),
        (1.0, np.array([0.1, -0.1]), 1.0),
        (1.0, np.array([0.1, np.nan]), 1.0),
        (1.0, 0.1, -0.1),
        (1.0, 0.1, float("nan")),
        ({"N2": 1.0}, 0.1, 1.0),  # missing species
    ],
)
def test_contract_pumping_depression_rejects_hostile_inputs(c_o, s_g, noble_ratio):
    """[contract] Hostile C_o / S_g / noble_ratio values fail fast."""
    with pytest.raises(ValueError):
        gauge.pumping_depression(c_o, s_g, noble_ratio=noble_ratio)


@given(
    c_o=st.floats(min_value=1e-3, max_value=1e3, allow_nan=False, allow_infinity=False),
    s_g=st.floats(min_value=0.0, max_value=1e2, allow_nan=False, allow_infinity=False),
    noble=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=80)
def test_contract_property_pumping_depression_bounds_and_monotonicity(c_o, s_g, noble):
    """[contract] Property test: D_j is strictly in (0, 1] and monotonically decreasing in S_g."""
    d = gauge.pumping_depression(c_o, s_g, noble_ratio=noble)
    assert np.all(np.isfinite(d))
    assert np.all((d > 0.0) & (d <= 1.0))
    d_higher = gauge.pumping_depression(c_o, s_g + 0.1, noble_ratio=noble)
    assert np.all(d_higher <= d + 1e-15)


# ============================================================================================
# [contract] Effusion gain with pumping + recombination
# ============================================================================================
def test_contract_effusion_gain_with_pumping_and_recombination():
    """[contract] effusion_gain incorporates 1/sqrt(m_j) and pumping depression C_o/(C_o+S_g), including O->O2 channel."""
    c_o = 0.374
    s_g = 0.25
    # Pure N2 with pumping equals D_N2
    d = gauge.pumping_depression(c_o, s_g)
    assert gauge.effusion_gain(_pure("N2"), C_o=c_o, S_g=s_g)[0] == pytest.approx(d[SPECIES.index("N2")], rel=1e-14)
    # Pure O with gamma=1 recombines to O2 and uses O2's effusion mass and O2's pumping factor
    assert gauge.effusion_gain(_pure("O"), gamma=1.0, C_o=c_o, S_g=s_g)[0] == pytest.approx(
        gauge.effusion_gain(_pure("O2"), gamma=0.0, C_o=c_o, S_g=s_g)[0], rel=1e-14
    )
    # Default C_o=None, S_g=0 matches legacy effusion_gain bit for bit
    frac = np.array([[0.10, 0.01, 0.80, 0.08, 0.01]])
    assert np.array_equal(gauge.effusion_gain(frac, 0.3), gauge.effusion_gain(frac, 0.3, C_o=None, S_g=0.0))

    # Passing S_g > 0 without C_o fails fast
    with pytest.raises(ValueError, match="C_o"):
        gauge.effusion_gain(frac, S_g=0.1)


def test_contract_effusion_vs_mass_weighted_helium_factor():
    """[contract] Bug #1 invariant: pure He Knudsen effusion gain exceeds mass-weighted by sqrt(m_N2/m_He) ~ 2.6455."""
    mw = gauge.SENSITIVITY["He"]
    ef = gauge.effusion_gain(_pure("He"))[0]
    assert ef / mw == pytest.approx(math.sqrt(SPECIES_MASS["N2"] / SPECIES_MASS["He"]), rel=1e-14)
    assert ef / mw == pytest.approx(2.6455, rel=1e-3)


# ============================================================================================
# [contract] F10.7 support in atmosphere + scenarios & Knudsen wiring in run_cell
# ============================================================================================
def test_contract_msis_eval_respects_f107_and_rejects_hostile():
    """[contract] Higher F10.7 yields strictly higher 400 km thermospheric density; hostile F10.7/Ap rejected."""
    r = np.array([[atm.orbit.R_E + 400e3, 0.0, 0.0]])
    t = np.array([0.0])
    rho_min, sp_min = atm.msis_eval(t, r, f107=70.0)
    rho_nom, _ = atm.msis_eval(t, r, f107=150.0)
    rho_max, sp_max = atm.msis_eval(t, r, f107=220.0)
    assert rho_min[0] < rho_nom[0] < rho_max[0]
    # At 600 km solar min, He mass fraction is substantially larger than at solar max
    r600 = np.array([[atm.orbit.R_E + 600e3, 0.0, 0.0]])
    _, sp6_min = atm.msis_eval(t, r600, f107=70.0)
    _, sp6_max = atm.msis_eval(t, r600, f107=220.0)
    he_frac_min = (sp6_min["He"][0] * SPECIES_MASS["He"]) / sum(sp6_min[k][0] * SPECIES_MASS[k] for k in SPECIES)
    he_frac_max = (sp6_max["He"][0] * SPECIES_MASS["He"]) / sum(sp6_max[k][0] * SPECIES_MASS[k] for k in SPECIES)
    assert he_frac_min > he_frac_max

    for kw in ({"f107": 0.0}, {"f107": -50.0}, {"f107": float("nan")}, {"f107a": float("inf")}, {"ap": -1.0}, {"ap": float("nan")}):
        with pytest.raises(ValueError):
            atm.msis_eval(t, r, **kw)


def test_contract_run_cell_default_unchanged_and_effusion_opt_in():
    """[contract] run_cell default (use_effusion=False) is bit-for-bit identical; use_effusion=True wires Knudsen physics."""
    base = scenarios.run_cell(400.0, "good", eps_B=0.0, n_orb=1, days=1.0, use_cache=False, mc_draws=10)
    explicit_false = scenarios.run_cell(
        400.0, "good", eps_B=0.0, n_orb=1, days=1.0, use_cache=False, mc_draws=10, use_effusion=False
    )
    assert base == explicit_false
    assert "use_effusion" not in base  # zero schema drift for existing callers

    eff0 = scenarios.run_cell(
        600.0, "good", eps_B=0.0, n_orb=1, days=1.0, use_cache=False, mc_draws=10,
        use_effusion=True, recomb_gamma=0.0, f107=70.0,
    )
    eff1 = scenarios.run_cell(
        600.0, "good", eps_B=0.0, n_orb=1, days=1.0, use_cache=False, mc_draws=10,
        use_effusion=True, recomb_gamma=1.0, f107=70.0,
    )
    legacy_solmin = scenarios.run_cell(
        600.0, "good", eps_B=0.0, n_orb=1, days=1.0, use_cache=False, mc_draws=10,
        use_effusion=False, f107=70.0,
    )
    assert eff0["use_effusion"] is True
    assert eff0["recomb_gamma"] == 0.0
    assert eff1["recomb_gamma"] == 1.0
    # At 600 km solar min, Knudsen effusion raw gain is substantially higher than legacy mass-weighted
    assert eff0["raw_gain_mean"] > 1.3 * legacy_solmin["raw_gain_mean"]
    # And orbital composition factor swing gbar differs from legacy mass-weighted
    assert eff0["gbar_max"] != legacy_solmin["gbar_max"]
    # Recombination gamma=1 changes the absolute raw gain vs gamma=0
    assert eff1["raw_gain_mean"] != eff0["raw_gain_mean"]


def test_contract_run_cell_pumping_drift_opt_in():
    """[contract] run_cell accepts pumping_C_o and time-varying pumping_S_g."""
    c_o = gauge.orifice_conductance_l_s(2.0, "N2")
    s_const = 0.25
    r_pump = scenarios.run_cell(
        400.0, "good", eps_B=0.0, n_orb=1, days=1.0, use_cache=False, mc_draws=10,
        use_effusion=True, recomb_gamma=0.0, pumping_C_o=c_o, pumping_S_g=s_const,
    )
    r_nopump = scenarios.run_cell(
        400.0, "good", eps_B=0.0, n_orb=1, days=1.0, use_cache=False, mc_draws=10,
        use_effusion=True, recomb_gamma=0.0,
    )
    # 2 mm orifice with S_g = 0.25 L/s depresses raw gauge gain substantially
    assert r_pump["raw_gain_mean"] < 0.75 * r_nopump["raw_gain_mean"]
    assert 0.5 < r_pump["pumping_depression_mean"] < 0.75
