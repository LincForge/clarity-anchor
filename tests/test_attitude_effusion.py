"""Round 4: attitude-dependent drag area, the anchor's area factor, and the Knudsen effusion chamber response."""
import math

import numpy as np
import pytest

from clarity_anchor import anchor, gauge, orbit, pod, scenarios
from clarity_anchor.atmosphere import SPECIES, SPECIES_MASS


def _pure(species):
    return np.array([[1.0 if s == species else 0.0 for s in SPECIES]])


# --------------------------------------------------------------------------------------------- B(theta)
def test_drag_area_factor_is_exactly_one_head_on():
    assert orbit.drag_area_factor(0.0, 3.0) == 1.0
    assert orbit.b_of_attitude(400e3, 0.0, 3.0) == orbit.b_true(400e3)


def test_drag_area_factor_values_and_symmetry():
    th = np.radians([5.0, -5.0, 90.0])
    f = orbit.drag_area_factor(th, 3.0)
    assert f[0] == pytest.approx(math.cos(th[0]) + 3.0 * math.sin(th[0]), rel=1e-15)
    assert f[0] == f[1]
    assert f[2] == pytest.approx(3.0, rel=1e-12)  # side-on: only the side face
    assert orbit.drag_area_factor(th[0], 0.0) == pytest.approx(math.cos(th[0]), rel=1e-15)  # flat plate
    assert orbit.b_of_attitude(400e3, th[0], 3.0) == pytest.approx(orbit.b_true(400e3) * f[0], rel=1e-15)


@pytest.mark.parametrize("theta", [float("nan"), float("inf"), 2.0, -2.0, [0.0, float("nan")]])
def test_contract_hostile_theta_is_rejected(theta):
    """[contract] NaN would pass any range comparison; it is rejected by name."""
    with pytest.raises(ValueError, match="theta"):
        orbit.drag_area_factor(theta, 1.0)


@pytest.mark.parametrize("ratio", [float("nan"), float("inf"), -0.1, True, "1"])
def test_contract_hostile_side_ratio_is_rejected(ratio):
    with pytest.raises(ValueError, match="side_ratio"):
        orbit.drag_area_factor(0.1, ratio)


@pytest.fixture(scope="module")
def arc():
    tr = scenarios.build_truth(400.0, days=0.2, use_cache=False)
    rng = np.random.default_rng(0)
    tp, rp, vp = pod.observe(tr.t, tr.states, "perfect", rng)
    return tr, tp, rp, vp


def test_contract_anchor_without_area_factor_is_unchanged(arc):
    """[contract] area_factor1=None and an all-ones factor give the round 1-3 integrals bit for bit."""
    tr, tp, rp, vp = arc
    meas = 1.2 * tr.rho1
    base = anchor.compute(tr.t1, meas, tp, rp, vp, tr.T_orb, tr.B_true, orbit.C_R)
    none = anchor.compute(tr.t1, meas, tp, rp, vp, tr.T_orb, tr.B_true, orbit.C_R, area_factor1=None)
    ones = anchor.compute(tr.t1, meas, tp, rp, vp, tr.T_orb, tr.B_true, orbit.C_R, area_factor1=np.ones_like(tr.t1))
    for key in base:
        assert np.array_equal(base[key], none[key]) and np.array_equal(base[key], ones[key]), key


def test_anchor_recovers_the_gain_of_a_pitched_host(arc):
    """A host held at 10 deg has 1.5x the drag area (r_s = 3). Told the area factor, the anchor still finds K = 1.2;
    untold, it is wrong by exactly that factor."""
    tr, tp, rp, vp = arc
    f = float(orbit.drag_area_factor(math.radians(10.0), 3.0))
    meas = 1.2 * tr.rho1
    told = anchor.compute(tr.t1, meas, tp, rp, vp, tr.T_orb, tr.B_true, orbit.C_R,
                          area_factor1=np.full_like(tr.t1, f))
    untold = anchor.compute(tr.t1, meas, tp, rp, vp, tr.T_orb, tr.B_true, orbit.C_R)
    i_pod = untold["I_pod"] * f  # first order: the same orbit with f times the drag work
    assert f == pytest.approx(1.5057, abs=1e-4)
    assert told["I_gauge"][0] / i_pod[0] == pytest.approx(1.2, abs=1e-5)
    assert untold["I_gauge"][0] / i_pod[0] == pytest.approx(1.2 / f, abs=1e-5)


@pytest.mark.parametrize("make", [lambda t: np.ones(len(t) - 1), lambda t: np.zeros_like(t),
                                  lambda t: -np.ones_like(t), lambda t: np.full_like(t, np.nan),
                                  lambda t: np.full_like(t, np.inf)])
def test_contract_hostile_area_factor_is_rejected(arc, make):
    tr, tp, rp, vp = arc
    with pytest.raises(ValueError, match="area_factor1"):
        anchor.compute(tr.t1, tr.rho1, tp, rp, vp, tr.T_orb, tr.B_true, orbit.C_R, area_factor1=make(tr.t1))


# --------------------------------------------------------------------------------------------- effusion
def test_effusion_gain_of_pure_species():
    m = {k: SPECIES_MASS[k] / SPECIES_MASS["N2"] for k in SPECIES}
    s = gauge.SENSITIVITY
    assert gauge.effusion_gain(_pure("N2"))[0] == 1.0
    assert gauge.effusion_gain(_pure("O2"))[0] == pytest.approx(s["O2"] / math.sqrt(m["O2"]), rel=1e-15)
    assert gauge.effusion_gain(_pure("O2"))[0] == pytest.approx(math.sqrt(28.0 / 32.0), rel=2e-3)
    assert gauge.effusion_gain(_pure("O"), gamma=0.0)[0] == pytest.approx(s["O"] / math.sqrt(m["O"]), rel=1e-15)
    assert gauge.effusion_gain(_pure("He"))[0] == pytest.approx(s["He"] / math.sqrt(m["He"]), rel=1e-15)


def test_fully_recombined_atomic_oxygen_reads_as_molecular_oxygen():
    """gamma = 1: every O atom leaves the wall as O2, mass conserved, so pure O reads exactly like pure O2."""
    assert gauge.effusion_gain(_pure("O"), gamma=1.0)[0] == pytest.approx(gauge.effusion_gain(_pure("O2"))[0],
                                                                         rel=1e-15)


def test_effusion_gain_is_linear_in_gamma_and_takes_one_value_per_row():
    frac = np.array([[0.08, 0.01, 0.90, 0.01, 0.0], [0.20, 0.02, 0.77, 0.01, 0.0]])
    g0, g1 = gauge.effusion_gain(frac, 0.0), gauge.effusion_gain(frac, 1.0)
    assert np.allclose(gauge.effusion_gain(frac, 0.3), 0.7 * g0 + 0.3 * g1, rtol=1e-14)
    per_row = gauge.effusion_gain(frac, np.array([0.0, 1.0]))
    assert per_row[0] == g0[0] and per_row[1] == g1[1]


def test_effusion_gain_ignores_the_scale_of_the_mass_fractions():
    frac = np.array([[0.08, 0.01, 0.90, 0.01, 0.0]])
    assert gauge.effusion_gain(7.0 * frac, 0.4)[0] == pytest.approx(gauge.effusion_gain(frac, 0.4)[0], rel=1e-14)


def test_effusion_differs_from_the_mass_weighted_model_by_the_root_mass_term():
    """The round 1-3 composition_factor weights sensitivities by mass fraction. For helium that misses a factor
    1 / sqrt(4/28) = 2.65 in the chamber number density."""
    mass_weighted = gauge.SENSITIVITY["He"]
    assert gauge.effusion_gain(_pure("He"))[0] / mass_weighted == pytest.approx(math.sqrt(28.0 / 4.0), rel=2e-3)


def test_effusion_composition_factor_is_normalised_to_the_first_sample():
    frac = np.array([[0.08, 0.01, 0.90, 0.01, 0.0], [0.20, 0.02, 0.77, 0.01, 0.0]])
    g = gauge.effusion_composition_factor(frac, 0.2)
    raw = gauge.effusion_gain(frac, 0.2)
    assert g[0] == 1.0 and g[1] == pytest.approx(raw[1] / raw[0], rel=1e-15)


@pytest.mark.parametrize("gamma", [float("nan"), float("inf"), -0.01, 1.01, [0.1, 0.2, 0.3], [[0.1]]])
def test_contract_hostile_gamma_is_rejected(gamma):
    """[contract] gamma is a fraction: outside [0, 1], non-finite or mis-shaped values fail fast."""
    with pytest.raises(ValueError, match="gamma"):
        gauge.effusion_gain(_pure("O"), gamma)


@pytest.mark.parametrize("frac", [np.zeros((1, 5)), np.array([[1.0, 0.0, -0.1, 0.0, 0.0]]),
                                  np.array([[np.nan, 0.0, 1.0, 0.0, 0.0]]), np.array([[np.inf, 0.0, 1.0, 0.0, 0.0]]),
                                  np.ones((1, 4))])
def test_contract_hostile_mass_fractions_are_rejected(frac):
    with pytest.raises(ValueError, match="mass_frac"):
        gauge.effusion_gain(frac)


# --------------------------------------------------------------------------------------------- non-linearity, orifice
def test_nonlinear_response_fixed_point_and_identity():
    x = np.array([0.5e-12, 1e-12, 5e-12])
    assert gauge.nonlinear_response(x, 1e-12, 1.0) is not None
    assert np.array_equal(gauge.nonlinear_response(x, 1e-12, 1.0), x)
    y = gauge.nonlinear_response(x, 1e-12, 1.15)
    assert y[1] == pytest.approx(1e-12, rel=1e-15)
    assert y[2] / x[2] == pytest.approx(5.0**0.15, rel=1e-12)  # a 5x storm over-reads by 27 %
    assert y[0] < x[0]


@pytest.mark.parametrize("kw", [{"rho_ref": 0.0, "n": 1.15}, {"rho_ref": float("nan"), "n": 1.15},
                                {"rho_ref": 1e-12, "n": 0.0}, {"rho_ref": 1e-12, "n": float("inf")},
                                {"rho_ref": 1e-12, "n": True}])
def test_contract_hostile_nonlinearity_parameters_are_rejected(kw):
    with pytest.raises(ValueError):
        gauge.nonlinear_response(np.array([1e-12]), **kw)


@pytest.mark.parametrize("x", [np.array([np.nan]), np.array([np.inf]), np.array([-1e-12])])
def test_contract_hostile_signal_is_rejected(x):
    with pytest.raises(ValueError, match="x must be"):
        gauge.nonlinear_response(x, 1e-12, 1.15)


def test_orifice_transmission():
    th = math.radians(5.0)
    assert gauge.orifice_transmission(0.0, 0.5) == 1.0
    assert gauge.orifice_transmission(th) == pytest.approx(math.cos(th), rel=1e-15)
    assert gauge.orifice_transmission(-th, 0.5) == pytest.approx(math.cos(th) * (1 - 0.5 * math.tan(th)), rel=1e-15)
    assert gauge.orifice_transmission(math.atan(2.0) + 0.01, 0.5) == 0.0  # lip shadows the whole orifice


@pytest.mark.parametrize("theta, lod", [(float("nan"), 0.0), (math.pi / 2, 0.0), (2.0, 0.0), (0.1, -1.0),
                                        (0.1, float("nan")), (0.1, True)])
def test_contract_hostile_orifice_inputs_are_rejected(theta, lod):
    with pytest.raises(ValueError):
        gauge.orifice_transmission(theta, lod)
