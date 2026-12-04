"""VLEO error channels and the uncertainty budget (clarity_anchor.vleo_budget)."""
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from clarity_anchor import vleo_budget as vb

DEG = math.radians(1.0)
HOSTILE = [float("nan"), float("inf"), -float("inf")]

# ---------------------------------------------------------------------------------------------------------------
# Channel 1: power-law gauge
# ---------------------------------------------------------------------------------------------------------------


def test_forward_and_invert_are_exact_inverses_on_arrays():
    p = np.geomspace(1e-9, 1e-3, 50)
    i = vb.gauge_forward(p, 2.5, 1.15)
    assert isinstance(i, np.ndarray)
    assert np.allclose(vb.gauge_invert(i, 2.5, 1.15), p, rtol=1e-12)


def test_scalar_in_scalar_out():
    assert isinstance(vb.gauge_forward(1e-6, 1.0), float)
    assert isinstance(vb.gauge_invert(1e-6, 1.0), float)


def test_calibrate_k_reproduces_the_reference_point():
    k = vb.calibrate_k(3e-7, 2e-6, 1.2)
    assert vb.gauge_invert(3e-7, k, 1.2) == pytest.approx(2e-6, rel=1e-12)


def test_linearised_bias_matches_w2a_storm_scale():
    """Reading gamma = 1.15 as linear: 5^0.15 - 1 = 27.3 % at a 5x storm, 0 at the reference."""
    assert vb.linearised_bias(5.0, 1.15, 1.0) == pytest.approx(5.0**0.15 - 1.0, rel=1e-12)
    assert vb.linearised_bias(1.0, 1.15, 1.0) == 0.0
    assert vb.linearised_bias(5.0, 1.15, 1.15) == pytest.approx(0.0, abs=1e-15)


def test_power_law_sigma_terms():
    """sigma_p/p from gamma = |ln r| sigma_gamma / gamma; the W2-A rule of thumb (+-0.02 at ln 5) gives ~3 %."""
    s = vb.power_law_sigma(5.0, 1.15, 0.02, sigma_ref_rel=0.01, sigma_current_rel=0.023)
    assert s.from_gamma == pytest.approx(math.log(5.0) * 0.02 / 1.15)
    assert s.from_reference == 0.01
    assert s.from_current == pytest.approx(0.02)
    assert s.total == pytest.approx(math.sqrt(s.from_gamma**2 + 0.01**2 + 0.02**2))
    assert vb.power_law_sigma(1.0, 1.15, 0.5).from_gamma == 0.0  # no lever arm at the reference point


def test_power_law_sigma_matches_finite_difference():
    r, g, sg = 3.7, 1.15, 1e-4
    k = vb.calibrate_k(1.0, 1.0, g)  # p_ref = 1, I_ref = 1
    i = vb.gauge_forward(r, k, g)
    p_hi = vb.gauge_invert(i, vb.calibrate_k(1.0, 1.0, g + sg), g + sg)
    assert abs(p_hi / r - 1.0) == pytest.approx(vb.power_law_sigma(r, g, sg).from_gamma, rel=1e-3)


@pytest.mark.parametrize("gamma", [0.0, -1.15, 3.5, *HOSTILE, True, "1.15", None])
def test_contract_gamma_out_of_range_rejected(gamma):
    """[contract] gamma must be a finite real in (0, GAMMA_MAX]; bool and strings are not numbers here."""
    with pytest.raises(ValueError):
        vb.gauge_forward(1e-6, 1.0, gamma)
    with pytest.raises(ValueError):
        vb.gauge_invert(1e-6, 1.0, gamma)


@pytest.mark.parametrize("bad", [0.0, -1e-6, *HOSTILE])
def test_contract_non_positive_or_non_finite_pressure_current_gain(bad):
    """[contract] pressures, currents and gains must be finite and > 0 (log / power of <= 0 is undefined)."""
    with pytest.raises(ValueError):
        vb.gauge_forward(bad, 1.0)
    with pytest.raises(ValueError):
        vb.gauge_forward(1e-6, bad)
    with pytest.raises(ValueError):
        vb.gauge_invert(bad, 1.0)
    with pytest.raises(ValueError):
        vb.calibrate_k(bad, 1.0)
    with pytest.raises(ValueError):
        vb.linearised_bias(bad, 1.15)


def test_contract_one_bad_element_rejects_the_whole_array():
    """[contract] a single NaN would otherwise propagate silently into every derived density."""
    with pytest.raises(ValueError):
        vb.gauge_invert(np.array([1e-6, float("nan"), 2e-6]), 1.0)
    with pytest.raises(ValueError):
        vb.gauge_forward(np.array([]), 1.0)
    with pytest.raises(ValueError):
        vb.gauge_forward(["a"], 1.0)


def test_contract_overflow_fails_fast():
    """[contract] a result that overflows to inf is an error, not a value."""
    with pytest.raises(ValueError):
        vb.gauge_forward(1e300, 1e10, 3.0)


@pytest.mark.parametrize("kw", [{"sigma_gamma": -0.01}, {"sigma_ref_rel": float("nan")}, {"sigma_current_rel": -1.0}])
def test_contract_negative_or_nan_sigmas_rejected(kw):
    with pytest.raises(ValueError):
        vb.power_law_sigma(2.0, **kw)


@settings(max_examples=200, deadline=None)
@given(p=st.floats(1e-12, 1e2), k=st.floats(1e-3, 1e3), gamma=st.floats(0.5, 2.0))
def test_property_inversion_round_trip(p, k, gamma):
    """invert(forward(p, gamma), gamma) == p across 14 decades of pressure."""
    assert vb.gauge_invert(vb.gauge_forward(p, k, gamma), k, gamma) == pytest.approx(p, rel=1e-9)


@settings(max_examples=200, deadline=None)
@given(r=st.floats(1e-3, 1e3), gamma=st.floats(0.5, 2.0), sg=st.floats(0.0, 0.5), sr=st.floats(0.0, 0.5))
def test_property_power_law_sigma_finite_and_non_negative(r, gamma, sg, sr):
    s = vb.power_law_sigma(r, gamma, sg, sr)
    for v in (s.from_gamma, s.from_reference, s.from_current, s.total):
        assert math.isfinite(v) and v >= 0.0
    assert s.total <= s.from_gamma + s.from_reference + s.from_current + 1e-15


# ---------------------------------------------------------------------------------------------------------------
# Channel 2: outgassing
# ---------------------------------------------------------------------------------------------------------------


def test_outgassing_shape():
    dp = vb.outgassing_excess(np.array([-10.0, 0.0, 30.0]), 2.0, 30.0)
    assert np.allclose(dp, [0.0, 2.0, 2.0 / math.e])


def test_mask_duration_hits_the_ceiling_exactly():
    t = vb.mask_duration(1.0, 30.0, 1.0, 0.02)
    assert t == pytest.approx(30.0 * math.log(50.0))
    assert vb.outgassing_excess(t, 1.0, 30.0) == pytest.approx(0.02)
    assert vb.mask_duration(0.01, 30.0, 1.0, 0.02) == 0.0  # burst never above the ceiling
    assert vb.mask_duration(0.0, 30.0, 1.0, 0.02) == 0.0


def test_fit_recovers_a_noiseless_burst_and_subtracts_it():
    t = np.arange(0.0, 300.0, 10.0)
    amb = 1.0
    p = amb + vb.outgassing_excess(t, 0.8, 45.0)
    fit = vb.fit_outgassing_transient(t, p - amb)
    assert fit.a0 == pytest.approx(0.8, rel=1e-9)
    assert fit.tau == pytest.approx(45.0, rel=1e-9)
    assert fit.n_used == t.size and fit.n_dropped == 0
    assert np.allclose(vb.subtract_outgassing(t, p, fit), amb)


def test_fit_with_noise_gives_honest_sigmas():
    rng = np.random.default_rng(7)
    t = np.arange(0.0, 240.0, 5.0)
    excess = 1.0 * np.exp(-t / 40.0) * np.exp(rng.normal(0.0, 0.03, t.size))
    fit = vb.fit_outgassing_transient(t, excess)
    assert abs(fit.tau - 40.0) < 4 * fit.sigma_tau
    assert abs(math.log(fit.a0)) < 4 * fit.sigma_ln_a0
    assert fit.sigma_tau > 0 and fit.sigma_ln_a0 > 0
    assert vb.outgassing_excess(240.0, fit.a0, fit.tau) < fit.a0  # sanity


def test_fit_counts_non_positive_samples_as_dropped():
    t = np.arange(0.0, 100.0, 10.0)
    e = np.exp(-t / 20.0)
    e[[2, 5]] = [-1e-3, 0.0]
    fit = vb.fit_outgassing_transient(t, e)
    assert fit.n_dropped == 2 and fit.n_used == 8


@pytest.mark.parametrize("excess", [np.zeros(10), np.array([1.0, 0.5, -1, -1, -1, -1]), np.ones(5) * 0.3,
                                    np.exp(np.arange(6.0) / 10.0)])
def test_contract_fit_refuses_without_a_decaying_transient(excess):
    """[contract] fewer than 3 positive samples, a flat or a growing excess: ValueError, never a fake tau."""
    with pytest.raises(ValueError):
        vb.fit_outgassing_transient(np.arange(float(excess.size)) * 10.0, excess)


def test_contract_fit_rejects_a_flat_excess_with_rounding_level_slope():
    """[contract] a flat excess must not pass as a decay because lstsq returns a -1e-18 slope (seen on Linux CI)."""
    t = np.arange(0.0, 50.0, 10.0)
    for e in (np.full(5, 0.3), 0.3 * np.exp(-t * 1e-17), 0.3 * np.exp(-t * 1e-12)):
        with pytest.raises(ValueError, match="does not decay"):
            vb.fit_outgassing_transient(t, e)
    assert vb.fit_outgassing_transient(t, 0.3 * np.exp(-t / 1e5)).tau == pytest.approx(1e5, rel=1e-6)


@pytest.mark.parametrize("args", [(1.0, 0.0, 1.0, 0.02), (1.0, -5.0, 1.0, 0.02), (1.0, 30.0, 0.0, 0.02),
                                  (1.0, 30.0, 1.0, 0.0), (1.0, 30.0, 1.0, 1.5), (-1.0, 30.0, 1.0, 0.02),
                                  (float("nan"), 30.0, 1.0, 0.02), (1.0, float("inf"), 1.0, 0.02)])
def test_contract_mask_duration_hostile(args):
    """[contract] tau > 0, ambient > 0, ceiling in (0, 1], A0 >= 0, all finite."""
    with pytest.raises(ValueError):
        vb.mask_duration(*args)


def test_contract_fit_shape_and_type_checks():
    with pytest.raises(ValueError):
        vb.fit_outgassing_transient(np.arange(5.0), np.ones(4))
    with pytest.raises(ValueError):
        vb.fit_outgassing_transient(np.zeros(5), np.ones(5))  # no distinct times... and no slope
    with pytest.raises(TypeError):
        vb.subtract_outgassing(np.arange(3.0), np.ones(3), fit=None)
    with pytest.raises(ValueError):
        vb.outgassing_excess(np.array([0.0, float("nan")]), 1.0, 30.0)


@settings(max_examples=200, deadline=None)
@given(a0=st.floats(1e-6, 1e3), tau=st.floats(1.0, 1e4), t1=st.floats(0.0, 1e5), dt=st.floats(1e-3, 1e4))
def test_property_burst_decays_monotonically(a0, tau, t1, dt):
    lo, hi = vb.outgassing_excess(np.array([t1, t1 + dt]), a0, tau)
    assert 0.0 <= hi <= lo <= a0


@settings(max_examples=200, deadline=None)
@given(a0=st.floats(1e-3, 1e3), tau=st.floats(1.0, 1e4), eps=st.floats(1e-4, 1.0))
def test_property_mask_meets_its_ceiling(a0, tau, eps):
    t = vb.mask_duration(a0, tau, 1.0, eps)
    assert t >= 0.0 and math.isfinite(t)
    assert vb.outgassing_excess(t, a0, tau) <= eps * (1 + 1e-9) or t == 0.0 and a0 <= eps


# ---------------------------------------------------------------------------------------------------------------
# Channel 3: drag area and ram angle
# ---------------------------------------------------------------------------------------------------------------


def test_area_factor_values():
    assert vb.area_factor(0.0, 3.0) == 1.0
    assert vb.area_factor(math.radians(30), 3.0) == pytest.approx(math.cos(math.radians(30)) + 1.5)
    assert vb.area_factor(-math.radians(30), 3.0) == vb.area_factor(math.radians(30), 3.0)


def test_area_moments_match_the_closed_form_fourier_series():
    """X ~ N(mu, s^2): E|sin X| = 2/pi - 4/pi sum_k cos(2k mu) e^{-2k^2 s^2} / (4k^2 - 1),
    and E cos X = cos mu e^{-s^2/2}."""
    for mu, s, r in [(0.0, 5 * DEG, 3.0), (2 * DEG, 2 * DEG, 1.0), (5 * DEG, 5 * DEG, 3.0)]:
        k = np.arange(1, 400)
        series = np.cos(2 * k * mu) * np.exp(-2 * k * k * s * s) / (4 * k * k - 1)
        e_abs_sin = 2 / math.pi - 4 / math.pi * np.sum(series)
        want = math.cos(mu) * math.exp(-s * s / 2) + r * e_abs_sin
        assert vb.area_moments(mu, s, r)[0] == pytest.approx(want, rel=2e-5)


def test_uncorrected_area_bias_is_inside_w2a_range():
    """W2-A: uncorrected 5 deg jitter biases accuracy by +13 % to +39 % at r_s = 3 (offsets 0-5 deg)."""
    mean0, _ = vb.area_moments(0.0, 5 * DEG, 3.0)
    mean5, _ = vb.area_moments(5 * DEG, 5 * DEG, 3.0)
    assert 0.13 <= mean0 - 1.0 <= 0.39
    assert 0.13 <= mean5 - 1.0 <= 0.39
    assert mean5 > mean0


def test_knowledge_residuals_shrink_with_better_knowledge_and_vanish_at_zero():
    a = [vb.area_knowledge_residual(0.0, 5 * DEG, sk * DEG, 3.0)[1] for sk in (2.0, 1.0, 0.5)]
    assert a[0] > a[1] > a[2] > 0.0
    assert vb.area_knowledge_residual(0.0, 5 * DEG, 0.0, 3.0) == (0.0, 0.0)
    r = [vb.ram_angle_residual(0.0, 5 * DEG, sk * DEG)[1] for sk in (2.0, 0.5)]
    assert r[0] > r[1] > 0.0


@pytest.mark.parametrize("kw", [{"theta0": math.radians(81)}, {"sigma_theta": -DEG}, {"sigma_theta": math.radians(31)},
                                {"theta0": float("nan")}, {"sigma_theta": float("inf")},
                                {"theta0": math.radians(60), "sigma_theta": math.radians(5)}])
def test_contract_attitude_out_of_model(kw):
    """[contract] angles outside the box-area model (incl. a quadrature span reaching 90 deg) are rejected."""
    args = {"theta0": 0.0, "sigma_theta": 5 * DEG, **kw}
    with pytest.raises(ValueError):
        vb.area_moments(args["theta0"], args["sigma_theta"], 3.0)
    with pytest.raises(ValueError):
        vb.ram_angle_residual(args["theta0"], args["sigma_theta"], 0.5 * DEG)


def test_contract_negative_side_ratio_rejected():
    with pytest.raises(ValueError):
        vb.area_factor(0.1, -1.0)
    with pytest.raises(ValueError):
        vb.area_knowledge_residual(0.0, 5 * DEG, 0.5 * DEG, float("nan"))


@settings(max_examples=60, deadline=None)
@given(th0=st.floats(-20 * DEG, 20 * DEG), s=st.floats(0.0, 6 * DEG), sk=st.floats(0.0, 2 * DEG),
       r=st.floats(0.0, 5.0))
def test_property_attitude_terms_finite_and_non_negative(th0, s, sk, r):
    mean, std = vb.area_moments(th0, s, r)
    assert math.isfinite(mean) and mean > 0 and std >= 0
    for bias, sd in (vb.area_knowledge_residual(th0, s, sk, r), vb.ram_angle_residual(th0, s, sk)):
        assert math.isfinite(bias) and math.isfinite(sd) and sd >= 0


# ---------------------------------------------------------------------------------------------------------------
# The budget
# ---------------------------------------------------------------------------------------------------------------


def test_budget_arithmetic():
    b = vb.UncertaintyBudget((vb.BudgetTerm("a", 0.03, 0.04), vb.BudgetTerm("b", 0.0, 0.0), vb.BudgetTerm("c", 0.04)))
    assert b.rss_sigma == pytest.approx(0.05)
    assert b.rss_bias == pytest.approx(0.04)
    assert b.rss_total == pytest.approx(math.sqrt(0.05**2 + 0.04**2))
    assert b.worst_case == pytest.approx(0.04 + 3 * 0.03 + 3 * 0.04)
    assert b.dominant().name == "a"
    assert b.passes() == {"accuracy_rss": True, "accuracy_worst_case": True, "precision": True}
    assert "| **Total** |" in b.to_markdown()
    assert b.as_dict()["dominant"] == "a"


def test_default_budget_passes_and_uncorrected_fails():
    """The W2-A mitigations (bench-fitted gamma, post-eclipse mask, corrected B(theta)) pass the OCC targets;
    reading the gauge as linear with uncorrected attitude fails accuracy."""
    good = vb.build_budget()
    assert all(good.passes().values())
    assert good.meta["t_mask_s"] == pytest.approx(30.0 * math.log(50.0))
    bad = vb.build_budget(vb.VleoBudgetInputs(gamma_assumed=1.0, area_corrected=False))
    p = bad.passes()
    assert not p["accuracy_rss"] and not p["accuracy_worst_case"]
    assert bad.dominant().name == "gauge non-linearity"


def test_budget_with_outgassing_fit_and_arc_averaging():
    t = np.arange(0.0, 300.0, 5.0)
    rng = np.random.default_rng(3)
    fit = vb.fit_outgassing_transient(t, np.exp(-t / 30.0) * np.exp(rng.normal(0, 0.05, t.size)))
    b1 = vb.build_budget(vb.VleoBudgetInputs(outgassing_fit=fit))
    term = next(t for t in b1.terms if t.name == "outgassing residual")
    assert term.bias == 0.0 and 0.0 < term.sigma < 0.02
    b45 = vb.build_budget(vb.VleoBudgetInputs(attitude_samples_per_arc=45))
    d1 = next(t for t in b1.terms if t.name.startswith("host drag"))
    d45 = next(t for t in b45.terms if t.name.startswith("host drag"))
    assert d45.sigma == pytest.approx(d1.sigma / math.sqrt(45), rel=1e-9)


@pytest.mark.parametrize("term", [("", 0.1), ("x", -0.1), ("x", float("nan")), ("x", 0.1, float("inf")),
                                  ("x", 0.1, -0.2)])
def test_contract_budget_term_rejects_hostile_values(term):
    """[contract] a NaN or negative variance contribution would poison the RSS silently."""
    with pytest.raises(ValueError):
        vb.BudgetTerm(*term)


def test_contract_budget_structure():
    with pytest.raises(ValueError):
        vb.UncertaintyBudget(())
    with pytest.raises(ValueError):
        vb.UncertaintyBudget((vb.BudgetTerm("a", 0.1), vb.BudgetTerm("a", 0.2)))
    with pytest.raises(ValueError):
        vb.UncertaintyBudget((vb.BudgetTerm("a", 0.1),), coverage_k=0.5)
    with pytest.raises(ValueError):
        vb.UncertaintyBudget(("a",))
    with pytest.raises(ValueError):
        vb.build_budget(vb.VleoBudgetInputs(attitude_samples_per_arc=0))
    with pytest.raises(ValueError):
        vb.build_budget(vb.VleoBudgetInputs(attitude_samples_per_arc=True))
    with pytest.raises(ValueError):
        vb.build_budget(vb.VleoBudgetInputs(gamma=float("nan")))
    with pytest.raises(TypeError):
        vb.build_budget({"gamma": 1.15})


terms_st = st.lists(st.tuples(st.floats(0.0, 1.0), st.floats(0.0, 1.0)), min_size=1, max_size=8)


@settings(max_examples=300, deadline=None)
@given(terms=terms_st, k=st.floats(1.0, 5.0))
def test_property_rss_never_exceeds_linear_sums(terms, k):
    """RSS <= sum of |terms| <= worst case, and every combined quantity is finite and >= 0."""
    b = vb.UncertaintyBudget(tuple(vb.BudgetTerm(f"t{i}", s, bi) for i, (s, bi) in enumerate(terms)), coverage_k=k)
    tol = 1e-12
    assert b.rss_sigma <= sum(s for s, _ in terms) + tol
    assert b.rss_bias <= sum(bi for _, bi in terms) + tol
    assert b.rss_total <= sum(t.combined for t in b.terms) + tol
    assert b.rss_total <= b.worst_case + tol
    for v in (b.rss_sigma, b.rss_bias, b.rss_total, b.worst_case):
        assert math.isfinite(v) and v >= 0.0
    assert all(t.combined >= 0.0 for t in b.terms)
