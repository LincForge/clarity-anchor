"""Round 4 adversarial stress scenarios (clarity_anchor/stress.py, docs/round4-stress-spec.md).

One 3-day, 400 km context is shared by the module (about 3 s). The 14-day table is in results/R4.json; the
thresholds below were taken from the 3-day run with margin, and say which way each effect goes, not how large it is.
"""
import json
import math

import numpy as np
import pytest

from clarity_anchor import filter as kf
from clarity_anchor import metrics, stress


@pytest.fixture(scope="module")
def ctx():
    return stress.Context(400.0, days=3.0, mc_draws=40, use_cache=False)


# --------------------------------------------------------------------------------------------- injections
def test_storm_envelope_shape():
    t = np.arange(0.0, 3 * 86400.0, 10.0)
    shape = stress.storm_envelope(t, 86400.0)
    assert np.all(shape[t <= 86400.0] == 0.0)
    assert shape.max() == 1.0 and np.all(shape >= 0.0)
    assert 86400.0 < t[np.argmax(shape)] < 86400.0 + 4 * 3600.0  # peaks within hours of the onset
    assert shape[-1] < 0.05  # two days later the 12 h decay has run out
    assert not stress.storm_envelope(t, t[-1] + 1.0).any()  # onset after the series: nothing


@pytest.mark.parametrize("kw", [{"onset_s": float("nan")}, {"onset_s": 0.0, "rise_s": 0.0},
                                {"onset_s": 0.0, "decay_s": -1.0}, {"onset_s": 0.0, "rise_s": float("inf")},
                                {"onset_s": 0.0, "decay_s": float("nan")}])
def test_contract_hostile_storm_parameters_are_rejected(kw):
    with pytest.raises(ValueError):
        stress.storm_envelope(np.arange(10.0), **kw)


@pytest.mark.parametrize("t", [np.array([0.0]), np.array([0.0, 0.0]), np.array([1.0, 0.0]),
                               np.array([0.0, np.nan]), np.zeros((2, 2))])
def test_contract_hostile_time_grid_is_rejected(t):
    """[contract] the injections need a finite, strictly increasing time grid."""
    with pytest.raises(ValueError, match="t must be"):
        stress.storm_envelope(t, 0.0)


def test_outgassing_burst_follows_every_eclipse_exit():
    t = np.arange(0.0, 6000.0, 1.0)
    nu = ((t % 2000.0) >= 1000.0).astype(float)  # exits at 1000, 3000, 5000
    burst = stress.outgassing_burst(t, nu)
    assert list(stress.eclipse_exits(nu)) == [1000, 3000, 5000]
    assert burst.max() == 1.0 and np.all(burst >= 0.0)
    assert np.all(burst[:1000] == 0.0) and burst[1000] == 0.0  # nothing before or at the exit itself
    assert 1020 < np.argmax(burst[:2000]) < 1080  # rise 20 s, decay 90 s: peak about 38 s after the exit
    assert burst[1900] < 1e-3  # gone 15 min later
    assert not stress.outgassing_burst(t, np.ones_like(t)).any()  # always sunlit: no exit, no burst


@pytest.mark.parametrize("kw", [{"rise_s": 90.0, "decay_s": 90.0}, {"rise_s": 100.0, "decay_s": 90.0},
                                {"rise_s": 0.0}, {"decay_s": float("nan")}, {"span_s": -1.0}])
def test_contract_hostile_burst_parameters_are_rejected(kw):
    t = np.arange(100.0)
    with pytest.raises(ValueError):
        stress.outgassing_burst(t, np.ones_like(t), **kw)


def test_contract_burst_rejects_a_mismatched_or_non_finite_shadow_series():
    t = np.arange(100.0)
    with pytest.raises(ValueError):
        stress.outgassing_burst(t, np.ones(99))
    with pytest.raises(ValueError):
        stress.outgassing_burst(t, np.full(100, np.nan))


def test_attitude_jitter_statistics():
    t = np.arange(0.0, 400000.0, 1.0)
    theta = stress.attitude_jitter(t, 5.0, tau_s=60.0, offset_deg=2.0, rng=np.random.default_rng(1))
    d = theta - math.radians(2.0)
    # the mean of 400000 s of jitter with a 60 s correlation time has a standard error of about 0.09 deg
    assert np.mean(theta) == pytest.approx(math.radians(2.0), abs=math.radians(0.35))
    assert np.std(d) == pytest.approx(math.radians(5.0), rel=0.05)
    assert np.corrcoef(d[:-60], d[60:])[0, 1] == pytest.approx(math.exp(-1.0), abs=0.05)  # one correlation time
    assert np.all(np.abs(theta) <= stress.THETA_MAX)
    still = stress.attitude_jitter(t[:10], 0.0, offset_deg=3.0)
    assert np.all(still == math.radians(3.0))


@pytest.mark.parametrize("kw", [{"sigma_deg": -1.0}, {"sigma_deg": float("nan")}, {"sigma_deg": float("inf")},
                                {"sigma_deg": 1.0, "tau_s": 0.0}, {"sigma_deg": 1.0, "offset_deg": 85.0},
                                {"sigma_deg": 1.0, "offset_deg": float("nan")}])
def test_contract_hostile_jitter_parameters_are_rejected(kw):
    with pytest.raises(ValueError):
        stress.attitude_jitter(np.arange(10.0), **kw)


def test_extreme_jitter_stays_inside_the_model_range():
    theta = stress.attitude_jitter(np.arange(0.0, 5000.0, 1.0), 60.0, offset_deg=80.0)
    assert np.all(np.isfinite(theta)) and np.all(np.abs(theta) <= stress.THETA_MAX)


# --------------------------------------------------------------------------------------------- (a) storm
@pytest.fixture(scope="module")
def storm(ctx):
    kw = {"onset_day": 1.0}
    return {"base": stress.storm_nonlinear(ctx, amp=1.0, n_exp=1.0, **kw),
            "x5": stress.storm_nonlinear(ctx, amp=5.0, n_exp=1.0, **kw),
            "x5_nl": stress.storm_nonlinear(ctx, amp=5.0, n_exp=1.15, **kw),
            **{a: stress.storm_nonlinear(ctx, amp=5.0, n_exp=1.15, nis_gate=kf.NIS_GATE, gate_action=a, **kw)
               for a in kf.GATE_ACTIONS}}


def test_storm_onset_is_mid_arc(ctx, storm):
    frac = (storm["x5"]["onset_day"] * stress.DAY / ctx.arc_len) % 1.0
    assert frac == pytest.approx(0.5, abs=1e-9)


def test_a_pure_density_step_is_invisible_to_the_ratio_filter(storm):
    """z_inv = I_pod / I_gauge does not change when the density does: a 5x storm on a linear gauge costs nothing."""
    base, x5 = storm["base"], storm["x5"]
    for window in ("storm", "recovery"):
        assert x5[window]["prec"] == pytest.approx(base[window]["prec"], abs=2e-3)
        assert x5[window]["acc"] == pytest.approx(base[window]["acc"], abs=2e-3)
    assert x5["storm"]["prec"] < 0.02
    assert x5["nis_storm"]["n_over_gate"] == base["nis_storm"]["n_over_gate"] == 0


def test_gauge_nonlinearity_breaks_the_storm_day(storm):
    """With reading ∝ signal^1.15 the same storm costs about 10 % precision and a 30 % worst bin (3 % linear)."""
    nl, lin = storm["x5_nl"], storm["x5"]
    assert nl["storm"]["prec"] > 5 * lin["storm"]["prec"]
    assert nl["storm"]["prec"] > 0.07 and nl["storm"]["max_abs"] > 0.20
    assert nl["pre"]["prec"] > 2 * lin["pre"]["prec"]  # it already costs precision in quiet time


def test_innovation_gate_detects_the_nonlinear_storm(storm):
    nl = storm["x5_nl"]
    assert nl["nis_storm"]["n_over_gate"] >= 6 and nl["nis_storm"]["max_abs_nis"] > 8.0
    assert nl["nis_quiet"]["n_over_gate"] <= 2
    assert nl["nis_storm"]["n_over_gate"] / nl["nis_storm"]["n"] > 3 * (
        nl["nis_quiet"]["n_over_gate"] / nl["nis_quiet"]["n"])


def test_flag_action_tags_the_storm_and_leaves_the_product_alone(storm):
    plain, flagged = storm["x5_nl"], storm["flag"]
    assert np.array_equal(flagged["series"]["e"], plain["series"]["e"], equal_nan=True)
    assert plain["series"]["degraded"] is None and not plain["series"]["degraded_b"].any()
    assert flagged["degraded_bin_frac_storm"] > 0.4
    assert flagged["degraded_bin_frac_pre"] < 0.2


def test_holding_the_state_through_the_storm_is_worse_than_tracking_it(storm):
    """Measured, and against the first guess: the anchor's storm-time measurement is a correct reading of the
    gauge's changed effective gain, so de-weighting it ("inflate") or dropping it ("hold") leaves the product
    biased by the over-read. The gate is a detector here, not a cure."""
    flag, inflate, hold = storm["flag"], storm["inflate"], storm["hold"]
    assert inflate["storm"]["acc"] > 3 * flag["storm"]["acc"]
    assert hold["storm"]["acc"] > 3 * flag["storm"]["acc"]
    assert hold["storm"]["acc"] > 0.10


# --------------------------------------------------------------------------------------------- (b) burst
def test_no_burst_passes_and_a_full_burst_fails_the_precision_benchmark(ctx):
    quiet = stress.eclipse_burst(ctx, peak=0.0)
    burst = stress.eclipse_burst(ctx, peak=1.0)
    assert quiet["n_eclipse_exits"] > 40  # about 15.6 orbits a day
    assert quiet["all"]["prec"] < 0.02
    assert burst["all"]["prec"] > metrics.PREC_LIMIT
    assert burst["post_exit_10min"]["mean"] > 0.10 and burst["post_exit_10min"]["prec"] > 0.20
    assert burst["all"]["acc"] < 0.01  # the orbit anchor still removes the mean: the damage is all in precision


def test_burst_error_grows_with_its_peak(ctx):
    half = stress.eclipse_burst(ctx, peak=0.5)
    full = stress.eclipse_burst(ctx, peak=1.0)
    assert 0.02 < half["all"]["prec"] < full["all"]["prec"]
    assert half["post_exit_10min"]["mean"] < full["post_exit_10min"]["mean"]


def test_shutter_does_not_help_against_the_burst(ctx):
    """10 closed seconds every 300 s cannot resolve a 90 s burst: with or without the shutter it fails."""
    with_shutter = stress.eclipse_burst(ctx, peak=1.0)
    without = stress.eclipse_burst(ctx, peak=1.0, shutter=False)
    assert without["mode"] is None
    assert with_shutter["all"]["prec"] > 0.8 * without["all"]["prec"]


def test_leak_past_the_closed_shutter_costs_precision_in_fit_mode(ctx):
    tight = stress.eclipse_burst(ctx, peak=0.0, leak=0.0)
    leaky = stress.eclipse_burst(ctx, peak=0.0, leak=0.22)
    assert leaky["all"]["prec"] > 2 * tight["all"]["prec"]


@pytest.mark.parametrize("kw", [{"peak": -0.1}, {"peak": float("nan")}, {"leak": -0.1}, {"leak": float("inf")}])
def test_contract_hostile_burst_scenario_parameters_are_rejected(ctx, kw):
    with pytest.raises(ValueError):
        stress.eclipse_burst(ctx, **kw)


# --------------------------------------------------------------------------------------------- (c) recombination
def test_slow_recombination_drift_is_absorbed_by_the_anchor(ctx):
    """gamma 0.2 -> 0.9 in 3 days (about 60x the 6-month rate) changes the gain by 7 %; the product does not notice."""
    const = stress.recombination_drift(ctx, 0.2, 0.2, "const")
    ramp = stress.recombination_drift(ctx, profile="ramp")
    assert ramp["gain_change_total"] < -0.05
    assert abs(const["gain_change_total"]) < 0.01
    assert ramp["all"]["prec"] < 0.01 and ramp["all"]["acc"] < 0.01
    assert ramp["all"]["prec"] == pytest.approx(const["all"]["prec"], abs=2e-3)


def test_recombination_step_is_flagged_and_then_recovered(ctx):
    step = stress.recombination_drift(ctx, profile="step", step_day=1.5, nis_gate=kf.NIS_GATE)
    assert step["nis_step"]["n_over_gate"] >= 2 and step["nis_step"]["max_abs_nis"] > 4.0
    assert step["after_step_1d"]["max_abs"] > 0.05
    assert step["later"]["acc"] < 0.02 and step["later"]["prec"] < 0.02


def test_contract_recombination_rejects_an_unknown_profile_and_bad_gamma(ctx):
    with pytest.raises(ValueError, match="profile"):
        stress.recombination_drift(ctx, profile="sawtooth")
    with pytest.raises(ValueError, match="gamma"):
        stress.recombination_drift(ctx, 0.2, 1.5, "ramp")
    with pytest.raises(ValueError, match="gamma"):
        stress.recombination_drift(ctx, float("nan"), 0.9, "const")


# --------------------------------------------------------------------------------------------- (d) attitude
def test_uncorrected_jitter_biases_the_product_by_the_mean_area_increase(ctx):
    """5 deg jitter on a host with 3x side area: 20 % more drag area on average, read as 20 % more density."""
    r = stress.attitude(ctx, sigma_deg=5.0, side_ratio=3.0, corrected=False)
    assert r["mean_area_factor"] == pytest.approx(1.20, abs=0.02)
    assert r["all"]["mean"] == pytest.approx(r["mean_area_factor"] - 1.0, abs=0.02)
    assert r["all"]["acc"] > 0.15  # at or beyond the 20 % accuracy benchmark
    assert r["mean_transmission"] > 0.99  # the orifice itself barely notices


def test_attitude_correction_restores_the_product(ctx):
    r = stress.attitude(ctx, sigma_deg=5.0, side_ratio=3.0, corrected=True, knowledge_deg=0.5)
    assert r["all"]["acc"] < 0.01 and r["all"]["prec"] < 0.02
    assert r["all"]["acc"] < metrics.ACC_LIMIT and r["all"]["prec"] < metrics.PREC_LIMIT


def test_attitude_bias_scales_with_jitter_and_side_area(ctx):
    small = stress.attitude(ctx, sigma_deg=2.0, side_ratio=1.0)
    large = stress.attitude(ctx, sigma_deg=5.0, side_ratio=3.0)
    assert 0.0 < small["all"]["mean"] < 0.5 * large["all"]["mean"]


def test_head_on_host_without_jitter_matches_the_plain_run(ctx):
    still = stress.attitude(ctx, sigma_deg=0.0, offset_deg=0.0, corrected=False)
    plain = stress.storm_nonlinear(ctx, amp=1.0, n_exp=1.0)
    assert still["mean_area_factor"] == 1.0 and still["mean_transmission"] == 1.0
    assert np.array_equal(still["series"]["e"], plain["series"]["e"])


# --------------------------------------------------------------------------------------------- table + CLI
def test_run_all_table_is_complete_and_serialisable(tmp_path):
    out = stress.run_all(400.0, days=3.0, mc_draws=20, use_cache=False)
    text = json.dumps(out)  # no arrays, no series
    assert set(out) >= {"storm", "burst", "recombination", "attitude", "R_std", "nis_gate"}
    assert len(out["storm"]) == 16 and len(out["burst"]) == 8
    assert len(out["recombination"]) == 6 and len(out["attitude"]) == 8
    assert "series" not in text
    assert all(math.isfinite(c["all"]["prec"]) for c in out["attitude"].values())


def test_cli_writes_the_table(tmp_path, capsys):
    path = tmp_path / "R4.json"
    stress.main(["--days", "1.5", "--mc-draws", "10", "--out", str(path)])
    table = json.loads(path.read_text())
    assert table["days"] == 1.5 and "x5_n1.15|gate=flag" in table["storm"]
    assert json.loads(capsys.readouterr().out) == table
