"""Round 4: innovation gate of the scalar filter (filter.run). [contract] tests carry the DbC obligations."""
import math

import numpy as np
import pytest

from clarity_anchor import filter as kf
from clarity_anchor import scenarios


def _legacy_run(t_meas, z, R, x0=kf.X0, p0=kf.P0, q_rel=kf.Q_REL, t0=0.0):
    """The round-2 loop, copied verbatim from the commit before the gate existed (c7294af)."""
    x, P, tp = float(x0), float(p0), float(t0)
    xs, Ps = np.empty(len(z)), np.empty(len(z))
    for k, (tk, zk) in enumerate(zip(t_meas, z)):
        P += q_rel * x * x * (tk - tp)
        G = P / (P + R)
        x += G * (zk - x)
        P *= 1.0 - G
        tp = tk
        xs[k], Ps[k] = x, P
    return xs, Ps


def _series(seed, n=60):
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.uniform(1000.0, 9000.0, n))
    z = rng.uniform(0.6, 1.4) + rng.standard_normal(n) * rng.uniform(1e-4, 0.2)
    return t, z, float(rng.uniform(1e-8, 1e-2))


@pytest.mark.parametrize("seed", range(200))
def test_contract_gate_off_is_the_round2_filter_bit_for_bit(seed):
    """[contract] nis_gate=None must not change a single bit of the estimate (F1-F7 reproducibility)."""
    t, z, R = _series(seed)
    res = kf.run(t, z, R)
    xs, Ps = _legacy_run(t, z, R)
    assert np.array_equal(res.x, xs) and np.array_equal(res.P, Ps)
    assert res.degraded is None and not res.degraded_at(t).any()


@pytest.mark.parametrize("seed", range(50))
def test_contract_flag_action_only_tags(seed):
    """[contract] "flag" keeps the estimate identical and flags exactly the updates with |nis| > gate."""
    t, z, R = _series(seed)
    z[len(z) // 2] += 5.0  # one gross outlier
    res = kf.run(t, z, R, nis_gate=3.0, gate_action="flag")
    xs, Ps = _legacy_run(t, z, R)
    assert np.array_equal(res.x, xs) and np.array_equal(res.P, Ps)
    assert np.array_equal(res.degraded, np.abs(res.nis) > 3.0)
    assert res.degraded[len(z) // 2]


def test_nis_is_the_normalised_innovation_of_the_prior():
    t, z, R = np.array([100.0, 200.0]), np.array([1.3, 0.9]), 0.01
    res = kf.run(t, z, R, q_rel=0.0)
    assert res.nis[0] == pytest.approx((1.3 - kf.X0) / math.sqrt(kf.P0 + R), rel=1e-12)
    assert res.nis[1] == pytest.approx((0.9 - res.x[0]) / math.sqrt(res.P[0] + R), rel=1e-12)


def test_hold_skips_the_update_and_keeps_the_predicted_variance():
    t = np.array([100.0, 200.0, 300.0])
    z = np.array([1.0, 9.0, 1.0])
    res = kf.run(t, z, 1e-4, nis_gate=3.0, gate_action="hold")
    free = kf.run(t[:1], z[:1], 1e-4)
    assert list(res.degraded) == [False, True, False]
    assert res.x[1] == res.x[0]
    assert res.P[1] == free.P[0] + kf.Q_REL * res.x[0] ** 2 * 100.0
    assert res.x[2] == pytest.approx(1.0, abs=1e-3)


def test_inflate_limits_the_step_to_the_gate():
    """A gated update moves the state by P gate^2 / nu^2 of the innovation, always less than the free update."""
    t, z, R, gate = np.array([100.0, 200.0]), np.array([1.0, 3.0]), 1e-4, 3.0
    res = kf.run(t, z, R, nis_gate=gate, gate_action="inflate", q_rel=0.0)
    free = kf.run(t, z, R, q_rel=0.0)
    P1, nu = res.P[0], 3.0 - res.x[0]
    assert res.degraded[1]
    assert res.x[1] - res.x[0] == pytest.approx(P1 * gate * gate / nu, rel=1e-12)
    assert 0.0 < res.x[1] - res.x[0] < free.x[1] - free.x[0]
    assert res.P[1] == pytest.approx(P1 * (1.0 - P1 * gate * gate / (nu * nu)), rel=1e-12)
    assert 0.0 < res.P[1] <= P1


@pytest.mark.parametrize("seed", range(100))
def test_property_gated_filter_stays_finite_and_positive(seed):
    """Property (seeded): for any finite series and any action the estimate stays finite and P stays in (0, prior]."""
    rng = np.random.default_rng(1000 + seed)
    t, z, R = _series(seed)
    z = z + (rng.random(len(z)) < 0.2) * rng.standard_normal(len(z)) * 10.0  # 20 % gross outliers
    for action in kf.GATE_ACTIONS:
        res = kf.run(t, z, R, nis_gate=float(rng.uniform(0.5, 6.0)), gate_action=action)
        assert np.all(np.isfinite(res.x)) and np.all(np.isfinite(res.P)) and np.all(np.isfinite(res.nis))
        assert np.all(res.P > 0.0)
        assert res.degraded.dtype == bool and len(res.degraded) == len(z)


@pytest.mark.parametrize("action", ["inflate", "hold"])
def test_single_outlier_is_rejected(action):
    rng = np.random.default_rng(3)
    t = np.arange(1, 101) * 5400.0
    z = 0.9 + 0.005 * rng.standard_normal(100)
    z[60] = 2.0
    free = kf.run(t, z, 2.5e-5)
    gated = kf.run(t, z, 2.5e-5, nis_gate=3.0, gate_action=action)
    assert abs(gated.x[60] - 0.9) < 0.1 * abs(free.x[60] - 0.9)
    assert gated.degraded[60]


def test_hold_never_follows_a_real_step_but_flag_does():
    """The price of "hold": a genuine gain step is rejected for as long as it lasts. "flag" tracks it."""
    t = np.arange(1, 201) * 5400.0
    z = np.where(t < 100 * 5400.0, 0.9, 1.2)
    held = kf.run(t, z, 2.5e-5, nis_gate=3.0, gate_action="hold")
    flagged = kf.run(t, z, 2.5e-5, nis_gate=3.0, gate_action="flag")
    assert held.x[-1] == pytest.approx(0.9, abs=1e-6) and held.degraded[100:].all()
    assert flagged.x[-1] == pytest.approx(1.2, abs=1e-3) and flagged.degraded[100]


def test_flagged_outlier_that_is_used_drags_the_next_update_over_the_gate_too():
    """With "flag" the outlier is still used, so the state jumps and the following good arc is flagged as well."""
    res = kf.run(np.array([100.0, 200.0, 300.0]), np.array([1.0, 9.0, 1.0]), 1e-4, nis_gate=3.0, gate_action="flag")
    assert list(res.degraded) == [False, True, True]


def test_degraded_at_is_causal():
    t = np.array([100.0, 200.0, 300.0])
    res = kf.run(t, np.array([1.0, 9.0, 1.0]), 1e-4, nis_gate=3.0, gate_action="hold")
    flags = res.degraded_at(np.array([0.0, 99.9, 100.0, 199.9, 200.0, 299.9, 300.0, 1e9]))
    assert list(flags) == [False, False, False, False, True, True, False, False]


@pytest.mark.parametrize("gate", [float("nan"), float("inf"), -float("inf"), 0.0, -3.0, True, "3", [3.0]])
def test_contract_hostile_gate_is_rejected(gate):
    """[contract] NaN compares false with everything, so a NaN gate would silently never fire."""
    with pytest.raises(ValueError, match="nis_gate"):
        kf.run(np.array([100.0]), np.array([1.0]), 1e-4, nis_gate=gate)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_contract_non_finite_measurement_is_rejected_when_gated(bad):
    """[contract] a NaN innovation never exceeds the gate; it must not slip through as a normal update."""
    with pytest.raises(ValueError, match="finite"):
        kf.run(np.array([100.0, 200.0]), np.array([1.0, bad]), 1e-4, nis_gate=3.0)


@pytest.mark.parametrize("R", [float("nan"), float("inf"), -1e-6])
def test_contract_hostile_R_is_rejected_when_gated(R):
    with pytest.raises(ValueError, match="finite"):
        kf.run(np.array([100.0]), np.array([1.0]), R, nis_gate=3.0)


@pytest.mark.parametrize("gate", [None, 3.0])
def test_contract_unknown_action_is_rejected(gate):
    with pytest.raises(ValueError, match="gate_action"):
        kf.run(np.array([100.0]), np.array([1.0]), 1e-4, nis_gate=gate, gate_action="ignore")


def test_zero_variance_innovation_is_defined():
    """P = R = 0: an exactly met prediction has nis 0, any miss is infinitely surprising and trips the gate."""
    exact = kf.run(np.array([100.0]), np.array([1.0]), 0.0, p0=0.0, q_rel=0.0, nis_gate=3.0)
    assert exact.nis[0] == 0.0 and not exact.degraded[0]
    assert exact.x[0] == 1.0 and exact.P[0] == 0.0  # no 0/0: the state is kept
    ungated = kf.run(np.array([100.0]), np.array([1.5]), 0.0, p0=0.0, q_rel=0.0)
    assert ungated.x[0] == 1.0 and ungated.P[0] == 0.0 and math.isinf(ungated.nis[0])
    miss = kf.run(np.array([100.0]), np.array([1.5]), 0.0, p0=0.0, q_rel=0.0, nis_gate=3.0, gate_action="hold")
    assert math.isinf(miss.nis[0]) and miss.degraded[0] and miss.x[0] == 1.0


# --------------------------------------------------------------------------------------------- run_cell wiring
@pytest.fixture(scope="module")
def cells():
    kw = {"days": 1.0, "use_cache": False, "mc_draws": 20}
    return (scenarios.run_cell(400.0, "good", **kw),
            scenarios.run_cell(400.0, "good", nis_gate=3.0, gate_action="flag", keep_series=True, **kw))


def test_contract_run_cell_without_gate_has_no_new_keys(cells):
    """[contract] results/F*.json stay byte-identical: the ungated cell must not grow keys."""
    plain, _ = cells
    assert not {"nis_gate", "gate_action", "n_gated", "max_abs_nis", "degraded_bin_frac"} & set(plain)


def test_run_cell_flag_gate_reports_without_changing_the_product(cells):
    plain, gated = cells
    for key in plain:
        assert gated[key] == plain[key] or (plain[key] != plain[key] and gated[key] != gated[key]), key
    assert gated["nis_gate"] == 3.0 and gated["gate_action"] == "flag"
    assert gated["n_gated"] == int(np.sum(np.abs(gated["series"]["nis"]) > 3.0))
    assert 0.0 <= gated["degraded_bin_frac"] <= 1.0
    assert gated["series"]["degraded_b"].shape == gated["series"]["tb"].shape


def test_contract_run_cell_rejects_gate_with_two_state_filter():
    with pytest.raises(ValueError, match="variant 'C'"):
        scenarios.run_cell(400.0, "good", days=1.0, use_cache=False, mc_draws=5, beta=(0.1, 0.1), variant="C",
                           nis_gate=3.0)
