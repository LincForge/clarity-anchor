import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from clarity_anchor import anchor, gauge, orbit, pod, scenarios
from clarity_anchor import filter as kf


def test_c_noiseless_one_arc_unit():
    """(c) K = 1.2, noiseless measurement -> K_hat = 1.2 after one arc."""
    res = kf.run(np.array([5400.0]), np.array([1.2]), R=0.0)
    assert res.x[0] == pytest.approx(1.2, abs=1e-12)


def test_c_noiseless_one_arc_end_to_end():
    tr = scenarios.build_truth(400.0, days=0.2, use_cache=False)
    rng = np.random.default_rng(0)
    meas = gauge.measure(tr.rho1, 1.2, 1.0, rng, noise=False)
    tp, rp, vp = pod.observe(tr.t, tr.states, "perfect", rng)
    a = anchor.compute(tr.t1, meas, tp, rp, vp, tr.T_orb, tr.B_true, orbit.C_R)
    res = kf.run(a["t_end"][:1], a["z_inv"][:1], R=1e-14)  # state y = 1/K_eff
    print(f"\n(c) K_hat = 1/y_hat after one arc = {1 / res.x[0]:.9f}")
    assert 1 / res.x[0] == pytest.approx(1.2, abs=1e-5)


def test_filter_averages_noise_and_holds_between_updates():
    rng = np.random.default_rng(1)
    tm = np.arange(1, 201) * 5400.0
    z = 0.9 + 0.01 * rng.standard_normal(200)
    res = kf.run(tm, z, R=1e-4)
    assert res.x[-1] == pytest.approx(0.9, abs=0.005)
    Q = kf.Q_REL * 0.81 * 5400.0  # per-arc process noise at x ~ 0.9
    assert res.P[-1] == pytest.approx(np.sqrt(Q * 1e-4) - Q / 2, rel=0.1)  # Riccati steady state
    k = res.at(np.array([0.0, 5400.0, 5401.0, 2 * 5400.0 - 1]))
    assert k[0] == pytest.approx(kf.X0)
    assert k[1] == res.x[0] and k[2] == res.x[0] and k[3] == res.x[0]


# --------------------------------------------------------------------------------------------- DbC [contract] tests
@pytest.mark.parametrize("nis_gate", [None, 3.0])
def test_contract_negative_dt_between_measurements_is_rejected(nis_gate):
    """[contract] Decreasing timestamps give dt < 0, which can drive P < 0 and gain outside [0, 1]."""
    with pytest.raises(ValueError, match="non-decreasing|dt"):
        kf.run(np.array([200.0, 100.0]), np.array([1.0, 1.1]), R=1e-4, q_rel=1e-2, nis_gate=nis_gate)


@pytest.mark.parametrize("t_meas,t0", [([-1.0], 0.0), ([5.0, 10.0], 10.0)])
@pytest.mark.parametrize("nis_gate", [None, 3.0])
def test_contract_first_timestamp_before_t0_is_rejected(t_meas, t0, nis_gate):
    """[contract] t_meas[0] < t0 yields negative initial dt and must fail fast."""
    with pytest.raises(ValueError, match="non-decreasing|t0|dt"):
        kf.run(np.array(t_meas), np.ones(len(t_meas)), R=1e-4, t0=t0, nis_gate=nis_gate)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("nis_gate", [None, 3.0])
def test_contract_non_finite_timestamps_rejected(bad, nis_gate):
    """[contract] NaN/Inf in t_meas or t0 must fail fast with ValueError."""
    with pytest.raises(ValueError, match="finite"):
        kf.run(np.array([100.0, bad]), np.array([1.0, 1.1]), R=1e-4, nis_gate=nis_gate)
    with pytest.raises(ValueError, match="finite"):
        kf.run(np.array([100.0]), np.array([1.0]), R=1e-4, t0=bad, nis_gate=nis_gate)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_contract_non_finite_measurements_rejected_ungated(bad):
    """[contract] Hostile floats in z must be rejected even when nis_gate is None."""
    with pytest.raises(ValueError, match="finite"):
        kf.run(np.array([100.0, 200.0]), np.array([1.0, bad]), R=1e-4)


@pytest.mark.parametrize("kw", [
    {"R": float("nan")},
    {"R": float("inf")},
    {"R": -float("inf")},
    {"R": -1e-6},
    {"p0": float("nan")},
    {"p0": float("inf")},
    {"p0": -float("inf")},
    {"p0": -1e-6},
    {"q_rel": float("nan")},
    {"q_rel": float("inf")},
    {"q_rel": -float("inf")},
    {"q_rel": -1e-9},
    {"x0": float("nan")},
    {"x0": float("inf")},
    {"x0": -float("inf")},
    {"R": True},
    {"p0": "0.1"},
])
def test_contract_hostile_scalar_params_rejected(kw):
    """[contract] Non-finite or negative variance/noise scalars must raise ValueError."""
    params = {"R": 1e-4}
    params.update(kw)
    with pytest.raises(ValueError):
        kf.run(np.array([100.0, 200.0]), np.array([1.0, 1.1]), **params)


def test_contract_mismatched_t_and_z_lengths_rejected():
    """[contract] Mismatched t_meas and z lengths would leave uninitialized output slots."""
    with pytest.raises(ValueError, match="length|shape"):
        kf.run(np.array([100.0]), np.array([1.0, 1.1]), R=1e-4)
    with pytest.raises(ValueError, match="length|shape"):
        kf.run(np.array([100.0, 200.0]), np.array([1.0]), R=1e-4)


def test_contract_zero_dt_and_empty_series_are_valid():
    """[contract] Non-decreasing timestamps (dt == 0) and empty series are valid boundary cases."""
    res_dup = kf.run(np.array([0.0, 0.0, 100.0]), np.array([1.2, 0.8, 1.0]), R=1e-2, t0=0.0)
    assert np.all(np.isfinite(res_dup.x)) and np.all(res_dup.P >= 0.0)

    res_empty = kf.run(np.array([]), np.array([]), R=1e-2)
    assert len(res_empty.t) == 0 and len(res_empty.x) == 0 and len(res_empty.P) == 0
    assert float(res_empty.at(0.0)) == pytest.approx(kf.X0)


@settings(max_examples=150, deadline=None)
@given(
    t0=st.floats(min_value=-1e5, max_value=1e5, allow_nan=False, allow_infinity=False),
    dts=st.lists(
        st.floats(min_value=0.0, max_value=1e5, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=25,
    ),
    data=st.data(),
    x0=st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
    p0=st.floats(min_value=0.0, max_value=1e3, allow_nan=False, allow_infinity=False),
    R=st.floats(min_value=0.0, max_value=1e3, allow_nan=False, allow_infinity=False),
    q_rel=st.floats(min_value=0.0, max_value=1e-2, allow_nan=False, allow_infinity=False),
    nis_gate=st.one_of(
        st.none(),
        st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
    ),
    gate_action=st.sampled_from(kf.GATE_ACTIONS),
)
def test_contract_filter_invariants_property(t0, dts, data, x0, p0, R, q_rel, nis_gate, gate_action):
    """[contract] Property: on valid finite non-decreasing inputs, P >= 0, gain in [0, 1],
    and each posterior estimate lies between its prediction and measurement."""
    n = len(dts)
    z = data.draw(
        st.lists(
            st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
            min_size=n,
            max_size=n,
        )
    )
    t_meas = t0 + np.cumsum(np.asarray(dts, dtype=float))
    z_arr = np.asarray(z, dtype=float)

    res = kf.run(
        t_meas,
        z_arr,
        R,
        x0=x0,
        p0=p0,
        q_rel=q_rel,
        t0=t0,
        nis_gate=nis_gate,
        gate_action=gate_action,
    )

    assert np.all(np.isfinite(res.x))
    assert np.all(np.isfinite(res.P))
    assert np.all(res.P >= 0.0)
    assert np.all(np.isfinite(res.sigma_at(t_meas)))
    assert np.all(res.sigma_at(t_meas) >= 0.0)

    x_prev, p_prev, t_prev = float(x0), float(p0), float(t0)
    for k in range(n):
        dt = float(t_meas[k]) - t_prev
        assert dt >= 0.0
        p_pred = p_prev + q_rel * x_prev * x_prev * dt
        assert p_pred >= 0.0

        x_post = float(res.x[k])
        p_post = float(res.P[k])
        zk = float(z_arr[k])

        # Posterior variance never exceeds predicted variance and never goes negative
        assert 0.0 <= p_post <= p_pred * (1.0 + 1e-12) + 1e-15

        # Effective gain G in [0, 1] and posterior estimate lies between prediction and measurement
        nu = zk - x_prev
        tol = 1e-12 * max(1.0, abs(x_prev), abs(zk))
        lo, hi = min(x_prev, zk), max(x_prev, zk)
        assert lo - tol <= x_post <= hi + tol
        if abs(nu) > tol:
            g_eff = (x_post - x_prev) / nu
            assert -1e-12 <= g_eff <= 1.0 + 1e-12
        if p_pred > 0.0:
            g_var = 1.0 - p_post / p_pred
            assert -1e-12 <= g_var <= 1.0 + 1e-12

        x_prev, p_prev, t_prev = x_post, p_post, float(t_meas[k])
        assert math.isfinite(x_prev) and math.isfinite(p_prev)
