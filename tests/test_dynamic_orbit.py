"""Wave 1 v2 tests for clarity_anchor.dynamic_orbit (Bug #2: full-force propagator + batch arc fit).

Follows LINC Design by Contract: [contract] tests for conservation laws, potential/gradient consistency,
zero-noise exact recovery, noisy kinematic POD convergence & formal uncertainty, and hostile-input rejection.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from clarity_anchor import anchor, dynamic_orbit, orbit, pod


# ============================================================================================
# [contract] Potential vs analytical acceleration gradient & ephemerides
# ============================================================================================
def test_contract_gravity_acceleration_matches_negative_gradient_of_potential():
    """[contract] Analytical J2+J3+J4+C22/S22 acceleration matches -grad(U) to < 1e-8 relative."""
    fm = dynamic_orbit.FullForceModel(
        third_body_moon=False, third_body_sun=False, srp=False, B=0.0,
    )
    rng = np.random.default_rng(42)
    eps = 1.0  # 1 m central difference step
    for t in (0.0, 12345.0, 54321.0):
        vec = rng.normal(size=3)
        r = vec / np.linalg.norm(vec) * (orbit.R_E + 450e3)
        state = np.concatenate([r, np.zeros(3)])
        a_ana = fm.accel(t, state)
        a_num = np.empty(3)
        for k in range(3):
            dr = np.zeros(3)
            dr[k] = eps
            up = dynamic_orbit.gravity_potential(t, r + dr)[0]
            um = dynamic_orbit.gravity_potential(t, r - dr)[0]
            a_num[k] = -(up - um) / (2.0 * eps)
        rel_err = np.linalg.norm(a_ana - a_num) / np.linalg.norm(a_ana)
        assert rel_err < 1e-8


def test_contract_sun_and_moon_ephemerides_physical_bounds():
    """[contract] Sun (~1 AU) and Moon (~384,400 km) ECI positions and tidal accelerations are physical."""
    for t in (0.0, 7 * 86400.0, 14 * 86400.0):
        rs = np.array(dynamic_orbit.sun_position(t))
        rm = np.array(dynamic_orbit.moon_position(t))
        ds = np.linalg.norm(rs)
        dm = np.linalg.norm(rm)
        assert 0.98 * orbit.AU < ds < 1.02 * orbit.AU
        assert 3.5e8 < dm < 4.1e8
        # Sun direction matches orbit.sun_unit to < 1e-12
        su = np.array(orbit.sun_unit(t))
        assert np.allclose(rs / ds, su, atol=1e-12)

    # Check third-body tidal acceleration order of magnitude at 500 km LEO
    r_sat = np.array([orbit.R_E + 500e3, 0.0, 0.0])
    fm_none = dynamic_orbit.FullForceModel(third_body_moon=False, third_body_sun=False, srp=False, B=0.0)
    fm_moon = dynamic_orbit.FullForceModel(third_body_moon=True, third_body_sun=False, srp=False, B=0.0)
    fm_sun = dynamic_orbit.FullForceModel(third_body_moon=False, third_body_sun=True, srp=False, B=0.0)
    s0 = np.concatenate([r_sat, np.zeros(3)])
    a_moon = fm_moon.accel(0.0, s0) - fm_none.accel(0.0, s0)
    a_sun = fm_sun.accel(0.0, s0) - fm_none.accel(0.0, s0)
    assert 1e-7 < np.linalg.norm(a_moon) < 5e-6
    assert 5e-8 < np.linalg.norm(a_sun) < 2e-6


# ============================================================================================
# [contract] Conservative invariants (Energy, L_z, and Rotating-Earth Jacobi Integral)
# ============================================================================================
def test_contract_zonal_only_conserves_energy_and_angular_momentum():
    """[contract] With J2+J3+J4 only (drag=0, SRP=0, 3rd-body=0, C22=S22=0), E and L_z are conserved < 1e-11."""
    fm = dynamic_orbit.FullForceModel(
        c22=0.0, s22=0.0, third_body_moon=False, third_body_sun=False, srp=False, B=0.0,
    )
    s0 = orbit.circular_state(450e3, inc_deg=87.0)
    T = orbit.kepler_period(450e3)
    t_eval = np.linspace(0.0, 5.0 * T, 501)
    t, states = dynamic_orbit.propagate(s0, t_eval, fm, method="DOP853", rtol=1e-12, atol=1e-12)

    r, v = states[:, :3], states[:, 3:]
    E = 0.5 * np.sum(v * v, axis=1) + dynamic_orbit.gravity_potential(t, r, c22=0.0, s22=0.0)
    Lz = r[:, 0] * v[:, 1] - r[:, 1] * v[:, 0]

    rel_E = np.max(np.abs(E - E[0])) / abs(E[0])
    rel_Lz = np.max(np.abs(Lz - Lz[0])) / abs(Lz[0])
    assert rel_E < 1e-11
    assert rel_Lz < 1e-11


def test_contract_rotating_earth_conserves_jacobi_integral_while_inertial_energy_oscillates():
    """[contract] With J2+J3+J4+C22/S22 (drag=0, SRP=0, 3rd-body=0), Jacobi J = E - omega_E*L_z is conserved < 1e-11,
    while J2-only inertial energy varies by > 100 J/kg (demonstrating Bug #2)."""
    fm = dynamic_orbit.FullForceModel(
        third_body_moon=False, third_body_sun=False, srp=False, B=0.0,
    )
    s0 = orbit.circular_state(500e3, inc_deg=87.0)
    T = orbit.kepler_period(500e3)
    t_eval = np.linspace(0.0, 5.0 * T, 501)
    t, states = dynamic_orbit.propagate(s0, t_eval, fm, method="DOP853", rtol=1e-12, atol=1e-12)

    r, v = states[:, :3], states[:, 3:]
    J = dynamic_orbit.jacobi_energy(t, r, v)
    rel_J = np.max(np.abs(J - J[0])) / abs(J[0])
    assert rel_J < 1e-11

    # Inertial J2-only energy oscillates strongly due to C22/S22 + J3/J4
    E_j2 = orbit.energy(r, v, j2=orbit.J2)
    assert np.ptp(E_j2) > 100.0  # > 100 J/kg non-drag swing!


# ============================================================================================
# [contract] Batch WLS Dynamic Arc Fit: exact noiseless recovery + noisy POD recovery
# ============================================================================================
def test_contract_batch_fit_exact_recovery_constant_density_zero_noise():
    """[contract] Zero-noise full-force orbit with constant density -> fit_arc recovers rho_true to < 1e-4 rel."""
    h_m = 500e3
    rho_true = 2.0e-12
    B = orbit.b_true(h_m)
    s0 = orbit.circular_state(h_m, inc_deg=87.0)
    T = orbit.kepler_period(h_m)
    t_obs = np.arange(0.0, T + 0.5, 10.0)

    fm_true = dynamic_orbit.FullForceModel(B=B, density=lambda t, x, y, z: rho_true)
    _, states = dynamic_orbit.propagate(s0, t_obs, fm_true, rtol=1e-12, atol=1e-12)

    # Estimator uses nominal density 1.0e-12 -> expects alpha_hat = 2.0 (rho_arc_hat = 2.0e-12)
    rho_nom = 1.0e-12
    fm_est = dynamic_orbit.FullForceModel(B=B, density=lambda t, x, y, z: rho_nom)
    res = dynamic_orbit.fit_arc(
        t_obs, states[:, :3], fm_est, sigma_r=0.05, alpha_init=1.0, rtol=1e-12, atol=1e-12,
    )
    assert res.converged is True
    assert res.alpha_hat == pytest.approx(2.0, rel=1e-4)
    assert res.rho_arc_hat == pytest.approx(rho_true, rel=1e-4)
    assert res.rms_pos_m < 1e-4


def test_contract_rk45_propagator_matches_dop853():
    """[contract] RK45 and DOP853 agree to < 5 mm over a full-force orbit (~1e-10 rel across x86_64/arm64)."""
    h_m = 450e3
    s0 = orbit.circular_state(h_m, inc_deg=87.0)
    T = orbit.kepler_period(h_m)
    t_eval = np.linspace(0.0, T, 101)
    fm = dynamic_orbit.FullForceModel(B=orbit.b_true(h_m), density=lambda t, x, y, z: 2e-12)
    _, s_dop = dynamic_orbit.propagate(s0, t_eval, fm, method="DOP853", rtol=1e-11, atol=1e-11)
    _, s_rk = dynamic_orbit.propagate(s0, t_eval, fm, method="RK45", rtol=1e-11, atol=1e-11)
    assert np.max(np.linalg.norm(s_dop[:, :3] - s_rk[:, :3], axis=1)) < 5e-3


def test_contract_benchmark_endpoint_vs_batch_returns_finite_advantage():
    """[contract] benchmark_endpoint_vs_batch quantifies full-force batch advantage over legacy J2 endpoint dE."""
    out = dynamic_orbit.benchmark_endpoint_vs_batch(
        600.0, storm_mult=1.0, n_orb=1, n_arcs=3, sigma_r=0.05, sigma_v=0.05e-3, srp_err=0.10, seed=7,
    )
    assert out["batch_dynamic_arc_fit"]["rms"] < 0.05
    assert out["legacy_j2_endpoint_on_full_force"]["rms"] > 10.0 * out["batch_dynamic_arc_fit"]["rms"]


def test_contract_batch_fit_exact_recovery_varying_storm_density_zero_noise():
    """[contract] Zero-noise 5x storm profile with unknown scale factor -> fit_arc recovers scale to < 1e-4 rel."""
    h_m = 400e3
    B = orbit.b_true(h_m)
    s0 = orbit.circular_state(h_m, inc_deg=87.0)
    T = orbit.kepler_period(h_m)
    t_obs = np.arange(0.0, T + 0.5, 10.0)

    def profile(t, x, y, z):
        # Diurnal + 5x mid-arc storm profile
        return 3.0e-12 * (1.0 + 0.3 * math.sin(2.0 * math.pi * t / T) + 4.0 * math.exp(-((t - 0.5 * T) / 900.0) ** 2))

    alpha_true = 1.35
    fm_true = dynamic_orbit.FullForceModel(B=B, density=profile, density_scale=alpha_true)
    _, states = dynamic_orbit.propagate(s0, t_obs, fm_true, rtol=1e-12, atol=1e-12)

    fm_est = dynamic_orbit.FullForceModel(B=B, density=profile, density_scale=1.0)
    res = dynamic_orbit.fit_arc(
        t_obs, states[:, :3], fm_est, sigma_r=0.05, alpha_init=1.0, rtol=1e-12, atol=1e-12,
    )
    assert res.converged is True
    assert res.alpha_hat == pytest.approx(alpha_true, rel=1e-4)
    assert res.rms_pos_m < 5e-4


def test_contract_batch_fit_noisy_pod_beats_legacy_endpoint_at_600km():
    """[contract] At 600 km with noisy kinematic POD (5 cm) on full-force orbit, batch arc fit recovers density
    accurately with finite formal uncertainty, dramatically outperforming legacy J2 endpoint dE."""
    h_m = 600e3
    rho_true = 5.0e-13
    B = orbit.b_true(h_m)
    s0 = orbit.circular_state(h_m, inc_deg=87.0)
    T = orbit.kepler_period(h_m)
    t_obs = np.arange(0.0, 3.0 * T + 0.5, 10.0)

    fm_true = dynamic_orbit.FullForceModel(B=B, density=lambda t, x, y, z: rho_true)
    _, states = dynamic_orbit.propagate(s0, t_obs, fm_true, rtol=1e-11, atol=1e-11)

    rng = np.random.default_rng(123)
    sigma_r = 0.05
    r_noisy = states[:, :3] + rng.normal(0.0, sigma_r, size=states[:, :3].shape)
    v_noisy = states[:, 3:] + rng.normal(0.0, 0.05e-3, size=states[:, 3:].shape)

    fm_est = dynamic_orbit.FullForceModel(B=B, density=lambda t, x, y, z: 5.0e-13)
    res = dynamic_orbit.fit_arc(t_obs, r_noisy, fm_est, sigma_r=sigma_r, alpha_init=0.8)
    assert res.converged is True
    assert np.isfinite(res.sigma_alpha) and res.sigma_alpha > 0.0
    assert 0.5 < res.chi2_red < 1.6
    batch_rel_err = abs(res.rho_arc_hat / rho_true - 1.0)
    assert batch_rel_err < 0.05  # < 5% error at 600 km!

    # Compare against legacy J2 endpoint dE on the same full-force trajectory
    t1 = np.arange(0.0, t_obs[-1] + 0.5, 1.0)
    a_leg = anchor.compute(t1, np.full_like(t1, rho_true), t_obs, r_noisy, v_noisy, 3.0 * T, B, orbit.C_R)
    legacy_rel_err = abs(a_leg["z_inv"][0] - 1.0)
    # Legacy J2 endpoint is catastrophically corrupted by C22/S22 + Moon/Sun tides
    assert legacy_rel_err > 10.0 * batch_rel_err


# ============================================================================================
# [contract] Hostile input rejection (DbC) & Hypothesis property test
# ============================================================================================
@pytest.mark.parametrize(
    "kw",
    [
        {"mass": 0.0},
        {"mass": -10.0},
        {"mass": float("nan")},
        {"mass": float("inf")},
        {"area": -1.0},
        {"area": float("nan")},
        {"B": -0.01},
        {"B": float("nan")},
        {"cr": float("nan")},
        {"mu": 0.0},
        {"density_scale": float("nan")},
    ],
)
def test_contract_force_model_rejects_hostile_params(kw):
    """[contract] FullForceModel fails fast on NaN/Inf/zero-mass/negative parameters."""
    with pytest.raises(ValueError):
        dynamic_orbit.FullForceModel(**kw)


def test_contract_propagate_and_fit_arc_reject_hostile_inputs():
    """[contract] propagate and fit_arc fail fast on NaN/Inf/empty/non-monotonic/degenerate inputs."""
    fm = dynamic_orbit.FullForceModel(B=0.015, density=lambda t, x, y, z: 1e-12)
    s0 = orbit.circular_state(400e3)
    t = np.arange(0.0, 100.0, 10.0)

    # Hostile s0
    s_nan = s0.copy()
    s_nan[0] = float("nan")
    with pytest.raises(ValueError):
        dynamic_orbit.propagate(s_nan, t, fm)
    with pytest.raises(ValueError):
        dynamic_orbit.propagate(np.zeros(6), t, fm)  # inside Earth / r=0
    with pytest.raises(ValueError):
        dynamic_orbit.propagate(s0, np.array([0.0]), fm)  # too few points
    with pytest.raises(ValueError):
        dynamic_orbit.propagate(s0, np.array([10.0, 5.0, 20.0]), fm)  # non-monotonic

    # Hostile fit_arc inputs
    _, states = dynamic_orbit.propagate(s0, t, fm)
    r_ok = states[:, :3]
    r_nan = r_ok.copy()
    r_nan[2, 1] = float("nan")
    with pytest.raises(ValueError):
        dynamic_orbit.fit_arc(t, r_nan, fm, sigma_r=0.05)
    with pytest.raises(ValueError):
        dynamic_orbit.fit_arc(t, r_ok, fm, sigma_r=0.0)
    with pytest.raises(ValueError):
        dynamic_orbit.fit_arc(t, r_ok, fm, sigma_r=float("nan"))
    with pytest.raises(ValueError):
        dynamic_orbit.fit_arc(t, r_ok[:3], fm, sigma_r=0.05)  # length mismatch
    with pytest.raises(ValueError):
        dynamic_orbit.fit_arc(t, r_ok, dynamic_orbit.FullForceModel(B=0.0), sigma_r=0.05)  # drag disabled


@given(
    alt_km=st.floats(min_value=250.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
    lat_deg=st.floats(min_value=-89.0, max_value=89.0, allow_nan=False, allow_infinity=False),
    lon_deg=st.floats(min_value=0.0, max_value=360.0, allow_nan=False, allow_infinity=False),
    t_s=st.floats(min_value=0.0, max_value=14 * 86400.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=50)
def test_contract_property_gravity_finite_and_inward(alt_km, lat_deg, lon_deg, t_s):
    """[contract] Property test: gravity acceleration is always finite and points inward (a . r < 0)."""
    r_mag = orbit.R_E + alt_km * 1e3
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    r = np.array([
        r_mag * math.cos(lat) * math.cos(lon),
        r_mag * math.cos(lat) * math.sin(lon),
        r_mag * math.sin(lat),
    ])
    fm = dynamic_orbit.FullForceModel(third_body_moon=True, third_body_sun=True, srp=False, B=0.0)
    a = fm.accel(t_s, np.concatenate([r, np.zeros(3)]))
    assert np.all(np.isfinite(a))
    assert float(np.dot(a, r)) < 0.0
    u = dynamic_orbit.gravity_potential(t_s, r)
    assert np.all(np.isfinite(u)) and u[0] < 0.0
