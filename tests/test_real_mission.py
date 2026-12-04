"""Wave 2 tests for clarity_anchor.real_mission (real ESA Swarm-A May 2024 Gannon G5 storm validation)
and SphericalHarmonicGravity in dynamic_orbit.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from clarity_anchor import dynamic_orbit, real_mission


def test_contract_read_cdf_rejects_hostile_bytes():
    """[contract] Pure-Python CDF v3 reader fails fast on invalid magic or truncated data."""
    with pytest.raises(ValueError, match="CDF v3"):
        real_mission.read_cdf_zvars(b"not a cdf file at all")
    with pytest.raises(ValueError):
        real_mission.read_cdf_zvars(b"")


def test_contract_parse_sp3_text_converts_gps_to_utc_and_km_to_m():
    """[contract] SP3c parser converts GPS->UTC (-18 s) and km->m accurately, and rejects empty/corrupt input."""
    sample = "\n".join([
        "#cV2024  5 11  0  0 18.00000000",
        "*  2024  5 11  0  0 18.00000000",
        "PL47    1000.500000  -2000.250000   6000.000000      0.008000",
        "VL47   10000.000000 -20000.000000  30000.000000 999999.999999",
        "*  2024  5 11  0  0 28.00000000",
        "PL47    1010.500000  -2020.250000   6030.000000      0.008000",
        "VL47   10000.000000 -20000.000000  30000.000000 999999.999999",
        "EOF",
    ])
    t_utc, r_m, v_ms = real_mission.parse_sp3_text(sample, sat_id="L47", gps_minus_utc_s=18.0, stride=1)
    assert np.allclose(t_utc, [0.0, 10.0])
    assert np.allclose(r_m[0], [1_000_500.0, -2_000_250.0, 6_000_000.0])
    assert np.allclose(v_ms[0], [1000.0, -2000.0, 3000.0])

    with pytest.raises(ValueError):
        real_mission.parse_sp3_text("no records here", sat_id="L47")


def test_contract_ecef_to_tod_preserves_radius_and_rejects_nan():
    """[contract] ECEF->TOD rotation is orthogonal (preserves |r|) and rejects non-finite inputs."""
    t = np.array([0.0, 1000.0, 5000.0])
    r = np.array([[6850e3, 0.0, 0.0], [4000e3, 5000e3, 2000e3], [0.0, -6850e3, 1000e3]])
    r_tod = real_mission.ecef_to_tod(t, r, epoch_jd=2460440.5)
    assert np.allclose(np.linalg.norm(r_tod, axis=1), np.linalg.norm(r, axis=1), rtol=1e-14)
    assert np.allclose(r_tod[:, 2], r[:, 2], rtol=1e-15)

    r_bad = r.copy()
    r_bad[1, 0] = float("nan")
    with pytest.raises(ValueError):
        real_mission.ecef_to_tod(t, r_bad, epoch_jd=2460440.5)


def test_contract_spherical_harmonic_gravity_matches_j2_j3_j4_c22_s22_and_rejects_hostile():
    """[contract] Degree-4 SphericalHarmonicGravity agrees with analytical J2/J3/J4/C22/S22 to < 1e-12."""
    C = np.zeros((5, 5))
    S = np.zeros((5, 5))
    C[0, 0] = 1.0
    C[2, 0] = -dynamic_orbit.J2
    C[3, 0] = -dynamic_orbit.J3
    C[4, 0] = -dynamic_orbit.J4
    C[2, 2] = dynamic_orbit.C22
    S[2, 2] = dynamic_orbit.S22
    sh = dynamic_orbit.SphericalHarmonicGravity(dynamic_orbit.MU, dynamic_orbit.R_E, C, S)

    fm_ana = dynamic_orbit.FullForceModel(third_body_moon=False, third_body_sun=False, srp=False, B=0.0)
    fm_sh = dynamic_orbit.FullForceModel(
        third_body_moon=False, third_body_sun=False, srp=False, B=0.0, gravity_model=sh,
    )
    st = np.array([4200e3, -3100e3, 4400e3, 0.0, 0.0, 0.0])
    a1 = fm_ana.accel(12345.0, st)
    a2 = fm_sh.accel(12345.0, st)
    assert np.linalg.norm(a1 - a2) / np.linalg.norm(a1) < 1e-12

    # Hostile checks
    with pytest.raises(ValueError):
        dynamic_orbit.SphericalHarmonicGravity(0.0, dynamic_orbit.R_E, C, S)
    C_nan = C.copy()
    C_nan[2, 0] = float("nan")
    with pytest.raises(ValueError):
        dynamic_orbit.SphericalHarmonicGravity(dynamic_orbit.MU, dynamic_orbit.R_E, C_nan, S)


@pytest.mark.skipif(
    not (real_mission.DEFAULT_DATA_DIR / "SW_OPER_DNSAPOD_2__20240511T000000_20240511T235930_0301.ZIP").exists(),
    reason="Real Swarm-A May 2024 files not staged in CLARITY_ANCHOR_DATA_DIR",
)
def test_contract_load_real_swarm_gannon_dataset_verified_sha256():
    """[contract] Loads genuine ESA Swarm-A May 10-12, 2024 Gannon G5 data with verified SHA-256 checksums."""
    ds = real_mission.load_swarm_gannon_2024()
    assert len(ds.days) == 3
    assert len(ds.t_density_s) == 3 * 2880
    assert np.all(np.isfinite(ds.rho_published)) and np.all(ds.rho_published > 0.0)
    # Gannon G5 superstorm peak > 6e-12 kg/m^3 at ~482 km
    assert float(np.max(ds.rho_published)) > 6.0e-12
    assert float(np.min(ds.rho_published)) < 6.0e-13
    assert len(ds.sha256) == 7  # 3 DNSAPOD + 3 MODA_SC_1B + 1 EGM96s
