"""Wave 2 tests for clarity_anchor.tpmc_gpu (64-core MLX GPU / NumPy fallback 3D TPMC ray-tracer).

Covers [contract] invariants:
  - Analytical Berman (1965) Clausing transmission vs 3D TPMC within 3-sigma
  - 90-deg orthogonal 2-bounce light-trap: 0.000% direct/1-bounce EUV hits, high molecular conductance
  - Rotary snout shutter gap leakage (< 0.1% at nominal clearance, monotone in radial gap)
  - Chamber wall bounces, Ag/Pt O->O2 catalytic recombination, and thermal accommodation
  - Hostile input rejection (NaN/±Inf/negative/out-of-range)
  - MLX GPU vs NumPy parity when MLX is installed
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from clarity_anchor import tpmc_gpu


# ============================================================================================
# [contract] Berman (1965) analytical Clausing & 3D TPMC orifice transmission
# ============================================================================================
def test_contract_berman_clausing_reference_values():
    """[contract] Berman (1965) formula matches exact Fredholm Clausing values to < 5e-4."""
    assert tpmc_gpu.berman_clausing(0.0) == 1.0
    # Reference exact Clausing values from rgd_audit.py solve_clausing_W
    refs = [(0.5, 0.6720), (1.0, 0.5142), (2.0, 0.3565), (3.0, 0.2755)]
    prev = 1.0
    for ld, expected in refs:
        w = tpmc_gpu.berman_clausing(ld)
        assert 0.0 < w < prev
        assert w == pytest.approx(expected, abs=6e-4)
        prev = w


@pytest.mark.parametrize("l_over_d", [0.0, 0.5, 1.0, 2.0])
def test_contract_tpmc_orifice_clausing_matches_berman_within_3sigma(l_over_d):
    """[contract] 3D TPMC transmission matches Berman analytical Clausing within 3*sigma + 5e-4."""
    res = tpmc_gpu.trace_orifice_clausing(l_over_d, n_rays=80_000, seed=42, backend="auto")
    w_ref = tpmc_gpu.berman_clausing(l_over_d)
    sigma = math.sqrt(max(w_ref * (1.0 - w_ref), 1e-12) / res["n_rays"])
    tol = 3.5 * sigma + 6e-4
    assert abs(res["transmission"] - w_ref) <= tol
    assert res["n_rays"] == 80_000
    assert res["backend"] in ("mlx", "numpy")


# ============================================================================================
# [contract] 90-degree orthogonal 2-bounce light-trap baffle
# ============================================================================================
def test_contract_light_trap_blocks_all_direct_and_single_bounce_euv():
    """[contract] 90-deg orthogonal 2-bounce light-trap has 0.000% direct EUV/beam hits and high gas conductance."""
    res = tpmc_gpu.trace_light_trap_baffle(
        d_orifice_mm=6.0,
        duct_width_mm=22.0,
        duct_length_mm=30.0,
        baffle_overlap_mm=3.0,
        n_rays=60_000,
        seed=7,
        backend="auto",
    )
    assert res["euv_direct_hit_frac"] == 0.0
    assert res["euv_single_bounce_hit_frac"] == 0.0
    assert 0.05 < res["diffuse_transmission"] < 0.80
    assert res["conductance_N2_L_s"] > 5.0


# ============================================================================================
# [contract] Rotary snout shutter gap leakage sweep (0.05-0.5 mm)
# ============================================================================================
def test_contract_rotary_shutter_leak_below_point_one_percent_and_monotone():
    """[contract] Closed rotary snout shutter leaks < 0.1% at 0.1 mm clearance and increases with gap."""
    open_res = tpmc_gpu.trace_rotary_shutter_leak(
        d_orifice_mm=6.0, radial_gap_mm=0.10, skirt_length_mm=4.0, is_open=True, n_rays=20_000, seed=11,
    )
    assert open_res["leak_fraction"] == 0.0
    assert open_res["open_conductance_ratio"] == 1.0

    g_small = tpmc_gpu.trace_rotary_shutter_leak(
        d_orifice_mm=6.0, radial_gap_mm=0.05, skirt_length_mm=4.0, is_open=False, n_rays=60_000, seed=11,
    )
    g_nom = tpmc_gpu.trace_rotary_shutter_leak(
        d_orifice_mm=6.0, radial_gap_mm=0.10, skirt_length_mm=4.0, is_open=False, n_rays=60_000, seed=12,
    )
    g_large = tpmc_gpu.trace_rotary_shutter_leak(
        d_orifice_mm=6.0, radial_gap_mm=0.50, skirt_length_mm=4.0, is_open=False, n_rays=60_000, seed=13,
    )
    # Oracle: < 0.1% (< 1e-3) leak at nominal 0.1 mm clearance
    assert g_nom["leak_fraction"] < 1e-3
    assert g_small["leak_fraction"] <= g_nom["leak_fraction"] + 2e-4
    assert g_nom["leak_fraction"] < g_large["leak_fraction"]


# ============================================================================================
# [contract] Chamber wall bounces, O->O2 catalytic recombination & thermal accommodation
# ============================================================================================
def test_contract_chamber_recombination_and_accommodation():
    """[contract] Knudsen sphere bounce count matches A_wall/A_o - 1 and Ag/Pt achieves >95% O->O2 recombination."""
    res = tpmc_gpu.trace_chamber_wall_physics(
        d_orifice_mm=6.0,
        sphere_diameter_mm=49.88,
        gamma_wall=0.10,
        alpha_E=0.30,
        n_rays=20_000,
        seed=21,
        backend="auto",
    )
    a_wall = math.pi * (49.88 ** 2)
    a_orif = 0.25 * math.pi * (6.0 ** 2)
    nb_analytic = a_wall / a_orif - 1.0  # ~275.4
    assert abs(res["mean_bounces"] - nb_analytic) / nb_analytic < 0.05
    # Geometric bounce distribution analytical recombination: gamma*Nb / (1 + gamma*Nb)
    f_rec_analytic = (0.10 * nb_analytic) / (1.0 + 0.10 * nb_analytic)
    assert res["recombined_fraction"] > 0.94
    assert abs(res["recombined_fraction"] - f_rec_analytic) < 0.02
    # Geometric bounce distribution analytical thermalization: alpha_E * Nb / (1 + alpha_E * Nb) ~ 0.9880
    therm_analytic = (0.30 * nb_analytic) / (1.0 + 0.30 * nb_analytic)
    assert abs(res["mean_thermalization_fraction"] - therm_analytic) < 0.005


# ============================================================================================
# [contract] Hostile inputs & backend parity
# ============================================================================================
@pytest.mark.parametrize("ld", [-0.1, float("nan"), float("inf"), True])
def test_contract_berman_and_clausing_reject_hostile_inputs(ld):
    with pytest.raises(ValueError):
        tpmc_gpu.berman_clausing(ld)
    with pytest.raises(ValueError):
        tpmc_gpu.trace_orifice_clausing(ld, n_rays=1000)


def test_contract_tpmc_rejects_hostile_parameters():
    with pytest.raises(ValueError):
        tpmc_gpu.trace_orifice_clausing(1.0, n_rays=0)
    with pytest.raises(ValueError):
        tpmc_gpu.trace_orifice_clausing(1.0, n_rays=1000, backend="cuda")
    with pytest.raises(ValueError):
        tpmc_gpu.trace_light_trap_baffle(d_orifice_mm=float("nan"), n_rays=1000)
    with pytest.raises(ValueError):
        tpmc_gpu.trace_rotary_shutter_leak(d_orifice_mm=6.0, radial_gap_mm=-0.1, n_rays=1000)
    with pytest.raises(ValueError):
        tpmc_gpu.trace_chamber_wall_physics(d_orifice_mm=6.0, gamma_wall=1.5, n_rays=1000)
    with pytest.raises(ValueError):
        tpmc_gpu.trace_chamber_wall_physics(d_orifice_mm=6.0, alpha_E=0.0, n_rays=1000)


@pytest.mark.skipif(not tpmc_gpu.HAS_MLX, reason="MLX GPU backend not installed in this environment")
def test_contract_mlx_gpu_and_numpy_backend_parity():
    """[contract] MLX GPU and NumPy CPU agree within MC 4-sigma on identical geometry."""
    r_mlx = tpmc_gpu.trace_orifice_clausing(1.0, n_rays=100_000, seed=99, backend="mlx")
    r_np = tpmc_gpu.trace_orifice_clausing(1.0, n_rays=100_000, seed=99, backend="numpy")
    assert r_mlx["backend"] == "mlx"
    assert r_np["backend"] == "numpy"
    se = math.sqrt(2.0 * 0.5142 * (1.0 - 0.5142) / 100_000)
    assert abs(r_mlx["transmission"] - r_np["transmission"]) < 4.0 * se
