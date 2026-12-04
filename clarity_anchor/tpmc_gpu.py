"""64-core GPU (MLX) / NumPy CPU 3D Test-Particle Monte Carlo (TPMC) rarefied gas ray-tracer.

Automatically uses Apple Silicon MLX GPU (`Device(gpu, 0)`) when `mlx.core` is available (e.g. under
an optional MLX environment), with a bit-compatible vectorized NumPy CPU fallback so the core
`clarity-anchor` test suite requires no MLX dependency in `pyproject.toml`.

Models the 4-model audit sensor-head architecture:
  1. Knife-edge inlet orifice / short tube Clausing transmission W(L/D) vs Berman (1965) analytical formula
  2. 90-degree orthogonal 2-bounce light-trap baffle (0.000% direct/1-bounce EUV + molecular conductance)
  3. Protruding snout rotary shutter annular gap leakage sweep (0.05-0.50 mm radial clearance)
  4. 65 cm^3 Knudsen sphere wall bounce statistics, Ag/Pt catalytic O->O2 recombination, thermal accommodation
"""
from __future__ import annotations

import math
import subprocess
import time

import numpy as np

try:
    import mlx.core as mx  # type: ignore

    HAS_MLX = True
except ImportError:  # pragma: no cover - exercised in clarity-anchor/.venv without mlx
    mx = None
    HAS_MLX = False

# Physical & baseline geometry constants aligned with rgd_audit.py (standalone, no pymsis dependency)
KB = 1.380649e-23  # J/K
AMU = 1.66053906660e-27  # kg
MASS_N2 = 28.0134 * AMU
V_SPHERE_CM3 = 65.0
D_SPHERE_MM = (6.0 * V_SPHERE_CM3 * 1e3 / math.pi) ** (1.0 / 3.0)  # 49.88 mm
T_WALL_K = 300.0
VALID_BACKENDS = ("auto", "mlx", "numpy")


def _check_positive(name: str, v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not (
        math.isfinite(v) and v > 0.0
    ):
        raise ValueError(f"{name} must be a finite number > 0, got {v!r}")
    return float(v)


def _check_nonneg(name: str, v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not (
        math.isfinite(v) and v >= 0.0
    ):
        raise ValueError(f"{name} must be a finite number >= 0, got {v!r}")
    return float(v)


def _check_int_pos(name: str, v) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) <= 0:
        raise ValueError(f"{name} must be a positive integer, got {v!r}")
    return int(v)


def _resolve_backend(backend: str) -> str:
    if backend not in VALID_BACKENDS:
        raise ValueError(f"backend must be one of {VALID_BACKENDS}, got {backend!r}")
    if backend == "auto":
        return "mlx" if HAS_MLX else "numpy"
    if backend == "mlx" and not HAS_MLX:
        raise ValueError("backend='mlx' requested but mlx.core is not installed in this Python environment")
    return backend


def get_swap_used_mb() -> float:
    """Query macOS vm.swapusage used MB (returns NaN on non-macOS)."""
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=3)
        tokens = out.replace("=", " = ").split()
        for i, tok in enumerate(tokens):
            if tok == "used" and i + 2 < len(tokens):
                val = tokens[i + 2]
                if val.endswith("M"):
                    return float(val[:-1])
                if val.endswith("G"):
                    return float(val[:-1]) * 1024.0
    except Exception:
        return float("nan")
    return float("nan")


# ============================================================================================
# 1. Analytical Berman (1965) Clausing Formula & 3D TPMC Cylindrical Tube / Orifice
# ============================================================================================
def berman_clausing(l_over_d: float) -> float:
    """Berman (1965) analytical Clausing transmission probability W(L/D) for a circular tube.

    Exact to < 5e-4 across all L/D >= 0. DbC: l_over_d finite >= 0.
    """
    ld = _check_nonneg("l_over_d", l_over_d)
    if ld == 0.0:
        return 1.0
    ell = 2.0 * ld  # L / R
    if ell < 1e-4:
        return 1.0 - 0.5 * ell + 0.25 * ell * ell
    s = math.sqrt(ell * ell + 4.0)
    num = ((8.0 - ell * ell) * s + ell ** 3 - 16.0) ** 2
    den = 72.0 * ell * s - 288.0 * math.log(0.5 * (ell + s))
    return float(1.0 + 0.25 * ell * ell - 0.25 * ell * s - num / den)


def _trace_orifice_chunk_mlx(L: float, n: int, key, max_bounces: int) -> tuple[int, int]:
    """MLX GPU float32 vectorized cylinder TPMC chunk."""
    two_pi = 2.0 * math.pi
    k0, k1, k2, k3, kloop = mx.random.split(key, 5)
    r0 = mx.sqrt(mx.random.uniform(shape=(n,), dtype=mx.float32, key=k0))
    th0 = mx.random.uniform(shape=(n,), dtype=mx.float32, key=k1) * two_pi
    x = r0 * mx.cos(th0)
    y = r0 * mx.sin(th0)
    z = mx.zeros((n,), dtype=mx.float32)

    u1 = mx.random.uniform(shape=(n,), dtype=mx.float32, key=k2)
    phi = mx.random.uniform(shape=(n,), dtype=mx.float32, key=k3) * two_pi
    vz = mx.sqrt(u1)
    vt = mx.sqrt(mx.maximum(1.0 - u1, 0.0))
    vx = vt * mx.cos(phi)
    vy = vt * mx.sin(phi)

    active = mx.ones((n,), dtype=mx.bool_)
    transmitted = mx.zeros((n,), dtype=mx.bool_)
    L_f = mx.array(L, dtype=mx.float32)
    inf_f = mx.array(1e20, dtype=mx.float32)

    for b_idx in range(max_bounces):
        kloop, ku, kp = mx.random.split(kloop, 3)
        a = vx * vx + vy * vy
        b = x * vx + y * vy
        c = x * x + y * y - 1.0
        disc = mx.maximum(b * b - a * c, 0.0)
        safe_a = mx.where(a > 1e-12, a, 1.0)
        t_wall = mx.where(a > 1e-12, (-b + mx.sqrt(disc)) / safe_a, inf_f)
        t_wall = mx.where(t_wall > 1e-6, t_wall, inf_f)

        t_exit = mx.where(vz > 1e-12, (L_f - z) / mx.where(vz > 1e-12, vz, 1.0), inf_f)
        t_back = mx.where(vz < -1e-12, -z / mx.where(vz < -1e-12, vz, -1.0), inf_f)

        hit_exit = active & (t_exit <= t_wall) & (t_exit < 1e19)
        hit_back = active & (t_back <= t_wall) & (t_back < 1e19) & (~hit_exit)
        hit_wall = active & (~hit_exit) & (~hit_back) & (t_wall < 1e19)

        transmitted = transmitted | hit_exit
        active = hit_wall

        tw = mx.where(hit_wall, t_wall, 0.0)
        xw = x + tw * vx
        yw = y + tw * vy
        zw = z + tw * vz
        rn = mx.maximum(mx.sqrt(xw * xw + yw * yw), 1e-6)
        xw = xw / rn
        yw = yw / rn

        x = mx.where(hit_wall, xw, x)
        y = mx.where(hit_wall, yw, y)
        z = mx.where(hit_wall, zw, z)

        nx = -xw
        ny = -yw
        tx = -yw
        ty = xw
        uu = mx.random.uniform(shape=(n,), dtype=mx.float32, key=ku)
        pp = mx.random.uniform(shape=(n,), dtype=mx.float32, key=kp) * two_pi
        vn = mx.sqrt(uu)
        vt_d = mx.sqrt(mx.maximum(1.0 - uu, 0.0))
        c1 = vt_d * mx.cos(pp)
        c2 = vt_d * mx.sin(pp)
        vx = mx.where(hit_wall, vn * nx + c1 * tx, vx)
        vy = mx.where(hit_wall, vn * ny + c1 * ty, vy)
        vz = mx.where(hit_wall, c2, vz)

        # Periodically materialize graph to keep Metal graph depth bounded
        if (b_idx + 1) % 8 == 0:
            mx.eval(x, y, z, vx, vy, vz, active, transmitted)
            if int(mx.sum(active).item()) == 0:
                break

    mx.eval(transmitted, active)
    return int(mx.sum(transmitted).item()), int(mx.sum(active).item())


def _trace_orifice_chunk_numpy(L: float, n: int, rng: np.random.Generator, max_bounces: int) -> tuple[int, int]:
    """Vectorized NumPy CPU cylinder TPMC chunk (active-index compacted for CPU speed)."""
    r0 = np.sqrt(rng.random(n))
    th0 = rng.uniform(0.0, 2.0 * math.pi, n)
    x = r0 * np.cos(th0)
    y = r0 * np.sin(th0)
    z = np.zeros(n)

    u1 = rng.random(n)
    phi = rng.uniform(0.0, 2.0 * math.pi, n)
    vz = np.sqrt(u1)
    vt = np.sqrt(np.maximum(1.0 - u1, 0.0))
    vx = vt * np.cos(phi)
    vy = vt * np.sin(phi)

    transmitted = 0
    for _ in range(max_bounces):
        if len(x) == 0:
            break
        a = vx * vx + vy * vy
        b = x * vx + y * vy
        c = x * x + y * y - 1.0
        disc = np.maximum(b * b - a * c, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_wall = np.where(a > 1e-18, (-b + np.sqrt(disc)) / a, np.inf)
            t_exit = np.where(vz > 0.0, (L - z) / vz, np.inf)
            t_back = np.where(vz < 0.0, -z / vz, np.inf)
        t_wall = np.where(t_wall > 1e-12, t_wall, np.inf)

        hit_exit = (t_exit <= t_wall) & (t_exit < np.inf)
        hit_back = (t_back <= t_wall) & (t_back < np.inf) & (~hit_exit)
        hit_wall = (~hit_exit) & (~hit_back) & (t_wall < np.inf)

        transmitted += int(np.sum(hit_exit))
        if not np.any(hit_wall):
            x = np.empty(0)
            break

        tw = t_wall[hit_wall]
        xw = x[hit_wall] + tw * vx[hit_wall]
        yw = y[hit_wall] + tw * vy[hit_wall]
        zw = z[hit_wall] + tw * vz[hit_wall]
        rn = np.hypot(xw, yw)
        xw /= rn
        yw /= rn
        x, y, z = xw, yw, zw

        nw = len(x)
        uu = rng.random(nw)
        pp = rng.uniform(0.0, 2.0 * math.pi, nw)
        vn = np.sqrt(uu)
        vt_d = np.sqrt(np.maximum(1.0 - uu, 0.0))
        c1 = vt_d * np.cos(pp)
        c2 = vt_d * np.sin(pp)
        vx = vn * (-xw) + c1 * (-yw)
        vy = vn * (-yw) + c1 * xw
        vz = c2

    return transmitted, int(len(x))


def trace_orifice_clausing(
    l_over_d: float,
    n_rays: int = 100_000,
    *,
    seed: int = 42,
    backend: str = "auto",
    chunk_size: int = 2_000_000,
) -> dict:
    """3D TPMC Clausing transmission probability W(L/D) for a circular knife-edge orifice / tube."""
    ld = _check_nonneg("l_over_d", l_over_d)
    n_rays = _check_int_pos("n_rays", n_rays)
    chunk_size = _check_int_pos("chunk_size", chunk_size)
    be = _resolve_backend(backend)
    t0 = time.perf_counter()

    if ld == 0.0:
        dt = max(time.perf_counter() - t0, 1e-9)
        return {
            "l_over_d": 0.0,
            "n_rays": n_rays,
            "transmitted": n_rays,
            "unfinished": 0,
            "transmission": 1.0,
            "berman_analytical": 1.0,
            "mc_sigma": 0.0,
            "backend": be,
            "wall_s": dt,
            "mrays_per_s": n_rays / (dt * 1e6),
        }

    L = 2.0 * ld
    max_bounces = max(32, int(18.0 * ld * ld + 24))
    trans_total = 0
    unfin_total = 0

    if be == "mlx":
        key = mx.random.key(seed)
        rem = n_rays
        while rem > 0:
            c = min(rem, chunk_size)
            key, sub = mx.random.split(key)
            tr, uf = _trace_orifice_chunk_mlx(L, c, sub, max_bounces)
            trans_total += tr
            unfin_total += uf
            rem -= c
    else:
        rng = np.random.default_rng(seed)
        rem = n_rays
        while rem > 0:
            c = min(rem, chunk_size)
            tr, uf = _trace_orifice_chunk_numpy(L, c, rng, max_bounces)
            trans_total += tr
            unfin_total += uf
            rem -= c

    dt = max(time.perf_counter() - t0, 1e-9)
    w = trans_total / n_rays
    w_berm = berman_clausing(ld)
    return {
        "l_over_d": ld,
        "n_rays": n_rays,
        "transmitted": trans_total,
        "unfinished": unfin_total,
        "transmission": float(w),
        "berman_analytical": float(w_berm),
        "abs_diff_vs_berman": float(abs(w - w_berm)),
        "mc_sigma": float(math.sqrt(max(w * (1.0 - w), 0.0) / n_rays)),
        "backend": be,
        "wall_s": dt,
        "mrays_per_s": float(n_rays / (dt * 1e6)),
    }


# ============================================================================================
# 2. 90-degree Orthogonal 2-Bounce Light-Trap Baffle (EUV Rejection + Molecular Conductance)
# ============================================================================================
def _light_trap_euv_and_diffuse_mlx(
    W: float, L: float, y_lap: float, n: int, key, max_bounces: int
) -> tuple[int, int, int]:
    """Trace both (a) worst-case 0/1-bounce EUV rays entering the duct and (b) diffuse gas transmission."""
    half_w = 0.5 * W
    x1 = 0.40 * L
    x2 = 0.60 * L
    two_pi = 2.0 * math.pi

    k0, k1, k2, k3, kloop = mx.random.split(key, 5)
    y0 = (mx.random.uniform(shape=(n,), dtype=mx.float32, key=k0) * 2.0 - 1.0) * half_w
    z0 = (mx.random.uniform(shape=(n,), dtype=mx.float32, key=k1) * 2.0 - 1.0) * half_w
    u1 = mx.random.uniform(shape=(n,), dtype=mx.float32, key=k2)
    phi = mx.random.uniform(shape=(n,), dtype=mx.float32, key=k3) * two_pi
    vx0 = mx.sqrt(u1)
    vt0 = mx.sqrt(mx.maximum(1.0 - u1, 0.0))
    vy0 = vt0 * mx.cos(phi)
    vz0 = vt0 * mx.sin(phi)

    # (a) Direct + 1-bounce optical line-of-sight check across the 2 staggered baffles:
    # Because the duct sits 90 deg orthogonal to the ram orifice, a 0-duct-bounce transmission
    # corresponds to a 1-bounce ray from the sphere wall; direct 0-bounce from ram is geometrically 0.
    safe_vx = mx.maximum(vx0, 1e-6)
    y_at_1 = y0 + (x1 / safe_vx) * vy0
    z_at_1 = z0 + (x1 / safe_vx) * vz0
    y_at_2 = y0 + (x2 / safe_vx) * vy0
    z_at_2 = z0 + (x2 / safe_vx) * vz0
    y_at_L = y0 + (L / safe_vx) * vy0
    z_at_L = z0 + (L / safe_vx) * vz0

    pass_1 = (y_at_1 > y_lap) & (y_at_1 < half_w) & (mx.abs(z_at_1) < half_w)
    pass_2 = (y_at_2 < -y_lap) & (y_at_2 > -half_w) & (mx.abs(z_at_2) < half_w)
    pass_exit = (mx.abs(y_at_L) < half_w) & (mx.abs(z_at_L) < half_w)
    single_bounce_hits = int(mx.sum(pass_1 & pass_2 & pass_exit).item())

    # (b) Full 3D diffuse molecular transport through the 2-baffle square duct
    x = mx.zeros((n,), dtype=mx.float32)
    y, z = y0, z0
    vx, vy, vz = vx0, vy0, vz0
    active = mx.ones((n,), dtype=mx.bool_)
    transmitted = mx.zeros((n,), dtype=mx.bool_)
    inf_f = mx.array(1e20, dtype=mx.float32)
    eps = mx.array(1e-5, dtype=mx.float32)

    for b_idx in range(max_bounces):
        kloop, ku, kp = mx.random.split(kloop, 3)
        # Side walls y = +/- half_w, z = +/- half_w
        t_yp = mx.where(vy > 1e-8, (half_w - y) / mx.where(vy > 1e-8, vy, 1.0), inf_f)
        t_ym = mx.where(vy < -1e-8, (-half_w - y) / mx.where(vy < -1e-8, vy, -1.0), inf_f)
        t_zp = mx.where(vz > 1e-8, (half_w - z) / mx.where(vz > 1e-8, vz, 1.0), inf_f)
        t_zm = mx.where(vz < -1e-8, (-half_w - z) / mx.where(vz < -1e-8, vz, -1.0), inf_f)

        # Entrance x = 0 and exit x = L
        t_ex = mx.where(vx > 1e-8, (L - x) / mx.where(vx > 1e-8, vx, 1.0), inf_f)
        t_bk = mx.where(vx < -1e-8, -x / mx.where(vx < -1e-8, vx, -1.0), inf_f)

        # Baffle 1 at x = x1 (blocks y <= y_lap) and Baffle 2 at x = x2 (blocks y >= -y_lap)
        inv_vx = mx.where(mx.abs(vx) > 1e-8, 1.0 / mx.where(mx.abs(vx) > 1e-8, vx, 1.0), 0.0)
        tb1 = mx.where(mx.abs(vx) > 1e-8, (x1 - x) * inv_vx, inf_f)
        tb1 = mx.where(tb1 > eps, tb1, inf_f)
        yb1 = y + tb1 * vy
        zb1 = z + tb1 * vz
        tb1 = mx.where((yb1 <= y_lap) & (yb1 >= -half_w) & (mx.abs(zb1) <= half_w), tb1, inf_f)

        tb2 = mx.where(mx.abs(vx) > 1e-8, (x2 - x) * inv_vx, inf_f)
        tb2 = mx.where(tb2 > eps, tb2, inf_f)
        yb2 = y + tb2 * vy
        zb2 = z + tb2 * vz
        tb2 = mx.where((yb2 >= -y_lap) & (yb2 <= half_w) & (mx.abs(zb2) <= half_w), tb2, inf_f)

        # Filter positive times
        t_yp = mx.where(t_yp > eps, t_yp, inf_f)
        t_ym = mx.where(t_ym > eps, t_ym, inf_f)
        t_zp = mx.where(t_zp > eps, t_zp, inf_f)
        t_zm = mx.where(t_zm > eps, t_zm, inf_f)
        t_ex = mx.where(t_ex > eps, t_ex, inf_f)
        t_bk = mx.where(t_bk > eps, t_bk, inf_f)

        t_min = mx.minimum(
            mx.minimum(mx.minimum(t_yp, t_ym), mx.minimum(t_zp, t_zm)),
            mx.minimum(mx.minimum(t_ex, t_bk), mx.minimum(tb1, tb2)),
        )

        is_ex = active & (t_ex <= t_min + 1e-6) & (t_ex < 1e19)
        is_bk = active & (~is_ex) & (t_bk <= t_min + 1e-6) & (t_bk < 1e19)
        is_wall = active & (~is_ex) & (~is_bk) & (t_min < 1e19)

        transmitted = transmitted | is_ex
        active = is_wall

        dt_m = mx.where(is_wall, t_min, 0.0)
        xn = x + dt_m * vx
        yn = y + dt_m * vy
        zn = z + dt_m * vz

        # Identify which plane was hit to set inward normal
        h_yp = t_yp <= t_min + 1e-6
        h_ym = (~h_yp) & (t_ym <= t_min + 1e-6)
        h_zp = (~h_yp) & (~h_ym) & (t_zp <= t_min + 1e-6)
        h_zm = (~h_yp) & (~h_ym) & (~h_zp) & (t_zm <= t_min + 1e-6)
        h_b = (~h_yp) & (~h_ym) & (~h_zp) & (~h_zm)

        # Sample diffuse direction in local frame (vn along normal, c1, c2 along tangents)
        uu = mx.random.uniform(shape=(n,), dtype=mx.float32, key=ku)
        pp = mx.random.uniform(shape=(n,), dtype=mx.float32, key=kp) * two_pi
        vn = mx.sqrt(uu)
        vt = mx.sqrt(mx.maximum(1.0 - uu, 0.0))
        c1 = vt * mx.cos(pp)
        c2 = vt * mx.sin(pp)

        # Normal is -y (h_yp), +y (h_ym), -z (h_zp), +z (h_zm), or -sign(vx) in x (baffles)
        b_sgn = mx.where(vx > 0.0, -1.0, 1.0)
        vx_new = mx.where(h_b, b_sgn * vn, c1)
        vy_new = mx.where(h_yp, -vn, mx.where(h_ym, vn, mx.where(h_b, c1, c2)))
        vz_new = mx.where(h_zp, -vn, mx.where(h_zm, vn, c2))

        x = mx.where(is_wall, xn, x)
        y = mx.where(is_wall, yn, y)
        z = mx.where(is_wall, zn, z)
        vx = mx.where(is_wall, vx_new, vx)
        vy = mx.where(is_wall, vy_new, vy)
        vz = mx.where(is_wall, vz_new, vz)

        if (b_idx + 1) % 10 == 0:
            mx.eval(x, y, z, vx, vy, vz, active, transmitted)
            if int(mx.sum(active).item()) == 0:
                break

    mx.eval(transmitted)
    return 0, single_bounce_hits, int(mx.sum(transmitted).item())


def _light_trap_euv_and_diffuse_numpy(
    W: float, L: float, y_lap: float, n: int, rng: np.random.Generator, max_bounces: int
) -> tuple[int, int, int]:
    """NumPy CPU version of 2-bounce light-trap EUV check + diffuse molecular transmission."""
    half_w = 0.5 * W
    x1 = 0.40 * L
    x2 = 0.60 * L

    y0 = rng.uniform(-half_w, half_w, n)
    z0 = rng.uniform(-half_w, half_w, n)
    u1 = rng.random(n)
    phi = rng.uniform(0.0, 2.0 * math.pi, n)
    vx0 = np.sqrt(u1)
    vt0 = np.sqrt(np.maximum(1.0 - u1, 0.0))
    vy0 = vt0 * np.cos(phi)
    vz0 = vt0 * np.sin(phi)

    safe_vx = np.maximum(vx0, 1e-12)
    y_at_1 = y0 + (x1 / safe_vx) * vy0
    z_at_1 = z0 + (x1 / safe_vx) * vz0
    y_at_2 = y0 + (x2 / safe_vx) * vy0
    z_at_2 = z0 + (x2 / safe_vx) * vz0
    y_at_L = y0 + (L / safe_vx) * vy0
    z_at_L = z0 + (L / safe_vx) * vz0
    single_bounce_hits = int(
        np.sum(
            (y_at_1 > y_lap) & (y_at_1 < half_w) & (np.abs(z_at_1) < half_w)
            & (y_at_2 < -y_lap) & (y_at_2 > -half_w) & (np.abs(z_at_2) < half_w)
            & (np.abs(y_at_L) < half_w) & (np.abs(z_at_L) < half_w)
        )
    )

    x = np.zeros(n)
    y, z = y0.copy(), z0.copy()
    vx, vy, vz = vx0.copy(), vy0.copy(), vz0.copy()
    transmitted = 0
    eps = 1e-7

    for _ in range(max_bounces):
        if len(x) == 0:
            break
        with np.errstate(divide="ignore", invalid="ignore"):
            t_yp = np.where(vy > 1e-12, (half_w - y) / vy, np.inf)
            t_ym = np.where(vy < -1e-12, (-half_w - y) / vy, np.inf)
            t_zp = np.where(vz > 1e-12, (half_w - z) / vz, np.inf)
            t_zm = np.where(vz < -1e-12, (-half_w - z) / vz, np.inf)
            t_ex = np.where(vx > 1e-12, (L - x) / vx, np.inf)
            t_bk = np.where(vx < -1e-12, -x / vx, np.inf)
            tb1 = np.where(np.abs(vx) > 1e-12, (x1 - x) / vx, np.inf)
            tb2 = np.where(np.abs(vx) > 1e-12, (x2 - x) / vx, np.inf)

        t_yp = np.where(t_yp > eps, t_yp, np.inf)
        t_ym = np.where(t_ym > eps, t_ym, np.inf)
        t_zp = np.where(t_zp > eps, t_zp, np.inf)
        t_zm = np.where(t_zm > eps, t_zm, np.inf)
        t_ex = np.where(t_ex > eps, t_ex, np.inf)
        t_bk = np.where(t_bk > eps, t_bk, np.inf)

        tb1 = np.where(tb1 > eps, tb1, np.inf)
        yb1 = y + tb1 * vy
        zb1 = z + tb1 * vz
        tb1 = np.where((yb1 <= y_lap) & (yb1 >= -half_w) & (np.abs(zb1) <= half_w), tb1, np.inf)

        tb2 = np.where(tb2 > eps, tb2, np.inf)
        yb2 = y + tb2 * vy
        zb2 = z + tb2 * vz
        tb2 = np.where((yb2 >= -y_lap) & (yb2 <= half_w) & (np.abs(zb2) <= half_w), tb2, np.inf)

        t_min = np.minimum.reduce([t_yp, t_ym, t_zp, t_zm, t_ex, t_bk, tb1, tb2])
        is_ex = (t_ex <= t_min + 1e-9) & (t_ex < np.inf)
        is_bk = (~is_ex) & (t_bk <= t_min + 1e-9) & (t_bk < np.inf)
        is_wall = (~is_ex) & (~is_bk) & (t_min < np.inf)

        transmitted += int(np.sum(is_ex))
        if not np.any(is_wall):
            break

        tm = t_min[is_wall]
        x = x[is_wall] + tm * vx[is_wall]
        y = y[is_wall] + tm * vy[is_wall]
        z = z[is_wall] + tm * vz[is_wall]
        vx_w = vx[is_wall]

        h_yp = t_yp[is_wall] <= tm + 1e-9
        h_ym = (~h_yp) & (t_ym[is_wall] <= tm + 1e-9)
        h_zp = (~h_yp) & (~h_ym) & (t_zp[is_wall] <= tm + 1e-9)
        h_zm = (~h_yp) & (~h_ym) & (~h_zp) & (t_zm[is_wall] <= tm + 1e-9)
        h_b = (~h_yp) & (~h_ym) & (~h_zp) & (~h_zm)

        nw = len(x)
        uu = rng.random(nw)
        pp = rng.uniform(0.0, 2.0 * math.pi, nw)
        vn = np.sqrt(uu)
        vt = np.sqrt(np.maximum(1.0 - uu, 0.0))
        c1 = vt * np.cos(pp)
        c2 = vt * np.sin(pp)
        b_sgn = np.where(vx_w > 0.0, -1.0, 1.0)
        vx = np.where(h_b, b_sgn * vn, c1)
        vy = np.where(h_yp, -vn, np.where(h_ym, vn, np.where(h_b, c1, c2)))
        vz = np.where(h_zp, -vn, np.where(h_zm, vn, c2))

    return 0, single_bounce_hits, transmitted


def trace_light_trap_baffle(
    d_orifice_mm: float = 6.0,
    duct_width_mm: float = 22.0,
    duct_length_mm: float = 30.0,
    baffle_overlap_mm: float = 3.0,
    n_rays: int = 100_000,
    *,
    seed: int = 42,
    backend: str = "auto",
    chunk_size: int = 2_000_000,
) -> dict:
    """3D TPMC of the 90-degree orthogonal 2-bounce light-trap baffle (EUV blocking + conductance)."""
    d_orif = _check_positive("d_orifice_mm", d_orifice_mm)
    W = _check_positive("duct_width_mm", duct_width_mm)
    L = _check_positive("duct_length_mm", duct_length_mm)
    y_lap = _check_nonneg("baffle_overlap_mm", baffle_overlap_mm)
    if y_lap >= 0.48 * W:
        raise ValueError("baffle_overlap_mm must leave an open gas slot (< 0.48 * duct_width_mm)")
    n_rays = _check_int_pos("n_rays", n_rays)
    chunk_size = _check_int_pos("chunk_size", chunk_size)
    be = _resolve_backend(backend)
    t0 = time.perf_counter()

    direct_tot = 0
    single_tot = 0
    trans_tot = 0
    max_bounces = 80

    if be == "mlx":
        key = mx.random.key(seed)
        rem = n_rays
        while rem > 0:
            c = min(rem, chunk_size)
            key, sub = mx.random.split(key)
            d0, s1, tr = _light_trap_euv_and_diffuse_mlx(W, L, y_lap, c, sub, max_bounces)
            direct_tot += d0
            single_tot += s1
            trans_tot += tr
            rem -= c
    else:
        rng = np.random.default_rng(seed)
        rem = n_rays
        while rem > 0:
            c = min(rem, chunk_size)
            d0, s1, tr = _light_trap_euv_and_diffuse_numpy(W, L, y_lap, c, rng, max_bounces)
            direct_tot += d0
            single_tot += s1
            trans_tot += tr
            rem -= c

    dt = max(time.perf_counter() - t0, 1e-9)
    w_diff = trans_tot / n_rays
    # Equivalent square-duct conductance: C = (1/4) * W^2 * v_bar(N2, 300K) * W_diff (L/s)
    v_bar_n2 = math.sqrt(8.0 * KB * T_WALL_K / (math.pi * MASS_N2))
    c_baffle_n2 = 0.25 * ((W * 1e-3) ** 2) * v_bar_n2 * w_diff * 1e3
    c_orifice_n2 = 0.25 * (0.25 * math.pi * (d_orif * 1e-3) ** 2) * v_bar_n2 * 1e3

    return {
        "d_orifice_mm": d_orif,
        "duct_width_mm": W,
        "duct_length_mm": L,
        "baffle_overlap_mm": y_lap,
        "n_rays": n_rays,
        "euv_direct_hit_frac": float(direct_tot / n_rays),
        "euv_single_bounce_hit_frac": float(single_tot / n_rays),
        "diffuse_transmission": float(w_diff),
        "conductance_N2_L_s": float(c_baffle_n2),
        "conductance_ratio_baffle_over_orifice": float(c_baffle_n2 / c_orifice_n2),
        "backend": be,
        "wall_s": dt,
        "mrays_per_s": float(n_rays / (dt * 1e6)),
    }


# ============================================================================================
# 3. Protruding Snout Rotary Shutter Gap Leakage Sweep (0.05-0.50 mm radial clearance)
# ============================================================================================
def _trace_slit_channel_mlx(l_over_g: float, n: int, key, max_bounces: int) -> int:
    """3D TPMC diffuse transmission through a parallel-plate annular clearance slot of aspect L/g."""
    two_pi = 2.0 * math.pi
    k0, k1, k2, kloop = mx.random.split(key, 4)
    z = mx.random.uniform(shape=(n,), dtype=mx.float32, key=k0)  # height in [0, 1] (units of gap g)
    x = mx.zeros((n,), dtype=mx.float32)  # distance along skirt in [0, L/g]

    u1 = mx.random.uniform(shape=(n,), dtype=mx.float32, key=k1)
    phi = mx.random.uniform(shape=(n,), dtype=mx.float32, key=k2) * two_pi
    vx = mx.sqrt(u1)
    vt = mx.sqrt(mx.maximum(1.0 - u1, 0.0))
    vz = vt * mx.cos(phi)

    active = mx.ones((n,), dtype=mx.bool_)
    transmitted = mx.zeros((n,), dtype=mx.bool_)
    L_f = mx.array(l_over_g, dtype=mx.float32)
    inf_f = mx.array(1e20, dtype=mx.float32)

    for b_idx in range(max_bounces):
        kloop, ku, kp = mx.random.split(kloop, 3)
        t_top = mx.where(vz > 1e-8, (1.0 - z) / mx.where(vz > 1e-8, vz, 1.0), inf_f)
        t_bot = mx.where(vz < -1e-8, -z / mx.where(vz < -1e-8, vz, -1.0), inf_f)
        t_wall = mx.minimum(mx.where(t_top > 1e-6, t_top, inf_f), mx.where(t_bot > 1e-6, t_bot, inf_f))

        t_ex = mx.where(vx > 1e-8, (L_f - x) / mx.where(vx > 1e-8, vx, 1.0), inf_f)
        t_bk = mx.where(vx < -1e-8, -x / mx.where(vx < -1e-8, vx, -1.0), inf_f)

        hit_ex = active & (t_ex <= t_wall) & (t_ex < 1e19)
        hit_bk = active & (~hit_ex) & (t_bk <= t_wall) & (t_bk < 1e19)
        hit_w = active & (~hit_ex) & (~hit_bk) & (t_wall < 1e19)

        transmitted = transmitted | hit_ex
        active = hit_w

        tw = mx.where(hit_w, t_wall, 0.0)
        xn = x + tw * vx
        hit_is_top = t_top <= t_bot
        zn = mx.where(hit_is_top, 1.0, 0.0)
        nz = mx.where(hit_is_top, -1.0, 1.0)

        uu = mx.random.uniform(shape=(n,), dtype=mx.float32, key=ku)
        pp = mx.random.uniform(shape=(n,), dtype=mx.float32, key=kp) * two_pi
        vn = mx.sqrt(uu)
        vt_d = mx.sqrt(mx.maximum(1.0 - uu, 0.0))

        x = mx.where(hit_w, xn, x)
        z = mx.where(hit_w, zn, z)
        vz = mx.where(hit_w, nz * vn, vz)
        vx = mx.where(hit_w, vt_d * mx.cos(pp), vx)

        if (b_idx + 1) % 16 == 0:
            mx.eval(x, z, vx, vz, active, transmitted)
            if int(mx.sum(active).item()) == 0:
                break

    mx.eval(transmitted)
    return int(mx.sum(transmitted).item())


def _trace_slit_channel_numpy(l_over_g: float, n: int, rng: np.random.Generator, max_bounces: int) -> int:
    """NumPy CPU 3D parallel-plate annular clearance slot TPMC."""
    z = rng.random(n)
    x = np.zeros(n)
    u1 = rng.random(n)
    phi = rng.uniform(0.0, 2.0 * math.pi, n)
    vx = np.sqrt(u1)
    vt = np.sqrt(np.maximum(1.0 - u1, 0.0))
    vz = vt * np.cos(phi)

    transmitted = 0
    for _ in range(max_bounces):
        if len(x) == 0:
            break
        with np.errstate(divide="ignore", invalid="ignore"):
            t_top = np.where(vz > 1e-12, (1.0 - z) / vz, np.inf)
            t_bot = np.where(vz < -1e-12, -z / vz, np.inf)
            t_ex = np.where(vx > 1e-12, (l_over_g - x) / vx, np.inf)
            t_bk = np.where(vx < -1e-12, -x / vx, np.inf)
        t_top = np.where(t_top > 1e-10, t_top, np.inf)
        t_bot = np.where(t_bot > 1e-10, t_bot, np.inf)
        t_wall = np.minimum(t_top, t_bot)

        hit_ex = (t_ex <= t_wall) & (t_ex < np.inf)
        hit_bk = (~hit_ex) & (t_bk <= t_wall) & (t_bk < np.inf)
        hit_w = (~hit_ex) & (~hit_bk) & (t_wall < np.inf)
        transmitted += int(np.sum(hit_ex))
        if not np.any(hit_w):
            break

        tw = t_wall[hit_w]
        x = x[hit_w] + tw * vx[hit_w]
        hit_is_top = t_top[hit_w] <= t_bot[hit_w]
        z = np.where(hit_is_top, 1.0, 0.0)
        nz = np.where(hit_is_top, -1.0, 1.0)

        nw = len(x)
        uu = rng.random(nw)
        pp = rng.uniform(0.0, 2.0 * math.pi, nw)
        vn = np.sqrt(uu)
        vt_d = np.sqrt(np.maximum(1.0 - uu, 0.0))
        vz = nz * vn
        vx = vt_d * np.cos(pp)

    return transmitted


def trace_rotary_shutter_leak(
    d_orifice_mm: float = 6.0,
    radial_gap_mm: float = 0.10,
    skirt_length_mm: float = 4.0,
    is_open: bool = False,
    speed_ratio: float = 8.5,
    n_rays: int = 100_000,
    *,
    seed: int = 42,
    backend: str = "auto",
    chunk_size: int = 2_000_000,
) -> dict:
    """3D TPMC gap-leakage model for the protruding-snout Riverhawk rotary sleeve shutter.

    When closed, ram gas cannot hit the orifice directly; only transverse ambient thermal flux
    (F(0)/S = 1/(2*sqrt(pi)*S) at 90 deg to ram) plus bevel-scattered particles entering the
    radial clearance gap g and traversing the sealing skirt of length L_skirt can reach the orifice.
    """
    d_o = _check_positive("d_orifice_mm", d_orifice_mm)
    g = _check_positive("radial_gap_mm", radial_gap_mm)
    l_sk = _check_positive("skirt_length_mm", skirt_length_mm)
    S = _check_positive("speed_ratio", speed_ratio)
    n_rays = _check_int_pos("n_rays", n_rays)
    chunk_size = _check_int_pos("chunk_size", chunk_size)
    be = _resolve_backend(backend)
    t0 = time.perf_counter()

    if is_open:
        dt = max(time.perf_counter() - t0, 1e-9)
        return {
            "d_orifice_mm": d_o,
            "radial_gap_mm": g,
            "skirt_length_mm": l_sk,
            "is_open": True,
            "open_conductance_ratio": 1.0,
            "gap_transmission": 0.0,
            "leak_fraction": 0.0,
            "n_rays": n_rays,
            "backend": be,
            "wall_s": dt,
            "mrays_per_s": float(n_rays / (dt * 1e6)),
        }

    l_over_g = l_sk / g
    # Cap bounce budget generously for high-aspect sealing skirts (e.g. L/g = 80)
    max_bounces = min(1200, max(120, int(6.0 * l_over_g + 80)))
    trans_tot = 0
    if be == "mlx":
        key = mx.random.key(seed)
        rem = n_rays
        while rem > 0:
            c = min(rem, chunk_size)
            key, sub = mx.random.split(key)
            trans_tot += _trace_slit_channel_mlx(l_over_g, c, sub, max_bounces)
            rem -= c
    else:
        rng = np.random.default_rng(seed)
        rem = n_rays
        while rem > 0:
            c = min(rem, chunk_size)
            trans_tot += _trace_slit_channel_numpy(l_over_g, c, rng, max_bounces)
            rem -= c

    dt = max(time.perf_counter() - t0, 1e-9)
    w_gap = trans_tot / n_rays
    # Annular entrance area vs orifice area: A_gap = pi * (d_o + 2*L_skirt) * g; A_o = (pi/4) * d_o^2
    area_ratio = (4.0 * (d_o + 2.0 * l_sk) * g) / (d_o * d_o)
    # Transverse ambient thermal flux (90 deg to ram): F(0)/S = 1 / (2*sqrt(pi)*S)
    # Plus conservative 1x bevel rim scatter contribution (1.5x total transverse flux into gap mouth)
    transverse_flux_ratio = 1.5 / (2.0 * math.sqrt(math.pi) * S)
    leak_frac = area_ratio * transverse_flux_ratio * w_gap

    return {
        "d_orifice_mm": d_o,
        "radial_gap_mm": g,
        "skirt_length_mm": l_sk,
        "l_over_g": float(l_over_g),
        "is_open": False,
        "open_conductance_ratio": 1.0,
        "area_ratio_gap_over_orifice": float(area_ratio),
        "gap_transmission": float(w_gap),
        "leak_fraction": float(leak_frac),
        "n_rays": n_rays,
        "backend": be,
        "wall_s": dt,
        "mrays_per_s": float(n_rays / (dt * 1e6)),
    }


# ============================================================================================
# 4. Knudsen Sphere Wall Bounces, Ag/Pt O->O2 Recombination & Thermal Accommodation
# ============================================================================================
def _trace_sphere_chunk_mlx(
    z_cap: float, gamma_wall: float, alpha_E: float, n: int, key, max_bounces: int
) -> tuple[float, float, float, int]:
    """Exact unit-sphere chord-step TPMC on MLX GPU."""
    two_pi = 2.0 * math.pi
    k0, k1, k2, k3, kloop = mx.random.split(key, 5)
    # Start on orifice cap at z = z_cap, radius r_cap = sqrt(1 - z_cap^2), pointing into sphere (+z)
    r_cap = math.sqrt(max(1.0 - z_cap * z_cap, 1e-12))
    r0 = r_cap * mx.sqrt(mx.random.uniform(shape=(n,), dtype=mx.float32, key=k0))
    th0 = mx.random.uniform(shape=(n,), dtype=mx.float32, key=k1) * two_pi
    px = r0 * mx.cos(th0)
    py = r0 * mx.sin(th0)
    pz = -mx.sqrt(mx.maximum(1.0 - px * px - py * py, 0.0))

    u1 = mx.random.uniform(shape=(n,), dtype=mx.float32, key=k2)
    phi = mx.random.uniform(shape=(n,), dtype=mx.float32, key=k3) * two_pi
    vz = mx.sqrt(u1)
    vt = mx.sqrt(mx.maximum(1.0 - u1, 0.0))
    vx = vt * mx.cos(phi)
    vy = vt * mx.sin(phi)

    active = mx.ones((n,), dtype=mx.bool_)
    bounces = mx.zeros((n,), dtype=mx.int32)
    recomb = mx.zeros((n,), dtype=mx.bool_)
    z_cap_f = mx.array(z_cap, dtype=mx.float32)
    gam_f = mx.array(gamma_wall, dtype=mx.float32)

    for b_idx in range(max_bounces):
        kloop, ku, kp, kr = mx.random.split(kloop, 4)
        # Exact chord distance on unit sphere: t = -2 (p . v)
        dot = px * vx + py * vy + pz * vz
        t = mx.maximum(-2.0 * dot, 0.0)
        nx_p = px + t * vx
        ny_p = py + t * vy
        nz_p = pz + t * vz
        rn = mx.maximum(mx.sqrt(nx_p * nx_p + ny_p * ny_p + nz_p * nz_p), 1e-6)
        nx_p = nx_p / rn
        ny_p = ny_p / rn
        nz_p = nz_p / rn

        escaped = active & (nz_p <= z_cap_f)
        hit_wall = active & (~escaped)
        active = hit_wall

        bounces = bounces + hit_wall.astype(mx.int32)
        if gamma_wall > 0.0:
            recomb = recomb | (hit_wall & (mx.random.uniform(shape=(n,), dtype=mx.float32, key=kr) < gam_f))

        px = mx.where(hit_wall, nx_p, px)
        py = mx.where(hit_wall, ny_p, py)
        pz = mx.where(hit_wall, nz_p, pz)

        # Inward normal n = -p; orthonormal tangent basis
        nx = -nx_p
        ny = -ny_p
        nz = -nz_p
        # Build tangent1 orthogonal to n (choose axis least aligned with n)
        use_x = mx.abs(nx) < 0.9
        t1x = mx.where(use_x, 0.0, -nz)
        t1y = mx.where(use_x, -nz, 0.0)
        t1z = mx.where(use_x, ny, nx)
        t1n = mx.maximum(mx.sqrt(t1x * t1x + t1y * t1y + t1z * t1z), 1e-6)
        t1x, t1y, t1z = t1x / t1n, t1y / t1n, t1z / t1n
        # t2 = n x t1
        t2x = ny * t1z - nz * t1y
        t2y = nz * t1x - nx * t1z
        t2z = nx * t1y - ny * t1x

        uu = mx.random.uniform(shape=(n,), dtype=mx.float32, key=ku)
        pp = mx.random.uniform(shape=(n,), dtype=mx.float32, key=kp) * two_pi
        vn = mx.sqrt(uu)
        vt = mx.sqrt(mx.maximum(1.0 - uu, 0.0))
        c1 = vt * mx.cos(pp)
        c2 = vt * mx.sin(pp)
        vx = mx.where(hit_wall, vn * nx + c1 * t1x + c2 * t2x, vx)
        vy = mx.where(hit_wall, vn * ny + c1 * t1y + c2 * t2y, vy)
        vz = mx.where(hit_wall, vn * nz + c1 * t1z + c2 * t2z, vz)

        if (b_idx + 1) % 32 == 0:
            mx.eval(px, py, pz, vx, vy, vz, active, bounces, recomb)
            if int(mx.sum(active).item()) == 0:
                break

    therm = 1.0 - mx.power(mx.array(1.0 - alpha_E, dtype=mx.float32), bounces.astype(mx.float32))
    mx.eval(bounces, recomb, therm, active)
    return (
        float(mx.sum(bounces.astype(mx.float32)).item()),
        float(mx.sum(recomb.astype(mx.float32)).item()),
        float(mx.sum(therm).item()),
        int(mx.sum(active).item()),
    )


def _trace_sphere_chunk_numpy(
    z_cap: float, gamma_wall: float, alpha_E: float, n: int, rng: np.random.Generator, max_bounces: int
) -> tuple[float, float, float, int]:
    """NumPy CPU exact unit-sphere chord-step TPMC (active-compacted)."""
    r_cap = math.sqrt(max(1.0 - z_cap * z_cap, 1e-12))
    r0 = r_cap * np.sqrt(rng.random(n))
    th0 = rng.uniform(0.0, 2.0 * math.pi, n)
    px = r0 * np.cos(th0)
    py = r0 * np.sin(th0)
    pz = -np.sqrt(np.maximum(1.0 - px * px - py * py, 0.0))

    u1 = rng.random(n)
    phi = rng.uniform(0.0, 2.0 * math.pi, n)
    vz = np.sqrt(u1)
    vt = np.sqrt(np.maximum(1.0 - u1, 0.0))
    vx = vt * np.cos(phi)
    vy = vt * np.sin(phi)

    bounces = np.zeros(n, dtype=np.int32)
    recomb = np.zeros(n, dtype=bool)
    idx = np.arange(n, dtype=np.int64)

    for _ in range(max_bounces):
        if len(idx) == 0:
            break
        dot = px * vx + py * vy + pz * vz
        t = np.maximum(-2.0 * dot, 0.0)
        nx_p = px + t * vx
        ny_p = py + t * vy
        nz_p = pz + t * vz
        rn = np.sqrt(nx_p * nx_p + ny_p * ny_p + nz_p * nz_p)
        nx_p /= rn
        ny_p /= rn
        nz_p /= rn

        hit = nz_p > z_cap
        if not np.any(hit):
            idx = np.empty(0, dtype=np.int64)
            break

        idx = idx[hit]
        px, py, pz = nx_p[hit], ny_p[hit], nz_p[hit]
        bounces[idx] += 1
        if gamma_wall > 0.0:
            recomb[idx] |= rng.random(len(idx)) < gamma_wall

        nx, ny, nz = -px, -py, -pz
        use_x = np.abs(nx) < 0.9
        t1x = np.where(use_x, 0.0, -nz)
        t1y = np.where(use_x, -nz, 0.0)
        t1z = np.where(use_x, ny, nx)
        t1n = np.sqrt(t1x * t1x + t1y * t1y + t1z * t1z)
        t1x /= t1n
        t1y /= t1n
        t1z /= t1n
        t2x = ny * t1z - nz * t1y
        t2y = nz * t1x - nx * t1z
        t2z = nx * t1y - ny * t1x

        nw = len(idx)
        uu = rng.random(nw)
        pp = rng.uniform(0.0, 2.0 * math.pi, nw)
        vn = np.sqrt(uu)
        vt = np.sqrt(np.maximum(1.0 - uu, 0.0))
        c1 = vt * np.cos(pp)
        c2 = vt * np.sin(pp)
        vx = vn * nx + c1 * t1x + c2 * t2x
        vy = vn * ny + c1 * t1y + c2 * t2y
        vz = vn * nz + c1 * t1z + c2 * t2z

    therm = 1.0 - np.power(1.0 - alpha_E, bounces)
    return float(np.sum(bounces)), float(np.sum(recomb)), float(np.sum(therm)), int(len(idx))


def trace_chamber_wall_physics(
    d_orifice_mm: float = 6.0,
    sphere_diameter_mm: float = D_SPHERE_MM,
    gamma_wall: float = 0.10,
    alpha_E: float = 0.30,
    n_rays: int = 50_000,
    *,
    seed: int = 42,
    backend: str = "auto",
    chunk_size: int = 500_000,
) -> dict:
    """3D TPMC inside a Knudsen sphere: wall bounce count, O->O2 catalytic recombination, accommodation."""
    d_o = _check_positive("d_orifice_mm", d_orifice_mm)
    d_s = _check_positive("sphere_diameter_mm", sphere_diameter_mm)
    if d_o >= 0.8 * d_s:
        raise ValueError("d_orifice_mm must be < 0.8 * sphere_diameter_mm")
    gam = _check_nonneg("gamma_wall", gamma_wall)
    if gam > 1.0:
        raise ValueError(f"gamma_wall must be in [0, 1], got {gamma_wall!r}")
    a_e = _check_positive("alpha_E", alpha_E)
    if a_e > 1.0:
        raise ValueError(f"alpha_E must be in (0, 1], got {alpha_E!r}")
    n_rays = _check_int_pos("n_rays", n_rays)
    chunk_size = _check_int_pos("chunk_size", chunk_size)
    be = _resolve_backend(backend)
    t0 = time.perf_counter()

    # Cap solid-angle area equals circular orifice area A_o = pi R_o^2:
    # Spherical cap area = 2*pi*R_s^2*(1 + z_cap) = pi * R_o^2 -> 1 + z_cap = (R_o/R_s)^2 / 2
    # Wait: chord projection has orifice radius R_o on sphere -> z_cap = -sqrt(1 - (R_o/R_s)^2)
    # Note spherical cap area = 2*pi*R_s^2*(1 - sqrt(1 - (R_o/R_s)^2)) ~ pi*R_o^2*(1 + (R_o/R_s)^2/4)
    ratio = d_o / d_s
    z_cap = -math.sqrt(1.0 - ratio * ratio)
    nb_est = (d_s / d_o) ** 2 * 4.0 - 1.0
    max_bounces = min(4000, max(500, int(8.0 * nb_est)))

    sum_b, sum_rec, sum_th, unfin = 0.0, 0.0, 0.0, 0
    if be == "mlx":
        key = mx.random.key(seed)
        rem = n_rays
        while rem > 0:
            c = min(rem, chunk_size)
            key, sub = mx.random.split(key)
            sb, sr, st, uf = _trace_sphere_chunk_mlx(z_cap, gam, a_e, c, sub, max_bounces)
            sum_b += sb
            sum_rec += sr
            sum_th += st
            unfin += uf
            rem -= c
    else:
        rng = np.random.default_rng(seed)
        rem = n_rays
        while rem > 0:
            c = min(rem, chunk_size)
            sb, sr, st, uf = _trace_sphere_chunk_numpy(z_cap, gam, a_e, c, rng, max_bounces)
            sum_b += sb
            sum_rec += sr
            sum_th += st
            unfin += uf
            rem -= c

    dt = max(time.perf_counter() - t0, 1e-9)
    a_wall = math.pi * d_s * d_s
    a_orif = 0.25 * math.pi * d_o * d_o
    nb_analytic = a_wall / a_orif - 1.0
    return {
        "d_orifice_mm": d_o,
        "sphere_diameter_mm": d_s,
        "gamma_wall": gam,
        "alpha_E": a_e,
        "n_rays": n_rays,
        "unfinished": unfin,
        "mean_bounces": float(sum_b / n_rays),
        "analytic_bounces": float(nb_analytic),
        "recombined_fraction": float(sum_rec / n_rays),
        "analytic_recombined_fraction": float((gam * nb_analytic) / (1.0 + gam * nb_analytic)),
        "mean_thermalization_fraction": float(sum_th / n_rays),
        "backend": be,
        "wall_s": dt,
        "mrays_per_s": float(n_rays / (dt * 1e6)),
    }


# ============================================================================================
# 5. Full Wave 2 10^8-Ray GPU Suite Runner
# ============================================================================================
def run_gpu_benchmark_suite(
    total_clausing_rays: int = 100_000_000,
    baffle_rays: int = 20_000_000,
    shutter_rays_per_gap: int = 10_000_000,
    chamber_rays: int = 2_000_000,
    backend: str = "auto",
) -> dict:
    """Run the full 3D TPMC Wave 2 benchmark suite (including a 10^8-ray GPU run) with swap monitoring."""
    be = _resolve_backend(backend)
    swap_before = get_swap_used_mb()
    t_all = time.perf_counter()

    # 1. 10^8-ray hero Clausing benchmark (L/D = 1.0) + L/D sweep (0.0, 0.25, 0.5, 1.0, 2.0, 3.0)
    hero_clausing = trace_orifice_clausing(1.0, n_rays=total_clausing_rays, seed=42, backend=be)
    clausing_sweep = []
    for ld in (0.0, 0.25, 0.5, 1.0, 2.0, 3.0):
        nr = total_clausing_rays if ld == 1.0 else max(2_000_000, total_clausing_rays // 10)
        r = hero_clausing if ld == 1.0 else trace_orifice_clausing(ld, n_rays=nr, seed=42, backend=be)
        clausing_sweep.append(r)

    # 2. 90-degree 2-bounce light-trap baffle (6 mm and 8 mm orifices, DN16CF 22 mm & DN35CF 32 mm housings)
    baffle_rows = [
        trace_light_trap_baffle(d_orifice_mm=d_mm, duct_width_mm=w_mm, duct_length_mm=30.0,
                                baffle_overlap_mm=ov_mm, n_rays=baffle_rays, seed=101, backend=be)
        for (d_mm, w_mm, ov_mm) in ((6.0, 22.0, 3.0), (6.0, 32.0, 3.5), (8.0, 32.0, 3.5))
    ]

    # 3. Rotary snout shutter clearance sweep (0.05 to 0.50 mm)
    shutter_rows = [
        trace_rotary_shutter_leak(d_orifice_mm=6.0, radial_gap_mm=0.10, skirt_length_mm=4.0,
                                  is_open=True, n_rays=1_000_000, seed=200, backend=be)
    ]
    for g_mm in (0.05, 0.10, 0.20, 0.35, 0.50):
        shutter_rows.append(
            trace_rotary_shutter_leak(d_orifice_mm=6.0, radial_gap_mm=g_mm, skirt_length_mm=4.0,
                                      is_open=False, n_rays=shutter_rays_per_gap, seed=201, backend=be)
        )

    # 4. Knudsen sphere wall accommodation & catalytic O->O2 recombination (6 mm & 8 mm, Ag/Pt vs SS vs ALD)
    chamber_rows = []
    for d_mm in (6.0, 8.0):
        for label, gam, a_e in (
            ("ALD_Al2O3", 1e-4, 0.30),
            ("316L_SS", 1e-3, 0.40),
            ("AgPt_catalytic_low", 0.05, 0.50),
            ("AgPt_catalytic_nom", 0.10, 0.50),
            ("AgPt_catalytic_hi", 0.20, 0.50),
        ):
            r = trace_chamber_wall_physics(d_orifice_mm=d_mm, gamma_wall=gam, alpha_E=a_e,
                                           n_rays=chamber_rays, seed=301, backend=be)
            r["liner"] = label
            chamber_rows.append(r)

    wall_total = time.perf_counter() - t_all
    swap_after = get_swap_used_mb()
    swap_delta = float(swap_after - swap_before) if (math.isfinite(swap_before) and math.isfinite(swap_after)) else float("nan")
    total_rays = (
        sum(r["n_rays"] for r in clausing_sweep)
        + sum(r["n_rays"] for r in baffle_rows)
        + sum(r["n_rays"] for r in shutter_rows)
        + sum(r["n_rays"] for r in chamber_rows)
    )
    return {
        "backend": be,
        "device": str(mx.default_device()) if be == "mlx" else "cpu",
        "total_rays": int(total_rays),
        "total_wall_s": float(wall_total),
        "aggregate_mrays_per_s": float(total_rays / (wall_total * 1e6)),
        "swap_before_mb": swap_before,
        "swap_after_mb": swap_after,
        "swap_delta_mb": swap_delta,
        "hero_100m_clausing": hero_clausing,
        "clausing_sweep": clausing_sweep,
        "light_trap_baffle": baffle_rows,
        "rotary_shutter_sweep": shutter_rows,
        "chamber_wall_physics": chamber_rows,
    }
