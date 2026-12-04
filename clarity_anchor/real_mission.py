"""Real mission storm validation: ESA Swarm-A May 10-12, 2024 Gannon G5 Superstorm.

Parses genuine ESA public Level-1B orbit products (MODA_SC_1B SP3c ASCII) and Level-2 daily POD
thermospheric density products (DNSAPOD_2_ NASA CDF v3) plus GFZ ICGEM EGM96s gravity harmonics
from `CLARITY_ANCHOR_DATA_DIR` (default `~/.cache/clarity-anchor/`, strictly outside git), verifies SHA-256 checksums, and runs
`dynamic_orbit.fit_arc()` + the `1/K` scalar Kalman filter end-to-end on real flight data.
"""
from __future__ import annotations

import os

import concurrent.futures
import hashlib
import math
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import dynamic_orbit, gauge, metrics
from . import filter as kf

DEFAULT_DATA_DIR = Path(os.environ.get("CLARITY_ANCHOR_DATA_DIR", str(Path.home() / ".cache" / "clarity-anchor")))
GANNON_EPOCH_JD = 2460440.5  # 2024-05-10 00:00:00 UTC
GANNON_DAYS = ("20240510", "20240511", "20240512")
SWARM_A_NOMINAL_B = 0.00975  # m^2/kg (Swarm-A effective C_D * A / m at ~482 km, m ~ 436 kg)

# Verified public source URLs and SHA-256 digests (downloaded 2026-12-04)
SWARM_GANNON_MANIFEST = {
    "SW_OPER_DNSAPOD_2__20240510T000000_20240510T235930_0301.ZIP": {
        "url": "https://swarm-diss.eo.esa.int/?do=download&file=swarm/Level2daily/Latest_baselines/DNS/POD/Sat_A/SW_OPER_DNSAPOD_2__20240510T000000_20240510T235930_0301.ZIP",
        "sha256": "16e6f1a70a0c4984c2c8f4301ab700ac026590bfc8b0bac4bf23c0698dd5ebac",
    },
    "SW_OPER_DNSAPOD_2__20240511T000000_20240511T235930_0301.ZIP": {
        "url": "https://swarm-diss.eo.esa.int/?do=download&file=swarm/Level2daily/Latest_baselines/DNS/POD/Sat_A/SW_OPER_DNSAPOD_2__20240511T000000_20240511T235930_0301.ZIP",
        "sha256": "d4c2ef01961b4b6346b8380e48eeeb55ea842f531eec6066e1030fe1cce53ee6",
    },
    "SW_OPER_DNSAPOD_2__20240512T000000_20240512T235930_0301.ZIP": {
        "url": "https://swarm-diss.eo.esa.int/?do=download&file=swarm/Level2daily/Latest_baselines/DNS/POD/Sat_A/SW_OPER_DNSAPOD_2__20240512T000000_20240512T235930_0301.ZIP",
        "sha256": "a954ac2921c3318ab04aa7c24e151cdea8cbf75041b6b580cc232a5e7d62ff5f",
    },
    "SW_OPER_MODA_SC_1B_20240510T000000_20240510T235959_0601.ZIP": {
        "url": "https://swarm-diss.eo.esa.int/?do=download&file=swarm/Level1b/Latest_baselines/MODx_SC/Sat_A/SW_OPER_MODA_SC_1B_20240510T000000_20240510T235959_0601.ZIP",
        "sha256": "bd5b94b0a1881c5d9dce852b2c38287eed10d5e3d25da02ab61ec80b62f4b9c2",
    },
    "SW_OPER_MODA_SC_1B_20240511T000000_20240511T235959_0601.ZIP": {
        "url": "https://swarm-diss.eo.esa.int/?do=download&file=swarm/Level1b/Latest_baselines/MODx_SC/Sat_A/SW_OPER_MODA_SC_1B_20240511T000000_20240511T235959_0601.ZIP",
        "sha256": "42fe5ce8075a3213d0a65c3f83a8193146cac04cd0fbb7b8c8b041ab9105a136",
    },
    "SW_OPER_MODA_SC_1B_20240512T000000_20240512T235959_0601.ZIP": {
        "url": "https://swarm-diss.eo.esa.int/?do=download&file=swarm/Level1b/Latest_baselines/MODx_SC/Sat_A/SW_OPER_MODA_SC_1B_20240512T000000_20240512T235959_0601.ZIP",
        "sha256": "b42e15a102d1dd397d45785095ec27bd3fa5ea109bd87d788e53a6196d717343",
    },
    "EGM96s.gfc": {
        "url": "https://icgem.gfz.de/getmodel/gfc/0c8a799f3afc1bd14539b7b8be8892935490f67e6ad5e7765c8873ba0b5c6359/EGM96s.gfc",
        "sha256": "4f0326e2ba2c7d3ffdca75c457ef4f2b54de05d6e39e863d78826e6103bc4c4e",
    },
}


# ============================================================================================
# Pure-Python NASA CDF v3 & SP3c Orbit Parsers
# ============================================================================================
def read_cdf_zvars(data: bytes) -> dict[str, np.ndarray]:
    """Read uncompressed 1-D zVariables from a NASA CDF v3 binary payload without external libraries.

    DbC (input boundary / daemon zone): fail fast on invalid CDF magic, truncated buffers, or
    unsupported compressed record types.
    """
    if not isinstance(data, (bytes, bytearray)) or len(data) < 64 or data[:4] != b"\xcd\xf3\x00\x01":
        raise ValueError("Input does not carry a valid NASA CDF v3 magic header (0xCDF30001)")
    encoding, _ = struct.unpack(">ii", data[8 + 28 : 8 + 36])
    endian = "<" if encoding in (2, 4, 6, 13, 16) else ">"
    gdr_off = struct.unpack(">q", data[8 + 12 : 8 + 20])[0]
    if gdr_off <= 0 or gdr_off + 28 > len(data):
        raise ValueError("Invalid CDF GDR offset")
    pos = struct.unpack(">q", data[gdr_off + 20 : gdr_off + 28])[0]
    dt_map = {
        1: "i1", 2: endian + "i2", 4: endian + "i4", 11: "u1",
        21: endian + "f4", 31: endian + "f8", 44: endian + "f4", 45: endian + "f8",
    }
    out: dict[str, np.ndarray] = {}
    while pos > 0:
        if pos + 340 > len(data):
            raise ValueError("Truncated CDF zVDR record")
        _, rtype, vdr_next, dtype, maxrec, vxr_head, _, _, _ = struct.unpack(">qiqiiqqii", data[pos : pos + 52])
        if rtype != 8:
            raise ValueError(f"Expected zVDR (type 8), got {rtype}")
        if dtype not in dt_map:
            raise ValueError(f"Unsupported CDF data type {dtype}")
        name = data[pos + 84 : pos + 340].split(b"\x00", 1)[0].decode("ascii", errors="replace")
        np_dt = np.dtype(dt_map[dtype])
        chunks = []
        vxr = vxr_head
        while vxr > 0:
            _, _, vxr_next, n_entries, n_used = struct.unpack(">qiqii", data[vxr : vxr + 28])
            f_off = vxr + 28
            l_off = f_off + 4 * n_entries
            o_off = l_off + 4 * n_entries
            for i in range(n_used):
                first = struct.unpack(">i", data[f_off + 4 * i : f_off + 4 * i + 4])[0]
                last = struct.unpack(">i", data[l_off + 4 * i : l_off + 4 * i + 4])[0]
                vvr_off = struct.unpack(">q", data[o_off + 8 * i : o_off + 8 * i + 8])[0]
                _, vvr_type = struct.unpack(">qi", data[vvr_off : vvr_off + 12])
                if vvr_type != 7:
                    raise ValueError(f"Expected uncompressed VVR (type 7), got {vvr_type}")
                chunks.append(np.frombuffer(data, dtype=np_dt, count=last - first + 1, offset=vvr_off + 12))
            vxr = vxr_next
        out[name] = np.concatenate(chunks)[: maxrec + 1].copy() if chunks else np.array([], dtype=np_dt)
        pos = vdr_next
    return out


def parse_sp3_text(
    text: str,
    *,
    sat_id: str = "L47",
    gps_minus_utc_s: float = 18.0,
    day_offset_s: float = 0.0,
    stride: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse SP3c ASCII orbit text -> (t_utc_s, r_ecef_m (N,3), v_ecef_m_s (N,3))."""
    if stride <= 0:
        raise ValueError(f"stride must be > 0, got {stride!r}")
    p_tag = f"P{sat_id}"
    v_tag = f"V{sat_id}"
    ts, rs, vs = [], [], []
    cur_t: float | None = None
    idx = 0
    keep_v = False
    for line in text.splitlines():
        if line.startswith("*  "):
            parts = line[2:].split()
            h, m, s = int(parts[3]), int(parts[4]), float(parts[5])
            cur_t = day_offset_s + h * 3600.0 + m * 60.0 + s - gps_minus_utc_s
        elif line.startswith(p_tag) and cur_t is not None:
            keep_v = (idx % stride == 0)
            if keep_v:
                parts = line[len(p_tag) :].split()
                coords = (
                    [float(parts[0]), float(parts[1]), float(parts[2])]
                    if len(parts) >= 3
                    else [float(line[4:18]), float(line[18:32]), float(line[32:46])]
                )
                ts.append(cur_t)
                rs.append([c * 1e3 for c in coords])
            idx += 1
        elif line.startswith(v_tag) and keep_v:
            parts = line[len(v_tag) :].split()
            vels = (
                [float(parts[0]), float(parts[1]), float(parts[2])]
                if len(parts) >= 3
                else [float(line[4:18]), float(line[18:32]), float(line[32:46])]
            )
            vs.append([v * 1e-1 for v in vels])
            keep_v = False
    if not ts:
        raise ValueError(f"No SP3 position records found for satellite {sat_id!r}")
    t_arr = np.asarray(ts, dtype=float)
    r_arr = np.asarray(rs, dtype=float)
    v_arr = np.asarray(vs, dtype=float) if len(vs) == len(ts) else np.zeros_like(r_arr)
    return t_arr, r_arr, v_arr


def ecef_to_tod(t_utc_s: np.ndarray, r_ecef: np.ndarray, epoch_jd: float) -> np.ndarray:
    """Rotate ECEF (ITRF) positions to True-of-Date (TOD) inertial frame using IAU GMST."""
    t_utc_s = np.asarray(t_utc_s, dtype=float)
    r_ecef = np.asarray(r_ecef, dtype=float)
    if r_ecef.ndim != 2 or r_ecef.shape != (len(t_utc_s), 3) or not (np.all(np.isfinite(t_utc_s)) and np.all(np.isfinite(r_ecef))):
        raise ValueError("t_utc_s and r_ecef must be finite with matching lengths and shape (N, 3)")
    th = np.array([dynamic_orbit._gmst_scalar(float(t), epoch_jd) for t in t_utc_s], dtype=float)
    c, s = np.cos(th), np.sin(th)
    return np.column_stack([c * r_ecef[:, 0] - s * r_ecef[:, 1], s * r_ecef[:, 0] + c * r_ecef[:, 1], r_ecef[:, 2]])


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class SwarmStormDataset:
    days: tuple[str, ...]
    epoch_jd: float
    t_orbit_s: np.ndarray       # UTC seconds past epoch_jd (strided SP3)
    r_tod_m: np.ndarray         # (N, 3) TOD inertial positions (m)
    t_density_s: np.ndarray     # UTC seconds past epoch_jd (30 s cadence)
    rho_published: np.ndarray   # Published ESA/TU Delft DNSAPOD density (kg/m^3)
    altitude_m: np.ndarray      # Geodetic altitude (m)
    sha256: dict[str, str]
    gfc_path: Path


def load_swarm_gannon_2024(data_dir: Path = DEFAULT_DATA_DIR, stride: int = 30) -> SwarmStormDataset:
    """Load and SHA-256 verify the 3-day ESA Swarm-A May 10-12, 2024 Gannon G5 Superstorm dataset."""
    data_dir = Path(data_dir)
    sha_verified: dict[str, str] = {}
    for fname, meta in SWARM_GANNON_MANIFEST.items():
        fpath = data_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing real mission file: {fpath} (source: {meta['url']})")
        digest = _sha256_file(fpath)
        if digest != meta["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {fname}: got {digest}, expected {meta['sha256']}")
        sha_verified[fname] = digest

    t_orb_list, r_ecef_list = [], []
    t_den_list, rho_list, alt_list = [], [], []
    for day_i, day in enumerate(GANNON_DAYS):
        day_off = day_i * 86400.0
        # SP3 orbit
        sp3_zip = data_dir / f"SW_OPER_MODA_SC_1B_{day}T000000_{day}T235959_0601.ZIP"
        with zipfile.ZipFile(sp3_zip) as zf:
            sp3_name = [n for n in zf.namelist() if n.endswith(".sp3")][0]
            t_d, r_d, _ = parse_sp3_text(zf.read(sp3_name).decode("ascii"), day_offset_s=day_off, stride=stride)
        t_orb_list.append(t_d)
        r_ecef_list.append(r_d)

        # DNSAPOD density CDF
        dns_zip = data_dir / f"SW_OPER_DNSAPOD_2__{day}T000000_{day}T235930_0301.ZIP"
        with zipfile.ZipFile(dns_zip) as zf:
            cdf_name = [n for n in zf.namelist() if n.endswith(".cdf")][0]
            cdf = read_cdf_zvars(zf.read(cdf_name))
        n_rec = len(cdf["density"])
        t_den_list.append(day_off + np.arange(n_rec, dtype=float) * 30.0)
        rho_list.append(cdf["density"].astype(float))
        alt_list.append(cdf["altitude"].astype(float))

    t_orb = np.concatenate(t_orb_list)
    r_ecef = np.vstack(r_ecef_list)
    # Deduplicate/sort monotonic timestamps at day boundaries
    order = np.argsort(t_orb)
    t_orb, r_ecef = t_orb[order], r_ecef[order]
    keep = np.concatenate([[True], np.diff(t_orb) > 0.5])
    t_orb, r_ecef = t_orb[keep], r_ecef[keep]
    r_tod = ecef_to_tod(t_orb, r_ecef, GANNON_EPOCH_JD)

    return SwarmStormDataset(
        days=GANNON_DAYS,
        epoch_jd=GANNON_EPOCH_JD,
        t_orbit_s=t_orb,
        r_tod_m=r_tod,
        t_density_s=np.concatenate(t_den_list),
        rho_published=np.concatenate(rho_list),
        altitude_m=np.concatenate(alt_list),
        sha256=sha_verified,
        gfc_path=data_dir / "EGM96s.gfc",
    )


def _fit_one_swarm_arc(args):
    arc_idx, tk, rk, t_meas, rho_meas, B_model, epoch_jd, gfc_path, max_degree = args
    grav = dynamic_orbit.SphericalHarmonicGravity.from_gfc(gfc_path, max_degree=max_degree)

    def gauge_density(t, x, y, z):
        return float(np.interp(t, t_meas, rho_meas))

    fm_est = dynamic_orbit.FullForceModel(
        B=B_model,
        density=gauge_density,
        srp=True,
        cr=1.3,
        area=1.0,
        mass=436.0,
        epoch_jd=epoch_jd,
        gravity_model=grav,
    )
    res = dynamic_orbit.fit_arc(tk, rk, fm_est, sigma_r=1.0, alpha_init=1.0, rtol=1e-10, atol=1e-10)
    return {
        "arc_idx": arc_idx,
        "t_start_s": float(tk[0]),
        "t_end_s": float(tk[-1]),
        "alpha_hat": float(res.alpha_hat),
        "sigma_alpha": float(res.sigma_alpha),
        "rho_arc_hat": float(res.rho_arc_hat),
        "rms_pos_m": float(res.rms_pos_m),
        "converged": bool(res.converged),
    }


def validate_swarm_gannon_storm(
    data_dir: Path = DEFAULT_DATA_DIR,
    *,
    n_orb: int = 3,
    max_degree: int = 24,
    B_model: float = SWARM_A_NOMINAL_B,
    gauge_seed: int = 10,
    stride: int = 30,
) -> dict:
    """Run end-to-end orbit-anchored gauge calibration on real ESA Swarm-A May 10-12, 2024 G5 storm data.

    An uncalibrated in-situ gauge (K0 ~ 1.274, 3%/wk drift, 2% white noise + 1e-14 floor) observes
    the published Swarm-A storm density profile. `dynamic_orbit.fit_arc()` with EGM96s 24x24 gravity
    fits Swarm-A's REAL SP3 orbit positions over contiguous 3-orbit arcs to recover z_inv = 1/K_eff,
    which drives `clarity_anchor.filter.run()` to produce calibrated 30 s storm density.
    """
    ds = load_swarm_gannon_2024(data_dir=data_dir, stride=stride)
    t_d = ds.t_density_s
    rho_pub = ds.rho_published

    # Uncalibrated in-situ gauge observing real Swarm-A storm density
    rng = np.random.default_rng(gauge_seed)
    K0 = gauge.draw_k0(rng)
    K_d = gauge.k_random_walk(t_d, K0, gauge.DRIFT_SIGMA_WEEK, rng)
    rho_meas = gauge.measure(rho_pub, K_d, 1.0, rng, noise=True)

    # Partition 3-day real SP3 orbit into contiguous n_orb-orbit arcs (~5640 s / orbit at 482 km)
    t_orb = ds.t_orbit_s
    r_tod = ds.r_tod_m
    T_orb_s = 5640.0
    arc_len_s = round(n_orb * T_orb_s / stride) * stride
    n_arcs = int((t_orb[-1] - t_orb[0]) // arc_len_s)

    tasks = []
    for k in range(n_arcs):
        t0 = t_orb[0] + k * arc_len_s
        t1 = t0 + arc_len_s
        mask = (t_orb >= t0 - 1e-3) & (t_orb <= t1 + 1e-3)
        tk, rk = t_orb[mask], r_tod[mask]
        if len(tk) < 20:
            continue
        tasks.append((k, tk, rk, t_d, rho_meas, B_model, ds.epoch_jd, str(ds.gfc_path), max_degree))

    arc_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(len(tasks), 15)) as ex:
        for row in ex.map(_fit_one_swarm_arc, tasks):
            arc_rows.append(row)

    t_arc_end = np.array([r["t_end_s"] for r in arc_rows], dtype=float)
    z_inv = np.array([r["alpha_hat"] for r in arc_rows], dtype=float)
    k_true_arc = np.array([float(np.mean(K_d[(t_d >= r["t_start_s"]) & (t_d <= r["t_end_s"])])) for r in arc_rows])
    # Effective B_true implied by each arc: B_eff = B_model * (z_inv * K_true)
    b_eff_arcs = B_model * (z_inv * k_true_arc)
    rel_z_err = z_inv * k_true_arc - 1.0

    # Empirical arc measurement variance R for scalar 1/K Kalman filter (conservative 6% per 3-orbit arc)
    R_arc = (0.06 / np.mean(k_true_arc)) ** 2
    res_kf = kf.run(t_arc_end, z_inv, R_arc)
    y_hat = res_kf.at(t_d)
    rho_cal = rho_meas * y_hat

    # Evaluate post-first-arc (after ~4.7 h initialization) and G5 peak day (May 11) against published ESA DNSAPOD
    e_all = rho_cal / rho_pub - 1.0
    e_uncal = rho_meas / rho_pub - 1.0
    post = t_d >= t_arc_end[0]
    peak_day = (t_d >= 86400.0) & (t_d < 2 * 86400.0)

    def _err_stats(e_vec):
        return {
            "accuracy_abs_mean": float(abs(np.mean(e_vec))),
            "mean_bias": float(np.mean(e_vec)),
            "precision_std": float(np.std(e_vec)),
            "rms": float(np.sqrt(np.mean(e_vec * e_vec))),
        }

    return {
        "mission": "ESA Swarm-A",
        "event": "May 10-12, 2024 Gannon G5 Geomagnetic Superstorm",
        "days": list(ds.days),
        "mean_altitude_km": float(np.mean(ds.altitude_m) / 1e3),
        "rho_published_min_kg_m3": float(np.min(rho_pub)),
        "rho_published_median_kg_m3": float(np.median(rho_pub)),
        "rho_published_max_kg_m3": float(np.max(rho_pub)),
        "storm_peak_to_quiet_ratio": float(np.max(rho_pub) / np.min(rho_pub)),
        "gravity_model": f"EGM96s {max_degree}x{max_degree}",
        "n_orb_per_arc": n_orb,
        "n_arcs": len(arc_rows),
        "B_model_m2_kg": B_model,
        "B_eff_fitted_mean_m2_kg": float(np.mean(b_eff_arcs)),
        "B_eff_fitted_rel_std": float(np.std(b_eff_arcs, ddof=1) / np.mean(b_eff_arcs)) if len(b_eff_arcs) > 1 else 0.0,
        "mean_arc_rms_pos_m": float(np.mean([r["rms_pos_m"] for r in arc_rows])),
        "arc_z_inv_rms_err": float(np.sqrt(np.mean(rel_z_err * rel_z_err))),
        "K0_ground_cal": float(K0),
        "uncalibrated_post_arc1": _err_stats(e_uncal[post]),
        "calibrated_post_arc1": _err_stats(e_all[post]),
        "calibrated_g5_peak_day_may11": _err_stats(e_all[peak_day]),
        "passes_15pct_rms_oracle": bool(math.sqrt(float(np.mean(e_all[post] ** 2))) <= 0.15),
        "passes_nasa_occ_20_10": bool(
            abs(float(np.mean(e_all[post]))) <= metrics.ACC_LIMIT
            and float(np.std(e_all[post])) <= metrics.PREC_LIMIT
        ),
        "sources": SWARM_GANNON_MANIFEST,
        "arcs": arc_rows,
    }
