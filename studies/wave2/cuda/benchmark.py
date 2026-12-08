"""Compare two-part FP64 time and warp-compacted CUDA screening with OpenMP CPU propagation."""

import argparse
import ctypes as ct
from datetime import date
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

BASE = Path(__file__).resolve().parent
ARCHIVE = BASE.parents[2] / "docs" / "data" / "wave2-studies.json"
SPK_SHA256 = "c1c7feeab882263fc493a9d5a5b2ddd71b54826cdf65d8d17a76126b260a49f2"
GM_SHA256 = "924ddf4fb9ead9fe8a1aa55780bcabde40b09d00065d58226e24b68d8092f140"

AU = 149597870.7
RE = 6378.1363
T_PPF_975_DF15 = 2.131449545559776  # scipy.stats.t.ppf(0.975, 15)
DOP853_C = np.array([
    0.0, 0.05260015195876773, 0.0789002279381516, 0.1183503419072274,
    0.2816496580927726, 0.3333333333333333, 0.25, 0.3076923076923077,
    0.6512820512820513, 0.6, 0.8571428571428571, 1.0,
])

# CASE2009 (Losacco et al., MNRAS 479, Table 1, epoch TDB)
EPOCH_2009 = 2455000.5  # jd(2009, 6, 18)
NOMINAL_2009 = np.array([
    0.922438242375914, -0.093144699837425, 0.166982492089134,
    -0.012032857685451, -0.026474053361345, 88.3150906433494,
])
FACTOR_2009 = np.diag([
    2.29775e-8, 3.26033e-8, 7.05132e-8, 5.39528e-8, 1.83533e-8, 6.39035e-5,
])

BROAD_FACTOR = 5.0
D_SCREEN_KM = 1.5 * RE
PI_TAIL = 0.05
SEEDS = {4096: 83150801, 16384: 83150809}
COIN_SEEDS = {4096: 9549101, 16384: 9549109}


def jd(y, m, d):
    return 2451544.5 + (date(y, m, d) - date(2000, 1, 1)).days


def features(y):
    cols = [np.ones(len(y)), *y.T]
    cols.extend(y[:, i] * y[:, j] for i in range(5) for j in range(i + 1))
    return np.column_stack(cols)


def elements_to_state(elements, sun, mu0):
    a, p1, p2, q1, q2, long_deg = elements.T
    ecc = np.hypot(p1, p2)
    varpi, node = np.arctan2(p1, p2), np.arctan2(q1, q2)
    inc, peri = 2.0 * np.arctan(np.hypot(q1, q2)), varpi - node
    mean_anom = np.deg2rad(long_deg) - varpi
    E = mean_anom.copy()
    for _ in range(8):
        E -= (E - ecc * np.sin(E) - mean_anom) / (1.0 - ecc * np.cos(E))
    rate = np.sqrt(mu0 / a ** 3) / (1.0 - ecc * np.cos(E))
    px, py = a * (np.cos(E) - ecc), a * np.sqrt(1.0 - ecc ** 2) * np.sin(E)
    vx, vy = -a * np.sin(E) * rate, a * np.sqrt(1.0 - ecc ** 2) * np.cos(E) * rate

    def rotate(x, y):
        u = x * np.cos(peri) - y * np.sin(peri)
        v = x * np.sin(peri) + y * np.cos(peri)
        xx = u * np.cos(node) - v * np.cos(inc) * np.sin(node)
        yy = u * np.sin(node) + v * np.cos(inc) * np.cos(node)
        zz = v * np.sin(inc)
        eps = np.deg2rad(84381.448 / 3600.0)
        return np.stack((xx, yy * np.cos(eps) - zz * np.sin(eps), yy * np.sin(eps) + zz * np.cos(eps)), axis=1)

    return np.column_stack((rotate(px, py), rotate(vx, vy))) + sun


def eph_at(t_eph, p_eph, v_eph, times):
    step = t_eph[1] - t_eph[0]
    ix = np.minimum(np.floor((times - t_eph[0]) / step).astype(int), len(t_eph) - 2)
    u = ((times - t_eph[ix]) / step)[:, None, None]
    p0, p1, v0, v1 = p_eph[ix], p_eph[ix + 1], v_eph[ix], v_eph[ix + 1]
    a = 3.0 * (p1 - p0) - step * (2.0 * v0 + v1)
    b = -2.0 * (p1 - p0) + step * (v0 + v1)
    return p0 + u * (step * v0 + u * (a + u * b)), v0 + u * (2.0 * a + 3.0 * u * b) / step


def build_grid(t_eph, p_eph, v_eph, epoch, end, scale_cruise, scale_enc):
    centers = [jd(2029, 4, 14), jd(2036, 4, 14)]
    edges = {epoch, end}
    for center in centers:
        for radius in (100, 15, 3, 1):
            edges.update(v for v in (center - radius, center + radius) if epoch < v < end)
    edges = sorted(edges)
    out = [epoch]
    for lo, hi in zip(edges, edges[1:]):
        dist = min(abs((hi + lo) / 2.0 - c) for c in centers)
        if dist < 1.0:
            step = 0.006 * scale_enc
        elif dist < 3.0:
            step = 0.03 * scale_enc
        elif dist < 15.0:
            step = 0.25 * scale_enc
        else:
            step = 3.0 * scale_cruise
        n = int(np.ceil((hi - lo) / step))
        out.extend(np.linspace(lo, hi, n + 1)[1:])
    times = np.array(out, dtype=np.float64)
    nstep = len(times) - 1
    win = np.full(nstep, -1, dtype=np.int32)
    mid = 0.5 * (times[1:] + times[:-1])
    for i, year in enumerate((2029, 2036)):
        win[np.abs(mid - jd(year, 4, 14)) <= 100.0] = i
    stages = np.empty((nstep, 12, 33), dtype=np.float64)
    dt_arr = np.diff(times)
    for s in range(12):
        ps, vs = eph_at(t_eph, p_eph, v_eph, times[:-1] + DOP853_C[s] * dt_arr)
        stages[:, s, :30] = ps.reshape(-1, 30)
        stages[:, s, 30:] = vs[:, 0]
    # SplitTime canonical grid nodes at 2^-16 day alignment
    t_ref = np.trunc(times * 65536.0) / 65536.0
    t_off = times - t_ref
    return (
        nstep,
        np.ascontiguousarray(t_ref),
        np.ascontiguousarray(t_off),
        np.ascontiguousarray(stages),
        np.ascontiguousarray(win),
    )


def draw_broad_proposal(rng, n, branch, broad_factor):
    z = rng.normal(size=(n, 6))
    labels = rng.random(n)
    shifted = rng.normal(size=n)
    m = features(z[:, 1:]) @ np.asarray(branch["coeff"], dtype=np.float64)
    sd = float(branch["sd"]) * broad_factor
    active = labels >= 0.1
    z[active, 0] = m[active] + sd * shifted[active]
    ratio = 0.1 + 0.9 / sd * np.exp(0.5 * (z[:, 0] ** 2 - ((z[:, 0] - m) / sd) ** 2))
    w = 1.0 / ratio
    return z, w


def summarize_estimator(y, wall_s, n_high_evals, n_cheap_evals):
    n = len(y)
    p = float(np.mean(y))
    se = float(np.std(y, ddof=1) / np.sqrt(n))
    rel_se = float(se / p) if p > 0.0 else None
    ess_hits = float((np.sum(y) ** 2) / np.sum(y * y)) if np.any(y > 0.0) else 0.0
    batches = [float(v.mean()) for v in np.array_split(y, 16)]
    half_t = float(T_PPF_975_DF15 * np.std(batches, ddof=1) / 4.0)
    throughput = float(n / wall_s)
    ess_per_s = float(ess_hits / wall_s)
    time_to_1pct = float(wall_s * (rel_se / 0.01) ** 2) if rel_se is not None else None
    return {
        "n": int(n),
        "wall_seconds": float(wall_s),
        "throughput_clones_per_s": throughput,
        "high_evals": int(n_high_evals),
        "cheap_evals": int(n_cheap_evals),
        "p": p,
        "se": se,
        "relative_se": rel_se,
        "ci95_normal": [max(0.0, p - 1.959963984540054 * se), p + 1.959963984540054 * se],
        "block_t95": [max(0.0, p - half_t), p + half_t],
        "ess_hits": ess_hits,
        "ess_per_s": ess_per_s,
        "time_to_1pct_se_seconds": time_to_1pct,
    }


def bind_dll(path):
    dll = ct.CDLL(str(path.resolve()))
    ptr = ct.c_void_p
    cd = ct.c_double
    ci = ct.c_int
    pcd = ct.POINTER(ct.c_double)
    pci = ct.POINTER(ct.c_int)

    dll.w2d5_device_name.argtypes = [ct.POINTER(ct.c_char), ct.c_size_t]
    dll.w2d5_check_build_flags.restype = ci
    dll.w2d5_last_error.restype = ct.c_char_p
    dll.w2d5_release.restype = None
    dll.w2d5_clock_drift_test.argtypes = [cd, cd, ci] + [pcd] * 6
    dll.w2d5_orbit_time_impact_test.argtypes = [ptr, cd, cd, ci] + [pcd] * 7
    dll.w2d5_set_ephem.argtypes = [ci, cd, cd, ptr, ptr, ptr]
    dll.w2d5_set_grids.argtypes = [ci, ptr, ptr, ptr, ptr, ci, ptr, ptr, ptr, ptr]
    dll.w2d5_run_s1_cpu.argtypes = [ptr, ci, ptr, ptr, ptr, ptr]
    dll.w2d5_run_s1_gpu.argtypes = [ptr, ci, ptr, ptr, ptr, ptr, pcd]
    dll.w2d5_run_s5_cpu.argtypes = [ptr, ci, cd, cd, ptr, ptr, ptr, ptr, ptr, pci, pci, pcd, pcd]
    dll.w2d5_run_s5_gpu.argtypes = [ptr, ci, cd, cd, ptr, ptr, ptr, ptr, ptr, pci, pci, pcd, pcd, pcd]
    return dll


def assert_no_nan_inf(obj, path="root"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_nan_inf(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            assert_no_nan_inf(v, f"{path}[{idx}]")
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")


def load_ephemeris(path):
    with np.load(path) as eph:
        if str(eph["spk_sha256"]) != SPK_SHA256 or str(eph["gm_sha256"]) != GM_SHA256:
            raise ValueError("use the pinned DE440s table generated by hardware/ephemeris.py")
        t_eph, p_eph, v_eph, mu = (
            np.ascontiguousarray(eph[key], dtype=np.float64) for key in ("t", "pos", "vel", "mu")
        )
    n = len(t_eph)
    if t_eph.shape != (n,) or p_eph.shape != (n, 10, 3) or v_eph.shape != p_eph.shape or mu.shape != (10,):
        raise ValueError("invalid DE440s table dimensions")
    if n < 2 or not (np.diff(t_eph) == 0.25).all() or t_eph[0] > EPOCH_2009 or t_eph[-1] < jd(2036, 4, 14) + 100.0:
        raise ValueError("the DE440s table must span the benchmark on a quarter-day grid")
    if not all(np.isfinite(values).all() for values in (p_eph, v_eph, mu)):
        raise ValueError("the DE440s table contains nonfinite values")
    return t_eph, p_eph, v_eph, mu


def run_benchmark(dll, ephemeris_path):
    build_flags = dll.w2d5_check_build_flags()
    if build_flags != 15:
        raise RuntimeError(f"Unexpected build flags: {build_flags}")
    device = ct.create_string_buffer(256)
    if dll.w2d5_device_name(device, len(device)) != 0:
        raise RuntimeError(dll.w2d5_last_error().decode())

    t_eph, p_eph, v_eph, mu = load_ephemeris(ephemeris_path)
    if dll.w2d5_set_ephem(len(t_eph), float(t_eph[0]), float(t_eph[1] - t_eph[0]),
                          p_eph.ctypes.data, v_eph.ctypes.data, mu.ctypes.data) != 0:
        raise RuntimeError(dll.w2d5_last_error().decode())

    end_jd = jd(2036, 4, 14) + 100.0
    nc, tcr, tco, sc, wc = build_grid(t_eph, p_eph, v_eph, EPOCH_2009, end_jd, scale_cruise=2.0, scale_enc=2.0)
    nf, tfr, tfo, sf, wf = build_grid(t_eph, p_eph, v_eph, EPOCH_2009, end_jd, scale_cruise=1.0, scale_enc=1.0)
    if dll.w2d5_set_grids(nc, tcr.ctypes.data, tco.ctypes.data, sc.ctypes.data, wc.ctypes.data,
                          nf, tfr.ctypes.data, tfo.ctypes.data, sf.ctypes.data, wf.ctypes.data) != 0:
        raise RuntimeError(dll.w2d5_last_error().decode())

    # ------------------------------------------------------------------------
    # Feature 1A: Clock-drift / step-floor benchmark (CPU & CUDA GPU)
    # ------------------------------------------------------------------------
    t0_clock = 2461000.5
    clock_cases = [
        ("sub_second_1e-5d", 1e-5, 100000),
        ("millisecond_1e-7d", 1e-7, 100000),
        ("sub_ulp_floor_2e-32d", 2.0 ** -32, 100000),
    ]
    clock_results = []
    for label, dt_val, n_steps in clock_cases:
        vals = [ct.c_double() for _ in range(6)]
        rc = dll.w2d5_clock_drift_test(t0_clock, dt_val, n_steps, *[ct.byref(v) for v in vals])
        if rc != 0:
            raise RuntimeError(dll.w2d5_last_error().decode())
        clock_results.append({
            "case": label,
            "t0_jd": t0_clock,
            "dt_days": dt_val,
            "dt_seconds": dt_val * 86400.0,
            "n_steps": n_steps,
            "cpu_single_double_err_ns": float(vals[0].value),
            "cpu_split_time_err_ns": float(vals[1].value),
            "gpu_single_double_err_ns": float(vals[2].value),
            "gpu_split_time_err_ns": float(vals[3].value),
            "gpu_single_double_elapsed_d": float(vals[4].value),
            "gpu_split_time_elapsed_d": float(vals[5].value),
        })

    # ------------------------------------------------------------------------
    # Feature 1B: Close-encounter orbit position & TCA residual (double vs SplitTime)
    # ------------------------------------------------------------------------
    # Construct a realistic hyperbolic Earth close-encounter state 1 day before 2036-04-14
    t_enc_start = jd(2036, 4, 13)
    # Hyperbolic approach with v_inf ~ 5.8 km/s and b ~ 3,500 km
    v_inf_au_d = np.array([5.8 * 86400.0 / AU, 0.0, 0.0])
    b_vec_au = np.array([0.0, 3500.0 / AU, 1200.0 / AU])
    pe0, ve0 = eph_at(t_eph, p_eph, v_eph, np.array([t_enc_start]))
    r0_enc = pe0[0, 3] - v_inf_au_d * 1.0 + b_vec_au
    v0_enc = ve0[0, 3] + v_inf_au_d
    enc_init = np.ascontiguousarray(np.r_[r0_enc, v0_enc], dtype=np.float64)

    d_dbl, d_spl = ct.c_double(), ct.c_double()
    t_dbl_jd, t_spl_ref, t_spl_off = ct.c_double(), ct.c_double(), ct.c_double()
    pos_diff_m, t_diff_ns = ct.c_double(), ct.c_double()
    # 200,000 sub-steps over 2.0 days => dt = 1e-5 d (0.864 s)
    if dll.w2d5_orbit_time_impact_test(
        enc_init.ctypes.data, t_enc_start, 2.0, 200000,
        ct.byref(d_dbl), ct.byref(d_spl), ct.byref(t_dbl_jd),
        ct.byref(t_spl_ref), ct.byref(t_spl_off),
        ct.byref(pos_diff_m), ct.byref(t_diff_ns),
    ) != 0:
        raise RuntimeError(dll.w2d5_last_error().decode())

    orbit_time_impact = {
        "t_start_jd": float(t_enc_start),
        "duration_days": 2.0,
        "n_sub_steps": 200000,
        "dt_days": 1e-5,
        "d_min_single_double_km": float(d_dbl.value),
        "d_min_split_time_km": float(d_spl.value),
        "d_min_diff_meters": float(abs(d_dbl.value - d_spl.value) * 1000.0),
        "t_ca_single_double_jd": float(t_dbl_jd.value),
        "t_ca_split_ref_jd": float(t_spl_ref.value),
        "t_ca_split_offset_d": float(t_spl_off.value),
        "t_ca_diff_ns": float(t_diff_ns.value),
        "final_pos_diff_meters": float(pos_diff_m.value),
    }

    # ------------------------------------------------------------------------
    # Feature 2: S1 vs Warp-Compacted S5 Benchmark at N = 4,096 and N = 16,384
    # ------------------------------------------------------------------------
    branch = json.loads((BASE / "solar-pilot-branch.json").read_text(encoding="utf-8"))
    p_sun, v_sun = eph_at(t_eph, p_eph, v_eph, np.array([EPOCH_2009]))
    sun_state = np.r_[p_sun[0, 0], v_sun[0, 0]]

    # GPU warmup on small batch
    warm_init = np.ascontiguousarray(elements_to_state(NOMINAL_2009[None, :], sun_state, mu[0]))
    wd29, wd36, wtr, wto = [np.zeros(1) for _ in range(4)]
    wkms = ct.c_double()
    if dll.w2d5_run_s1_gpu(
        warm_init.ctypes.data, 1, wd29.ctypes.data, wd36.ctypes.data,
        wtr.ctypes.data, wto.ctypes.data, ct.byref(wkms),
    ) != 0:
        raise RuntimeError(dll.w2d5_last_error().decode())

    ensembles = {}
    for n in (4096, 16384):
        rng = np.random.default_rng(SEEDS[n])
        z, w = draw_broad_proposal(rng, n, branch, BROAD_FACTOR)
        init_states = np.ascontiguousarray(elements_to_state(NOMINAL_2009 + z @ FACTOR_2009.T, sun_state, mu[0]), dtype=np.float64)
        coin_rng = np.random.default_rng(COIN_SEEDS[n])
        coins = np.ascontiguousarray(coin_rng.random(n), dtype=np.float64)

        # 1. CPU-S1
        d29_cs1 = np.zeros(n); d36_cs1 = np.zeros(n); tr_cs1 = np.zeros(n); to_cs1 = np.zeros(n)
        t0 = perf_counter()
        rc = dll.w2d5_run_s1_cpu(init_states.ctypes.data, n, d29_cs1.ctypes.data, d36_cs1.ctypes.data, tr_cs1.ctypes.data, to_cs1.ctypes.data)
        t_cpu_s1 = perf_counter() - t0
        if rc != 0:
            raise RuntimeError("CPU-S1 failed")

        # 2. GPU-S1 (uncompacted)
        d29_gs1 = np.zeros(n); d36_gs1 = np.zeros(n); tr_gs1 = np.zeros(n); to_gs1 = np.zeros(n)
        kms_gs1 = ct.c_double()
        t0 = perf_counter()
        rc = dll.w2d5_run_s1_gpu(init_states.ctypes.data, n, d29_gs1.ctypes.data, d36_gs1.ctypes.data, tr_gs1.ctypes.data, to_gs1.ctypes.data, ct.byref(kms_gs1))
        t_gpu_s1 = perf_counter() - t0
        if rc != 0:
            raise RuntimeError(dll.w2d5_last_error().decode())

        # 3. CPU-S5
        dc_cs5 = np.zeros(n); dh_cs5 = np.zeros(n); xi_cs5 = np.zeros(n, dtype=np.int32); pi_cs5 = np.zeros(n)
        ncore_c, nact_c = ct.c_int(), ct.c_int()
        pa_c, pb_c = ct.c_double(), ct.c_double()
        t0 = perf_counter()
        rc = dll.w2d5_run_s5_cpu(
            init_states.ctypes.data, n, D_SCREEN_KM, PI_TAIL, coins.ctypes.data,
            dc_cs5.ctypes.data, dh_cs5.ctypes.data, xi_cs5.ctypes.data, pi_cs5.ctypes.data,
            ct.byref(ncore_c), ct.byref(nact_c), ct.byref(pa_c), ct.byref(pb_c),
        )
        t_cpu_s5 = perf_counter() - t0
        if rc != 0:
            raise RuntimeError("CPU-S5 failed")

        # 4. GPU-S5 (warp-compacted)
        dc_gs5 = np.zeros(n); dh_gs5 = np.zeros(n); xi_gs5 = np.zeros(n, dtype=np.int32); pi_gs5 = np.zeros(n)
        ncore_g, nact_g = ct.c_int(), ct.c_int()
        pa_g, cmp_g, pb_g = ct.c_double(), ct.c_double(), ct.c_double()
        t0 = perf_counter()
        rc = dll.w2d5_run_s5_gpu(
            init_states.ctypes.data, n, D_SCREEN_KM, PI_TAIL, coins.ctypes.data,
            dc_gs5.ctypes.data, dh_gs5.ctypes.data, xi_gs5.ctypes.data, pi_gs5.ctypes.data,
            ct.byref(ncore_g), ct.byref(nact_g), ct.byref(pa_g), ct.byref(cmp_g), ct.byref(pb_g),
        )
        t_gpu_s5 = perf_counter() - t0
        if rc != 0:
            raise RuntimeError(dll.w2d5_last_error().decode())

        # Verification: 0 CPU-vs-GPU clone classification flips
        hit_cs1 = d36_cs1 < RE
        hit_gs1 = d36_gs1 < RE
        s1_flips = int(np.sum(hit_cs1 != hit_gs1))
        s1_max_d_diff_km = float(np.max(np.abs(d36_cs1 - d36_gs1)))

        act_c = xi_cs5 == 1
        act_g = xi_gs5 == 1
        s5_xi_mismatches = int(np.sum(act_c != act_g))
        s5_core_mismatches = int(np.sum((pi_cs5 > 0.5) != (pi_gs5 > 0.5)))
        hit_cs5_act = (dh_cs5 < RE) & act_c
        hit_gs5_act = (dh_gs5 < RE) & act_g
        s5_flips = int(np.sum(hit_cs5_act != hit_gs5_act))
        s5_max_d_diff_km = float(np.max(np.abs(dh_cs5[act_g] - dh_gs5[act_g])))
        cheap_flips = int(np.sum((dc_cs5 < RE) != (dc_gs5 < RE)))

        # Oracle check: true S1 hits outside S5 core screen
        outside_core_oracle_hits = int(np.sum(hit_gs1 & (pi_gs5 < 0.99)))
        tail_audited_hits = int(np.sum(hit_gs5_act & (pi_gs5 < 0.99)))

        # Unbiased HT / PB estimators
        y_cs1 = w * hit_cs1.astype(float)
        y_gs1 = w * hit_gs1.astype(float)

        i_cheap_c = (dc_cs5 < RE).astype(float)
        i_high_c = np.where(act_c, (dh_cs5 < RE).astype(float), 0.0)
        y_cs5 = w * (i_cheap_c + (xi_cs5 / pi_cs5) * (i_high_c - i_cheap_c))

        i_cheap_g = (dc_gs5 < RE).astype(float)
        i_high_g = np.where(act_g, (dh_gs5 < RE).astype(float), 0.0)
        y_gs5 = w * (i_cheap_g + (xi_gs5 / pi_gs5) * (i_high_g - i_cheap_g))
        y_gs5_ht = w * (xi_gs5 / pi_gs5) * i_high_g
        pb_ht_identical = bool(np.allclose(y_gs5, y_gs5_ht, rtol=0.0, atol=1e-15))

        res_cs1 = summarize_estimator(y_cs1, t_cpu_s1, n, 0)
        res_gs1 = summarize_estimator(y_gs1, t_gpu_s1, n, 0)
        res_gs1["gpu_kernel_ms"] = float(kms_gs1.value)

        res_cs5 = summarize_estimator(y_cs5, t_cpu_s5, int(nact_c.value), n)
        res_cs5["phase_a_ms"] = float(pa_c.value)
        res_cs5["phase_b_ms"] = float(pb_c.value)

        res_gs5 = summarize_estimator(y_gs5, t_gpu_s5, int(nact_g.value), n)
        res_gs5["phase_a_ms"] = float(pa_g.value)
        res_gs5["compact_ms"] = float(cmp_g.value)
        res_gs5["phase_b_ms"] = float(pb_g.value)

        ensembles[str(n)] = {
            "n": n,
            "seed": SEEDS[n],
            "coin_seed": COIN_SEEDS[n],
            "n_core": int(ncore_g.value),
            "n_tail": int(n - ncore_g.value),
            "n_active": int(nact_g.value),
            "active_fraction": float(nact_g.value / n),
            "s1_true_hits": int(hit_gs1.sum()),
            "s1_within_4re_count": int(np.sum(d36_gs1 <= 4.0 * RE)),
            "s5_audited_hits": int(hit_gs5_act.sum()),
            "s5_tail_audited_hits": tail_audited_hits,
            "outside_core_oracle_hits": outside_core_oracle_hits,
            "pb_ht_identical": pb_ht_identical,
            "verification": {
                "s1_cpu_vs_gpu_flips": s1_flips,
                "s1_max_d36_diff_km": s1_max_d_diff_km,
                "s5_cpu_vs_gpu_flips": s5_flips,
                "s5_cheap_flips": cheap_flips,
                "s5_xi_mismatches": s5_xi_mismatches,
                "s5_core_mismatches": s5_core_mismatches,
                "s5_max_d36_diff_km": s5_max_d_diff_km,
            },
            "methods": {
                "CPU-S1": res_cs1,
                "CPU-S5": res_cs5,
                "GPU-S1": res_gs1,
                "GPU-S5": res_gs5,
            },
            "speedups": {
                "gpu_s5_vs_gpu_s1_wall": float(t_gpu_s1 / t_gpu_s5),
                "gpu_s5_vs_cpu_s5_wall": float(t_cpu_s5 / t_gpu_s5),
                "gpu_s5_vs_cpu_s1_wall": float(t_cpu_s1 / t_gpu_s5),
                "gpu_s5_vs_gpu_s1_ess_per_s": float(res_gs5["ess_per_s"] / res_gs1["ess_per_s"]),
                "gpu_s5_vs_cpu_s5_ess_per_s": float(res_gs5["ess_per_s"] / res_cs5["ess_per_s"]),
                "gpu_s5_vs_gpu_s1_time_to_1pct": float(res_gs1["time_to_1pct_se_seconds"] / res_gs5["time_to_1pct_se_seconds"]),
                "gpu_s5_vs_cpu_s5_time_to_1pct": float(res_cs5["time_to_1pct_se_seconds"] / res_gs5["time_to_1pct_se_seconds"]),
            },
        }
        print(
            f"[N={n}] CPU-S1={t_cpu_s1:.2f}s | CPU-S5={t_cpu_s5:.2f}s | "
            f"GPU-S1={t_gpu_s1:.2f}s | GPU-S5={t_gpu_s5:.2f}s | "
            f"flips(S1={s1_flips},S5={s5_flips}) | "
            f"GPU-S5/S1={t_gpu_s1/t_gpu_s5:.2f}x | GPU-S5/CPU-S5={t_cpu_s5/t_gpu_s5:.2f}x",
            flush=True,
        )

    return {
        "track": "W2-D5",
        "device": device.value.decode(),
        "build_flags": int(build_flags),
        "config": {
            "epoch_jd": EPOCH_2009,
            "end_jd": float(end_jd),
            "earth_radius_km": RE,
            "substep_trigger_radii": 4.0,
            "broad_factor": BROAD_FACTOR,
            "d_screen_km": D_SCREEN_KM,
            "pi_tail": PI_TAIL,
            "coarse_steps": int(nc),
            "fine_steps": int(nf),
        },
        "clock_drift_test": clock_results,
        "orbit_time_impact_test": orbit_time_impact,
        "ensembles": ensembles,
    }


def check_archive(result):
    """Compare scientific outputs from a new run with the published aggregates."""
    reference = json.loads(ARCHIVE.read_text(encoding="utf-8"))["w2_d5_cuda_s5"]

    def compare(observed, expected, label, *, rel_tol=0.0, abs_tol=0.0):
        match = (
            math.isclose(observed, expected, rel_tol=rel_tol, abs_tol=abs_tol)
            if isinstance(expected, float) else observed == expected
        )
        if not match:
            raise ValueError(f"{label}: reproduced {observed}, archived {expected}")

    for key, expected in reference["config"].items():
        compare(result["config"][key], expected, f"config.{key}")
    for observed, expected in zip(result["clock_drift_test"], reference["clock_drift"], strict=True):
        for key in expected:
            compare(observed[key], expected[key], f"{expected['case']}.{key}", abs_tol=1e-6)
    for key, expected in reference["orbit_time_impact"].items():
        compare(result["orbit_time_impact_test"][key], expected, key, rel_tol=1e-6, abs_tol=1e-6)
    for size, expected in reference["ensembles"].items():
        observed = result["ensembles"][size]
        for key in ("n_core", "n_active", "s1_true_hits", "s5_audited_hits",
                    "s5_tail_audited_hits", "outside_core_oracle_hits", "pb_ht_identical"):
            compare(observed[key], expected[key], f"N={size}.{key}")
        for key, value in expected["verification"].items():
            compare(observed["verification"][key], value, f"N={size}.{key}", abs_tol=1e-8)
        for method, expected_summary in expected["methods"].items():
            for key in ("p", "se", "ess_hits", "high_evals", "cheap_evals"):
                compare(observed["methods"][method][key], expected_summary[key],
                        f"N={size}.{method}.{key}", rel_tol=1e-10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dll", required=True, type=Path, help="Benchmark DLL from build.py")
    parser.add_argument("--ephemeris", required=True, type=Path, help="Table from hardware/ephemeris.py")
    parser.add_argument("--output", required=True, type=Path, help="Destination JSON")
    parser.add_argument("--check-archive", action="store_true", help="Compare new results with the archive")
    args = parser.parse_args()
    dll = bind_dll(args.dll)
    try:
        result = run_benchmark(dll, args.ephemeris)
    finally:
        dll.w2d5_release()
    assert_no_nan_inf(result)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")
    if args.check_archive:
        check_archive(result)
        print("Reproduced the archived W2-D5 scientific outputs.")


if __name__ == "__main__":
    main()
