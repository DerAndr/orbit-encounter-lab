"""Calculate the anchor-recentered multifidelity importance sampling baseline."""

from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
from scipy.stats import t

from orbit_encounter_lab.model_paths import AU

from .encounter import classify_state
from .ladder import WINDOW, build_model
from .reference import archival_initial, state
from .statistics import draw_proposal, features, verify_weights

TARGET_SHIFT_LADDER = {
    "gravity_mission": 0.0009323608398436045,
    "active_mission": 0.5508484328678972,
}

_WORKER_MODEL = None
_WORKER_TARGET_JD = None


def _init_worker(profile, strict=False, target_jd=None):
    global _WORKER_MODEL, _WORKER_TARGET_JD
    _WORKER_MODEL = build_model(profile, strict=strict)
    _WORKER_TARGET_JD = target_jd


def _worker_classify(z):
    epoch, y = archival_initial(_WORKER_MODEL, 2009, np.asarray(z, dtype=float))
    return classify_state(_WORKER_MODEL, epoch, y, *WINDOW)


def _worker_bplane(z):
    ep, y = archival_initial(_WORKER_MODEL, 2009, np.asarray(z, dtype=float))
    st = _WORKER_MODEL.states(ep, y, [_WORKER_TARGET_JD])[0]
    ea = state(
        _WORKER_MODEL.ephem.get_particle(
            "Earth", _WORKER_TARGET_JD - _WORKER_MODEL.ephem.jd_ref
        )
    )
    rel = st - ea
    r, v = rel[:3], rel[3:]
    return ((r - v * ((r @ v) / (v @ v))) * AU).tolist()


def calibrate_solar_proxy_bias(branch_solar, workers):
    """Measure incoming B-plane derivative and proxy-to-impact center bias on y=0 in solar."""
    t0 = perf_counter()
    target_jd = branch_solar["incoming_jd"]
    x_sol = float(branch_solar["axis_center"])
    h = 0.0003
    calls = 0

    with ProcessPoolExecutor(
        workers, initializer=_init_worker, initargs=("solar", False, target_jd)
    ) as pool:
        zs = [
            np.array([x_sol - h, 0, 0, 0, 0, 0]),
            np.array([x_sol, 0, 0, 0, 0, 0]),
            np.array([x_sol + h, 0, 0, 0, 0, 0]),
        ]
        bs = np.array(list(pool.map(_worker_bplane, zs)))
        calls += 3
        b0_solar = bs[1]
        b_deriv_solar = (bs[2] - bs[0]) / (2.0 * h)

        # Bracket exact classify_state strip [l, r] on y=0 around x_sol
        # Coarse check at interior and flanks in one parallel batch of 3
        flanks = [
            np.array([x_sol - 0.0010, 0, 0, 0, 0, 0]),
            np.array([x_sol, 0, 0, 0, 0, 0]),
            np.array([x_sol + 0.0010, 0, 0, 0, 0, 0]),
        ]
        f_res = list(pool.map(_worker_classify, flanks))
        calls += 3
        if not f_res[1]["hit"] or f_res[0]["hit"] or f_res[2]["hit"]:
            raise RuntimeError(f"Unexpected solar axis bracket state: {f_res}")

        lo_l, hi_l = x_sol - 0.0010, x_sol
        lo_r, hi_r = x_sol, x_sol + 0.0010
        for _ in range(
            11
        ):  # 22 cheap solar classify calls in parallel pairs -> tol < 5e-7 sigma
            mid_l = 0.5 * (lo_l + hi_l)
            mid_r = 0.5 * (lo_r + hi_r)
            res = list(
                pool.map(
                    _worker_classify,
                    [
                        np.array([mid_l, 0, 0, 0, 0, 0]),
                        np.array([mid_r, 0, 0, 0, 0, 0]),
                    ],
                )
            )
            calls += 2
            if res[0]["hit"]:
                hi_l = mid_l
            else:
                lo_l = mid_l
            if res[1]["hit"]:
                lo_r = mid_r
            else:
                hi_r = mid_r

    left = 0.5 * (lo_l + hi_l)
    right = 0.5 * (lo_r + hi_r)
    center_cls = 0.5 * (left + right)
    half_width = 0.5 * (right - left)
    beta_proxy = center_cls - x_sol
    return {
        "wall_seconds": perf_counter() - t0,
        "propagations": calls,
        "b0_solar_km": b0_solar.tolist(),
        "b_deriv_solar_km_per_sigma": b_deriv_solar.tolist(),
        "solar_cls_center_y0": float(center_cls),
        "solar_half_width_y0": float(half_width),
        "beta_proxy_sigma": float(beta_proxy),
    }


def calibrate_high_anchor(profile, branch_solar, solar_calib, workers):
    """Find 1D shift dx_0 = x_high(0) - x_solar(0) in 9 B-plane calls + 3 fiber checks."""
    t0 = perf_counter()
    target_jd = branch_solar["incoming_jd"]
    x_sol = float(branch_solar["axis_center"])
    coeff_sol = np.array(branch_solar["coeff"], dtype=float)
    beta_proxy = float(solar_calib["beta_proxy_sigma"])
    x = x_sol
    calls = 0

    with ProcessPoolExecutor(
        workers, initializer=_init_worker, initargs=(profile, False, target_jd)
    ) as pool:
        for h in (0.02, 0.002, 0.0005):
            zs = [
                np.array([x - h, 0, 0, 0, 0, 0]),
                np.array([x, 0, 0, 0, 0, 0]),
                np.array([x + h, 0, 0, 0, 0, 0]),
            ]
            bs = np.array(list(pool.map(_worker_bplane, zs)))
            calls += 3
            deriv = (bs[2] - bs[0]) / (2.0 * h)
            x -= float((bs[1] @ deriv) / (deriv @ deriv))

        dx_0 = x - x_sol
        # Verify sheet transfer at y5 in {0, -1, +1} in one parallel 3-worker batch
        ys = np.array([[0, 0, 0, 0, 0.0], [0, 0, 0, 0, -1.0], [0, 0, 0, 0, 1.0]])
        z0s = features(ys) @ coeff_sol + dx_0 + beta_proxy
        fibers = np.column_stack((z0s, ys))
        fiber_res = list(pool.map(_worker_classify, fibers))
        calls += 3

    fiber_hits = [bool(r["hit"]) for r in fiber_res]
    if not all(fiber_hits):
        raise RuntimeError(
            f"Anchor fiber verification failed for {profile}: {fiber_res}"
        )

    return {
        "profile": profile,
        "wall_seconds": perf_counter() - t0,
        "propagations": calls,
        "x_high_proxy_y0": float(x),
        "dx_0_sigma": float(dx_0),
        "dx_0_metres": float(dx_0 * 3437.3850740092494),
        "fiber_y5": [0.0, -1.0, 1.0],
        "fiber_hits": fiber_hits,
    }


def screen_signed_solar_bplane(
    z,
    branch_solar,
    solar_calib,
    anchor,
    workers,
    inner_mult=0.80,
    outer_mult=1.45,
    accept_mult=1.08,
):
    """Hierarchical zero-cost coordinate gate + signed solar B-plane check on boundary ring."""
    t0 = perf_counter()
    coeff_sol = np.array(branch_solar["coeff"], dtype=float)
    dx_0 = float(anchor["dx_0_sigma"])
    beta_proxy = float(solar_calib["beta_proxy_sigma"])
    hw = float(solar_calib["solar_half_width_y0"])
    b0_sol = np.array(solar_calib["b0_solar_km"], dtype=float)
    b_deriv = np.array(solar_calib["b_deriv_solar_km_per_sigma"], dtype=float)
    deriv_norm2 = float(b_deriv @ b_deriv)
    target_jd = branch_solar["incoming_jd"]

    # Center coordinates on exact bias-corrected recentered sheet
    pred_center = features(z[:, 1:]) @ coeff_sol + dx_0 + beta_proxy
    delta_coord = z[:, 0] - pred_center
    abs_d = np.abs(delta_coord)

    inner_thr = inner_mult * hw
    outer_thr = outer_mult * hw
    accept_thr = accept_mult * hw

    auto_core = abs_d <= inner_thr
    auto_tail = abs_d > outer_thr
    ring_idx = np.flatnonzero((~auto_core) & (~auto_tail))

    core_mask = auto_core.copy()
    s_bplane = np.full(len(z), np.nan, dtype=float)

    if len(ring_idx) > 0:
        # Counter-shift ring clones back onto the cheap solar coordinate sheet
        z_shifted = z[ring_idx].copy()
        z_shifted[:, 0] -= dx_0
        with ProcessPoolExecutor(
            workers, initializer=_init_worker, initargs=("solar", False, target_jd)
        ) as pool:
            bs = np.array(list(pool.map(_worker_bplane, z_shifted, chunksize=8)))
        s_ring = ((bs - b0_sol[None, :]) @ b_deriv) / deriv_norm2 - beta_proxy
        s_bplane[ring_idx] = s_ring
        core_mask[ring_idx] = np.abs(s_ring) <= accept_thr

    wall = perf_counter() - t0
    return {
        "core_mask": core_mask,
        "delta_coord": delta_coord,
        "s_bplane": s_bplane,
        "auto_core_count": int(auto_core.sum()),
        "ring_solar_bplane_evals": int(len(ring_idx)),
        "auto_tail_count": int(auto_tail.sum()),
        "core_count": int(core_mask.sum()),
        "tail_count": int((~core_mask).sum()),
        "wall_seconds": wall,
        "thresholds_sigma": {
            "half_width_y0": float(hw),
            "inner_coord_gate": float(inner_thr),
            "outer_coord_gate": float(outer_thr),
            "bplane_accept": float(accept_thr),
        },
    }


def selective_mf_stats(
    w, core_mask, xi, pi, i_high_audited, i_cheap_surrogate=None, pi_tail=0.10
):
    """Compute exact two-stage HT/PB estimators, variance decomposition, and zero-hit tail bounds."""
    n = len(w)
    xi = np.asarray(xi, dtype=bool)
    pi = np.asarray(pi, dtype=float)
    core_mask = np.asarray(core_mask, dtype=bool)
    tail_mask = ~core_mask

    i_high_full = np.zeros(n, dtype=float)
    i_high_full[xi] = np.asarray(i_high_audited, dtype=float)

    # Pure Horvitz-Thompson: Y_i = w_i * (xi_i / pi_i) * I_high_i
    y_ht = w * (xi / pi) * i_high_full
    p_ht = float(y_ht.mean())
    var_total_ht = float(y_ht.var(ddof=1) / n)
    se_ht = float(np.sqrt(var_total_ht))
    var_audit_ht = float(
        np.sum((w[xi] ** 2) * ((1.0 - pi[xi]) / (pi[xi] ** 2)) * (i_high_full[xi] ** 2))
        / (n**2)
    )
    var_is_ht = max(0.0, var_total_ht - var_audit_ht)
    ess_ht = float(y_ht.sum() ** 2 / (y_ht @ y_ht)) if np.any(y_ht > 0) else 0.0

    batches_ht = [float(v.mean()) for v in np.array_split(y_ht, 16)]
    half_ht = float(t.ppf(0.975, 15) * np.std(batches_ht, ddof=1) / 4.0)

    # Recentered Prescott-Baker: equals HT identically whenever i_cheap_surrogate == 0 on S^c
    if i_cheap_surrogate is None:
        i_cheap = core_mask.astype(float)
    else:
        i_cheap = np.asarray(i_cheap_surrogate, dtype=float)
    delta_pb = np.zeros(n, dtype=float)
    delta_pb[xi] = i_high_full[xi] - i_cheap[xi]
    y_pb = w * (i_cheap + (xi / pi) * delta_pb)
    p_pb = float(y_pb.mean())
    se_pb = float(np.sqrt(y_pb.var(ddof=1) / n))
    var_audit_pb = float(
        np.sum((w[xi] ** 2) * ((1.0 - pi[xi]) / (pi[xi] ** 2)) * (delta_pb[xi] ** 2))
        / (n**2)
    )

    tail_audited = xi & tail_mask
    n_tail = int(tail_mask.sum())
    m_tail = int(tail_audited.sum())
    tail_hits = int(np.sum(i_high_full[tail_audited] > 0.5))

    w_max_global = 10.0
    w_max_tail = float(np.max(w[tail_mask])) if n_tail > 0 else 0.0
    w_mean_tail = float(np.mean(w[tail_mask])) if n_tail > 0 else 0.0
    flank_weights = w[tail_mask & (w < 0.05)]
    w_max_flank = float(np.max(flank_weights)) if len(flank_weights) > 0 else 0.0

    zero_hit_bounds = None
    if m_tail > 0 and tail_hits == 0:
        cp_tail_rate = float(-np.expm1(np.log(0.05) / m_tail))
        cp_n_tail_rate = float(-np.expm1(np.log(0.05) / n_tail))
        cond_bound_wmax = float(
            (n_tail / n) * min(w_max_global, w_max_global * cp_tail_rate)
        )
        cond_bound_wtail = float(
            (n_tail / n) * min(w_max_tail, w_max_tail * cp_tail_rate)
        )
        uncond_ht_bound = float(
            (n_tail / n) * min(w_max_global, (w_max_global / pi_tail) * cp_n_tail_rate)
        )
        flank_bound = (
            float((len(flank_weights) / n) * w_max_flank * cp_tail_rate)
            if len(flank_weights) > 0
            else 0.0
        )
        zero_hit_bounds = {
            "clopper_upper95_rate_m_audited": cp_tail_rate,
            "conditional_bound_wmax10": cond_bound_wmax,
            "conditional_bound_wtail_max": cond_bound_wtail,
            "unconditional_ht_bound_wmax10": uncond_ht_bound,
            "flank_only_max_weight": w_max_flank,
            "flank_only_bound_95": flank_bound,
            "tail_mean_weight": w_mean_tail,
            "tail_n_flank_w_lt_0p05": int(len(flank_weights)),
            "tail_n_defensive_w_ge_0p05": int(n_tail - len(flank_weights)),
        }

    return {
        "n": n,
        "pi_tail": float(pi_tail),
        "n_core": int(core_mask.sum()),
        "n_tail": n_tail,
        "m_tail_audited": m_tail,
        "total_high_evals": int(xi.sum()),
        "audited_high_hits": int(np.sum(i_high_full[xi] > 0.5)),
        "tail_audited_high_hits": tail_hits,
        "identical_pb_ht": bool(np.allclose(y_pb, y_ht, rtol=0, atol=1e-15)),
        "horvitz_thompson": {
            "p": p_ht,
            "se": se_ht,
            "relative_se": float(se_ht / p_ht) if p_ht > 0 else None,
            "ci95_normal": [
                max(0.0, p_ht - 1.959963984540054 * se_ht),
                p_ht + 1.959963984540054 * se_ht,
            ],
            "block_t95": [max(0.0, p_ht - half_ht), p_ht + half_ht],
            "var_total": var_total_ht,
            "var_audit_component": var_audit_ht,
            "var_is_component": var_is_ht,
            "effective_hits": ess_ht,
            "max_hit_share": float(y_ht.max() / y_ht.sum())
            if np.any(y_ht > 0)
            else None,
        },
        "prescott_baker_recentered": {
            "p": p_pb,
            "se": se_pb,
            "var_audit_component": var_audit_pb,
        },
        "tail_zero_hit_bounds": zero_hit_bounds,
    }


def run_strategy5_target(
    target_profile,
    branch_solar,
    solar_calib,
    pilot_solar_wall,
    n,
    workers,
    pi_tail,
    is_seed,
    coin_seed,
    strict_seed,
    run_posthoc=True,
):
    """Execute end-to-end Strategy 5 on target_profile, plus post-hoc oracle & strict verification."""
    print(
        f"\n=== Strategy 5: solar -> {target_profile} (N={n}, pi_tail={pi_tail}, workers={workers}) ===",
        flush=True,
    )
    anchor = calibrate_high_anchor(target_profile, branch_solar, solar_calib, workers)
    print(
        f"  Anchor calibrated in {anchor['wall_seconds']:.2f}s ({anchor['propagations']} calls): "
        f"dx_0={anchor['dx_0_sigma']:+.8f} ({anchor['dx_0_metres']:+.2f} m), fiber_hits={anchor['fiber_hits']}",
        flush=True,
    )

    b_mf = [
        dict(
            branch_solar,
            coeff=[
                branch_solar["coeff"][0] + anchor["dx_0_sigma"],
                *branch_solar["coeff"][1:],
            ],
            sd=1.15 * branch_solar["sd"],
        )
    ]
    rng = np.random.default_rng(is_seed)
    z, w = draw_proposal(rng, n, b_mf)
    verify_weights(z, w, b_mf)

    screen = screen_signed_solar_bplane(z, branch_solar, solar_calib, anchor, workers)
    core_mask = screen["core_mask"]
    print(
        f"  Screen in {screen['wall_seconds']:.2f}s: auto_core={screen['auto_core_count']}, "
        f"ring_solar_bplane={screen['ring_solar_bplane_evals']}, auto_tail={screen['auto_tail_count']} "
        f"-> N_core={screen['core_count']}, N_tail={screen['tail_count']}",
        flush=True,
    )

    pi = np.where(core_mask, 1.0, pi_tail)
    rng_coin = np.random.default_rng(coin_seed)
    xi = core_mask | (rng_coin.random(n) < pi_tail)
    audit_idx = np.flatnonzero(xi)

    t0 = perf_counter()
    with ProcessPoolExecutor(
        workers, initializer=_init_worker, initargs=(target_profile, False)
    ) as pool:
        rows_audited = list(pool.map(_worker_classify, z[audit_idx], chunksize=4))
    selective_high_sec = perf_counter() - t0

    preimpacts_audited = sum(1 for r in rows_audited if r["preimpact"])
    if preimpacts_audited:
        raise ArithmeticError(
            f"Preimpact detected in {target_profile}: {preimpacts_audited}"
        )

    i_high_audited = np.array([r["hit"] for r in rows_audited], dtype=float)
    stats = selective_mf_stats(w, core_mask, xi, pi, i_high_audited, pi_tail=pi_tail)

    total_wall = (
        pilot_solar_wall
        + solar_calib["wall_seconds"]
        + anchor["wall_seconds"]
        + screen["wall_seconds"]
        + selective_high_sec
    )
    ess = stats["horvitz_thompson"]["effective_hits"]
    ess_per_sec = ess / total_wall

    print(
        f"  Selective high evals ({len(audit_idx)}/{n}) in {selective_high_sec:.2f}s | "
        f"Total S5={total_wall:.2f}s | hits={stats['audited_high_hits']} | "
        f"p={stats['horvitz_thompson']['p']:.6e} +/- {stats['horvitz_thompson']['se']:.6e} | "
        f"ESS={ess:.1f} ({ess_per_sec:.3f} ESS/s)",
        flush=True,
    )

    out = {
        "target_profile": target_profile,
        "ladder_true_shift_sigma": TARGET_SHIFT_LADDER.get(target_profile),
        "timing_breakdown_seconds": {
            "cheap_solar_pilot": float(pilot_solar_wall),
            "cheap_solar_bias_calib": float(solar_calib["wall_seconds"]),
            "high_anchor_calib": float(anchor["wall_seconds"]),
            "signed_screen": float(screen["wall_seconds"]),
            "selective_high_eval": float(selective_high_sec),
            "total_end_to_end": float(total_wall),
        },
        "evaluations": {
            "cheap_pilot_calls": 207,
            "cheap_bias_calib_calls": solar_calib["propagations"],
            "high_anchor_calls": anchor["propagations"],
            "screen_solar_bplane_calls": screen["ring_solar_bplane_evals"],
            "high_selective_calls": int(len(audit_idx)),
            "high_eval_fraction": float(len(audit_idx) / n),
        },
        "anchor_calibration": anchor,
        "screen_diagnostics": {
            k: v
            for k, v in screen.items()
            if k not in ("core_mask", "delta_coord", "s_bplane")
        },
        "stats": stats,
        "ess_per_second": float(ess_per_sec),
    }

    if run_posthoc:
        # Post-hoc verification strictly excluded from Strategy 5 wall-clock timing
        un_idx = np.flatnonzero(~xi)
        t_post = perf_counter()
        with ProcessPoolExecutor(
            workers, initializer=_init_worker, initargs=(target_profile, False)
        ) as pool:
            rows_un = list(pool.map(_worker_classify, z[un_idx], chunksize=4))
        t_un = perf_counter() - t_post

        i_high_all = np.zeros(n, dtype=bool)
        i_high_all[audit_idx] = i_high_audited > 0.5
        i_high_all[un_idx] = np.array([r["hit"] for r in rows_un], dtype=bool)
        true_tail_hits = int(np.sum((~core_mask) & i_high_all))
        oracle_val = w * i_high_all
        oracle_p = float(oracle_val.mean())
        oracle_se = float(oracle_val.std(ddof=1) / np.sqrt(n))
        oracle_ess = (
            float(oracle_val.sum() ** 2 / (oracle_val @ oracle_val))
            if np.any(oracle_val > 0)
            else 0.0
        )

        # Strict epsilon=1e-10 verification on 64 audited clones
        rng_st = np.random.default_rng(strict_seed)
        st_pos = np.sort(
            rng_st.choice(len(audit_idx), size=min(64, len(audit_idx)), replace=False)
        )
        st_clones = audit_idx[st_pos]
        t_st = perf_counter()
        with ProcessPoolExecutor(
            workers, initializer=_init_worker, initargs=(target_profile, True)
        ) as pool:
            rows_st = list(pool.map(_worker_classify, z[st_clones], chunksize=4))
        t_strict = perf_counter() - t_st
        before = i_high_audited[st_pos] > 0.5
        after = np.array([r["hit"] for r in rows_st], dtype=bool)
        flips = int(np.sum(before != after))
        delta_st = (after.astype(float) - before.astype(float)) * w[st_clones]

        print(
            f"  Post-hoc check: true_tail_hits_missed={true_tail_hits}, oracle_p={oracle_p:.6e} (ESS={oracle_ess:.1f}), "
            f"strict_64_flips={flips} ({t_strict:.1f}s)",
            flush=True,
        )
        out["posthoc_verification"] = {
            "unaudited_eval_seconds": float(t_un),
            "true_hits_outside_screen": true_tail_hits,
            "oracle_all_512_hits": int(i_high_all.sum()),
            "oracle_p": oracle_p,
            "oracle_se": oracle_se,
            "oracle_ess": oracle_ess,
            "strict_1e10_subset": {
                "n_strict": int(len(st_clones)),
                "wall_seconds": float(t_strict),
                "flips": flips,
                "delta_p": float(delta_st.mean()),
                "sample_se": float(delta_st.std(ddof=1) / np.sqrt(len(st_clones)))
                if flips > 0
                else 0.0,
            },
        }
        out["records"] = {
            "w": w.tolist(),
            "core_mask": core_mask.astype(int).tolist(),
            "xi": xi.astype(int).tolist(),
            "pi": pi.tolist(),
            "delta_coord_sigma": screen["delta_coord"].tolist(),
            "i_high_true": i_high_all.astype(int).tolist(),
        }

    return out
