"""Live DE441 benchmark for the Bernstein audit and its same-session baselines."""

from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
from scipy.stats import t

from orbit_encounter_lab.assets import KERNELS
from orbit_encounter_lab.model_paths import AU, ASTEROIDS, PLANETS

from .bernstein import (
    LazyBernsteinCertifier,
    build_design_matrix,
    cheb_to_bernstein_nd,
    coeff_vec_to_cheb_tensor,
    evaluate_s_surrogate,
)
from .cpu.encounter import classify_state
from .cpu.ladder import WINDOW, build_model
from .cpu.pilot import run_pilot, summarize_is
from .cpu.reference import archival_initial, state
from .cpu.refinement import calibrate_solar_proxy_bias, run_strategy5_target
from .cpu.statistics import draw_proposal, features, verify_weights

MF_SEEDS = {
    "s5_gravity_is": 83150801,
    "s5_gravity_coin": 9549101,
    "s5_gravity_strict": 717101,
}


SEEDS = {
    "s6_fit_design": 20261204,
    "s6_audit_coin": 20261214,
    "offline_truth": 20261224,
    "offline_repeats": 20261234,
    "de441_coin_ablation": 20261244,
}


TARGET_JD = 2464794.0


_WORKER_MODEL = None


def _init_worker(profile="gravity_mission", strict=False):
    global _WORKER_MODEL
    _WORKER_MODEL = build_model(profile, strict=strict)


def _worker_bplane(z):
    ep, y = archival_initial(_WORKER_MODEL, 2009, np.asarray(z, dtype=float))
    st = _WORKER_MODEL.states(ep, y, [TARGET_JD])[0]
    ea = state(
        _WORKER_MODEL.ephem.get_particle(
            "Earth", TARGET_JD - _WORKER_MODEL.ephem.jd_ref
        )
    )
    rel = st - ea
    r, v = rel[:3], rel[3:]
    return ((r - v * ((r @ v) / (v @ v))) * AU).tolist()


def _worker_classify(z):
    ep, y = archival_initial(_WORKER_MODEL, 2009, np.asarray(z, dtype=float))
    return classify_state(_WORKER_MODEL, ep, y, *WINDOW)


def fit_gravity_mission_surrogate(branch_solar, workers, d_par=6, l0=0.0025, ly=4.0):
    """Fit the signed fixed-epoch b-plane proxy from 48 DE441 propagations."""
    t0 = perf_counter()
    x_sol = float(branch_solar["axis_center"])
    coeff_sol = np.array(branch_solar["coeff"], dtype=float)
    calls_bplane = 0
    calls_classify = 0

    with ProcessPoolExecutor(
        workers, initializer=_init_worker, initargs=("gravity_mission", False)
    ) as pool:
        # 1) 3 B-plane calls around x_sol to obtain B-plane tangent and 1-step anchor x_bmin
        zs_tan = [
            np.array([x_sol - 0.001, 0, 0, 0, 0, 0]),
            np.array([x_sol, 0, 0, 0, 0, 0]),
            np.array([x_sol + 0.001, 0, 0, 0, 0, 0]),
        ]
        bs_tan = np.array(list(pool.map(_worker_bplane, zs_tan)), dtype=float)
        calls_bplane += 3
        b_deriv = (bs_tan[2] - bs_tan[0]) / 0.002
        deriv_norm2 = float(b_deriv @ b_deriv)
        x_bmin = x_sol - float((bs_tan[1] @ b_deriv) / deriv_norm2)

        # 2) 10 classify_state calls (5 parallel bisection pairs) to bracket exact impact edges on y=0
        ll, lh = x_bmin - 0.00075, x_bmin - 0.00045
        rl, rh = x_bmin + 0.00045, x_bmin + 0.00075
        for _ in range(5):
            ml = 0.5 * (ll + lh)
            mr = 0.5 * (rl + rh)
            res = list(
                pool.map(
                    _worker_classify,
                    [np.array([ml, 0, 0, 0, 0, 0]), np.array([mr, 0, 0, 0, 0, 0])],
                )
            )
            calls_classify += 2
            if res[0]["hit"]:
                lh = ml
            else:
                ll = ml
            if res[1]["hit"]:
                rl = mr
            else:
                rh = mr

        left_edge = 0.5 * (ll + lh)
        right_edge = 0.5 * (rl + rh)
        c_grav = 0.5 * (left_edge + right_edge)
        hw_grav = 0.5 * (right_edge - left_edge)
        dx_c = c_grav - x_sol

        # 3) 7 Chebyshev-Lobatto 1D points + 28 6D points = 35 B-plane calls (48 total DE441 calls)
        k = np.arange(d_par + 1)
        d_cheb = l0 * np.cos(np.pi * k / d_par)
        zs_1d = [np.array([c_grav + dd, 0, 0, 0, 0, 0]) for dd in d_cheb]

        rng = np.random.default_rng(SEEDS["s6_fit_design"])
        ys_28 = rng.normal(size=(28, 5))
        ds_28 = rng.uniform(-l0, l0, size=28)
        z0_28 = features(ys_28) @ coeff_sol + dx_c + ds_28
        zs_28 = np.column_stack((z0_28, ys_28))

        all_zs = np.vstack((np.array(zs_1d), zs_28))
        all_bs = np.array(
            list(pool.map(_worker_bplane, all_zs, chunksize=4)), dtype=float
        )
        calls_bplane += len(all_zs)

    wall = perf_counter() - t0
    b0_center = all_bs[d_par // 2]
    all_d = np.concatenate([d_cheb, ds_28])
    all_y = np.vstack([np.zeros((d_par + 1, 5)), ys_28])
    u0 = all_d / l0
    uy = all_y / ly
    X = build_design_matrix(u0, uy, d_par)
    s_meas = ((all_bs - b0_center[None, :]) @ b_deriv) / deriv_norm2
    coef_s = np.linalg.lstsq(X, s_meas, rcond=None)[0]
    resid = X @ coef_s - s_meas
    C_s = coeff_vec_to_cheb_tensor(coef_s, d_par)
    B_s = cheb_to_bernstein_nd(C_s)

    return {
        "wall_seconds": float(wall),
        "bplane_calls": int(calls_bplane),
        "classify_calls": int(calls_classify),
        "total_fit_calls": int(calls_bplane + calls_classify),
        "d_par": int(d_par),
        "l0_sigma": float(l0),
        "ly_sigma": float(ly),
        "x_bmin_sigma": float(x_bmin),
        "c_grav_y0_sigma": float(c_grav),
        "hw_grav_y0_sigma": float(hw_grav),
        "dx_center_shift_sigma": float(dx_c),
        "design_cond": float(np.linalg.cond(X)),
        "train_resid_rms_sigma": float(np.sqrt(np.mean(resid**2))),
        "train_resid_max_sigma": float(np.max(np.abs(resid))),
        "C_s": C_s,
        "B_s": B_s,
        "coeff_sol": coeff_sol,
    }


def bernstein_audit_stats(
    w, cert_hit, cert_miss, boundary, i_tilde, xi, pi, i_high_audited, pi_cert
):
    """Compute exact unbiased Prescott-Baker HT estimator, variance decomposition, and certification diagnostics."""
    n = len(w)
    xi = np.asarray(xi, dtype=bool)
    pi = np.asarray(pi, dtype=float)
    i_tilde = np.asarray(i_tilde, dtype=float)

    i_high_full = np.zeros(n, dtype=float)
    i_high_full[xi] = np.asarray(i_high_audited, dtype=float)

    delta_pb = np.zeros(n, dtype=float)
    delta_pb[xi] = i_high_full[xi] - i_tilde[xi]

    y_pb = w * (i_tilde + (xi / pi) * delta_pb)
    p_pb = float(y_pb.mean())
    var_total = float(y_pb.var(ddof=1) / n)
    se_pb = float(np.sqrt(var_total))
    var_audit = float(
        np.sum((w[xi] ** 2) * ((1.0 - pi[xi]) / (pi[xi] ** 2)) * (delta_pb[xi] ** 2))
        / (n**2)
    )
    var_is = max(0.0, var_total - var_audit)
    ess = float(y_pb.sum() ** 2 / (y_pb @ y_pb)) if np.any(y_pb > 0) else 0.0

    batches = [float(v.mean()) for v in np.array_split(y_pb, 16)]
    half_t = float(t.ppf(0.975, 15) * np.std(batches, ddof=1) / 4.0)

    cert_mask = cert_hit | cert_miss
    cert_audited = xi & cert_mask
    discrepancies_audited = int(np.sum(np.abs(delta_pb[cert_audited]) > 0.5))

    return {
        "n": n,
        "pi_cert": float(pi_cert),
        "n_certified_hit": int(cert_hit.sum()),
        "n_certified_miss": int(cert_miss.sum()),
        "n_certified_total": int(cert_mask.sum()),
        "n_boundary": int(boundary.sum()),
        "m_certified_audited": int(cert_audited.sum()),
        "total_high_evals": int(xi.sum()),
        "high_eval_fraction": float(xi.sum() / n),
        "audited_high_hits": int(np.sum(i_high_full[xi] > 0.5)),
        "certified_audit_discrepancies": discrepancies_audited,
        "prescott_baker_ht": {
            "p": p_pb,
            "se": se_pb,
            "relative_se": float(se_pb / p_pb) if p_pb > 0 else None,
            "ci95_normal": [
                max(0.0, p_pb - 1.959963984540054 * se_pb),
                p_pb + 1.959963984540054 * se_pb,
            ],
            "block_t95": [max(0.0, p_pb - half_t), p_pb + half_t],
            "var_total": var_total,
            "var_audit_component": var_audit,
            "var_is_component": var_is,
            "effective_hits": ess,
            "max_hit_share": float(y_pb.max() / y_pb.sum())
            if np.any(y_pb > 0)
            else None,
        },
    }


def run_live_s6_gravity(branch_solar, workers, baseline, pi_cert, tau_g):
    """Run live S6_bernstein_audit on DE441 `gravity_mission` using the frozen S5 proposal clones."""
    surrogate = fit_gravity_mission_surrogate(
        branch_solar, workers, d_par=6, l0=0.0025, ly=4.0
    )

    # Use the exact frozen S5 proposal distribution (same b_mf & seed as multifidelity_selective_refinement.py)
    oracle_i_true = np.asarray(baseline["oracle_hit_flags"], dtype=float)
    n = len(oracle_i_true)
    dx_anchor_frozen = baseline["anchor_shift_sigma"]
    b_mf = [
        dict(
            branch_solar,
            coeff=[
                branch_solar["coeff"][0] + dx_anchor_frozen,
                *branch_solar["coeff"][1:],
            ],
            sd=1.15 * branch_solar["sd"],
        )
    ]
    rng_is = np.random.default_rng(MF_SEEDS["s5_gravity_is"])
    z, w = draw_proposal(rng_is, n, b_mf)
    verify_weights(z, w, b_mf)

    t_cert0 = perf_counter()
    certifier = LazyBernsteinCertifier(
        surrogate["B_s"], surrogate["hw_grav_y0_sigma"], tau_g=tau_g, max_depth=22
    )
    t_pts, s_pt = evaluate_s_surrogate(
        surrogate["C_s"],
        z,
        surrogate["coeff_sol"],
        surrogate["dx_center_shift_sigma"],
        surrogate["l0_sigma"],
        surrogate["ly_sigma"],
    )
    cert_hit, cert_miss, boundary, i_tilde = certifier.classify_points(t_pts, s_pt)
    cert_wall = perf_counter() - t_cert0

    cert_mask = cert_hit | cert_miss
    pi = np.where(cert_mask, pi_cert, 1.0)
    rng_coin = np.random.default_rng(SEEDS["s6_audit_coin"])
    xi = boundary | (rng_coin.random(n) < pi_cert)
    audit_idx = np.flatnonzero(xi)

    t_aud0 = perf_counter()
    with ProcessPoolExecutor(
        workers, initializer=_init_worker, initargs=("gravity_mission", False)
    ) as pool:
        rows_audited = list(pool.map(_worker_classify, z[audit_idx], chunksize=4))
    audit_wall = perf_counter() - t_aud0

    preimpacts = sum(1 for r in rows_audited if r["preimpact"])
    if preimpacts:
        raise ArithmeticError(f"Preimpact detected in S6 audit: {preimpacts}")

    i_high_audited = np.array([r["hit"] for r in rows_audited], dtype=float)
    stats = bernstein_audit_stats(
        w, cert_hit, cert_miss, boundary, i_tilde, xi, pi, i_high_audited, pi_cert
    )

    # Verify against the 512-clone DE441 oracle stored in multifidelity_selective_result.json
    audited_oracle_mismatches = int(
        np.sum(np.abs(i_high_audited - oracle_i_true[audit_idx]) > 0.5)
    )
    all_512_cert_miscls = int(
        np.sum(cert_mask & (np.abs(oracle_i_true - i_tilde) > 0.5))
    )

    surrogate_plus_audit_wall = surrogate["wall_seconds"] + cert_wall + audit_wall
    ess = stats["prescott_baker_ht"]["effective_hits"]

    # 1,000-repeat audit-coin ablation on the real 512 DE441 oracle records
    rng_abl = np.random.default_rng(SEEDS["de441_coin_ablation"])
    p_oracle = float(np.mean(w * oracle_i_true))
    coin_ablation = []
    for pc in (0.02, 0.05, 0.10, 0.20):
        pi_c = np.where(cert_mask, pc, 1.0)
        ests = np.empty(1000)
        ses = np.empty(1000)
        for rep in range(1000):
            xi_c = boundary | (rng_abl.random(n) < pc)
            del_c = np.where(xi_c, oracle_i_true - i_tilde, 0.0)
            y_c = w * (i_tilde + (xi_c / pi_c) * del_c)
            ests[rep] = y_c.mean()
            ses[rep] = y_c.std(ddof=1) / np.sqrt(n)
        coin_ablation.append(
            {
                "pi_cert": float(pc),
                "expected_high_evals": float(np.sum(pi_c)),
                "mean_estimate": float(ests.mean()),
                "bias_vs_oracle": float(ests.mean() - p_oracle),
                "empirical_coin_sd": float(ests.std(ddof=1)),
                "mean_reported_se": float(ses.mean()),
            }
        )

    return {
        "timing_breakdown_seconds": {
            "compact_de441_fit": float(surrogate["wall_seconds"]),
            "bernstein_subdivision_cert": float(cert_wall),
            "selective_high_audit": float(audit_wall),
            "surrogate_plus_audit_total": float(surrogate_plus_audit_wall),
        },
        "evaluations": {
            "fit_bplane_calls": surrogate["bplane_calls"],
            "fit_classify_calls": surrogate["classify_calls"],
            "fit_total_calls": surrogate["total_fit_calls"],
            "audit_classify_calls": int(len(audit_idx)),
            "total_de441_calls": int(surrogate["total_fit_calls"] + len(audit_idx)),
            "bernstein_tree_nodes": int(certifier.nodes_created),
        },
        "surrogate_fit_diagnostics": {
            k: v for k, v in surrogate.items() if k not in ("C_s", "B_s", "coeff_sol")
        },
        "oracle_cross_check": {
            "audited_vs_stored_oracle_mismatches": audited_oracle_mismatches,
            "all_512_certified_false_certifications": all_512_cert_miscls,
            "oracle_p": p_oracle,
            "oracle_ess": float(
                (w * oracle_i_true).sum() ** 2 / np.sum((w * oracle_i_true) ** 2)
            ),
        },
        "stats": stats,
        "ess_per_second_surrogate_plus_audit": float(ess / surrogate_plus_audit_wall),
        "de441_coin_ablation_1000": coin_ablation,
    }


def run_s1_same_session(workers, n=512):
    """Run S1 direct `gravity_mission` IS on the exact same `--workers` budget for hardware fairness."""
    pilot_grav = run_pilot("gravity_mission", workers)
    b_grav = pilot_grav["branches"]
    rng1 = np.random.default_rng(83150719)
    z1, w1 = draw_proposal(rng1, n, b_grav)
    verify_weights(z1, w1, b_grav)
    t0 = perf_counter()
    with ProcessPoolExecutor(
        workers, initializer=_init_worker, initargs=("gravity_mission", False)
    ) as pool:
        rows1 = list(pool.map(_worker_classify, z1, chunksize=4))
    t_eval = perf_counter() - t0
    s1_stats = summarize_is(rows1, w1)
    t_total = pilot_grav["wall_seconds"] + t_eval
    return {
        "workers": int(workers),
        "pilot_seconds": float(pilot_grav["wall_seconds"]),
        "eval_seconds": float(t_eval),
        "total_seconds": float(t_total),
        "total_de441_calls": int(pilot_grav["propagations"] + n),
        "stats": s1_stats,
        "ess_per_second": float(s1_stats["effective_hits"] / t_total),
    }


def run_live(args, mf_ref):
    baseline = mf_ref["strategy5_gravity_mission"]
    n = len(baseline["oracle_hit_flags"])
    worker_tag = f"{args.workers}w"
    comparison_key = f"s6_vs_same_session_{args.workers}worker"
    print(
        f"\n=== Live DE441 S6_bernstein_audit (gravity_mission, N={n}, workers={args.workers}) ===",
        flush=True,
    )
    pilot_solar = run_pilot("solar", args.workers)
    b_sol = pilot_solar["branches"][0]
    s6_res = run_live_s6_gravity(
        b_sol, args.workers, baseline, pi_cert=args.pi_cert, tau_g=args.tau_g
    )

    s6_ess = s6_res["stats"]["prescott_baker_ht"]["effective_hits"]
    s6_wall_no_pilot = s6_res["timing_breakdown_seconds"]["surrogate_plus_audit_total"]
    s6_wall_with_pilot = s6_wall_no_pilot + pilot_solar["wall_seconds"]
    s6_res["timing_breakdown_seconds"]["cheap_solar_pilot"] = float(
        pilot_solar["wall_seconds"]
    )
    s6_res["timing_breakdown_seconds"]["end_to_end_with_solar_pilot"] = float(
        s6_wall_with_pilot
    )
    s6_res["ess_per_second_with_solar_pilot"] = float(s6_ess / s6_wall_with_pilot)

    print(
        f"  S6 done: fit_calls={s6_res['evaluations']['fit_total_calls']}, "
        f"audit_calls={s6_res['evaluations']['audit_classify_calls']} "
        f"(total DE441={s6_res['evaluations']['total_de441_calls']}) | "
        f"cert_hit={s6_res['stats']['n_certified_hit']}, cert_miss={s6_res['stats']['n_certified_miss']}, "
        f"boundary={s6_res['stats']['n_boundary']} | false_certs={s6_res['oracle_cross_check']['all_512_certified_false_certifications']} | "
        f"wall={s6_wall_no_pilot:.2f}s (w/pilot {s6_wall_with_pilot:.2f}s) | "
        f"ESS={s6_ess:.1f} ({s6_ess / s6_wall_no_pilot:.2f} ESS/s; w/pilot {s6_ess / s6_wall_with_pilot:.2f} ESS/s)",
        flush=True,
    )

    same_session = {}
    if not args.skip_baselines:
        print(
            f"\n=== Same-Session S1 & S5 Baselines on workers={args.workers} ===",
            flush=True,
        )
        s1_same = run_s1_same_session(args.workers, n=n)
        print(
            f"  S1 (workers={args.workers}): wall={s1_same['total_seconds']:.2f}s, "
            f"DE441_calls={s1_same['total_de441_calls']}, ESS={s1_same['stats']['effective_hits']:.1f} "
            f"({s1_same['ess_per_second']:.3f} ESS/s)",
            flush=True,
        )
        solar_calib = calibrate_solar_proxy_bias(b_sol, args.workers)
        s5_same = run_strategy5_target(
            "gravity_mission",
            b_sol,
            solar_calib,
            pilot_solar["wall_seconds"],
            n,
            args.workers,
            0.10,
            MF_SEEDS["s5_gravity_is"],
            MF_SEEDS["s5_gravity_coin"],
            MF_SEEDS["s5_gravity_strict"],
            run_posthoc=False,
        )
        same_session = {
            "S1_direct_full": s1_same,
            "S5_anchor_recentered_mfis": s5_same,
        }

    s1_ref_3w = mf_ref["gravity_mission_baselines"]["strategy1_direct_full"]
    s5_ref_3w = mf_ref["strategy5_gravity_mission"]

    comparison = {
        "frozen_3worker_reference": {
            "S1_3w_total_seconds": s1_ref_3w["total_seconds"],
            "S1_3w_de441_calls": 207 + 512,
            "S1_3w_ess_per_second": s1_ref_3w["ess_per_second"],
            "S5_3w_total_seconds": s5_ref_3w["timing_breakdown_seconds"][
                "total_end_to_end"
            ],
            "S5_3w_de441_calls": s5_ref_3w["evaluations"]["high_anchor_calls"]
            + s5_ref_3w["evaluations"]["high_selective_calls"],
            "S5_3w_cheap_solar_calls": (
                s5_ref_3w["evaluations"]["cheap_pilot_calls"]
                + s5_ref_3w["evaluations"]["cheap_bias_calib_calls"]
                + s5_ref_3w["evaluations"]["screen_solar_bplane_calls"]
            ),
            "S5_3w_ess_per_second": s5_ref_3w["ess_per_second"],
        },
        comparison_key: None,
    }
    if same_session:
        s1 = same_session["S1_direct_full"]
        s5 = same_session["S5_anchor_recentered_mfis"]
        s5_wall = s5["timing_breakdown_seconds"]["total_end_to_end"]
        s5_calls = (
            s5["evaluations"]["high_anchor_calls"]
            + s5["evaluations"]["high_selective_calls"]
        )
        comparison[comparison_key] = {
            f"S1_{worker_tag}_wall_s": s1["total_seconds"],
            f"S1_{worker_tag}_de441_calls": s1["total_de441_calls"],
            f"S1_{worker_tag}_ess": s1["stats"]["effective_hits"],
            f"S1_{worker_tag}_ess_per_s": s1["ess_per_second"],
            f"S5_{worker_tag}_wall_s": s5_wall,
            f"S5_{worker_tag}_de441_calls": s5_calls,
            f"S5_{worker_tag}_ess": s5["stats"]["horvitz_thompson"]["effective_hits"],
            f"S5_{worker_tag}_ess_per_s": s5["ess_per_second"],
            f"S6_{worker_tag}_wall_surrogate_plus_audit_s": s6_wall_no_pilot,
            f"S6_{worker_tag}_wall_with_solar_pilot_s": s6_wall_with_pilot,
            f"S6_{worker_tag}_de441_calls": s6_res["evaluations"]["total_de441_calls"],
            f"S6_{worker_tag}_ess": s6_ess,
            f"S6_{worker_tag}_ess_per_s_surrogate_plus_audit": s6_res[
                "ess_per_second_surrogate_plus_audit"
            ],
            f"S6_{worker_tag}_ess_per_s_with_solar_pilot": s6_res[
                "ess_per_second_with_solar_pilot"
            ],
            "de441_call_reduction_vs_S1": float(
                s1["total_de441_calls"] / s6_res["evaluations"]["total_de441_calls"]
            ),
            "de441_call_reduction_vs_S5": float(
                s5_calls / s6_res["evaluations"]["total_de441_calls"]
            ),
            "ess_per_s_gain_vs_S1_surrogate_plus_audit": float(
                s6_res["ess_per_second_surrogate_plus_audit"] / s1["ess_per_second"]
            ),
            "ess_per_s_gain_vs_S1_with_solar_pilot": float(
                s6_res["ess_per_second_with_solar_pilot"] / s1["ess_per_second"]
            ),
            "ess_per_s_gain_vs_S5_surrogate_plus_audit": float(
                s6_res["ess_per_second_surrogate_plus_audit"] / s5["ess_per_second"]
            ),
            "ess_per_s_gain_vs_S5_with_solar_pilot": float(
                s6_res["ess_per_second_with_solar_pilot"] / s5["ess_per_second"]
            ),
        }

    out = {
        "experiment": "W2-D4 Hybrid Multivariate Chebyshev-Bernstein Surrogate + Unbiased 1/pi_i Audit (S6_bernstein_audit)",
        "ephemeris": {
            "planets": PLANETS.name,
            "planets_sha256": KERNELS[PLANETS],
            "asteroids": ASTEROIDS.name,
            "asteroids_sha256": KERNELS[ASTEROIDS],
            "window_jd_tdb": list(WINDOW),
        },
        "config": {
            "n": n,
            "workers": args.workers,
            "pi_cert": args.pi_cert,
            "tau_g": args.tau_g,
            "seeds": SEEDS,
        },
        f"cheap_solar_pilot_{worker_tag}": pilot_solar,
        "strategy6_bernstein_audit": s6_res,
        f"same_session_baselines_{worker_tag}": same_session,
        "comparison_summary": comparison,
    }
    return out
