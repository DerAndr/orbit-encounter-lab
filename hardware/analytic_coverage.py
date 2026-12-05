"""Known-answer two-interval rare-event benchmark: MC vs. IS interval coverage and branch discovery.

Evaluates the standard normal event |z| in [3.80, 3.95] (two symmetric branches, each with mass
Phi(-3.80) - Phi(-3.95), total ~ 6.6544895e-5) across independent repeats:
1. Direct Monte Carlo (exact Clopper-Pearson binomial intervals, one-sided upper bound on 0 hits).
2. Frozen known-center defensive importance sampling (10% N(0,1) + 45% N(-3.875, 0.1^2)
   + 45% N(+3.875, 0.1^2)), checking bias, RMSE, weight diagnostics, and empirical 95% CI coverage.
3. Controlled 0.01 coordinate-rounding perturbation paired on identical draws.
4. Hidden-branch stress tests:
   - Single-branch IS (deliberately omits -3.875) to quantify missed-branch undercoverage.
   - Blind branch-discovery pilot followed by frozen fresh-draw IS evaluation.
"""
import argparse
import json
from math import erfc, exp, expm1, lgamma, log, sqrt
from pathlib import Path
from time import perf_counter

import numpy as np

LOWER = 3.80
UPPER = 3.95
CENTER = 0.5 * (LOWER + UPPER)  # 3.875
PROPOSAL_SD = 0.1
PRIOR_FRAC = 0.10


def normal_cdf(x):
    return 0.5 * erfc(-float(x) / sqrt(2.0))


def analytic_masses(lower=LOWER, upper=UPPER):
    branch = normal_cdf(-lower) - normal_cdf(-upper)
    total = 2.0 * branch
    # numpy.round(x, 2) maps [3.795, 3.955] to [3.80, 3.95] (3.795 rounds to even 3.80,
    # 3.955 rounds to even 3.96 so strict upper cutoff at 3.955 has measure zero under N(0,1)).
    rounded_branch = normal_cdf(-(lower - 0.005)) - normal_cdf(-(upper + 0.005))
    rounded_total = 2.0 * rounded_branch
    each_edge_gain = (normal_cdf(-(lower - 0.005)) - normal_cdf(-lower)) + (
        normal_cdf(-upper) - normal_cdf(-(upper + 0.005))
    )
    return {
        "lower": lower,
        "upper": upper,
        "branch_exact": branch,
        "total_exact": total,
        "rounded_0p01_branch_exact": rounded_branch,
        "rounded_0p01_total_exact": rounded_total,
        "rounding_miss_to_hit_exact": 2.0 * each_edge_gain,
        "rounding_hit_to_miss_exact": 0.0,
        "rounding_net_delta_exact": rounded_total - total,
    }


def _betacf(a, b, x):
    """Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def betainc_reg(a, b, x):
    """Regularized incomplete beta function I_x(a, b) in pure Python."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = lgamma(a) + lgamma(b) - lgamma(a + b)
    front = exp(a * log(x) + b * log(1.0 - x) - lbeta)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def beta_ppf(q, a, b):
    """Inverse regularized incomplete beta by bisection to machine precision."""
    lo, hi = 0.0, 1.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if betainc_reg(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def student_t_crit_two_sided(df, alpha=0.05):
    """Two-sided (1 - alpha) critical value of Student's t via I_x(df/2, 1/2) = alpha."""
    x = beta_ppf(alpha, 0.5 * df, 0.5)
    return sqrt(df * (1.0 - x) / x)


def clopper_pearson_interval(k, n, alpha=0.05):
    """Exact binomial interval; returns [0, upper_one_sided_95] when k == 0."""
    if k == 0:
        return 0.0, float(-expm1(log(alpha) / n))
    if k == n:
        return float(alpha ** (1.0 / n)), 1.0
    lo = float(beta_ppf(alpha / 2.0, float(k), float(n - k + 1)))
    hi = float(beta_ppf(1.0 - alpha / 2.0, float(k + 1), float(n - k)))
    return lo, hi


def coverage_summary(covered_flags, alpha=0.05):
    r = len(covered_flags)
    k = int(sum(covered_flags))
    rate = k / r
    se = sqrt(rate * (1.0 - rate) / r)
    lo, hi = clopper_pearson_interval(k, r, alpha=alpha)
    return {
        "covered_repeats": k,
        "total_repeats": r,
        "empirical_coverage": rate,
        "coverage_se": se,
        "clopper_pearson_95": [lo, hi],
    }


def sample_mixture(rng, n, centers, sd=PROPOSAL_SD, prior_frac=PRIOR_FRAC):
    """Draw n samples from q(z) = prior_frac * N(0,1) + (1 - prior_frac)/m * sum_j N(c_j, sd^2)."""
    z_base = rng.normal(size=n)
    if not centers:
        return z_base, np.ones(n, dtype=float)
    centers_arr = np.asarray(centers, dtype=float)
    m = len(centers_arr)
    u = rng.uniform(size=n)
    is_prior = u < prior_frac
    comp_idx = rng.integers(0, m, size=n)
    z = np.where(is_prior, z_base, centers_arr[comp_idx] + sd * z_base)

    # Exact likelihood ratio p(z) / q(z) using the full mixture density in the denominator.
    diff = (z[:, None] - centers_arr[None, :]) / sd
    ratios = np.exp(0.5 * (z[:, None] ** 2 - diff**2)) / sd
    comp_weight = (1.0 - prior_frac) / m
    denom = prior_frac + comp_weight * np.sum(ratios, axis=1)
    weights = 1.0 / denom
    return z, weights


def evaluate_repeat(z, weights, exact_total, exact_branch, method, max_weight, alpha=0.05):
    n = len(z)
    neg_hit = (z <= -LOWER) & (z >= -UPPER)
    pos_hit = (z >= LOWER) & (z <= UPPER)
    fine_hit = neg_hit | pos_hit

    z_round = np.round(z, 2)
    coarse_hit = (np.abs(z_round) >= LOWER) & (np.abs(z_round) <= UPPER)

    contrib = weights * fine_hit
    neg_contrib = weights * neg_hit
    pos_contrib = weights * pos_hit
    coarse_contrib = weights * coarse_hit

    miss_to_hit = weights * ((~fine_hit) & coarse_hit)
    hit_to_miss = weights * (fine_hit & (~coarse_hit))

    est = float(np.mean(contrib))
    se = float(np.std(contrib, ddof=1) / sqrt(n))
    total_hits = int(np.sum(fine_hit))

    t_crit = student_t_crit_two_sided(n - 1, alpha=alpha)
    if method == "MC":
        ci_lo, ci_hi = clopper_pearson_interval(total_hits, n, alpha=alpha)
    else:
        if total_hits > 0:
            ci_lo = max(0.0, est - t_crit * se)
            ci_hi = min(1.0, est + t_crit * se)
        else:
            ci_lo = 0.0
            ci_hi = float(min(1.0, max_weight * (-expm1(log(alpha) / n))))

    # Also compute Student-t raw interval without zero-hit fallback to expose naive undercoverage.
    naive_lo = max(0.0, est - t_crit * se)
    naive_hi = min(1.0, est + t_crit * se)

    sum_c = float(np.sum(contrib))
    sum_c2 = float(np.sum(contrib**2))
    eff_hits = (sum_c**2 / sum_c2) if sum_c2 > 0.0 else 0.0
    max_share = float(np.max(contrib) / sum_c) if sum_c > 0.0 else 0.0
    ess_all = float((np.sum(weights) ** 2) / np.sum(weights**2))

    return {
        "estimate": est,
        "se": se,
        "neg_estimate": float(np.mean(neg_contrib)),
        "pos_estimate": float(np.mean(pos_contrib)),
        "neg_hits": int(np.sum(neg_hit)),
        "pos_hits": int(np.sum(pos_hit)),
        "total_hits": total_hits,
        "ci_95": [ci_lo, ci_hi],
        "covered": bool(ci_lo <= exact_total <= ci_hi),
        "naive_normal_covered": bool(naive_lo <= exact_total <= naive_hi),
        "coarse_estimate": float(np.mean(coarse_contrib)),
        "rounding_miss_to_hit": float(np.mean(miss_to_hit)),
        "rounding_hit_to_miss": float(np.mean(hit_to_miss)),
        "rounding_net_delta": float(np.mean(coarse_contrib - contrib)),
        "effective_hits": eff_hits,
        "max_hit_weight_share": max_share,
        "max_weight_observed": float(np.max(weights)),
        "mean_weight": float(np.mean(weights)),
        "proposal_ess": ess_all,
    }


def blind_discover_centers(rng, pilot_grid_n=257, span=6.0, refine_bisections=8):
    """Discover hit intervals on [-span, span] without knowing [-3.95, -3.80] or [3.80, 3.95]."""
    grid = np.linspace(-span, span, pilot_grid_n)
    # Add small random jitter inside interior cells so discovery is stochastic across repeats.
    dx = grid[1] - grid[0]
    probes = grid + np.r_[0.0, rng.uniform(-0.35 * dx, 0.35 * dx, size=pilot_grid_n - 2), 0.0]
    probes.sort()

    def is_hit(x):
        ax = abs(x)
        return (ax >= LOWER) & (ax <= UPPER)

    flags = is_hit(probes)
    evals = len(probes)

    # Group contiguous hit segments and refine edges by bisection.
    centers = []
    i = 0
    while i < len(probes):
        if not flags[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(probes) and flags[j + 1]:
            j += 1
        left_in, right_in = float(probes[i]), float(probes[j])
        left_out = float(probes[i - 1]) if i > 0 else left_in - dx
        right_out = float(probes[j + 1]) if j + 1 < len(probes) else right_in + dx
        lo, hi = left_out, left_in
        for _ in range(refine_bisections):
            mid = 0.5 * (lo + hi)
            evals += 1
            if is_hit(mid):
                hi = mid
            else:
                lo = mid
        edge_l = 0.5 * (lo + hi)

        lo, hi = right_in, right_out
        for _ in range(refine_bisections):
            mid = 0.5 * (lo + hi)
            evals += 1
            if is_hit(mid):
                lo = mid
            else:
                hi = mid
        edge_r = 0.5 * (lo + hi)
        centers.append(0.5 * (edge_l + edge_r))
        i = j + 1

    return centers, evals


def summarize_series(rows, exact_info, elapsed_s, pilot_evals_per_repeat=0):
    ests = np.array([r["estimate"] for r in rows], dtype=float)
    neg_ests = np.array([r["neg_estimate"] for r in rows], dtype=float)
    pos_ests = np.array([r["pos_estimate"] for r in rows], dtype=float)
    coarse_ests = np.array([r["coarse_estimate"] for r in rows], dtype=float)
    deltas = np.array([r["rounding_net_delta"] for r in rows], dtype=float)
    m2h = np.array([r["rounding_miss_to_hit"] for r in rows], dtype=float)
    h2m = np.array([r["rounding_hit_to_miss"] for r in rows], dtype=float)

    exact = exact_info["total_exact"]
    repeats = len(rows)
    bias = float(np.mean(ests) - exact)
    rmse = float(np.sqrt(np.mean((ests - exact) ** 2)))
    zero_hit_repeats = sum(1 for r in rows if r["total_hits"] == 0)

    return {
        "repeats": repeats,
        "total_elapsed_seconds": elapsed_s,
        "mean_seconds_per_repeat": elapsed_s / repeats,
        "pilot_evaluations_per_repeat": pilot_evals_per_repeat,
        "mean_estimate": float(np.mean(ests)),
        "se_of_mean_across_repeats": float(np.std(ests, ddof=1) / sqrt(repeats)),
        "empirical_sd_single_repeat": float(np.std(ests, ddof=1)),
        "mean_reported_se": float(np.mean([r["se"] for r in rows])),
        "bias": bias,
        "rmse": rmse,
        "relative_rmse": rmse / exact,
        "neg_branch_mean": float(np.mean(neg_ests)),
        "pos_branch_mean": float(np.mean(pos_ests)),
        "total_branch_hits": [
            int(sum(r["neg_hits"] for r in rows)),
            int(sum(r["pos_hits"] for r in rows)),
        ],
        "zero_hit_repeats": zero_hit_repeats,
        "coverage_95": coverage_summary([r["covered"] for r in rows]),
        "naive_normal_coverage_95": coverage_summary([r["naive_normal_covered"] for r in rows]),
        "weight_diagnostics": {
            "mean_weight": float(np.mean([r["mean_weight"] for r in rows])),
            "max_weight_observed": float(np.max([r["max_weight_observed"] for r in rows])),
            "mean_effective_hits": float(np.mean([r["effective_hits"] for r in rows])),
            "mean_max_hit_weight_share": float(np.mean([r["max_hit_weight_share"] for r in rows])),
            "mean_proposal_ess": float(np.mean([r["proposal_ess"] for r in rows])),
        },
        "rounding_0p01_perturbation": {
            "coarse_mean_estimate": float(np.mean(coarse_ests)),
            "miss_to_hit_mean": float(np.mean(m2h)),
            "hit_to_miss_mean": float(np.mean(h2m)),
            "paired_net_delta_mean": float(np.mean(deltas)),
            "paired_net_delta_se": float(np.std(deltas, ddof=1) / sqrt(repeats)),
            "exact_net_delta": exact_info["rounding_net_delta_exact"],
        },
        "per_repeat": rows,
    }


def run_benchmark(n=32768, repeats=64, seed=20360413, include_per_repeat=False):
    exact_info = analytic_masses()
    exact_total = exact_info["total_exact"]
    exact_branch = exact_info["branch_exact"]
    max_w = 1.0 / PRIOR_FRAC

    methods = {}

    # 1. Direct Monte Carlo.
    rng_mc = np.random.default_rng(seed)
    t0 = perf_counter()
    mc_rows = []
    for _ in range(repeats):
        z, w = sample_mixture(rng_mc, n, centers=())
        mc_rows.append(evaluate_repeat(z, w, exact_total, exact_branch, "MC", max_weight=1.0))
    methods["direct_mc"] = summarize_series(mc_rows, exact_info, perf_counter() - t0)

    # 2. Frozen known-center defensive IS (both branches known: -3.875, +3.875).
    rng_is = np.random.default_rng(seed + 1)
    t0 = perf_counter()
    is_rows = []
    for _ in range(repeats):
        z, w = sample_mixture(rng_is, n, centers=(-CENTER, CENTER))
        is_rows.append(evaluate_repeat(z, w, exact_total, exact_branch, "IS", max_weight=max_w))
    methods["known_two_branch_is"] = summarize_series(is_rows, exact_info, perf_counter() - t0)

    # 3. Deliberately omitted branch IS (proposal only targets +3.875; -3.875 is undiscovered).
    rng_one = np.random.default_rng(seed + 2)
    t0 = perf_counter()
    one_rows = []
    for _ in range(repeats):
        z, w = sample_mixture(rng_one, n, centers=(CENTER,))
        one_rows.append(evaluate_repeat(z, w, exact_total, exact_branch, "IS", max_weight=max_w))
    methods["omitted_negative_branch_is"] = summarize_series(one_rows, exact_info, perf_counter() - t0)

    # 4. Blind branch-discovery trial: centers hidden, discovered by coarse scan + bisection,
    # then frozen before drawing fresh IS evaluation samples.
    rng_blind = np.random.default_rng(seed + 3)
    t0 = perf_counter()
    blind_rows = []
    discovered_counts = []
    pilot_evals = []
    for _ in range(repeats):
        centers_found, eval_count = blind_discover_centers(rng_blind, pilot_grid_n=129, span=6.0)
        discovered_counts.append(len(centers_found))
        pilot_evals.append(eval_count)
        z, w = sample_mixture(rng_blind, n, centers=centers_found)
        blind_rows.append(
            evaluate_repeat(
                z,
                w,
                exact_total,
                exact_branch,
                "IS" if centers_found else "MC",
                max_weight=max_w if centers_found else 1.0,
            )
        )
    blind_summary = summarize_series(
        blind_rows,
        exact_info,
        perf_counter() - t0,
        pilot_evals_per_repeat=float(np.mean(pilot_evals)),
    )
    blind_summary["discovery_diagnostics"] = {
        "both_branches_found_repeats": int(sum(1 for c in discovered_counts if c == 2)),
        "mean_branches_found": float(np.mean(discovered_counts)),
        "min_branches_found": int(min(discovered_counts)),
    }
    methods["blind_discovery_then_is"] = blind_summary

    if not include_per_repeat:
        for m in methods.values():
            del m["per_repeat"]

    return {
        "n_per_repeat": n,
        "repeats": repeats,
        "base_seed": seed,
        "proposal_spec": {
            "defensive_prior_fraction": PRIOR_FRAC,
            "known_centers": [-CENTER, CENTER],
            "component_sd": PROPOSAL_SD,
            "max_importance_weight": max_w,
        },
        "analytic": exact_info,
        "methods": methods,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=32768)
    parser.add_argument("--repeats", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20360413)
    parser.add_argument("--include-repeats", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    result = run_benchmark(
        n=args.n,
        repeats=args.repeats,
        seed=args.seed,
        include_per_repeat=args.include_repeats,
    )
    exact = result["analytic"]["total_exact"]
    print(f"Analytic two-interval probability: {exact:.12f} (per branch: {result['analytic']['branch_exact']:.12f})")
    for name, s in result["methods"].items():
        cov = s["coverage_95"]
        naive = s["naive_normal_coverage_95"]
        print(
            f"  {name:<28} mean={s['mean_estimate']:.9f} RMSE={s['rmse']:.3e} "
            f"cov95={cov['covered_repeats']}/{cov['total_repeats']} ({cov['empirical_coverage']*100:.1f}%) "
            f"naive_cov={naive['covered_repeats']}/{naive['total_repeats']} "
            f"eff_hits={s['weight_diagnostics']['mean_effective_hits']:.1f} "
            f"time={s['total_elapsed_seconds']:.3f}s"
        )
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
