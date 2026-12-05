"""Paired directional impact transitions across two grids on the archived 2009 Apophis sample.

Uses only the Python standard library. Pairs per-clone classifications between two archived
time-grid scales (0.50 -> 0.25) and reports counts, weighted directional transition masses,
net probability shift, total turnover mass, bounded-weight zero-count upper bounds, and
conditional transition fractions with explicit separate denominators.
"""
import argparse
import hashlib
import json
from math import expm1, isclose, isfinite, log, sqrt
from pathlib import Path
from statistics import stdev

ROOT = Path(__file__).resolve().parent
DEFAULT_BENCHMARK = ROOT.parent / "docs" / "data" / "gpu-benchmark.json"
DEFAULT_CLONES = ROOT / "apophis2009-clones.json"
MAX_WEIGHT = 10.0


def require(condition, message):
    if not condition:
        raise ValueError(f"Paired transition check failed: {message}")


def bounded_zero_upper95(n, max_weight=MAX_WEIGHT, alpha=0.05):
    """Conservative one-sided (1-alpha) upper bound for a nonnegative weight bounded by max_weight."""
    require(n >= 1 and max_weight > 0 and 0 < alpha < 1, "invalid zero-bound parameters")
    p_draw_upper = -expm1(log(alpha) / n)
    return min(1.0, max_weight * p_draw_upper)


def indicator_flags(samples, radius_km):
    target = samples["target_km"]
    earlier = samples["earlier_km"]
    require(len(target) == len(earlier) and len(target) >= 2, "mismatched distance arrays")
    require(
        all(isfinite(d) and d >= 0.0 for seq in (target, earlier) for d in seq),
        "nonfinite or negative distances",
    )
    return [d < radius_km <= d0 for d, d0 in zip(target, earlier)]


def mean_and_se(values):
    n = len(values)
    mean_val = sum(values) / n
    se_val = stdev(values) / sqrt(n)
    return mean_val, se_val


def event_summary(contributions, max_weight=MAX_WEIGHT):
    n = len(contributions)
    count = sum(1 for x in contributions if x > 0.0)
    mean_val, se_val = mean_and_se(contributions)
    out = {
        "count": count,
        "mass": mean_val,
        "standard_error": se_val if count > 0 else None,
    }
    if count == 0:
        out["one_sided_upper_95"] = bounded_zero_upper95(n, max_weight=max_weight)
    return out


def conditional_fraction(numerator_contrib, denominator_contrib, denom_label, boundary):
    n = len(numerator_contrib)
    denom_mass = sum(denominator_contrib) / n
    if denom_mass <= 0.0:
        return {
            "denominator_label": denom_label,
            "denominator_mass": 0.0,
            "fraction": None,
            "standard_error": None,
            "boundary_estimate": True,
        }
    num_mass = sum(numerator_contrib) / n
    ratio = num_mass / denom_mass
    linearized = [u - ratio * v for u, v in zip(numerator_contrib, denominator_contrib)]
    se = (stdev(linearized) / (denom_mass * sqrt(n))) if not boundary else None
    return {
        "denominator_label": denom_label,
        "denominator_mass": denom_mass,
        "fraction": ratio,
        "standard_error": se,
        "boundary_estimate": bool(boundary),
    }


def compute_paired_transitions(
    before_flags,
    after_flags,
    weights,
    *,
    max_weight=MAX_WEIGHT,
    before_label="scale_0.50",
    after_label="scale_0.25",
):
    n = len(weights)
    require(
        len(before_flags) == len(after_flags) == n and n >= 2,
        "flag and weight lengths must match and exceed 1",
    )
    require(
        all(isfinite(w) and 0.0 < w <= max_weight + 1e-12 for w in weights),
        "weights must be positive, finite, and within max_weight",
    )

    miss_to_hit_rows = [i for i, (b0, b1) in enumerate(zip(before_flags, after_flags)) if (not b0) and b1]
    hit_to_miss_rows = [i for i, (b0, b1) in enumerate(zip(before_flags, after_flags)) if b0 and (not b1)]
    shared_hit_rows = [i for i, (b0, b1) in enumerate(zip(before_flags, after_flags)) if b0 and b1]
    shared_miss_count = sum(1 for b0, b1 in zip(before_flags, after_flags) if (not b0) and (not b1))

    before_contrib = [w if b0 else 0.0 for w, b0 in zip(weights, before_flags)]
    after_contrib = [w if b1 else 0.0 for w, b1 in zip(weights, after_flags)]
    gain_contrib = [w if ((not b0) and b1) else 0.0 for w, b0, b1 in zip(weights, before_flags, after_flags)]
    loss_contrib = [w if (b0 and (not b1)) else 0.0 for w, b0, b1 in zip(weights, before_flags, after_flags)]
    shared_contrib = [w if (b0 and b1) else 0.0 for w, b0, b1 in zip(weights, before_flags, after_flags)]
    before_miss_contrib = [1.0 - (w if b0 else 0.0) for w, b0 in zip(weights, before_flags)]

    turnover_contrib = [g + l for g, l in zip(gain_contrib, loss_contrib)]
    net_diff_contrib = [g - l for g, l in zip(gain_contrib, loss_contrib)]

    gain_summary = event_summary(gain_contrib, max_weight=max_weight)
    gain_summary["changed_rows"] = [
        {"row": i, "weight": weights[i], "mass_contribution": weights[i] / n}
        for i in miss_to_hit_rows
    ]
    loss_summary = event_summary(loss_contrib, max_weight=max_weight)
    loss_summary["changed_rows"] = [
        {"row": i, "weight": weights[i], "mass_contribution": weights[i] / n}
        for i in hit_to_miss_rows
    ]

    turnover = event_summary(turnover_contrib, max_weight=max_weight)
    net_mean, net_se = mean_and_se(net_diff_contrib)
    net_summary = {
        "delta_mass": net_mean,
        "paired_standard_error": net_se if turnover["count"] > 0 else None,
    }
    if turnover["count"] == 0:
        ub = turnover["one_sided_upper_95"]
        net_summary["bounded_interval_95"] = [-ub, ub]

    no_gain = len(miss_to_hit_rows) == 0
    no_loss = len(hit_to_miss_rows) == 0
    no_shared = len(shared_hit_rows) == 0

    return {
        "n": n,
        "max_weight": max_weight,
        "before_label": before_label,
        "after_label": after_label,
        "before_hits": event_summary(before_contrib, max_weight=max_weight),
        "after_hits": event_summary(after_contrib, max_weight=max_weight),
        "shared_hits": event_summary(shared_contrib, max_weight=max_weight),
        "shared_misses_count": shared_miss_count,
        "miss_to_hit": gain_summary,
        "hit_to_miss": loss_summary,
        "turnover": turnover,
        "net_change": net_summary,
        "conditional_fractions": {
            "hit_to_miss_among_before_hits": conditional_fraction(
                loss_contrib,
                before_contrib,
                f"{before_label} impact probability mass",
                boundary=(no_loss or no_shared),
            ),
            "miss_to_hit_among_before_flybys": conditional_fraction(
                gain_contrib,
                before_miss_contrib,
                f"1 - ({before_label} impact probability mass)",
                boundary=no_gain,
            ),
            "miss_to_hit_among_after_hits": conditional_fraction(
                gain_contrib,
                after_contrib,
                f"{after_label} impact probability mass",
                boundary=(no_gain or no_shared),
            ),
        },
    }


def load_archived_report(
    benchmark_path=DEFAULT_BENCHMARK,
    clones_path=DEFAULT_CLONES,
    *,
    backend="cpu",
    scale_before=0.5,
    scale_after=0.25,
    verify_fixture=True,
):
    raw_bench = benchmark_path.read_bytes()
    raw_clones = clones_path.read_bytes()
    bench = json.loads(raw_bench)
    clones = json.loads(raw_clones)

    clones_sha = hashlib.sha256(raw_clones).hexdigest()
    require(clones_sha == bench["input_sha256"], "clone input SHA-256 mismatch")
    weights = clones["weights"]
    require(len(weights) == bench["n"] == 1536, "unexpected archived clone count")
    radius_km = bench["event_radius_km"]
    require(radius_km == 6378.1363, "unexpected event radius")

    runs_by_scale = {float(r["scale"]): r for r in bench["runs"]}
    require(scale_before in runs_by_scale and scale_after in runs_by_scale, "requested grid scales missing")

    run_before = runs_by_scale[scale_before]
    run_after = runs_by_scale[scale_after]
    flags_before = indicator_flags(run_before["samples"][backend], radius_km)
    flags_after = indicator_flags(run_after["samples"][backend], radius_km)

    report = compute_paired_transitions(
        flags_before,
        flags_after,
        weights,
        max_weight=MAX_WEIGHT,
        before_label=f"{backend}_scale_{scale_before:.2f}",
        after_label=f"{backend}_scale_{scale_after:.2f}",
    )
    report["provenance"] = {
        "benchmark_sha256": hashlib.sha256(raw_bench).hexdigest(),
        "input_sha256": clones_sha,
        "backend": backend,
        "event_radius_km": radius_km,
        "scale_before": scale_before,
        "scale_after": scale_after,
        "ground_truth_note": (
            "Labels compare fixed-grid DOP853 discretizations under the same historical "
            "force model; they do not provide an independent physical ground truth."
        ),
    }

    # Algebraic identity checks.
    a = report["miss_to_hit"]["mass"]
    b = report["hit_to_miss"]["mass"]
    p0 = report["before_hits"]["mass"]
    p1 = report["after_hits"]["mass"]
    require(isclose(p1 - p0, a - b, rel_tol=1e-12, abs_tol=1e-18), "net change identity p1 - p0 == a - b")
    require(
        isclose(report["turnover"]["mass"], a + b, rel_tol=1e-12, abs_tol=1e-18),
        "turnover identity F == a + b",
    )

    if verify_fixture and scale_before == 0.5 and scale_after == 0.25:
        require(report["before_hits"]["count"] == 598, "expected 598 hits at scale 0.50")
        require(report["after_hits"]["count"] == 597, "expected 597 hits at scale 0.25")
        require(report["miss_to_hit"]["count"] == 0, "expected 0 miss->hit transitions")
        require(report["hit_to_miss"]["count"] == 1, "expected 1 hit->miss transition")
        changed = report["hit_to_miss"]["changed_rows"][0]
        require(changed["row"] == 485, "expected zero-based row 485 to change")
        require(
            isclose(changed["weight"], 0.00000706837460744, rel_tol=1e-11, abs_tol=1e-18),
            "unexpected importance weight at row 485",
        )
        require(
            isclose(report["hit_to_miss"]["mass"], 4.601806385052e-9, rel_tol=1e-9, abs_tol=1e-18),
            "unexpected lost probability mass",
        )

    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--clones", type=Path, default=DEFAULT_CLONES)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--no-fixture-check", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = load_archived_report(
        args.benchmark,
        args.clones,
        backend=args.backend,
        verify_fixture=not args.no_fixture_check,
    )
    m2h = report["miss_to_hit"]
    h2m = report["hit_to_miss"]
    net = report["net_change"]
    print(
        f"{report['before_label']} -> {report['after_label']}: "
        f"hits {report['before_hits']['count']} -> {report['after_hits']['count']} | "
        f"miss->hit count={m2h['count']}, mass={m2h['mass']:.12e} "
        f"(95% upper={m2h.get('one_sided_upper_95', 0.0):.6e}) | "
        f"hit->miss count={h2m['count']}, rows={[r['row'] for r in h2m['changed_rows']]}, "
        f"mass={h2m['mass']:.12e} +/- {h2m['standard_error']:.6e} | "
        f"net delta={net['delta_mass']:.12e} +/- {net['paired_standard_error']:.6e}"
    )
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
