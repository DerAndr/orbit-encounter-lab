"""Check the archived measurements against raw distances and timing repetitions."""
import argparse
import hashlib
import json
from math import floor, isclose, isfinite, sqrt
from pathlib import Path
from statistics import median, stdev


ROOT = Path(__file__).resolve().parent


def require(condition, label):
    if not condition:
        raise ValueError(f"Archive check failed: {label}")


def check_number(stored, computed, label):
    require(isclose(stored, computed, rel_tol=1e-12, abs_tol=1e-18), label)


def verify_run(run, source, radius, repeats, weights):
    n = len(weights)
    flags = {}
    contributions = {}
    for backend in ("cpu", "gpu"):
        samples = run["samples"][backend]
        target, earlier = samples["target_km"], samples["earlier_km"]
        require(len(target) == n and len(earlier) == n, f"{backend} sample lengths")
        require(all(isfinite(d) and d >= 0 for distances in (target, earlier) for d in distances),
                f"{backend} finite distances")
        flags[backend] = [d < radius <= d0 for d, d0 in zip(target, earlier)]
        contributions[backend] = [w * flag for w, flag in zip(weights, flags[backend])]
        require(sum(flags[backend]) == run["impact_counts"][backend], f"{backend} hit count")
        check_number(run["prior_minimum_km"][backend], min(earlier), f"{backend} prior minimum")
        check_number(run["estimate"][backend], sum(contributions[backend]) / n, f"{backend} estimate")
        check_number(run["standard_error"][backend], stdev(contributions[backend]) / sqrt(n), f"{backend} SE")

    expected = source["archived_flags"][str(run["scale"])]
    require(len(expected) == n and sum(expected) == run["archived_gpu_impact_count"], "input archive flag count")
    require(sum(a != b for a, b in zip(flags["gpu"], expected)) == run["gpu_archive_class_changes"],
            "changes relative to input archive")
    paired = [g - c for c, g in zip(contributions["cpu"], contributions["gpu"])]
    check_number(run["gpu_minus_cpu_estimate"], sum(paired) / n, "paired estimate")
    check_number(run["gpu_minus_cpu_paired_standard_error"], stdev(paired) / sqrt(n), "paired SE")
    gpu = run["samples"]["gpu"]["target_km"]
    cpu = run["samples"]["cpu"]["target_km"]
    differences = [abs(c - g) for c, g in zip(cpu, gpu)]
    compare = run["absolute_target_distance_error_between_devices_km"]
    check_number(compare["median"], median(differences), "median distance difference")
    check_number(compare["max"], max(differences), "maximum distance difference")
    ordered = sorted(differences)
    rank = (n - 1) * 0.95
    lo = floor(rank)
    p95 = ordered[lo] + (ordered[lo + 1] - ordered[lo]) * (rank - lo)
    check_number(compare["p95"], p95, "95th percentile distance difference")
    mismatches = [{"clone": i, "cpu_km": cpu[i], "gpu_km": gpu[i]}
                  for i, (c, g) in enumerate(zip(flags["cpu"], flags["gpu"])) if c != g]
    require(mismatches == run["class_changes"], "CPU/GPU class changes")
    for name in ("target", "earlier"):
        timing = run["timing"][name]
        c, g = timing["cpu_seconds"], timing["gpu_seconds"]
        require(len(c) == len(g) == repeats >= 2, f"{name} repetition counts")
        require(all(isfinite(t) and t > 0 for t in [*c, *g, timing["gpu_grid_upload_seconds"]]),
                f"{name} positive wall times")
        check_number(timing["warm_cpu_over_gpu"], median(c[1:]) / median(g[1:]), f"{name} warm ratio")
    return flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", type=Path, nargs="?",
                        default=ROOT.parent / "docs" / "data" / "gpu-benchmark.json")
    args = parser.parse_args()
    evidence = json.loads(args.measurement.read_bytes())
    inputs = (ROOT / "apophis2009-clones.json").read_bytes()
    source = json.loads(inputs)
    weights = source["weights"]
    require(evidence["schema_version"] == 1, "schema version")
    require(hashlib.sha256(inputs).hexdigest() == evidence["input_sha256"], "input SHA-256")
    require(len(source["z"]) == len(weights) == evidence["n"] >= 2, "clone count")
    require(all(isfinite(w) and 0 <= w <= 10 for w in weights), "importance weights")
    radius = evidence["event_radius_km"]
    require(radius == 6378.1363, "event radius")
    for run in evidence["runs"]:
        flags = verify_run(run, source, radius, evidence["repeats"], weights)
        changed = sum(c != g for c, g in zip(flags["cpu"], flags["gpu"]))
        target = run["timing"]["target"]["warm_cpu_over_gpu"]
        print(f"scale={run['scale']}: CPU {sum(flags['cpu'])}, GPU {sum(flags['gpu'])}, "
              f"changed {changed}, warm target ratio {target:.2f}x")


if __name__ == "__main__":
    main()
