"""Command line for numerical runs and archive verification."""
import argparse
import json
from pathlib import Path

from .assets import fetch, require_assets, valid
from .model_paths import DATA


def verify(archives):
    from numpy.polynomial import polynomial as poly

    from .everhart27_isolation import isolate_polynomial
    from .everhart27_table import table

    roots = [0.031, 0.5201, 0.5202, 0.981]
    isolated = isolate_polynomial(poly.polyfromroots(roots))
    actual = [candidate.fraction for candidate in isolated.candidates]
    if isolated.unresolved or len(actual) != len(roots) or any(
        abs(a - b) > 1e-8 for a, b in zip(actual, roots)
    ):
        raise ValueError("Synthetic close-root isolation failed")
    stages, _, _, _ = table()
    if len(stages) != 14:
        raise ValueError("Unexpected Radau stage count")
    manifests = [DATA / "snapshot-manifest.json"]
    if archives is not None:
        manifests.append(archives / "cpu-archive-manifest.json")
    for path in manifests:
        manifest = json.loads(path.read_bytes())
        for name, record in manifest.items():
            if not valid(path.parent / name, record["sha256"]):
                raise ValueError(f"SHA-256 mismatch for {name}")
        print(f"Verified {len(manifest)} files from {path.name}")
    print("Verified 14-stage table and synthetic close-root isolation")


def run(args):
    require_assets()
    from .everhart27_adaptive import Budget
    from .everhart27_run import run_nominal, save_report
    from .ias15_modes import inputs, run as run_ias15

    if args.method == "ias15":
        initial = inputs(args.body)
        modes = ("global", "prs23")
        settings = [(1e-12, .0001)] if args.body == "Apophis" else [(1e-9, .0005), (1e-10, .0005)]
        origins = (initial[3], 2451545.)
        report = {"body": args.body, "runs": [
            run_ias15(args.body, initial, mode, epsilon, origin, sample, floor)
            for epsilon, floor in settings
            for origin in origins
            for sample in ("dense", "exact")
            for mode in modes
        ]}
    else:
        adaptive = args.method == "adaptive"
        options = {
            "clock_mode": "baseline" if args.method == "baseline" else "local",
            "event_subdivisions": None if args.method == "baseline" else args.subdivisions,
            "compare_event_locators": args.method == "isolation",
            "fixed_after_switch_days": .03125 if args.body == "Apophis" and not adaptive else None,
        }
        if adaptive:
            initial = inputs(args.body)
            encounter = next(row for row in initial[2] if row["body"] == "Earth" and row["cd"].startswith(
                "2029-Apr" if args.body == "Apophis" else "2012-Jan"
            ))
            options["step_control"] = Budget(args.position_metres, args.velocity_mm_s)
            options["step_profile_jd"] = float(encounter["jd"])
        report = run_nominal(args.body, **options)
    save_report(report, args.output)
    print(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", help="Download and check kernels and native ABI headers")
    check = sub.add_parser("verify", help="Check small inputs and polynomial methods offline")
    check.add_argument("--archives", type=Path, help="Also verify CPU archives in this directory")
    prop = sub.add_parser("run", help="Integrate from the frozen SBDB covariance epoch")
    prop.add_argument("body", choices=("Apophis", "Eros"))
    prop.add_argument("--method", choices=("baseline", "scan", "isolation", "adaptive", "ias15"),
                      default="isolation")
    prop.add_argument("--subdivisions", type=int, default=8)
    prop.add_argument("--position-metres", type=float, default=2e-7)
    prop.add_argument("--velocity-mm-s", type=float, default=5e-8)
    prop.add_argument("--output", type=Path, required=True)
    post = sub.add_parser("postflyby", help="Compare Apophis post-flyby step policies")
    post.add_argument("--output", type=Path, required=True)
    clocks = sub.add_parser("clocks", help="Compare clock arithmetic and step refinement")
    clocks.add_argument("--output", type=Path, required=True)
    clocks.add_argument("--jobs", type=int, default=1)
    trace = sub.add_parser("apophis-clock-trace", help="Reintegrate the IAS15 clock-floor experiment")
    trace.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "fetch":
            fetch()
        elif args.command == "verify":
            verify(args.archives)
        elif args.command == "postflyby":
            require_assets()
            from .everhart27_postflyby import benchmark
            benchmark(args.output)
        elif args.command == "clocks":
            require_assets()
            from .everhart27_clock_benchmark import benchmark
            benchmark(args.output, args.jobs)
        elif args.command == "apophis-clock-trace":
            require_assets()
            from .apophis_clock_trace import run as run_clock_trace
            run_clock_trace(args.output)
        else:
            run(args)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"orbit-lab: {error}\n")


if __name__ == "__main__":
    main()
