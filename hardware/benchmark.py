"""Replay the same historical orbit clones on CPU/OpenMP and an NVIDIA GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
from time import perf_counter

import numpy as np
import scipy

from propagate import AU, RE, BASE, Ephemeris, Runner, jd


def run_paired(eph, case, z, weights, archived, scale, repeats):
    start = perf_counter()
    encounter = Runner(eph, scale, **case)
    earlier = Runner(eph, scale, **case)
    earlier.nstep = int(np.searchsorted(earlier.times, jd(2036, 4, 14) - 100))
    if earlier.times[earlier.nstep] != jd(2036, 4, 14) - 100:
        raise RuntimeError("The fixed mesh must include the earlier screening cutoff.")
    earlier.window[:earlier.nstep] = 0
    earlier.window[earlier.nstep - 1] = 1
    preparation = perf_counter() - start

    times = {}
    distances = {}
    for runner, name in [(encounter, "target"), (earlier, "earlier")]:
        stage = {"cpu_seconds": [], "gpu_seconds": []}
        for idx in range(repeats):
            # Alternate execution order to avoid giving either device a fixed slot.
            for backend in (("cpu", "gpu") if idx % 2 == 0 else ("gpu", "cpu")):
                if backend == "gpu" and idx == 0:
                    start = perf_counter()
                    runner.activate()
                    stage["gpu_grid_upload_seconds"] = perf_counter() - start
                start = perf_counter()
                tracks = runner.run(z, backend=backend)
                stage[f"{backend}_seconds"].append(perf_counter() - start)
                squared = tracks[:, 11] if name == "target" else np.minimum(tracks[:, 6], tracks[:, 11])
                distance = AU * np.sqrt(squared)
                if (name, backend) in distances and not np.array_equal(distance, distances[name, backend]):
                    raise ArithmeticError(f"Non-repeatable distance on {backend} in {name}")
                distances[name, backend] = distance
        stage["steps"] = runner.nstep
        stage["warm_cpu_over_gpu"] = statistics.median(stage["cpu_seconds"][1:]) / statistics.median(
            stage["gpu_seconds"][1:])
        times[name] = stage

    flags = {b: (distances["target", b] < RE) & (distances["earlier", b] >= RE)
             for b in ("cpu", "gpu")}
    contributions = {b: weights * flags[b] for b in flags}
    difference = contributions["gpu"] - contributions["cpu"]
    delta = abs(distances["target", "gpu"] - distances["target", "cpu"])
    mismatches = np.flatnonzero(flags["gpu"] != flags["cpu"])
    return {
        "scale": scale,
        "preparation_seconds": preparation,
        "timing": times,
        "impact_counts": {b: int(f.sum()) for b, f in flags.items()},
        "prior_minimum_km": {b: float(distances["earlier", b].min()) for b in flags},
        "archived_gpu_impact_count": int(archived.sum()),
        "gpu_archive_class_changes": int(np.count_nonzero(flags["gpu"] != archived)),
        "class_changes": [
            {"clone": int(i), "cpu_km": float(distances["target", "cpu"][i]),
             "gpu_km": float(distances["target", "gpu"][i])} for i in mismatches
        ],
        "absolute_target_distance_error_between_devices_km": {
            "median": float(np.median(delta)), "p95": float(np.quantile(delta, 0.95)),
            "max": float(delta.max()),
        },
        "estimate": {b: float(v.mean()) for b, v in contributions.items()},
        "standard_error": {b: float(v.std(ddof=1) / np.sqrt(len(z))) for b, v in contributions.items()},
        "gpu_minus_cpu_estimate": float(difference.mean()),
        "gpu_minus_cpu_paired_standard_error": float(difference.std(ddof=1) / np.sqrt(len(z))),
        "samples": {
            b: {"target_km": distances["target", b].tolist(), "earlier_km": distances["earlier", b].tolist()}
            for b in flags
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scales", nargs="+", type=float, default=[0.5, 0.25], choices=[0.5, 0.25])
    parser.add_argument("--repeats", type=int, default=3, help="First pass plus at least one warm pass per window.")
    parser.add_argument("--cpu-model", default=platform.processor(), help="CPU description to store in results.")
    parser.add_argument("--output", type=Path, default=Path("hardware-result.json"))
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("--repeats must be at least 2")
    os.environ.setdefault("OMP_NUM_THREADS", "6")
    os.environ["OMP_DYNAMIC"] = "FALSE"
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()
    if len(devices) != 1:
        parser.error("This benchmark requires exactly one NVIDIA GPU reported by nvidia-smi.")
    gpu, driver = (value.strip() for value in devices[0].split(","))
    input_bytes = (BASE / "apophis2009-clones.json").read_bytes()
    source = json.loads(input_bytes)
    case = dict(epoch=source["epoch"], nominal=np.array(source["nominal"]), factor=np.array(source["factor"]))
    z, weights = np.array(source["z"]), np.array(source["weights"])
    with (BASE / "de440s_025d.npz").open("rb") as eph_file:
        eph_hash = hashlib.file_digest(eph_file, "sha256").hexdigest()
    eph = Ephemeris()
    result = {
        "schema_version": 1,
        "n": len(z),
        "repeats": args.repeats,
        "input_sha256": hashlib.sha256(input_bytes).hexdigest(),
        "ephemeris_table_sha256": eph_hash,
        "platform": platform.system(),
        "cpu": args.cpu_model,
        "omp_threads": int(os.environ["OMP_NUM_THREADS"]),
        "gpu": gpu,
        "nvidia_driver": driver,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "integrator": "DOP853 stages on a prescribed shared mesh, compensated FP64",
        "event_radius_km": RE,
        "runs": [],
    }
    for scale in args.scales:
        archived = np.array(source["archived_flags"][str(scale)])
        run = run_paired(eph, case, z, weights, archived, scale, args.repeats)
        result["runs"].append(run)
        print(f"scale={scale}: {run['impact_counts']}, {len(run['class_changes'])} CPU/GPU class changes", flush=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
