"""Compare clock arithmetic on matched nominal trajectories and frozen references."""
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal as D, localcontext
import hashlib
import platform

import assist
import numpy as np
import rebound
import scipy

from .everhart27_run import BASE, inputs, run_nominal, save_report, refinement
from .model_paths import DATA


ORIGINS = {"J2000": 2451545., "encounter": 2462240.5}


def time_difference(a, b):
    a, b = a["time_tdb"], b["time_tdb"]
    with localcontext() as ctx:
        ctx.prec = 80
        return float(((D.from_float(a["epoch_jd"]) - D.from_float(b["epoch_jd"]))
                      + (D.from_float(a["offset_days"]) - D.from_float(b["offset_days"]))) * 86400)


def comparison(a, b):
    return [{"date": x["date"], "distance_m": 1000 * (x["minimum_km"] - y["minimum_km"]),
             "time_s": time_difference(x, y)}
            for x, y in zip(a["comparisons"], b["comparisons"], strict=True)]


def benchmark(output, jobs=1):
    if jobs < 1:
        raise ValueError("--jobs must be positive")
    files = ("everhart27_run.py", "everhart27_table.py", "everhart27_native.c", "everhart27_events.py",
             "everhart27_clock_benchmark.py", "ias15_modes.py", "modern_sbdb_assist.py",
             "assist_reference.py", "apophis_forces_gate.c", "case_inputs.py")
    results = {"runtime": {"python": platform.python_version(), "platform": platform.platform(),
                           "assist": assist.__version__, "rebound": rebound.__version__,
                           "numpy": np.__version__, "scipy": scipy.__version__},
               "source_and_reference_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                                for path in [*(BASE/name for name in files), *sorted(DATA.glob("*.json"))]},
               "requested_epochs_jd_tdb": ORIGINS,
               "clock_modes": {"baseline": "Requested JD is used throughout, as in the original run.",
                               "local": "SBDB epoch sets the elapsed integration counter. A whole-day shift of that epoch establishes each step's ASSIST JD reference. Stage and event offsets are evaluated near that reference. Requested epoch is used only for time display."},
               "comparison_sign": "first minus second; event time differences use split TDB epochs",
               "absolute_error_note": "CAD and independent-model residuals include differences in orbit and force models. Equality across requested display epochs is an invariance check, not an absolute error estimate.",
               "timing_note": "One wall-time observation per variant, measuring propagation, event localization and terminal extraction; excludes loading and compilation. Parallel workers may contend for resources.",
               "parallel_workers": jobs,
               "force_profile": {"common": "Sun, planets, SB441-N16 asteroids, GR EIH (11 sources)",
                                 "Apophis": "Earth J2 pole of date inside 1 AU, SBDB Marsden A1/A2",
                                 "Eros": "Earth J2/J3/J4, Sun J2, no Marsden term"},
               "objects": {}}
    settings = {"Apophis": [(8., .03125), (8., .015625)], "Eros": [(8., None), (4., None)]}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = {}
        for body, steps in settings.items():
            for label, (cap, fixed) in zip(("h", "h_half"), steps, strict=True):
                for mode in ("baseline", "local"):
                    for origin_label, origin in ORIGINS.items():
                        tasks[body, f"{label}/{mode}/{origin_label}"] = pool.submit(
                            run_nominal, body, variable_step_cap_days=cap, fixed_after_switch_days=fixed,
                            internal_origin_jd=origin, clock_mode=mode)
        return summarize(results, settings, tasks, output)


def summarize(results, settings, tasks, output):
    for body, steps in settings.items():
        _, _, rows, _, _, refs = inputs(body)
        experiment = {"reference_events": [{"date": row["cd"], "CAD_JD_TDB": row["jd"],
                                            "CAD_distance_AU": row["dist"], "independent": refs[row["cd"], "Earth"]}
                                           for row in rows if row["body"] == "Earth" and (row["cd"], "Earth") in refs],
                      "variants": {}, "origin_pairs": {}, "refinement_pairs": {}}
        results["objects"][body] = experiment
        variants = experiment["variants"]
        for label, _ in zip(("h", "h_half"), steps, strict=True):
            for mode in ("baseline", "local"):
                for origin_label in ORIGINS:
                    key = f"{label}/{mode}/{origin_label}"
                    variants[key] = tasks[body, key].result()
                    run = variants[key]["runs"][0]
                    print(body, key, run["seconds"], run["rhs_calls"], flush=True)
            keys = [f"{label}/{mode}/{name}" for mode in ("baseline", "local") for name in ORIGINS]
            reference = variants[keys[0]]
            for key in keys[1:]:
                variant = variants[key]
                for field in ("solution", "initial_ssb_icrf_au_aud", "epoch", "a123", "checksums", "controller"):
                    assert variant[field] == reference[field], (body, key, field)
                for field in ("ordered_steps_sha256_f64le", "accepted_steps", "endpoint_jd_tdb"):
                    assert variant["runs"][0][field] == reference["runs"][0][field], (body, key, field)
            for mode in ("baseline", "local"):
                first, second = [variants[f"{label}/{mode}/{name}"]["runs"][0] for name in ORIGINS]
                delta = comparison(first, second)
                experiment["origin_pairs"][f"{label}/{mode}"] = delta
                if mode == "local":
                    assert all(r["distance_m"] == r["time_s"] == 0. for r in delta)
                    for field in ("final_ssb_icrf_au_aud", "rhs_calls", "ephemeris_epoch_rebases", "iterations"):
                        assert first[field] == second[field], (body, label, field)
                    assert first["ephemeris_epoch_rebases"] > 0
            experiment.setdefault("local_minus_baseline", {})[label] = {
                name: comparison(variants[f"{label}/local/{name}"]["runs"][0],
                                 variants[f"{label}/baseline/{name}"]["runs"][0]) for name in ORIGINS}
        for mode in ("baseline", "local"):
            for name in ORIGINS:
                a, b = [variants[f"{label}/{mode}/{name}"]["runs"][0] for label in ("h", "h_half")]
                experiment["refinement_pairs"][f"{mode}/{name}"] = {
                    **refinement(a, b), "split_time_encounters": comparison(a, b)}
    # Eros is an inexpensive full-span control for the optional dense scan.
    match = results["objects"]["Eros"]["variants"]["h/local/J2000"]["runs"][0]
    scanned = run_nominal("Eros", internal_origin_jd=ORIGINS["J2000"], clock_mode="local",
                          event_subdivisions=16)["runs"][0]
    assert scanned["ordered_steps_sha256_f64le"] == match["ordered_steps_sha256_f64le"]
    assert scanned["final_ssb_icrf_au_aud"] == match["final_ssb_icrf_au_aud"]
    results["event_scan_control"] = {"body": "Eros", "scan": scanned,
                                    "endpoint_locator_seconds": match["seconds"],
                                    "seconds_ratio": scanned["seconds"]/match["seconds"],
                                    "scan_minus_endpoint_locator": comparison(scanned, match)}
    save_report(results, output)
