"""Compare Apophis step policies after a fixed epoch following the 2029 flyby."""

from decimal import Decimal
import math
from time import perf_counter

from .everhart27_run import AU, run_nominal, save_report


EXIT_JD = 2462246.5  # 2029-04-20 00:00 TDB
POLICIES = {
    "fixed_45min": {"fixed_after_stop_days": 0.03125},
    "fixed_22_5min": {"fixed_after_stop_days": 0.015625},
    "variable_8d": {"post_stop_step_cap_days": 8.},
    "variable_4d": {"post_stop_step_cap_days": 4.},
    "variable_2d": {"post_stop_step_cap_days": 2.},
}


def difference(run, control):
    a = run["final_ssb_icrf_au_aud"]
    b = control["final_ssb_icrf_au_aud"]
    delta = [x-y for x, y in zip(a, b, strict=True)]
    encounters = []
    for event, baseline in zip(run["comparisons"], control["comparisons"], strict=True):
        assert event["date"] == baseline["date"]
        t1, t0 = event["time_tdb"], baseline["time_tdb"]
        delta_days = Decimal.from_float(t1["epoch_jd"]) - Decimal.from_float(t0["epoch_jd"])
        delta_days += Decimal.from_float(t1["offset_days"]) - Decimal.from_float(t0["offset_days"])
        encounters.append({
            "date": event["date"],
            "distance_m": (event["minimum_km"] - baseline["minimum_km"]) * 1000.,
            "time_s": float(delta_days * 86400),
        })
    return {
        "terminal_state_delta_au_aud": delta,
        "terminal_position_gap_m": math.hypot(*delta[:3])*AU*1000.,
        "terminal_velocity_gap_mm_s": math.hypot(*delta[3:])*AU*1e6/86400.,
        "encounters": encounters,
    }


def benchmark(output):
    common = None
    runs = {}
    for label, policy in POLICIES.items():
        start = perf_counter()
        header = run_nominal("Apophis", clock_mode="local", event_subdivisions=8,
                             fixed_after_switch_days=0.03125, fixed_stop_jd=EXIT_JD,
                             **policy)
        run, = header.pop("runs")
        run["full_wall_seconds"] = perf_counter()-start
        if common is None:
            common = header
        else:
            assert header == common, "Different initial state, forces, or runtime"
        runs[label] = run
        print(label, run["accepted_steps"], run["rhs_calls"], run["full_wall_seconds"],
              flush=True)
    control = runs["fixed_45min"]
    for run in runs.values():
        assert run["endpoint_jd_tdb"] == control["endpoint_jd_tdb"]
        assert run["fixed_stop_checkpoint"] == control["fixed_stop_checkpoint"]
        assert len(run["comparisons"]) == len(control["comparisons"]) == 2
    compared = {label: difference(run, control) for label, run in runs.items()}
    refinement = {
        "variable_8d_minus_4d": difference(runs["variable_8d"], runs["variable_4d"]),
        "variable_4d_minus_2d": difference(runs["variable_4d"], runs["variable_2d"]),
    }
    save_report({
        **common, "fixed_stop_jd_tdb": EXIT_JD, "policies": POLICIES,
        "event_locator": {"kind": "dense_sign_scan", "subdivisions_per_step": 8,
                          "completeness_guaranteed": False},
        "runs": runs, "minus_fixed_45min": compared, "variable_refinement": refinement,
    }, output)
