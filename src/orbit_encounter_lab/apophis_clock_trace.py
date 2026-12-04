"""Reintegrate the Apophis #220 IAS15 clock-floor experiment."""
import ctypes as ct
from datetime import datetime, timedelta
import json
import math

import assist
import numpy as np
import rebound
from rebound.integrators.ias15 import reb_dp7

from .assist_reference import state
from .case_inputs import ORIGIN, published, start_state
from .ias15_modes import minimum, model_for
from .model_paths import AU, SRC
from .modern_sbdb import Solution

J2000 = 2451545.0
FLOOR = 0.0001
EPSILON = 1e-12
DAY_SECONDS = 86400


def schedule_for(epoch):
    rows = published()
    timeline = set([epoch, epoch + 1, epoch + 7, epoch + 30, epoch + 90,
                           epoch + 180, 2461200.5]
                          + [epoch + year * 365.25 for year in range(1, 16)]
                          + [float(row["jd"]) for row in rows])
    schedule = set(timeline)
    encounter_grids = []
    for row in rows:
        center = float(row["jd"])
        grid = center + np.arange(-1200, 1201, 30) / DAY_SECONDS
        schedule.update(grid)
        for year, prefix in ((2029, "2029-Apr-13"), (2036, "2036-Mar")):
            if row["body"] == "Earth" and row["cd"].startswith(prefix):
                encounter_grids.append((year, row, grid))
    if [year for year, _, _ in encounter_grids] != [2029, 2036]:
        raise ValueError("Frozen 2029 and 2036 Earth encounter grids are required")
    center = float(encounter_grids[0][1]["jd"])
    offsets = [-365, -180, -90, 90, 180, 365, *range(-30, 31),
               *(hour / 24 for hour in range(-24, 25)), -1/48, -1/96, 1/96, 1/48]
    trace_times = sorted(timeline | {center + offset for offset in offsets})
    return sorted(schedule), trace_times, encounter_grids


def replay(solution, y, origin, floor, schedule, additional, encounter_grids):
    # The observer evaluates added samples into a separate particle buffer.
    # Only the original calls below can advance the integration.
    epoch = solution.epoch
    model = model_for("Apophis", solution, origin, "global", EPSILON, floor)
    sim, extra = model.setup(epoch - origin, y)
    if extra.gr_eih_sources != 11 or sim.ri_ias15.adaptive_mode.lower() != "global":
        raise ValueError("Unexpected IAS15 or relativity settings")
    query = np.array(sorted(set(additional) | set(schedule)))
    query_t = query - origin
    output = np.zeros((len(query), 6))
    output[0] = y
    step_records = []
    idx = 1
    last = sim.t
    invalid_samples = []
    interpolation = assist.clibassist.assist_interpolate
    interpolation.argtypes = [
        ct.POINTER(rebound.Particle), reb_dp7, ct.c_double, ct.c_double,
        ct.c_int, ct.POINTER(rebound.Particle),
    ]
    interpolation.restype = None
    particle = rebound.Particle()

    def observe(ptr):
        nonlocal last, idx
        sim = ptr.contents
        t = sim.t
        if t == last:
            return
        dt = sim.dt_last_done
        step_records.append((t, dt, (t - last) - dt))
        while idx < len(query) and query_t[idx] <= t:
            target = query_t[idx]
            weight = 1 - (t - target) / dt
            if not -1e-7 <= weight <= 1 + 1e-7:
                invalid_samples.append((target, t, dt, weight))
            if target == t:
                output[idx] = state(sim.particles[0])
            else:
                interpolation(extra.last_state, sim.ri_ias15._br, dt, weight, 1, ct.byref(particle))
                output[idx] = state(particle)
            idx += 1
        last = t

    sim.heartbeat = observe
    actual = {}
    for t in schedule:
        if t != epoch:
            extra.integrate_or_interpolate(t - origin)
        actual[t] = state(sim.particles[0])
    if idx != len(query) or invalid_samples:
        raise ValueError(f"Passive observer sampled {idx}/{len(query)} epochs, "
                         f"invalid step weights: {invalid_samples[:2]}")
    lookup = dict(zip(query, output))
    dense_diff = float(max(np.max(abs(actual[t] - lookup[t])) for t in schedule))
    if dense_diff != 0:
        raise ValueError(f"Passive samples differ from ASSIST dense output by {dense_diff}")
    events = []
    for year, row, grid in encounter_grids:
        center = float(row["jd"])
        rv = np.array([actual[t] - state(model.ephem.get_particle("Earth", t - origin))
                       for t in grid])
        km, seconds, _, _ = minimum(center, grid, rv)
        events.append({"year": year, "jd_tdb": center, "minimum_km": km,
                       "offset_s": seconds,
                       "fixed_range_km": math.hypot(*rv[len(grid) // 2, :3]) * AU})
    steps = np.array(step_records)
    at_floor = steps[:, 1] <= floor + 1e-11
    floor_steps = steps[at_floor]
    checkpoints = {}
    for t in additional:
        # Count only complete accepted steps ending on or before that epoch.
        n = int(np.searchsorted(steps[:, 0], t - origin, side="right"))
        checkpoints[t] = {
            "floor_steps": int(np.count_nonzero(at_floor[:n])),
            "clock_defect_s": float(steps[:n, 2].sum() * DAY_SECONDS),
        }
    monitor = {
        "dense_output_max_abs_AU_or_AUd": dense_diff,
        "original_query_count": len(schedule),
        "accepted_steps": len(steps),
        "min_step_d": float(steps[:, 1].min()),
        "floor_count": len(floor_steps),
        "floor_first_jd": float(origin + floor_steps[0, 0]) if len(floor_steps) else None,
        "floor_last_jd": float(origin + floor_steps[-1, 0]) if len(floor_steps) else None,
        "floor_clock_defect_s": float(floor_steps[:, 2].sum() * DAY_SECONDS),
    }
    return {t: lookup[t] for t in additional}, events, checkpoints, monitor


def experiment():
    solution = Solution.from_file(SRC)
    if solution.id != "220" or solution.epoch != 2459215.5:
        raise ValueError("The frozen SBDB #220 solution is required")
    model = model_for("Apophis", solution, ORIGIN, "global", EPSILON, FLOOR)
    _, initial, _ = start_state(solution, model)
    schedule, times, encounters = schedule_for(solution.epoch)
    if len(schedule) != 751 or len(times) != 147:
        raise ValueError("Unexpected frozen query schedule length")
    near, j2000 = [replay(solution, initial, origin, FLOOR, schedule, times, encounters)
                   for origin in (ORIGIN, J2000)]
    center = near[1][0]["jd_tdb"]
    samples = []
    for jd in times:
        a, b = j2000[2][jd], near[2][jd]
        phase = b["clock_defect_s"] - a["clock_defect_s"]
        delta = j2000[0][jd] - near[0][jd]
        position = delta[:3] * AU
        velocity = near[0][jd][3:] * AU / DAY_SECONDS
        samples.append(dict(
            jd_tdb=jd,
            date_tdb=(datetime(2000, 1, 1, 12) + timedelta(days=jd-J2000)).isoformat(),
            days_from_2029=jd-center, position_gap_km=float(np.linalg.norm(delta[:3])*AU),
            velocity_gap_ms=float(np.linalg.norm(delta[3:])*AU/86.4),
            clock_j2000_s=a["clock_defect_s"], clock_near_s=b["clock_defect_s"],
            floor_j2000=a["floor_steps"], floor_near=b["floor_steps"],
            clock_phase_prediction_s=phase,
            measured_phase_s=float(position@velocity/(velocity@velocity)),
            phase_residual_km=float(np.linalg.norm(position-phase*velocity))))
    by_jd = {sample["jd_tdb"]: sample for sample in samples}
    events = []
    for a, b in zip(j2000[1], near[1]):
        jd = a["jd_tdb"]
        events.append(dict(year=a["year"], jd_tdb=jd,
                           same_epoch_range_delta_km=a["fixed_range_km"]-b["fixed_range_km"],
                           same_epoch_position_gap_km=by_jd[jd]["position_gap_km"],
                           minimum_range_delta_km=a["minimum_km"]-b["minimum_km"],
                           minimum_time_delta_s=a["offset_s"]-b["offset_s"],
                           minimum_j2000_km=a["minimum_km"], minimum_near_km=b["minimum_km"]))
    tick = math.ulp(ORIGIN-J2000)
    lower = math.floor(FLOOR/tick)*tick
    keys = ("year", "minimum_range_delta_km", "minimum_time_delta_s")
    controls = [dict(id="baseline", floor_days=FLOOR, floor_change_ns=0.0,
                     events=[{key: event[key] for key in keys} for event in events])]
    for label, floor in (("lower", lower), ("upper", lower+tick)):
        a, b = [replay(solution, initial, origin, floor, schedule, [], encounters)[1]
                for origin in (J2000, ORIGIN)]
        controls.append(dict(id=label, floor_days=floor, floor_change_ns=(floor-FLOOR)*DAY_SECONDS*1e9,
                             events=[dict(year=x["year"], minimum_range_delta_km=x["minimum_km"]-y["minimum_km"],
                                          minimum_time_delta_s=x["offset_s"]-y["offset_s"])
                                     for x, y in zip(a, b)]))
    return dict(schema_version=1, initial_jd_tdb=solution.epoch,
                origins=dict(j2000=J2000, near=ORIGIN), epsilon=EPSILON,
                floor_days=FLOOR, tick_days=tick, sign="J2000 minus encounter-near origin",
                initial_ssb_icrf_au_aud=initial.tolist(),
                reproduction=dict(j2000=j2000[3], near=near[3]),
                events=events, controls=controls, samples=samples)


def run(output):
    report = experiment()
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(output)
