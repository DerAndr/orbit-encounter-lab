"""First geocentric sphere entry and local minimum distance for the archived integrations."""

from math import isfinite, sqrt

import numpy as np
from scipy.optimize import brentq

from orbit_encounter_lab.model_paths import AU, jd
from hardware.propagate import RE

ORIGIN = jd(2029, 4, 14)
RADIUS = RE / AU
NEAR = 4 * RADIUS
# Declared upper relative speed for screening the archived encounters.
SPEED_LIMIT = 150 * 86400 / AU


def _sample(model, t, p):
    e = model.ephem.get_particle(3, t)
    x, y, z = p.x - e.x, p.y - e.y, p.z - e.z
    vx, vy, vz = p.vx - e.vx, p.vy - e.vy, p.vz - e.vz
    v2 = vx * vx + vy * vy + vz * vz
    if not (v2 < SPEED_LIMIT * SPEED_LIMIT):
        raise ArithmeticError("Relative speed outside the archival screening envelope")
    d = sqrt(x * x + y * y + z * z)
    if not isfinite(d):
        raise ArithmeticError("Nonfinite encounter distance")
    return d, x * vx + y * vy + z * vz, sqrt(v2)


def _state(p):
    return (p.x, p.y, p.z, p.vx, p.vy, p.vz)


def _refine(model, t0, state0, dt, turn, crossing):
    """Local re-integrations maintain an independent bracket in relative days."""

    def at(offset):
        sim, extra = model.setup(t0, state0)
        if offset:
            sim.integrate(t0 + offset)
        return _sample(model, t0 + offset, sim.particles[0])

    nearest = dt
    if turn:
        nearest = brentq(lambda x: at(x)[1], 0, dt, xtol=2e-12)
    dist = at(nearest)[0]
    entry = None
    if crossing or dist < RADIUS:
        if dist >= RADIUS:
            raise ArithmeticError(
                "Dense and independently refined entry brackets disagree"
            )
        entry = brentq(lambda x: at(x)[0] - RADIUS, 0, nearest, xtol=2e-12)
    return nearest, dist, entry


def classify_state(model, epoch, y, start_jd, end_jd, *, scan_days=None):
    """First geocentric sphere entry of a barycentric ICRF test particle (JD TDB, AU, AU/day)."""
    origin = model.ephem.jd_ref
    if not jd(2004, 1, 1) <= epoch <= start_jd < end_jd <= jd(2036, 12, 1):
        raise ValueError(
            "Check epoch/window order and the validated perturber ephemeris interval"
        )
    y = np.asarray(y, dtype=float)
    if y.shape != (6,) or not np.isfinite(y).all():
        raise ValueError("Invalid barycentric state")
    start, end = start_jd - origin, end_jd - origin
    t = epoch - origin
    sim, extra = model.setup(t, y)
    p = sim.particles[0]
    dist, radial, speed = _sample(model, t, p)
    if dist <= RADIUS:
        raise ValueError("Initial state must be outside Earth to determine first entry")
    prev = _state(p)
    min_d, min_t = (dist, t) if t == start else (float("inf"), None)
    queries, near_steps = 0, 0
    target_step = (
        (0.25 if model.epsilon < 1e-9 else 0.5)
        if scan_days is None
        else float(scan_days)
    )
    if not isfinite(target_step) or not 0 < target_step <= 0.5:
        raise ValueError("Encounter scan step must be positive and at most half a day")
    while t < end:
        in_window = t >= start
        edge = end if in_window else start
        if dist <= NEAR:
            # At 4 radii switch from unchecked internal overshoot to exact short
            # endpoint steps. No trajectory is propagated beyond its first
            # detected intersecting step. Sample <= 5% of a local crossing time.
            if near_steps == 0:
                sim, extra = model.setup(t, prev)
            near_steps += 1
            dt = 0.05 * dist / max(speed, 5 * 86400 / AU)
            new_t = min(edge, t + dt)
            sim.integrate(new_t)
        else:
            # Even at the screening envelope a body starting beyond 4R
            # cannot cover more than half of its initial distance per query.
            dt = min(target_step if in_window else 25.0, 0.5 * dist / SPEED_LIMIT)
            new_t = min(edge, t + dt)
            if near_steps:
                sim, extra = model.setup(t, prev)
                near_steps = 0
            extra.integrate_or_interpolate(new_t)
        if not new_t > t:
            raise ArithmeticError("Time did not advance")
        p = sim.particles[0]
        new_d, new_rad, new_speed = _sample(model, new_t, p)
        queries += 1
        turn = radial <= 0 <= new_rad
        crossing = dist >= RADIUS and new_d < RADIUS
        if crossing or (turn and (in_window or min(dist, new_d) <= NEAR)):
            offset, d_local, entry = _refine(model, t, prev, new_t - t, turn, crossing)
            if entry is not None:
                entry_t = t + entry
                hit = start <= entry_t <= end
                return {
                    "hit": bool(hit),
                    "score_km": 0.0 if hit else None,
                    "preimpact": not hit,
                    "first_entry_jd": origin + entry_t,
                    "minimum_jd": None,
                    "queries": queries,
                }
            if in_window and d_local < min_d:
                min_d, min_t = d_local, t + offset
        # At a distant shallow minimum, roundoff in distance can make a nearby
        # scan node look smaller than the refined stationary point. The only
        # nonstationary candidates for a window minimum are its two endpoints.
        if new_t in (start, end) and new_d < min_d:
            min_d, min_t = new_d, new_t
        t, dist, radial, speed = new_t, new_d, new_rad, new_speed
        prev = _state(p)
    if not isfinite(min_d):
        raise ArithmeticError("Missing target window")
    return {
        "hit": False,
        "score_km": min_d * AU,
        "preimpact": False,
        "first_entry_jd": None,
        "minimum_jd": origin + min_t,
        "queries": queries,
        "minimum_days_from_origin": min_t,
    }
