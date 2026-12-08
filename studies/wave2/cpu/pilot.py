"""Fit and evaluate the low-cost solar-relativity proposal."""

from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
from scipy.stats import t

from hardware.propagate import RE
from orbit_encounter_lab.model_paths import AU, jd

from .encounter import ORIGIN, classify_state
from .ladder import WINDOW, build_model
from .reference import archival_initial, state
from .statistics import features


CENTER = jd(2036, 4, 14)
_WORKER_MODEL = None

SEEDS = {
    "pilot": 5501209,
    "strategy1_grav_is": 83150719,
    "strategy2_narrow_solar_is": 83150720,
    "strategy3_broad_solar_is": 83150721,
    "strategy4_audit_coin": 9549031,
    "offline_audit_mc": 20261205,
}


def _init_worker(profile):
    global _WORKER_MODEL
    _WORKER_MODEL = build_model(profile, strict=False)


def _pilot_trajectory(task):
    kind, z, target = task
    model = _WORKER_MODEL
    epoch, y = archival_initial(model, 2009, np.asarray(z, dtype=float))
    if kind == "survey":
        times = np.arange(CENTER - 100.0, CENTER + 101.0, 2.0)
    else:
        times = np.array([target], dtype=float)
    states = model.states(epoch, y, times)
    earth = [state(model.ephem.get_particle("Earth", tm - ORIGIN)) for tm in times]
    r = states[:, :3] - np.array([e[:3] for e in earth])
    v = states[:, 3:] - np.array([e[3:] for e in earth])
    if kind == "survey":
        d = np.diff(r, axis=0)
        u = np.clip(
            -np.einsum("ij,ij->i", r[:-1], d) / np.einsum("ij,ij->i", d, d), 0.0, 1.0
        )
        dist = np.linalg.norm(r[:-1] + u[:, None] * d, axis=1) * AU
        i = int(np.argmin(dist))
        return [float(dist[i]), float(times[i] + 2.0 * u[i])]
    vel = v[0]
    b = r[0] - vel * (r[0] @ vel) / (vel @ vel)
    return (AU * b).tolist()


def _classify_z(z):
    model = _WORKER_MODEL
    epoch, y = archival_initial(model, 2009, np.asarray(z, dtype=float))
    return classify_state(model, epoch, y, *WINDOW)


def run_pilot(profile, workers):
    """Run the 207-trajectory archival pilot search on DE441 for the given force profile."""
    start = perf_counter()
    rng = np.random.default_rng(SEEDS["pilot"])
    with ProcessPoolExecutor(
        workers, initializer=_init_worker, initargs=(profile,)
    ) as pool:
        count = 0

        def batch(z_arr, kind="aim", target=CENTER):
            nonlocal count
            z_arr = np.atleast_2d(z_arr)
            out = list(
                pool.map(_pilot_trajectory, ((kind, row, target) for row in z_arr))
            )
            count += len(out)
            return np.array(out)

        axis = np.linspace(-8.0, 8.0, 65)
        line = np.zeros((len(axis), 6))
        line[:, 0] = axis
        survey = batch(line, "survey")
        minima = (
            np.flatnonzero(
                (survey[1:-1, 0] < survey[:-2, 0])
                & (survey[1:-1, 0] < survey[2:, 0])
                & (survey[1:-1, 0] < 5e6)
            )
            + 1
        )
        branches = []
        for i in minima:
            target = float(np.floor(survey[i, 1]) - 2.0)
            x = np.zeros(6)
            x[0] = axis[i]

            def tangent(pt, h):
                samples = np.tile(pt, (3, 1))
                samples[:, 0] += [-h, 0.0, h]
                b = batch(samples, target=target)
                return b[1], (b[2] - b[0]) / (2.0 * h)

            for h in (0.02, 0.002, 0.0005):
                offset, derivative = tangent(x, h)
                x[0] -= offset @ derivative / (derivative @ derivative)
            offset, derivative = tangent(x, 0.0003)
            if np.linalg.norm(offset) > 4e4 or abs(x[0] - axis[i]) > 0.5:
                continue

            def correct(xs, ys):
                b = batch(np.column_stack((xs, ys)), target=target)
                return xs - b @ derivative / (derivative @ derivative)

            basis = np.vstack((np.eye(5), -np.eye(5)))
            centers = correct(np.full(10, x[0]), basis)
            slopes = (centers[:5] - centers[5:]) / 2.0
            ys = rng.normal(size=(48, 5))
            pred = x[0] + ys @ slopes
            measured = correct(pred, ys)
            measured = correct(measured, ys)
            coeff = np.linalg.lstsq(features(ys), measured, rcond=None)[0]
            ys2 = rng.normal(size=(24, 5))
            p2 = features(ys2) @ coeff
            residuals = correct(p2, ys2) - p2
            width = max(
                1.7 * RE / np.linalg.norm(derivative),
                3.0 * np.sqrt(np.mean(residuals**2)),
            )
            branches.append(
                dict(
                    coeff=coeff.tolist(),
                    sd=float(width),
                    axis_center=float(x[0]),
                    incoming_jd=target,
                    axis_proxy_km=float(np.linalg.norm(offset)),
                    incoming_gradient_km_per_sigma=float(np.linalg.norm(derivative)),
                )
            )
        if not branches:
            raise RuntimeError(f"Pilot failed to find near-Earth return for {profile}")
    wall = perf_counter() - start
    return dict(
        profile=profile,
        workers=workers,
        propagations=count,
        wall_seconds=wall,
        branches=branches,
    )


def summarize_is(rows, w):
    hits = np.array([r["hit"] for r in rows], dtype=bool)
    n = len(w)
    k = int(hits.sum())
    val = w * hits
    p = float(val.mean())
    se = float(val.std(ddof=1) / np.sqrt(n))
    batches = [float(v.mean()) for v in np.array_split(val, 16)]
    half = float(t.ppf(0.975, 15) * np.std(batches, ddof=1) / 4.0)
    return dict(
        n=n,
        hits=k,
        p=p,
        se=se,
        relative_se=float(se / p) if p > 0 else None,
        ci95_normal=[max(0.0, p - 1.959963984540054 * se), p + 1.959963984540054 * se],
        block_t95=[max(0.0, p - half), p + half],
        effective_hits=float(val.sum() ** 2 / (val @ val)) if k else 0.0,
        max_weight=float(w.max()),
        max_hit_weight=float(val.max()) if k else 0.0,
        largest_share=float(val.max() / val.sum()) if k else None,
    )
