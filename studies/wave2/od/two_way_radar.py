"""Dependency-light two-way geometric radar solver.

Times are receive-relative TDB seconds from a nearby origin. State callbacks
accept such seconds and return ``(position_km, velocity_km_s)`` as two finite
length-three vectors in one inertial frame. The station callback describes the
same station worldline at both emission and reception. Residuals are duration
minus geometric light time, in seconds. Endpoint state tuples use the same
position, velocity order and units as the callbacks.

This computes instantaneous geometric reflection. It does not model media,
relativity, instrument calibration, or target shape.
"""
from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

State = tuple[np.ndarray, np.ndarray]
StateProvider = Callable[[float], tuple[object, object]]


@dataclass(frozen=True)
class RadarSolution:
    """Two-way radar result with event and endpoint evidence."""

    receive_s: float
    reflection_s: float
    emission_s: float
    range_km: float
    range_rate_km_s: float
    downlink_residual_s: float
    uplink_residual_s: float
    downlink_iterations: int
    uplink_iterations: int
    target_at_reflection: State
    station_at_emission: State
    station_at_reception: State
    converged: bool


class RadarConvergenceError(RuntimeError):
    """Raised when either light-time leg fails its residual tolerance."""


def _state(provider: StateProvider, time_s: float, label: str) -> State:
    try:
        raw = provider(time_s)
        if len(raw) != 2:
            raise ValueError
        position = np.array(raw[0], dtype=np.float64, copy=True)
        velocity = np.array(raw[1], dtype=np.float64, copy=True)
    except Exception as exc:
        raise ValueError(f"Invalid {label} state at t={time_s!r} s") from exc
    if position.shape != (3,) or velocity.shape != (3,):
        raise ValueError(f"Invalid {label} state shape at t={time_s!r} s")
    if not np.isfinite(position).all() or not np.isfinite(velocity).all():
        raise ValueError(f"Non-finite {label} state at t={time_s!r} s")
    return position, velocity


def _light_time(position_a: np.ndarray, position_b: np.ndarray, c_km_s: float) -> tuple[float, np.ndarray]:
    delta = position_a - position_b
    distance = float(np.linalg.norm(delta))
    if not math.isfinite(distance) or distance == 0.0:
        raise ValueError("Radar endpoints must have finite, nonzero separation")
    return distance / c_km_s, delta / distance


def _check_speed(state: State, c_km_s: float, label: str) -> None:
    speed = float(np.linalg.norm(state[1]))
    if not math.isfinite(speed) or speed >= c_km_s:
        raise ValueError(f"Nonphysical {label} speed {speed!r} km/s")


def solve_two_way_radar(
    receive_s: float,
    target_state_at: StateProvider,
    station_state_at: StateProvider,
    c_km_s: float,
    *,
    tolerance_s: float = 1.0e-10,
    max_iterations: int = 20,
) -> RadarSolution:
    """Solve downlink then uplink and return geometric range and receive rate.

    ``receive_s`` is the reception epoch in seconds relative to a nearby TDB
    origin. Both callbacks return barycentric states in km and km/s. Iteration
    acceptance is based on the absolute leg residual, ``duration - distance/c``,
    in seconds. Invalid states, superluminal speeds, singular endpoints,
    nonpositive implicit denominators, and nonconvergence raise explicitly.
    """
    if not math.isfinite(receive_s):
        raise ValueError("receive_s must be finite")
    if not math.isfinite(c_km_s) or c_km_s <= 0.0:
        raise ValueError("c_km_s must be finite and positive")
    if not math.isfinite(tolerance_s) or tolerance_s <= 0.0:
        raise ValueError("tolerance_s must be finite and positive")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")

    station_r = _state(station_state_at, receive_s, "station reception")
    _check_speed(station_r, c_km_s, "station")
    target_r = _state(target_state_at, receive_s, "target reception")
    _check_speed(target_r, c_km_s, "target")

    # Downlink: reception is fixed; solve R - B = |x(B) - s(R)| / c.
    tau, _ = _light_time(target_r[0], station_r[0], c_km_s)
    reflection_s = receive_s - tau
    down_residual = math.inf
    target_b = target_r
    down_iterations = 0
    for down_iterations in range(1, max_iterations + 1):
        target_b = _state(target_state_at, reflection_s, "target reflection")
        _check_speed(target_b, c_km_s, "target")
        leg_s, direction_d = _light_time(target_b[0], station_r[0], c_km_s)
        down_residual = (receive_s - reflection_s) - leg_s
        if abs(down_residual) <= tolerance_s:
            break
        denominator = 1.0 + float(np.dot(direction_d, target_b[1])) / c_km_s
        if not math.isfinite(denominator) or denominator <= 0.0:
            raise ValueError("Nonpositive downlink light-time derivative")
        reflection_s += down_residual / denominator
    else:
        raise RadarConvergenceError(
            f"Downlink did not converge in {max_iterations} iterations; residual={down_residual:.17g} s"
        )

    # Uplink: reflection and target state are fixed; solve B - E = |x(B)-s(E)|/c.
    station_b = _state(station_state_at, reflection_s, "station reflection")
    _check_speed(station_b, c_km_s, "station")
    tau, _ = _light_time(target_b[0], station_b[0], c_km_s)
    emission_s = reflection_s - tau
    up_residual = math.inf
    station_e = station_b
    up_iterations = 0
    for up_iterations in range(1, max_iterations + 1):
        station_e = _state(station_state_at, emission_s, "station emission")
        _check_speed(station_e, c_km_s, "station")
        leg_s, direction_u = _light_time(target_b[0], station_e[0], c_km_s)
        up_residual = (reflection_s - emission_s) - leg_s
        if abs(up_residual) <= tolerance_s:
            break
        denominator = 1.0 - float(np.dot(direction_u, station_e[1])) / c_km_s
        if not math.isfinite(denominator) or denominator <= 0.0:
            raise ValueError("Nonpositive uplink light-time derivative")
        emission_s += up_residual / denominator
    else:
        raise RadarConvergenceError(
            f"Uplink did not converge in {max_iterations} iterations; residual={up_residual:.17g} s"
        )

    if not emission_s < reflection_s < receive_s:
        raise ValueError("Solved radar events must satisfy E < B < R")

    # Implicit receive-time derivative. Algebraically combine 1 - dE/dR to
    # avoid cancellation when the range rate is small compared with c.
    nd, nu = direction_d, direction_u
    a = float(np.dot(nd, station_r[1])) / c_km_s
    b = float(np.dot(nd, target_b[1])) / c_km_s
    cc = float(np.dot(nu, target_b[1])) / c_km_s
    d = float(np.dot(nu, station_e[1])) / c_km_s
    down_den = 1.0 + b
    up_den = 1.0 - d
    if down_den <= 0.0 or up_den <= 0.0:
        raise ValueError("Nonpositive implicit derivative denominator")
    range_rate = (c_km_s / 2.0) * ((b - a) + (cc - d) + (a * cc - b * d)) / (down_den * up_den)
    range_km = (c_km_s / 2.0) * (receive_s - emission_s)
    values = (range_km, range_rate, down_residual, up_residual)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Non-finite two-way radar result")
    return RadarSolution(
        receive_s=float(receive_s),
        reflection_s=float(reflection_s),
        emission_s=float(emission_s),
        range_km=float(range_km),
        range_rate_km_s=float(range_rate),
        downlink_residual_s=float(down_residual),
        uplink_residual_s=float(up_residual),
        downlink_iterations=down_iterations,
        uplink_iterations=up_iterations,
        target_at_reflection=target_b,
        station_at_emission=station_e,
        station_at_reception=station_r,
        converged=True,
    )
