"""Optional dense-output scan for Earth-relative distance minima."""

from dataclasses import dataclass
import math
import operator


@dataclass(frozen=True)
class MinimumScan:
    offsets: tuple[float, ...]
    zero_boundaries: tuple[float, ...]
    unresolved_brackets: tuple[tuple[float, float], ...]


def scan_minima(at, h, *, subdivisions=16, xtol=2e-14):
    """Scan d(r²)/dt for strict negative-to-positive sign changes.

    at(u) supplies (x, y, z, vx, vy, vz) relative to Earth. Boundary
    zeros require evidence from neighboring steps. Finite sampling cannot
    certify completeness and zero plateaux cannot locate a unique minimum.
    """
    subdivisions = operator.index(subdivisions)
    if subdivisions < 2 or not (math.isfinite(h) and 0 < xtol < h / subdivisions):
        raise ValueError("Require subdivisions ≥ 2 and 0 < xtol < h/subdivisions")

    def radial(u):
        state = at(u)
        value = math.fsum(float(state[k]) * float(state[k + 3]) for k in range(3))
        if not math.isfinite(value):
            raise ArithmeticError(f"Nonfinite radial derivative at offset {u}")
        return value

    offsets = []
    boundaries = []
    unresolved = []
    previous = None
    for i in range(subdivisions + 1):
        u = h * (i / subdivisions)
        value = radial(u)
        if value == 0:
            if i in (0, subdivisions):
                boundaries.append(u)
            continue
        if previous is not None and previous[1] < 0 < value:
            left, right = previous[0], u
            lower, upper = left, right
            while upper - lower > xtol:
                mid = lower + (upper - lower) / 2
                if mid in (lower, upper):
                    break
                if radial(mid) <= 0:
                    lower = mid
                else:
                    upper = mid
            root = lower + (upper - lower) / 2
            probe = max(8 * xtol, 8 * math.ulp(root))
            if radial(max(left, root - probe)) < 0 < radial(min(right, root + probe)):
                offsets.append(root)
            else:
                unresolved.append((left, right))
        previous = (u, value)
    return MinimumScan(tuple(offsets), tuple(boundaries), tuple(unresolved))
