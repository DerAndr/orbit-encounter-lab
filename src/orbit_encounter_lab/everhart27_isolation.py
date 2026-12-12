"""Polynomial isolation for Everhart dense output (Biscani & Izzo, 2022).

Their Collins–Akritas algorithm applies Descartes' rule after transforming an
interval to the positive half-line. The transformed coefficients have the
signs of the Bernstein coefficients on the interval: the binomial factors
are positive. Here a cached power-to-Bernstein conversion and de Casteljau
subdivision implement the same root-count principle. Brackets with one sign
variation are polished against the original dense state and ephemeris.

The event polynomial is formed from the Nyström dense state and each DE441
SPK record on its portion of the accepted step. In heyoka, event series also
inform timestep selection. This locator leaves accepted steps unchanged.
Limits include integrator error, ephemeris model error, and FP arithmetic.
Agreement checks and the coefficient roundoff guard are numerical diagnostics.
DOI: 10.1093/mnras/stac1092, sections 3.1, 3.3, 4.1 and 6.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
import struct

import numpy as np
from numpy.polynomial import polynomial as poly
from numpy.polynomial.chebyshev import cheb2poly, chebder, chebvander
from scipy.optimize import brentq


_EPS = np.finfo(float).eps
_XTOL = 8 * _EPS


@dataclass(frozen=True)
class EventCandidate:
    fraction: float
    direction: str
    bracket: tuple[float, float]


@dataclass(frozen=True)
class IsolationResult:
    candidates: tuple[EventCandidate, ...]
    unresolved: tuple[tuple[float, float, str], ...]
    stats: dict


@lru_cache(maxsize=64)
def _power_to_bernstein(degree):
    return np.array([[math.comb(k, j) / math.comb(degree, j) if j <= k else 0.
                      for j in range(degree + 1)] for k in range(degree + 1)])


def _split_bernstein(coef, fraction):
    work = coef.copy()
    left = coef.copy()
    right = coef.copy()
    for i in range(1, len(coef)):
        work = (1. - fraction) * work[:-1] + fraction * work[1:]
        left[i] = work[0]
        right[-i-1] = work[-1]
    return left, right


def _merge_unresolved(intervals):
    merged = []
    for lo, hi, reason in sorted(intervals):
        if merged and merged[-1][2] == reason and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]), reason)
        else:
            merged.append((lo, hi, reason))
    return tuple(merged)


def _direction(sign_after):
    return "minimum" if sign_after > 0 else "maximum"


def isolate_polynomial(coefficients, *, initially_owns_left=True, error=0.):
    """Isolate signed simple roots of an ascending power series on [0, 1].

    Exact endpoint zeros are factored for open-interval counting. Multiple
    roots and sign-indeterminate clusters are returned as unresolved regions.
    """
    coef = np.trim_zeros(np.asarray(coefficients, dtype=float), "b")
    if len(coef) == 0:
        return IsolationResult((), ((0., 1., "identically_zero"),), {"subdivisions": 0})
    if not np.all(np.isfinite(coef)) or not math.isfinite(error):
        return IsolationResult((), ((0., 1., "nonfinite_polynomial"),), {"subdivisions": 0})

    # A power-series interval enclosure is linear in degree and suffices for
    # most distant steps. Include cancellation in subsequent sign decisions.
    l1 = float(np.sum(np.abs(coef)))
    band = 4 * _EPS * l1 + error
    if abs(coef[0]) > (l1 - abs(coef[0])) + band:
        return IsolationResult((), (), {"subdivisions": 0, "power_exclusions": 1})
    events = []
    unresolved = []
    left_order = next(i for i, c in enumerate(coef) if c != 0.)
    coef = coef[left_order:]
    right_order = 0
    while len(coef) > 1 and math.fsum(coef) == 0.:
        # p = (1-x) q, where q consists of the prefix sums of p.
        coef = np.asarray([math.fsum(coef[:i]) for i in range(1, len(coef))])
        right_order += 1
    if left_order and initially_owns_left:
        if left_order == 1 and abs(coef[0]) > band:
            events.append(EventCandidate(0., _direction(coef[0]), (0., 0.)))
        else:
            unresolved.append((0., 0., "degenerate_boundary"))
    if right_order:
        sign_before = math.fsum(coef)
        if right_order == 1 and abs(sign_before) > band:
            events.append(EventCandidate(1., _direction(-sign_before), (1., 1.)))
        else:
            unresolved.append((1., 1., "degenerate_boundary"))

    b = _power_to_bernstein(len(coef) - 1) @ coef
    stack = [(0., 1., b, 0)]
    subdivisions = 0
    while stack:
        lo, hi, b, depth = stack.pop()
        if np.min(b) > band or np.max(b) < -band:
            continue
        if np.max(np.abs(b)) <= band or depth >= 40 or subdivisions >= 1024:
            unresolved.append((lo, hi, "indeterminate_polynomial"))
            continue

        opposite_endpoints = ((b[0] < -band and b[-1] > band)
                              or (b[-1] < -band and b[0] > band))
        if opposite_endpoints:
            positive = b > band
            negative = b < -band
            # A zero between opposite signs does not increase variation.
            known = np.flatnonzero(positive | negative)
            signs = positive[known]
            changes = np.flatnonzero(signs[1:] != signs[:-1])
            gaps = np.flatnonzero(np.diff(known) > 1)
            one_variation = (len(changes) == 1
                             and all(i == changes[0] and known[i+1] - known[i] == 2
                                     for i in gaps))
            diff = np.diff(b)
            monotone = np.all(diff > 2 * band) or np.all(diff < -2 * band)
            if one_variation or monotone:
                root = brentq(lambda x: poly.polyval(x, coef), lo, hi, xtol=_XTOL)
                events.append(EventCandidate(root, _direction(b[-1]), (lo, hi)))
                continue

        fraction = .5
        left, right = _split_bernstein(b, fraction)
        if abs(left[-1]) <= band:
            # Avoid putting an otherwise simple root exactly on a split.
            for alternative in (.4375, .5625, .375, .625, .25, .75):
                ls, rs = _split_bernstein(b, alternative)
                if abs(ls[-1]) > abs(left[-1]):
                    fraction, left, right = alternative, ls, rs
                if abs(left[-1]) > band:
                    break
        mid = lo + fraction * (hi - lo)
        stack.extend(((mid, hi, right, depth + 1), (lo, mid, left, depth + 1)))
        subdivisions += 1
    return IsolationResult(tuple(sorted(events, key=lambda e: e.fraction)),
                           _merge_unresolved(unresolved), {"subdivisions": subdivisions})


@lru_cache(maxsize=16)
def _dense_matrix(poly_basis):
    return np.asarray(poly_basis, dtype=float).T


def dense_state_coefficients(poly_basis, accelerations, start, h):
    """Convert Radau stage accelerations to state powers of fraction u/h."""
    matrix = _dense_matrix(tuple(map(tuple, poly_basis)))
    degree = len(matrix)
    # The Lagrange basis sums to one. Removing the constant acceleration
    # before mixing large power coefficients reduces cancellation.
    acceleration = accelerations[0]
    ac = matrix @ (accelerations - acceleration)
    ac[0] = acceleration
    coef = np.zeros((degree + 2, 6))
    coef[0] = start
    coef[1, :3] = h * start[3:]
    degrees = np.arange(1, degree + 1)[:, None]
    velocity = h * ac / degrees
    coef[1:-1, 3:] = velocity
    coef[2:, :3] = h * velocity / (degrees + 1)
    return coef


@lru_cache(maxsize=64)
def _binomial_basis(size):
    return np.asarray([[math.comb(k, j) if k >= j else 0.
                        for k in range(size)] for j in range(size)])


def _rebase_power(coef, offset, scale):
    if offset == 0. and scale == 1.:
        return coef
    if offset == 0.:
        return coef * (scale ** np.arange(len(coef)))[:, None]
    degree = np.arange(len(coef))
    offset_power = offset ** np.maximum(degree[None, :] - degree[:, None], 0)
    return ((_binomial_basis(len(coef)) * offset_power) @ coef) * (scale ** degree)[:, None]


@lru_cache(maxsize=32)
def _cheb_to_power(size):
    identity = np.eye(size)
    return np.column_stack([np.pad(p, (0, size - len(p)))
                            for p in (cheb2poly(row) for row in identity)])


class EarthSPK:
    """Earth state from the frozen little-endian type-2 DE441 SPK records."""

    def __init__(self, path, *, au):
        raw = Path(path).read_bytes()
        if (raw[:8], raw[88:96], struct.unpack_from("<ii", raw, 8)) != (
                b"DAF/SPK ", b"LTL-IEEE", (2, 6)):
            raise ValueError("Expected a little-endian DAF/SPK file")
        data = np.frombuffer(raw, dtype="<f8")
        self.records = {}
        block = struct.unpack_from("<i", raw, 76)[0]
        while block:
            base = (block - 1) * 1024
            block, _previous, count = map(int, struct.unpack_from("<ddd", raw, base))
            for i in range(count):
                begin, end, target, center, frame, kind, i0, i1 = struct.unpack_from(
                    "<dd6i", raw, base + 24 + 40 * i)
                if (center, target) not in ((0, 3), (3, 399)):
                    continue
                if frame != 1 or kind != 2 or target in self.records:
                    raise ValueError("Expected one ICRF type-2 Earth/EMB SPK segment each")
                epoch, interval, size, n = data[i1-4:i1]
                records = data[i0-1:i1-4].reshape(int(n), int(size))
                cheb = records[:, 2:].reshape(len(records), 3, -1).transpose(0, 2, 1) / au
                velocity = chebder(cheb, axis=1) * (86400. / records[:, 1, None, None])
                powers = _cheb_to_power(cheb.shape[1])
                coef = np.concatenate((powers @ cheb, powers[:, :-1] @ velocity), axis=2)
                self.records[target] = (begin / 86400., end / 86400., epoch / 86400.,
                                        interval / 86400., records[:, 0] / 86400.,
                                        records[:, 1] / 86400., coef)
        if self.records.keys() != {3, 399}:
            raise ValueError("SPK does not contain both 0→3 and 3→399")

    def pieces(self, epoch_jd, clock, h):
        """Return (left, right, Earth coefficients in local fraction) pieces."""
        start = (epoch_jd - 2451545.) + clock
        edges = {0., 1.}
        for begin, end, epoch, interval, _, _, _ in self.records.values():
            if start < begin or start + h > end:
                raise ValueError("Step outside the frozen Earth ephemeris")
            first_knot = math.floor((start - epoch) / interval) + 1
            last_knot = math.ceil((start + h - epoch) / interval)
            for i in range(first_knot, last_knot):
                offset = ((2451545. + epoch + i * interval) - epoch_jd) - clock
                if 0. < offset < h:
                    edges.add(offset / h)
        ordered = sorted(edges)
        pieces = []
        for lo, hi in zip(ordered, ordered[1:]):
            terms = []
            for _, _, epoch, interval, mids, radii, coef in self.records.values():
                idx = math.floor(((start - epoch) + h * ((lo + hi) / 2)) / interval)
                idx = min(idx, len(coef) - 1)
                z0 = (((epoch_jd - (2451545. + mids[idx])) + clock) + h * lo) / radii[idx]
                terms.append(_rebase_power(coef[idx], z0, h * (hi - lo) / radii[idx]))
            pieces.append((lo, hi, _combine(*terms)))
        return pieces


def _combine(a, b, sign=1.):
    result = np.zeros((max(len(a), len(b)), a.shape[1]))
    result[:len(a)] = a
    result[:len(b)] += sign * b
    return result
@lru_cache(maxsize=8)
def _fit_setup(degree):
    x = (1. - np.cos(np.pi * np.arange(degree + 1) / degree)) / 2.
    return x, np.linalg.inv(chebvander(2. * x - 1., degree))


def _fit_state(at):
    x, inverse = _fit_setup(16)
    _, coarse_inverse = _fit_setup(8)
    rv = np.array([at(float(u)) for u in x])
    chord = rv[0] + x[:, None] * (rv[-1] - rv[0])
    residual = rv - chord
    fine = inverse @ residual
    coarse = coarse_inverse @ residual[::2]
    delta = fine.copy()
    delta[:len(coarse)] -= coarse
    estimate = np.sum(np.abs(delta), axis=0)
    for check_x in (.13, .33, .61, .87):
        fit = rv[0] + check_x * (rv[-1] - rv[0])
        fit += np.polynomial.chebyshev.chebval(2. * check_x - 1., fine)
        estimate = np.maximum(estimate, np.abs(fit - at(check_x)))
    # Discard trailing Chebyshev coefficients indistinguishable from sample
    # rounding before the potentially ill-conditioned conversion to powers.
    budget = 32 * _EPS * np.max(np.abs(rv), axis=0)
    while len(fine) > 1 and np.all(np.abs(fine[-1]) <= budget):
        estimate += np.abs(fine[-1])
        fine = fine[:-1]
    coef = np.zeros((max(2, len(fine)), 6))
    coef[:len(fine)] = _rebase_power(_cheb_to_power(len(fine)) @ fine, -1., 2.)
    coef[0] += rv[0]
    coef[1] += rv[-1] - rv[0]
    return coef, estimate


def _radial_coefficients(relative):
    return sum(np.convolve(relative[:, i], relative[:, i+3]) for i in range(3))


def _event_error(relative, state_error):
    bound = np.sum(np.abs(relative), axis=0)
    return float(bound[:3] @ state_error[3:] + state_error[:3] @ bound[3:]
                 + state_error[:3] @ state_error[3:])


def isolate_step(asteroid_at, earth_at, h, *, initially_owns_left=False,
                 endpoint_relative=None, asteroid_coefficients=None, earth_pieces=None):
    """Locate Earth-relative extrema in one accepted step.

    Callbacks use days since the step start and return AU and AU/day states.
    Earth pieces, when supplied, span the step in normalized fractions and
    contain state power coefficients in the normalized local piece fraction.
    The callable-only mode estimates model discrepancies with nested
    Chebyshev fits and held-out comparisons. This is finite sampling of
    approximation error, superseded by direct SPK polynomials in the lab.
    """
    if h <= 0. or not math.isfinite(h):
        raise ValueError("Expected finite positive step duration")
    states = {}
    if endpoint_relative is not None:
        states.update(zip((0., 1.), endpoint_relative))
    stats = dict(earth_queries=0, pieces=0, subdivisions=0, power_exclusions=0,
                 max_position_disagreement_au=0., max_velocity_disagreement_au_per_day=0.)

    def at(fraction):
        if fraction not in states:
            u = h * fraction
            states[fraction] = np.asarray(asteroid_at(u)) - np.asarray(earth_at(u))
            stats["earth_queries"] += 1
        return states[fraction]

    def earth_sample(fraction):
        if fraction in states:
            return np.asarray(asteroid_at(h * fraction)) - states[fraction]
        u = h * fraction
        earth = np.asarray(earth_at(u))
        states[fraction] = np.asarray(asteroid_at(u)) - earth
        stats["earth_queries"] += 1
        return earth

    def radial(fraction):
        state = at(fraction)
        return float(state[:3] @ state[3:])

    exact_model = asteroid_coefficients is not None and earth_pieces is not None
    stats["coefficient_source"] = "dense_spk" if exact_model else "sampled"
    if exact_model:
        models = [(lo, hi,
                   _combine(_rebase_power(asteroid_coefficients, lo, hi-lo), earth, -1.),
                   np.zeros(6)) for lo, hi, earth in earth_pieces]
    elif asteroid_coefficients is not None:
        earth, residual = _fit_state(earth_sample)
        relative = _combine(asteroid_coefficients, earth, -1.)
        models = [(0., 1., relative, residual)]
    else:
        relative, residual = _fit_state(at)
        models = [(0., 1., relative, residual)]

    events = []
    unresolved = []
    prev_approx_end = None
    for piece_index, (lo, hi, relative, residual) in enumerate(models):
        stats["pieces"] += 1
        width = hi - lo
        for x in (0., .5, 1.):
            actual = at(lo + width * x)
            fitted = poly.polyval(x, relative)
            residual = np.maximum(residual, np.abs(fitted - actual))
        stats["max_position_disagreement_au"] = max(
            stats["max_position_disagreement_au"], float(np.max(residual[:3])))
        stats["max_velocity_disagreement_au_per_day"] = max(
            stats["max_velocity_disagreement_au_per_day"], float(np.max(residual[3:])))
        g = _radial_coefficients(relative)
        error = 2. * _event_error(relative, residual)
        g_start, g_end = radial(lo), radial(hi)
        snap = error + 16 * _EPS * np.sum(np.abs(g))
        if g_start == 0. and abs(g[0]) <= snap:
            g[0] = 0.
        if g_end == 0. and abs(math.fsum(g)) <= snap:
            g = np.append(g, -math.fsum(g))
        if prev_approx_end is not None:
            if ((prev_approx_end < 0. < g[0]) or (g[0] < 0. < prev_approx_end)):
                unresolved.append((lo, lo, "ephemeris_knot_sign_disagreement"))
        prev_approx_end = math.fsum(g)
        result = isolate_polynomial(g, initially_owns_left=lo == 0. and initially_owns_left,
                                    error=error)
        for key in ("subdivisions", "power_exclusions"):
            stats[key] += result.stats.get(key, 0)
        for left, right, reason in result.unresolved:
            unresolved.append((lo + width * left, lo + width * right, reason))
        for candidate in result.candidates:
            a, b = (lo + width * v for v in candidate.bracket)
            ga, gb = radial(a), radial(b)
            if a == b:
                if ga != 0.:
                    unresolved.append((a, b, "endpoint_disagreement"))
                    continue
                if lo < a == hi < 1.:
                    next_hi = models[piece_index + 1][1]
                    probe = min(width, next_hi-hi) * 2.**-20
                    before, after = radial(a-probe), radial(a+probe)
                    crossing = (before < 0. < after if candidate.direction == "minimum"
                                else after < 0. < before)
                    if not crossing:
                        unresolved.append((a, b, "knot_orientation_disagreement"))
                        continue
                events.append(EventCandidate(a, candidate.direction, (a, b)))
                continue
            minimum = candidate.direction == "minimum"
            model_root = lo + width * candidate.fraction
            crossing = ga < 0. < gb if minimum else gb < 0. < ga
            # Endpoint zeros are owned separately. They must not be used as
            # the opposite side of an interior root's refinement bracket.
            if not crossing and (ga == 0. or gb == 0.):
                left = .5 * (a + model_root)
                right = .5 * (model_root + b)
                gl, gr = radial(left), radial(right)
                if minimum:
                    crossing = gl < 0. < gr
                else:
                    crossing = gr < 0. < gl
                if crossing:
                    a, b = left, right
            if crossing:
                root = brentq(radial, a, b, xtol=_XTOL)
                derivative = abs(poly.polyval(candidate.fraction, poly.polyder(g)))
                slope_tolerance = 4. * (error + 16 * _EPS * np.sum(np.abs(g)))
                shift_limit = width * slope_tolerance / derivative if derivative else 0.
                if abs(root - model_root) <= max(shift_limit, 32 * _EPS):
                    events.append(EventCandidate(root, candidate.direction, (a, b)))
                else:
                    unresolved.append((a, b, "root_shift_disagreement"))
            else:
                unresolved.append((a, b, "bracket_sign_disagreement"))
    return IsolationResult(tuple(events), _merge_unresolved(unresolved), stats)
