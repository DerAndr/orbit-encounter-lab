"""Frozen 2009 Apophis initial conditions and ASSIST dense-output sampling."""

import numpy as np
from scipy.optimize import brentq

from hardware.propagate import elements_to_state
from orbit_encounter_lab.assist_reference import Reference as PackageReference, state
from orbit_encounter_lab.model_paths import AU, jd


# Losacco et al., MNRAS 479 (2018), Table 1. The epoch is TDB.
CASE2009 = dict(
    epoch=jd(2009, 6, 18),
    nominal=np.array(
        [
            0.922438242375914,
            -0.093144699837425,
            0.166982492089134,
            -0.012032857685451,
            -0.026474053361345,
            88.3150906433494,
        ]
    ),
    factor=np.diag(
        [2.29775e-8, 3.26033e-8, 7.05132e-8, 5.39528e-8, 1.83533e-8, 6.39035e-5]
    ),
)


class Reference(PackageReference):
    def states(self, epoch_jd, y, output_jds):
        times = np.asarray(output_jds, dtype=float) - self.ephem.jd_ref
        t0 = epoch_jd - self.ephem.jd_ref
        if len(times) == 0 or t0 > times[0] or np.any(np.diff(times) < 0):
            raise ValueError("Supply sorted, forward output epochs")
        # Leave headroom for IAS15 dense output to advance beyond its last query.
        if epoch_jd < jd(2004, 1, 1) or output_jds[-1] > jd(2036, 12, 1):
            raise ValueError(
                "Requested span outside the validated asteroid ephemeris interval"
            )
        sim, extra = self.setup(t0, y)
        output = []
        for t in times:
            if t != t0:
                extra.integrate_or_interpolate(t)
            output.append(state(sim.particles[0]))
        return np.array(output)

    def encounter(self, epoch_jd, y, center, spacing=0.5):
        # Absolute JD is large; refine in days relative to the nearby bracket.
        times = np.linspace(center - 100, center + 100, int(np.ceil(200 / spacing)) + 1)
        states = self.states(epoch_jd, y, times)
        times_rel = times - self.ephem.jd_ref

        def earth(t):
            return state(self.ephem.get_particle("Earth", t))

        rel = states - np.array([earth(t) for t in times_rel])
        radial = np.einsum("ij,ij->i", rel[:, :3], rel[:, 3:])
        events = [(times[j], np.linalg.norm(rel[j, :3])) for j in (0, -1)]
        for i in np.flatnonzero((radial[:-1] <= 0) & (radial[1:] >= 0)):
            start = times_rel[i]

            def relative(dt):
                sim, extra = self.setup(start, states[i])
                if dt:
                    sim.integrate(start + dt)
                return state(sim.particles[0]) - earth(start + dt)

            def derivative(dt):
                q = relative(dt)
                return q[:3] @ q[3:]

            dt = brentq(derivative, 0, times[i + 1] - times[i], xtol=2e-12)
            events.append((times[i] + dt, np.linalg.norm(relative(dt)[:3])))
        closest_jd, distance = min(events, key=lambda x: x[1])
        return {
            "jd_tdb": float(closest_jd),
            "d_km": float(distance * AU),
            "interior_minima": len(events) - 2,
            "scan_step_days": spacing,
        }


def archival_initial(ref, year, z):
    if year != 2009:
        raise ValueError("The study fixture contains the 2009 solution only")
    epoch, nominal, factor = (CASE2009[k] for k in ("epoch", "nominal", "factor"))
    sun = ref.ephem.get_particle("Sun", epoch - ref.ephem.jd_ref)
    return epoch, elements_to_state((nominal + factor @ z)[None, :], state(sun), sun.m)[
        0
    ]
