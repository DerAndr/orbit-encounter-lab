"""Configure ASSIST forces and REBOUND IAS15 on the verified kernels."""
import assist
import numpy as np
import rebound

from .assist_reference_kernel import prepare
from .model_paths import AU, PLANETS, ASTEROIDS

FORCES = ["SUN", "PLANETS", "ASTEROIDS", "EARTH_HARMONICS", "SUN_HARMONICS", "GR_EIH"]
PROFILES = {"solar": ["SUN", "PLANETS", "GR_SIMPLE"],
            "eih": ["SUN", "PLANETS", "GR_EIH"], "full": FORCES}


def state(p):
    return np.array([p.x, p.y, p.z, p.vx, p.vy, p.vz])


class Reference:
    def __init__(self, a1=0.0, a2=0.0, epsilon=1e-9, profile="full", planets=PLANETS,
                 adaptive_mode="global", min_dt=None, jd_origin=2451545.0):
        if not planets.is_file() or not ASTEROIDS.is_file():
            raise FileNotFoundError("Run orbit-lab fetch before numerical integration")
        adapted, constants = prepare(planets, ASTEROIDS.parent)
        self.ephem = assist.Ephem(str(adapted), str(ASTEROIDS))
        self.a1, self.a2, self.epsilon = a1, a2, epsilon
        self.adaptive_mode = adaptive_mode
        self.min_dt = (.001 if epsilon >= 1e-9 else .0005) if min_dt is None else min_dt
        self.forces = PROFILES[profile] + (["NON_GRAVITATIONAL"] if a1 or a2 else [])
        # A file load can succeed even if a mass could not be matched to the SPK.
        masses = [self.ephem.get_particle(i, 6000.0).m for i in range(27)]
        earth = constants["GMB"] * constants["EMRAT"] / (1 + constants["EMRAT"])
        moon = constants["GMB"] / (1 + constants["EMRAT"])
        ast_numbers = [107,1,65,511,15,31,52,10,704,7,3,2,16,87,88,4]
        expected = [constants[k] for k in ("GMS","GM1","GM2")] + [earth,moon]
        expected += [constants[f"GM{i}"] for i in range(4,10)]
        expected += [constants[f"MA{i:04d}"] for i in ast_numbers]
        np.testing.assert_allclose(masses, expected, rtol=2e-15, atol=0)
        self.asteroid_masses = dict(zip(ast_numbers, masses[11:]))
        for key in ("AU","EMRAT","RE","CLIGHT","ASUN","J2E","J3E","J4E","J2SUN"):
            np.testing.assert_equal(getattr(self.ephem,key),constants[key])
        if not np.isclose(self.ephem.AU, AU, atol=1e-6, rtol=0):
            raise ValueError("Invalid AU read from ephemeris constants")
        self.ephem.jd_ref = jd_origin

    def setup(self, t, y):
        sim = rebound.Simulation()
        sim.t = t
        sim.add(x=y[0], y=y[1], z=y[2], vx=y[3], vy=y[4], vz=y[5])
        extra = assist.Extras(sim, self.ephem)
        extra.gr_eih_sources = 11
        extra.forces = self.forces
        if self.a1 or self.a2:
            extra.particle_params = np.array([self.a1, self.a2, 0.0], dtype=float)
            extra.alpha, extra.nk, extra.nm, extra.r0 = 1.0, 0.0, 2.0, 1.0
        sim.ri_ias15.epsilon = self.epsilon
        # Published ASSIST/JPL close-approach regression uses global control and a floor.
        sim.ri_ias15.adaptive_mode = self.adaptive_mode
        assert sim.ri_ias15.adaptive_mode.lower() == self.adaptive_mode.lower()
        sim.ri_ias15.min_dt = self.min_dt
        return sim, extra

