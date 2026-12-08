"""Dynamical force profiles for the second-wave Apophis integrations."""

from orbit_encounter_lab.apophis_forces_native import apply_gate
from orbit_encounter_lab.model_paths import AU, PLANETS, jd

from .encounter import ORIGIN
from .reference import CASE2009, Reference


WINDOW = (jd(2036, 4, 14) - 100.0, jd(2036, 4, 14) + 100.0)


SLICE_SEED = 1436894


Z0_TOL = 3.5e-7


SIGMA_A0_METRES = (
    float(CASE2009["factor"][0, 0]) * AU * 1000.0
)  # ~3437.38512 m per unit z0


A1_220 = 5.0e-13


A2_220 = -2.901766637153165e-14


_MODELS = {}


def build_model(profile, strict=False):
    key = (profile, bool(strict))
    if key in _MODELS:
        return _MODELS[key]

    eps = 1e-10 if strict else 1e-9
    a1, a2 = 0.0, 0.0
    if profile in ("mission_plus_a1", "active_mission"):
        a1 = A1_220
    if profile in ("mission_plus_a2", "active_mission"):
        a2 = A2_220

    base_prof = (
        "solar"
        if profile in ("newtonian", "solar")
        else ("eih" if profile == "eih11" else "full")
    )
    ref = Reference(
        a1=a1,
        a2=a2,
        epsilon=eps,
        profile=base_prof,
        planets=PLANETS,
        adaptive_mode="global",
        jd_origin=ORIGIN,
    )

    if profile == "newtonian":
        ref.forces = ["SUN", "PLANETS"]
    elif profile == "solar":
        ref.forces = ["SUN", "PLANETS", "GR_SIMPLE"]
    elif profile == "eih11":
        ref.forces = ["SUN", "PLANETS", "GR_EIH"]
    elif profile == "eih11_ast16":
        ref.forces = ["SUN", "PLANETS", "ASTEROIDS", "GR_EIH"]
    elif profile in (
        "gravity_fixed_pole_j2",
        "gravity_mission",
        "gravity_with_sun_j2",
        "mission_plus_a1",
        "mission_plus_a2",
        "active_mission",
    ):
        dated = profile not in ("gravity_fixed_pole_j2", "gravity_with_sun_j2")
        apply_gate(ref, pole_of_date=dated)
        forces = ["SUN", "PLANETS", "ASTEROIDS", "EARTH_HARMONICS", "GR_EIH"]
        if profile == "gravity_with_sun_j2":
            forces.append("SUN_HARMONICS")
        if a1 or a2:
            forces.append("NON_GRAVITATIONAL")
        ref.forces = forces
    else:
        raise ValueError(f"Unknown profile {profile}")

    _MODELS[key] = ref
    return ref
