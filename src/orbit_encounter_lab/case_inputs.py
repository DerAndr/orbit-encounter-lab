"""Prepare the covariance-epoch initial state and archived CAD comparisons."""
from decimal import Decimal
import json

from .assist_reference import state
from .model_paths import DATA, SRC

ORIGIN = 2462240.5


def published():
    archive = json.loads((DATA / "apophis_eph_cad_all.json").read_bytes())
    rows = [dict(zip(archive["fields"], values)) for values in archive["data"]]
    earth = json.loads((DATA / "apophis_cad.json").read_bytes())
    rows += [
        {**dict(zip(earth["fields"], values)), "body": "Earth"}
        for values in earth["data"] if "2036-Mar" in values[3]
    ]
    return rows


def start_state(solution, model):
    sun = model.ephem.get_particle("Sun", solution.epoch - model.ephem.jd_ref)
    covariance = json.loads(SRC.read_bytes())["orbit"]["covariance"]
    perihelion = next(value["value"] for value in covariance["elements"] if value["name"] == "tp")
    assert solution.nominal_dt_days == float(Decimal(covariance["epoch"]) - Decimal(perihelion))
    heliocentric = solution.heliocentric(solution.mean, sun.m, tp_offset_days=0.0)
    return heliocentric, heliocentric + state(sun), sun.m
