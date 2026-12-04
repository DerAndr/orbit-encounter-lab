"""Paths for frozen small inputs and locally generated ephemerides."""
from datetime import date
import os
from pathlib import Path

DATA = Path(__file__).resolve().with_name("data")
CACHE = Path(
    os.environ.get(
        "ORBIT_LAB_CACHE",
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "orbit-encounter-lab",
    )
).expanduser().resolve()
PLANETS = CACHE / "apophis_eph_de441.bsp"
ASTEROIDS = CACHE / "sb441_2003_2037.bsp"
SRC = DATA / "apophis_sbdb.json"
EROS = DATA / "eros_sbdb.json"
EROS_CAD = DATA / "eros_cad.json"
AU = 149597870.7


def jd(y, m, d):
    return 2451544.5 + (date(y, m, d) - date(2000, 1, 1)).days
