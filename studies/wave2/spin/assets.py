"""Verify the frozen W2-D3 inputs and obtain the DE442 ephemeris assets."""
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from orbit_encounter_lab.assets import digest, valid
from orbit_encounter_lab.model_paths import CACHE

INPUTS = Path(__file__).with_name("inputs.json")
INPUTS_SHA256 = "8c7f96974d0371de7f2a655776e3f8e81bbec54a5a1dd922845d33a1f2b655ca"
DE442S = CACHE / "de442s.bsp"
DE442_ASSETS = {
    DE442S: (
        "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de442s.bsp",
        "54d97562a5b094d298b1b8eafa5a2e17e3e010ce85e1a366d07f003ad159323c",
    ),
    CACHE / "header.442": (
        "https://ssd.jpl.nasa.gov/ftp/eph/planets/ascii/de442/header.442",
        "6218da631cda46ff03b33b40b2271e4d333bde2ab66463dfa6542b7f35dc88ab",
    ),
}


def load_inputs():
    if not valid(INPUTS, INPUTS_SHA256):
        raise ValueError(f"{INPUTS.name} SHA-256 mismatch")
    return json.loads(INPUTS.read_text(encoding="utf-8"))


def require_de442_assets():
    for path, (_, expected) in DE442_ASSETS.items():
        if not valid(path, expected):
            raise ValueError(
                f"{path.name} is missing or has the wrong SHA-256. Run "
                "python -m studies.wave2.spin.yarkovsky --fetch-assets."
            )
    return DE442S


def fetch_assets():
    CACHE.mkdir(parents=True, exist_ok=True)
    for path, (url, expected) in DE442_ASSETS.items():
        if not valid(path, expected):
            with TemporaryDirectory(dir=CACHE) as temporary:
                download = Path(temporary) / path.name
                with urlopen(url, timeout=60) as response, download.open("wb") as stream:
                    copyfileobj(response, stream)
                if not valid(download, expected):
                    raise ValueError(f"{path.name} SHA-256 mismatch: {digest(download)}")
                download.replace(path)
        print(f"Verified {path.name}")
