"""Retrieve and validate the kernels and native ABI headers."""
import hashlib
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from . import de441
from .model_paths import ASTEROIDS, CACHE, PLANETS

ASTEROID_URL = "https://ssd.jpl.nasa.gov/ftp/eph/small_bodies/asteroids_de441/sb441-n16.bsp"
ASSIST_COMMIT = "69e003ea075511dfdeb122c7c87787296ba08e88"
HEADERS = {
    "assist.h": "167a86ec762c56fe2c6738e19543ef98ec82d56d6d93670ca4cdd9b21e4752df",
    "forces.h": "f01c0c75e4a9592166a7e725c7b241675858bb1e7a0679eb3ee40e15ddbf258f",
    "spk.h": "7acc2ea3e6ebbebc4178bf0340faeaec1083ba6b1547b4837828c934faf06383",
}
KERNELS = {
    PLANETS: "1e98d6f2d9b756e5d02aa12a22a5edc4511e54a49d236a7baedecdfe63d3c413",
    ASTEROIDS: "fdbeb67641fb43d4ceef84880fde5ecffa2ceaa16443399fa393bbdbee22b617",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def valid(path, expected):
    return path.is_file() and digest(path) == expected


def assets():
    return {
        **KERNELS,
        **{CACHE / "assist-headers" / name: value for name, value in HEADERS.items()},
    }


def require_assets():
    for path, expected in assets().items():
        if not valid(path, expected):
            raise ValueError(f"{path.name} is missing or has the wrong SHA-256. Run orbit-lab fetch.")


def asteroid_excerpt(output):
    subprocess.run(
        [
            sys.executable, "-m", "jplephem", "excerpt", "2003/12/01", "2037/01/01",
            ASTEROID_URL, str(output),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def download_header(output):
    url = f"https://raw.githubusercontent.com/matthewholman/assist/{ASSIST_COMMIT}/src/{output.name}"
    with urlopen(url, timeout=30) as reply:
        output.write_bytes(reply.read(1_000_000))


def fetch():
    for destination, expected in assets().items():
        if valid(destination, expected):
            print(f"Verified {destination.name}")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as work:
            output = Path(work) / destination.name
            if destination == PLANETS:
                de441.rebuild(output)
            elif destination == ASTEROIDS:
                asteroid_excerpt(output)
            else:
                download_header(output)
            if not valid(output, expected):
                raise ValueError(f"{destination.name} SHA-256 mismatch: {digest(output)}")
            output.replace(destination)
        print(f"Built and verified {destination.name}")

