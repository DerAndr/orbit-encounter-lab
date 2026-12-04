"""Build an ICRF solar-system barycentric DE440s table for cubic Hermite interpolation.

Dependencies are listed in requirements.txt.
"""
import argparse
from datetime import date, timedelta
import hashlib
from pathlib import Path
import re
import shutil
import tempfile
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "ephemeris_cache"
from jplephem.spk import SPK

AU_KM = 149597870.7
DAY_S = 86400.0
STEP = 0.25
SPK_URL = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp"
SPK_SHA = "c1c7feeab882263fc493a9d5a5b2ddd71b54826cdf65d8d17a76126b260a49f2"
GM_URL = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/gm_de440.tpc"
GM_SHA = "924ddf4fb9ead9fe8a1aa55780bcabde40b09d00065d58226e24b68d8092f140"
NAMES = ("Sun", "Mercury", "Venus", "Earth", "Moon", "Mars", "Jupiter",
         "Saturn", "Uranus", "Neptune")
IDS = (10, 199, 299, 399, 301, 4, 5, 6, 7, 8)
PARENTS = (0, 1, 2, 3, 3, 0, 0, 0, 0, 0)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cached_file(name, url, expected):
    CACHE.mkdir(exist_ok=True)
    target = CACHE / name
    if target.is_file() and digest(target) == expected:
        return target
    with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as file:
        tmp = Path(file.name)
    try:
        with urlopen(url, timeout=60) as response, tmp.open("wb") as file:
            shutil.copyfileobj(response, file)
        if digest(tmp) != expected:
            raise ValueError(f"{url} SHA-256 differs from pinned value")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def evaluate(kernel, t):
    pos = np.empty((len(t), len(IDS), 3))
    vel = np.empty_like(pos)
    for j, (parent, body) in enumerate(zip(PARENTS, IDS)):
        r, v = kernel[parent, body].compute_and_differentiate(t)
        if parent:
            rb, vb = kernel[0, parent].compute_and_differentiate(t)
            r += rb
            v += vb
        pos[:, j] = r.T / AU_KM
        vel[:, j] = v.T / AU_KM
    return pos, vel


def read_gm(path):
    raw = re.findall(r"^\s*BODY(\d+)_GM\s*=\s*\(\s*([\d.ED+-]+)", path.read_text(), re.M)
    gm = {int(code): float(val.replace("D", "E")) for code, val in raw}
    if not np.isclose(gm[399] + gm[301], gm[3], rtol=1e-14, atol=0):
        raise ValueError("Earth and Moon gravitational parameters do not sum to EMB")
    return np.array([gm[i] for i in IDS]) * DAY_S**2 / AU_KM**3


def jd_midnight(d):
    return 2451544.5 + (d - date(2000, 1, 1)).days


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2004, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2036, 8, 1),
                        help="Last calendar date in TDB, inclusive for the whole day")
    parser.add_argument("--output", type=Path, default=ROOT / "de440s_025d.npz")
    args = parser.parse_args()
    if args.end < args.start:
        parser.error("--end must be on or after --start")
    t = np.arange(jd_midnight(args.start), jd_midnight(args.end + timedelta(days=1)) + STEP, STEP)
    spk = cached_file("kernel-de440s.bsp", SPK_URL, SPK_SHA)
    gm = cached_file("gm_snapshot.tpc", GM_URL, GM_SHA)
    mu = read_gm(gm)
    with SPK.open(str(spk)) as kernel:
        pos, vel = evaluate(kernel, t)
        # Compare interpolation with direct SPK evaluation at every interval midpoint.
        true_pos, _ = evaluate(kernel, t[:-1] + STEP / 2)
    mid = (pos[:-1] + pos[1:]) / 2 + STEP * (vel[:-1] - vel[1:]) / 8
    err_km = np.linalg.norm(mid - true_pos, axis=2).max(axis=0) * AU_KM
    ranges = np.linalg.norm(pos[:, 3] - pos[:, 4], axis=1) * AU_KM
    if not (np.isfinite(vel).all() and np.isfinite(pos).all()
            and ranges.min() > 350000 and ranges.max() < 410000):
        raise ValueError("Earth-Moon or finite-state check failed")

    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        with tmp.open("wb") as stream:
            np.savez(stream, t=t, pos=pos, vel=vel, mu=mu, names=NAMES, naif_ids=IDS,
                     frame="ICRF; SSB; geometric", time_scale="TDB", length_unit="AU",
                     time_unit="day", spk_url=SPK_URL, spk_sha256=SPK_SHA, gm_url=GM_URL,
                     gm_sha256=GM_SHA, midpoint_max_err_km=err_km)
        tmp.replace(args.output)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"{args.output} SHA256={digest(args.output)}")
    print(f"JD {t[0]} .. {t[-1]}, {len(t)} nodes; Earth-Moon {ranges.min():.2f} .. {ranges.max():.2f} km")
    print("Maximum midpoint Hermite position errors in km:", dict(zip(NAMES, err_km.tolist())))


if __name__ == "__main__":
    main()
