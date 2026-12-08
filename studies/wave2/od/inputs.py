"""Verify the frozen observation and calibration files used by W2-D1 and W2-D2."""

import hashlib
import json
from pathlib import Path


DATA = Path(__file__).with_name("data")


def verify_fixtures():
    manifest = json.loads((DATA / "sha256.json").read_text(encoding="utf-8"))
    for name, sha256 in manifest.items():
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != sha256:
            raise ValueError(f"W2-D1/D2 input digest mismatch: {name}")
    return manifest


def read_calibration():
    return json.loads((DATA / "calibration.json").read_text(encoding="utf-8"))
