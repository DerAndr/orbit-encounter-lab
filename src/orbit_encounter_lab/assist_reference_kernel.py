"""Repack only DAF comment records for ASSIST's SPK constant parser (issue at block boundaries)."""
import hashlib
import re
import struct
import tempfile
from pathlib import Path


def prepare(path, cache):
    raw = Path(path).read_bytes()
    if raw[88:96] != b"LTL-IEEE":
        raise ValueError("This adapter expects a little-endian DAF/SPK")
    first = struct.unpack_from("<i", raw, 76)[0]
    blocks = first - 2
    comments = b"".join(raw[i*1024:i*1024+1000] for i in range(1, first-1))
    lines = comments.split(b"\x04", 1)[0].replace(b"\x00", b"\n").decode("ascii")
    heading = "Initial conditions and constants used for integration:"
    constants = {}
    if heading in lines:
        section = lines.split(heading, 1)[1]
        pairs = re.findall(r"^\s*(\w+)\s+([-+.\d]+[eEdD][-+]?\d+|[-+.\d]+)\s*$", section, re.M)
    elif "DE442" in lines:
        hp = cache / "header.442"
        data = hp.read_bytes()
        if hashlib.sha256(data).hexdigest() != "6218da631cda46ff03b33b40b2271e4d333bde2ab66463dfa6542b7f35dc88ab":
            raise ValueError("DE442 JPL header hash mismatch")
        groups = re.split(r"GROUP\s+(\d+)", data.decode("ascii"))
        groups = dict(zip(groups[1::2], groups[2::2]))
        n1, *labels = groups["1040"].split()
        n2, *values = groups["1041"].split()
        if not len(labels) == len(values) == int(n1) == int(n2):
            raise ValueError("Inconsistent DE442 header dimensions")
        pairs = list(zip(labels, values))
    else:
        raise ValueError(f"No supported constants section in {path}")
    for k, v in pairs:
        if k.startswith(("GM", "MA")) or k in ("AU","EMRAT","J2E","J3E","J4E","J2SUN","RE","CLIGHT","ASUN"):
            constants[k] = v
    names = ("GMS","GM1","GM2","GMB","GM4","GM5","GM6","GM7","GM8","GM9","AU",
             "EMRAT","J2E","J3E","J4E","J2SUN","RE","CLIGHT","ASUN")
    missing = set(names) - constants.keys()
    if missing:
        raise ValueError(f"Missing integration constants in {path}: {sorted(missing)}")
    header = [heading] + [f"{k} {v}" for k,v in constants.items()]
    records, current = [], bytearray()
    for line in header:
        entry = line.encode() + b"\0"
        if len(current) + len(entry) > 975:
            records.append(current)
            current = bytearray()
        current.extend(entry)
    records.append(current + b"\x04")
    if len(records) > blocks:
        raise ValueError("Insufficient DAF comment area")
    records.extend([b""] * (blocks - len(records)))
    comments = b"".join(bytes(r).ljust(1000, b" ") + b"\0"*24 for r in records)
    assert len(comments) == blocks * 1024
    adapted = raw[:1024] + comments + raw[1024*(first-1):]
    checksum = hashlib.sha256(adapted).hexdigest()
    target = cache / f"assist-{checksum[:16]}.bsp"
    if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != checksum:
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as buffer:
            buffer.write(adapted)
            tmp = Path(buffer.name)
        tmp.replace(target)
    return target, {k:float(v.replace("D","E").replace("d","e")) for k,v in constants.items()}
