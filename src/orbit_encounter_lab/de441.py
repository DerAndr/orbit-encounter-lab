"""Extract original Type 2 records from NAIF DE441 with bounded HTTP requests."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import struct
from time import sleep
from urllib.request import Request, urlopen

import numpy as np
from jplephem.daf import DAF

from .model_paths import DATA

URL = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de441_part-2.bsp"
SOURCE_BYTES = 1656830976

# 2003-01-01 .. 2038-01-01 TDB, includes Reference's J2000+6000 mass audit.
JDS = (2452640.5, 2465424.5)


def fetch(first, stop):
    size = stop-first
    if not 0 < size < 4*1024**2:
        raise ValueError(f"Unexpected Range size {size}")
    req = Request(f"{URL}?range={first}-{stop-1}", headers={"Range": f"bytes={first}-{stop-1}"})
    for attempt in range(3):
        try:
            with urlopen(req, timeout=30) as reply:
                if reply.status != 206 or reply.headers["Content-Range"] != f"bytes {first}-{stop-1}/{SOURCE_BYTES}":
                    raise ValueError("Remote server returned an unexpected source or range")
                data = reply.read(size+1)
            if len(data) != size:
                raise ValueError("Truncated source range")
            return data, {"first_byte": first, "stop_byte_exclusive": stop, "sha256": sha256(data).hexdigest()}
        except OSError:
            if attempt == 2:
                raise
            sleep(1)


def segment(item):
    name, v = item
    _, _, target, _, frame, typ, start, end = v
    if frame != 1 or typ != 2:
        raise ValueError("Expected J2000 Type 2 SPK in DE441")
    directory, directory_meta = fetch((end-4)*8, end*8)
    init, intlen, r, count = struct.unpack("<4d", directory)
    size, n = int(r), int(count)
    if size*n+4 != end-start+1 or size < 5:
        raise ValueError("Invalid source record layout")
    t1,t2 = [(t-2451545.)*86400. for t in JDS]
    i,j = int((t1-init)//intlen), int((t2-init)//intlen)+1
    if not 0 <= i < j <= n:
        raise ValueError("Requested range exceeds original segment")
    record, record_meta = fetch(8*(start-1+i*size), 8*(start-1+j*size))
    data = record + struct.pack("<4d", init+i*intlen, intlen, size, j-i)
    return name, (t1,t2,*v[2:]), data, {"target_naif": target, "directory": directory_meta,
                                         "coefficients": record_meta, "records": j-i}


def rebuild(output):
    first, first_meta = fetch(0, 1024)
    fward, bward = struct.unpack_from("<ii", first, 76)
    if not fward == bward == 62:
        raise ValueError("Source DAF summary layout changed")
    prefix, prefix_meta = fetch(1024, (fward+1)*1024)
    source = DAF(BytesIO(first+prefix))
    if "lunar ephemeris DE441" not in source.comments():
        raise ValueError("Wrong DE source")
    entries = list(source.summaries())
    with ThreadPoolExecutor(max_workers=4) as pool:
        arrays = list(pool.map(segment, entries))
    metadata = []
    out = BytesIO(first+prefix)
    d = DAF(out)
    d.write_record(fward, bytes(1024))
    d.write_record(fward+1, b" "*1024)
    d.free = (fward+1)*128+1
    d.write_file_record()
    for name,v,data,meta in arrays:
        d.add_array(name,v,np.frombuffer(data,dtype="<f8"))
        metadata.append(meta)
    buf = out.getvalue()
    buf += bytes(-len(buf)%1024)
    # Verify the new DAF contains the exact downloaded coefficient bytes.
    for (_,v),meta in zip(DAF(BytesIO(buf)).summaries(), metadata, strict=True):
        coeff = buf[(v[-2]-1)*8:(v[-1]-4)*8]
        if sha256(coeff).hexdigest() != meta["coefficients"]["sha256"]:
            raise AssertionError("Subset coefficients differ from original record bytes")
    digest = sha256(buf).hexdigest()
    if digest != "1e98d6f2d9b756e5d02aa12a22a5edc4511e54a49d236a7baedecdfe63d3c413":
        raise ValueError(f"DE441 extraction differs from the verified subset: {digest}")
    expected = json.loads((DATA / "de441-manifest.json").read_bytes())
    if (expected["header"] != first_meta or expected["source_metadata"] != prefix_meta
            or expected["segments"] != metadata):
        raise ValueError("DE441 source byte ranges differ from the frozen manifest")
    output.write_bytes(buf)
