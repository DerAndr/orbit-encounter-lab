"""Propagate archived public GP elements to a common UTC snapshot with SGP4."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

from sgp4 import omm
from sgp4.api import Satrec, jday


GROUPS = ("starlink", "gps-ops", "glo-ops", "galileo", "stations", "geo")


def read_elements(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def read_epoch(value):
    epoch = datetime.fromisoformat(value)
    return (epoch.replace(tzinfo=timezone.utc) if epoch.tzinfo is None
            else epoch.astimezone(timezone.utc))


def select_elements(directory, instant):
    selected = []
    for group in GROUPS:
        rows = read_elements(directory / (group + ".csv"))
        rows = [row for row in rows
                if 0 <= (instant - read_epoch(row["EPOCH"])).total_seconds() <= 72 * 3600]
        if group == "starlink":
            rows.sort(key=lambda row: float(row["RA_OF_ASC_NODE"]))
            rows = [rows[len(rows) * i // 72] for i in range(72)]
        elif group == "stations":
            rows = [row for row in rows if row["NORAD_CAT_ID"] in ("25544", "48274")]
        elif group == "geo":
            rows = [row for row in rows if row["OBJECT_NAME"].startswith(
                ("GOES ", "METEOSAT-", "HIMAWARI-", "EUTELSAT ")
            )]
            rows.sort(key=lambda row: int(row["NORAD_CAT_ID"]), reverse=True)
            rows = rows[:16]
        if not rows:
            raise ValueError(f"No eligible elements for {group}")
        selected.extend({"group": group, **row} for row in rows)
    return selected


def propagate(rows, instant):
    jd, fraction = jday(instant.year, instant.month, instant.day,
                         instant.hour, instant.minute, instant.second + instant.microsecond / 1e6)
    satellites = []
    for row in rows:
        sat = Satrec()
        omm.initialize(sat, row)
        half_period = .5 / float(row["MEAN_MOTION"])

        def position(offset):
            error, xyz, _ = sat.sgp4(jd, fraction + offset)
            if error:
                raise ValueError(f"SGP4 error {error} for {row['NORAD_CAT_ID']}")
            return [round(value, 1) for value in xyz]

        path = [position(half_period * (i - 32) / 32) for i in range(65)]
        satellites.append({
            "group": row["group"],
            "id": int(row["NORAD_CAT_ID"]),
            "name": row["OBJECT_NAME"],
            "element_epoch_utc": read_epoch(row["EPOCH"]).isoformat(),
            "inclination_deg": float(row["INCLINATION"]),
            "xyz_km": path[32],
            "orbit_xyz_km": path,
        })
    return satellites


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--groups", type=Path, help="Directory of CelesTrak GP group CSV files")
    source.add_argument("--elements", type=Path, help="Previously frozen selection CSV")
    parser.add_argument("--utc", required=True, help="Common UTC epoch in ISO 8601 format")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    instant = read_epoch(args.utc)
    if args.groups:
        rows = select_elements(args.groups, instant)
        elements = args.output.with_name("elements.csv")
        with elements.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        elements = args.elements
        rows = read_elements(elements)
    data = {
        "epoch_utc": instant.isoformat(),
        "frame": "TEME",
        "units": "km",
        "elements_sha256": sha256(elements.read_bytes()).hexdigest(),
        "satellites": propagate(rows, instant),
    }
    args.output.write_text(json.dumps(data, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
                           + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
