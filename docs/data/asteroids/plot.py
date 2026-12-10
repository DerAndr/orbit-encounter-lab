"""Rebuild object-page CSV tables and figures from the public result archives."""

import csv
from datetime import datetime, timedelta
import hashlib
from io import StringIO
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import dates, pyplot as plt
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).parent
BLUE, ORANGE = "#15517b", "#af4924"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.spines.right": False,
    "axes.spines.top": False, "axes.axisbelow": True, "svg.fonttype": "none",
    "svg.hashsalt": "orbit-encounter-lab-object-pages",
})


def load(name):
    return json.loads((ROOT.parent / f"{name}.json").read_bytes())


def write(name, records):
    with (ROOT / f"{name}.csv").open("w", newline="", encoding="ascii") as output:
        writer = csv.DictWriter(output, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def save(figure, name):
    output = StringIO()
    figure.savefig(output, format="svg", metadata={"Date": None}, bbox_inches="tight")
    svg = "\n".join(line.rstrip() for line in output.getvalue().split("\n"))
    (ROOT / f"{name}.svg").write_text(svg, encoding="utf-8", newline="\n")
    plt.close(figure)


def minima(name, source):
    records = [
        {"epoch_jd_tdb": row["jd_tdb"], "distance_km": row["distance_km"]}
        for row in source["all_geocentric_minima"]
    ]
    assert len(records) == {"eros": 5, "apophis": 17}[name]
    write(name + "-minima", records)
    figure, ax = plt.subplots(figsize=(7.1, 3.35), layout="constrained")
    epochs = [datetime(2000, 1, 1, 12) + timedelta(days=row["epoch_jd_tdb"] - 2451545.0)
              for row in records]
    distance = [row["distance_km"] for row in records]
    ax.scatter(epochs, distance, color=BLUE, s=28)
    reference_epochs = {row["jd_tdb"] for row in source["comparisons"] if "minus_independent_km" in row}
    picks = [i for i, row in enumerate(records) if row["epoch_jd_tdb"] in reference_epochs]
    if picks:
        ax.scatter([epochs[i] for i in picks], [distance[i] for i in picks], color=ORANGE, s=58)
        for index in picks:
            ax.annotate(str(epochs[index].year), (epochs[index], distance[index]),
                        xytext=(-10, 9), textcoords="offset points", ha="right", color=ORANGE)
    ax.xaxis.set_major_locator(dates.YearLocator(2))
    ax.xaxis.set_major_formatter(dates.DateFormatter("%Y"))
    ax.set(xlabel="Epoch (TDB)", ylabel="Minimum geocentric distance (km)", yscale="log")
    ax.grid(axis="y", alpha=0.25)
    save(figure, name + "-minima")


def optical(name, designation, cutoffs, rows):
    records = [row for row in rows if row["object"] == designation]
    write(f"{name}-optical-exposures", records)
    figure, ax = plt.subplots(figsize=(7.1, 3.45), layout="constrained")
    for (cutoff, label), marker, color in zip(cutoffs, ("o", "^"), (BLUE, ORANGE)):
        points = [row for row in records if (row["cutoff"], row["force"], row["method"])
                  == (cutoff, "newtonian", "wls")]
        assert len(points) == {"gm3": 25, "yr4": 41}[name]
        ax.scatter([int(row["observation"]) for row in points],
                   [float(row["angular_error_arcsec"]) for row in points],
                   marker=marker, s=25, color=color, label=label)
    ax.set(xlabel="Held-out observation (reception order)", ylabel="Great-circle error (arcsec)", yscale="log")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    save(figure, f"{name}-optical-errors")


def ensembles(turnover):
    os_case = turnover["os2026"]
    labels = {"newtonian": "Newtonian", "solar": "Simple solar relativity",
              "eih11": "11-body EIH", "gravity_mission": "Full gravitational model"}
    variants = [
        {"force_model": key, "trajectories": os_case["ensemble_n"],
         "hits": row["hits_in_sample"], "weighted_probability": row["estimate"],
         "standard_error": row["se"]}
        for key, row in os_case["ensemble_profiles"].items()
    ]
    write("os2026-ensemble", variants)
    fig, ax = plt.subplots(figsize=(7.1, 3.25), layout="constrained")
    ax.errorbar([row["weighted_probability"] * 1e5 for row in variants],
                [labels[row["force_model"]] for row in variants],
                xerr=[row["standard_error"] * 1e5 for row in variants], fmt="o", capsize=3, color=BLUE)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)
    ax.set(xlabel="Weighted event probability (10⁻⁵)")
    save(fig, "os2026-ensemble")

    sx55 = turnover["sx55_2022"]
    labels = {"shared": "Hit in both models", "neither": "Missed in both models",
              "loss": "Loss on model change", "gain": "Gain on model change"}
    outcomes = [{"paired_outcome": key, "count": sx55["counts"][key]} for key in labels]
    assert sum(row["count"] for row in outcomes) == sx55["n"]
    write("sx55-ensemble", outcomes)
    fig, ax = plt.subplots(figsize=(7.1, 3.25), layout="constrained")
    ax.barh([labels[row["paired_outcome"]] for row in outcomes], [row["count"] for row in outcomes], color=BLUE)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)
    ax.set(xlabel="Number of paired model trajectories")
    save(fig, "sx55-ensemble")


def main():
    minima("eros", load("everhart27_isolation_eros")["runs"][0])
    minima("apophis", load("everhart27_isolation_apophis")["nominal"])
    with (ROOT.parent / "wave3/optical-exposures.csv").open(newline="", encoding="ascii") as source:
        exposures = list(csv.DictReader(source))
    optical("gm3", "2013 GM3", (("early", "4 April"), ("late", "8 April")), exposures)
    optical("yr4", "2024 YR4", (("Y140", "Y140"), ("Y189", "Y189")), exposures)
    ensembles(load("turnover-studies"))
    manifest = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(ROOT.glob("*.csv"))}
    (ROOT / "SHA256.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="ascii", newline="\n")


if __name__ == "__main__":
    main()
