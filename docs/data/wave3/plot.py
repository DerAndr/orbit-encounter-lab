"""Rebuild the four published figures from the accompanying CSV tables."""

import csv
from io import StringIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).parent
BLUE, ORANGE, GRAY = "#15517b", "#af4924", "#626c76"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.spines.right": False,
    "axes.spines.top": False, "axes.labelcolor": "#17273a", "axes.titleweight": "bold",
    "text.color": "#17273a", "axes.axisbelow": True, "svg.fonttype": "none",
    "svg.hashsalt": "orbit-encounter-lab-wave3",
})


def table(name):
    with (ROOT / f"{name}.csv").open(newline="", encoding="ascii") as source:
        return list(csv.DictReader(source))


def save(figure, name):
    output = StringIO()
    figure.savefig(output, format="svg", metadata={"Date": None}, bbox_inches="tight")
    svg = "\n".join(line.rstrip() for line in output.getvalue().split("\n"))
    (ROOT / f"{name}.svg").write_text(svg, encoding="utf-8", newline="\n")
    plt.close(figure)


def errors():
    rows = table("optical-exposures")
    figure, axes = plt.subplots(2, 1, figsize=(7.1, 6), layout="constrained")
    for ax, obj, cutoffs in zip(axes, ("2013 GM3", "2024 YR4"), (("early", "late"), ("Y140", "Y189"))):
        for cutoff, marker, color in zip(cutoffs, ("o", "^"), (BLUE, ORANGE)):
            points = [row for row in rows if (row["object"], row["cutoff"], row["force"], row["method"])
                      == (obj, cutoff, "newtonian", "wls")]
            ax.scatter([int(row["observation"]) for row in points],
                       [float(row["angular_error_arcsec"]) for row in points], marker=marker, s=22,
                       color=color, label=f"{'Early' if cutoff == cutoffs[0] else 'Late'} cutoff")
        ax.set(title=obj, xlabel="Held-out observation (reception order)",
               ylabel="Great-circle error (arcsec)", yscale="log")
        ax.legend(loc="best", frameon=False, ncol=2)
        ax.grid(axis="y", alpha=0.25)
    save(figure, "optical-errors")


def affine():
    rows = {row["rule"]: row for row in table("gm3-affine-scores")}
    figure, ax = plt.subplots(figsize=(7.1, 2.8), layout="constrained")
    names = ["Original grid", "Affine order 17", "Expanded affine order 20"]
    values = [float(rows[key]["ranging_minus_wls_nat"]) for key in ("original", "order17", "order20")]
    ax.barh(names, values, height=0.48, color=[GRAY, BLUE, ORANGE])
    ax.axvline(0, color="#17273a", lw=1)
    ax.invert_yaxis()
    ax.set(xlabel="Ranging minus WLS mean log score (nat per observation)", xlim=(-0.035, 0.21))
    ax.grid(axis="x", alpha=0.25)
    save(figure, "gm3-affine")


def returns():
    rows = table("gm3-return-search")
    figure, ax = plt.subplots(figsize=(7.1, 3.6), layout="constrained")
    names = ["Trough " + row["trough"] for row in rows]
    for index, key in enumerate(("coarse_min_km", "candidate_min_km")):
        ax.scatter(names, [float(row[key]) for row in rows], marker=("o", "^")[index], s=85,
                   color=(BLUE, ORANGE)[index], label=("Coarse sample", "Refined candidate")[index])
    ax.axhline(6378.1363, color=GRAY, linestyle="--", label="Classification radius")
    ax.set(ylabel="Geocentric distance (km)", yscale="log", ylim=(2500, 3e8), xlim=(-0.55, 1.55))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="center", frameon=False, ncol=1)
    save(figure, "gm3-return")


def synthetic():
    rows = table("synthetic-discovery")
    figure, ax = plt.subplots(figsize=(7.1, 3.35), layout="constrained")
    for offset, method, color, label in ((-0.18, "single_curve", BLUE, "Single curve"),
                                         (0.18, "multi_start", ORANGE, "Multiple starts")):
        recalls = [float(row["mean_recall"]) for row in rows if row["method"] == method]
        ax.bar([offset, 1 + offset], recalls, width=0.33, color=color, label=label)
    ax.set(ylim=(0, 1), ylabel="Mean fraction of branches found")
    ax.set_xticks([0, 1], ["Geometry A", "Geometry B"])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    save(figure, "synthetic-recall")


if __name__ == "__main__":
    errors()
    affine()
    returns()
    synthetic()
