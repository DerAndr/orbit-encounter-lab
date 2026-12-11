"""Rebuild the 2036 fixed-orbit sensitivity figure from the release table."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def main():
    directory = Path(__file__).resolve().parent
    with (directory / "apophis-yorp.csv").open(newline="", encoding="utf-8") as stream:
        values = {
            row["scenario"]: float(row["fixed_orbit_reduction_percent"])
            for row in csv.DictReader(stream)
            if row["year"] == "2036"
        }

    labels = [
        "Optical shape,\nzero inertia",
        "Radar shape,\nlinear",
        "Radar shape,\nnonlinear (fine)",
        "Radar shape,\nnonlinear (coarse)",
    ]
    order = ("optical_zero", "radar_finite", "radar_nonlinear", "radar_nonlinear_coarse")
    reductions = [values[scenario] for scenario in order]
    fig, axis = plt.subplots(figsize=(7.6, 3.8), layout="constrained")
    bars = axis.barh(labels, reductions, color=["#355b79", "#355b79", "#355b79", "#a84831"])
    axis.bar_label(bars, labels=[f"{value:.2f}%" for value in reductions], padding=5, fontsize=11)
    axis.invert_yaxis()
    axis.set(xlim=(-9, 54), xticks=[0, 10, 20, 30, 40, 50])
    axis.set_xlabel("Reduction in central 90% distance width (%)", fontsize=11)
    axis.tick_params(axis="both", labelsize=10, length=0, pad=6)
    axis.axvline(0, color="#5c6570", linewidth=0.8)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#b0b7bc")
    fig.savefig(directory / "apophis-yorp.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
