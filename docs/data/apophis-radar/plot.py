"""Plot the frozen Apophis Goldstone holdout residuals."""
import csv
from io import StringIO
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = {
    "optical": ("Optical only", "#365981", "o"),
    "optical_radar": ("Optical + radar", "#a14c2c", "s"),
}

def main():
    with (ROOT / "march-2021-radar-residuals.csv").open(newline="", encoding="ascii") as source:
        fit_rows = [row for row in csv.DictReader(source) if row["profile"] == "gravity"]
    matplotlib.rcParams.update({"svg.hashsalt": "apophis-radar-2021", "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.2), width_ratios=(3, 1.4), layout="constrained")
    for axis, kind, scale, units in zip(
        axes, ("delay", "doppler"), (0.149896229, 1),
        ("One-way range equivalent (km)", "Doppler residual (Hz)"), strict=True,
    ):
        for offset, (key, (name, color, marker)) in zip((-0.10, 0.10), MODELS.items(), strict=True):
            rows = [r for r in fit_rows if r["fit"] == key and r["measurement"] == kind]
            x = np.arange(len(rows))
            y = np.array([float(r["computed_minus_observed"]) for r in rows]) * scale
            error = np.array([float(r["measurement_sigma"]) for r in rows]) * scale
            axis.errorbar(x + offset, y, error, marker=marker, markersize=5,
                          color=color, linestyle="none", capsize=3, label=name)
        axis.set_xticks(x, [f"{int(row['utc'][8:10])} Mar" for row in rows])
        axis.set_ylabel(units)
        axis.set_xlim(-0.45, len(rows) - 0.55)
        axis.spines[["top", "right"]].set_visible(False)
        axis.axhline(0, color="#5f6b78", linewidth=0.8)
        axis.grid(axis="y", alpha=0.20)
    axes[0].legend(loc="upper left", frameon=False, fontsize=9)
    output = StringIO()
    fig.savefig(output, format="svg", metadata={
        "Date": None, "Title": "Apophis predictions on the March 2021 Goldstone holdout"})
    svg = "\n".join(line.rstrip() for line in output.getvalue().splitlines()) + "\n"
    (ROOT / "march-2021-radar-residuals.svg").write_text(svg, encoding="utf-8", newline="\n")
    plt.close(fig)

if __name__ == "__main__":
    main()
