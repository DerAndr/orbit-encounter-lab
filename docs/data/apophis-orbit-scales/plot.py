"""Plot the Apophis flyby against orbital distance guides and the lunar scale."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.ticker import FuncFormatter


def main():
    directory = Path(__file__).resolve().parent
    with (directory / "distances.csv").open(newline="", encoding="utf-8") as stream:
        radius = {row["reference"]: float(row["geocentric_distance_km"]) for row in csv.DictReader(stream)}
    trajectory = json.loads((directory.parent / "apophis-flyby-2029.json").read_text(encoding="utf-8"))
    _, x, y = zip(*trajectory["samples"])

    paper, ink = "#f3f6fa", "#1a304a"
    earth, leo, gps, geo, asteroid = "#2f5c80", "#3b7c86", "#3d677e", "#6a588d", "#a34722"
    fig = plt.figure(figsize=(7.1, 7.3), facecolor=paper)
    grid = fig.add_gridspec(2, 1, height_ratios=[5, 1], left=.1, right=.9, bottom=.08, top=.97, hspace=.16)
    near = fig.add_subplot(grid[0])
    near.set_facecolor(paper)
    near.set_aspect("equal")
    near.set(xlim=(-50000, 50000), ylim=(-46500, 49500))
    near.set_axis_off()
    near.add_patch(Circle((0, 0), radius["Earth reference surface"], facecolor=earth))
    near.text(0, 0, "Earth", ha="center", va="center", color="white", fontsize=9, weight="bold")
    for key, color, pattern in [
        ("Low Earth orbit example", leo, "solid"),
        ("GPS orbit", gps, "dashed"),
        ("Geostationary orbit", geo, "solid"),
    ]:
        near.add_patch(Circle((0, 0), radius[key], fill=False, edgecolor=color, linestyle=pattern, linewidth=1.5))
    near.plot(x, y, color=asteroid, linewidth=2, clip_on=True)
    near.scatter(0, radius["Apophis closest approach"], s=33, color=asteroid, zorder=5)

    for label, point, text, color in [
        ("Apophis", (0, radius["Apophis closest approach"]), (5500, 30500), asteroid),
        ("GEO", (0, -radius["Geostationary orbit"]), (14000, -35500), geo),
        ("GPS", (radius["GPS orbit"], 0), (30900, -10500), gps),
        ("LEO", (-radius["Low Earth orbit example"], 0), (-21700, 7500), leo),
    ]:
        near.annotate(label, xy=point, xytext=text, color=color, fontsize=11, weight="bold",
                      arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.9})

    far = fig.add_subplot(grid[1])
    far.set_facecolor(paper)
    far.spines[["top", "right", "left"]].set_visible(False)
    far.spines["bottom"].set_color("#aebcca")
    far.set(xlim=(-7000, 405000), ylim=(-.12, 1.15), yticks=[])
    far.set_xticks([0, 100000, 200000, 300000, 400000])
    far.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k" if value else "0"))
    far.tick_params(axis="x", colors=ink, labelsize=10, length=3)
    far.axvspan(0, 50000, color="#dbe7f0")
    far.hlines(.37, 0, radius["Moon"], color="#8092a6", linewidth=1.3)
    far.scatter([0, radius["Apophis closest approach"], radius["Moon"]], [.37] * 3,
                s=[55, 25, 45], color=[earth, asteroid, "#626f80"], zorder=5)
    far.text(0, .66, "Earth", color=earth, fontsize=10)
    far.annotate("Apophis", xy=(radius["Apophis closest approach"], .37), xytext=(69000, .69),
                 color=asteroid, fontsize=10, arrowprops={"arrowstyle": "-", "color": asteroid})
    far.text(radius["Moon"], .66, "Moon", color=ink, fontsize=10, ha="right")
    far.set_xlabel("Geocentric distance (km)", color=ink, fontsize=11)
    fig.savefig(directory / "distance-scales.png", dpi=180, facecolor=paper)
    plt.close(fig)


if __name__ == "__main__":
    main()
