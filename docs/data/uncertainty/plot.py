"""Rebuild the post-flyby Apophis tables and figures from public aggregates."""

import argparse
import csv
import hashlib
from io import StringIO
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator


ROOT = Path(__file__).resolve().parent
BLUE = "#15517b"
ORANGE = "#9c3d21"
MUTED = "#536675"
VARIANTS = {
    "nominal_sam": "Nominal short-axis mode",
    "nominal_pa": "Principal-axis initial spin",
    "shape_elongated": "Elongated shape",
    "shape_rounded": "Rounded shape",
    "shape_triaxial": "Triaxial shape",
    "pole_1sigma_tilt": "Tilted pole",
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.spines.right": False,
    "axes.spines.top": False, "axes.axisbelow": True, "svg.fonttype": "none",
    "svg.hashsalt": "orbit-encounter-lab-apophis-uncertainty",
})


def write_csv(output, name, rows):
    with (output / f"{name}.csv").open("w", newline="", encoding="ascii") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_plot(output, figure, name, description):
    image = StringIO()
    figure.savefig(image, format="svg", metadata={"Date": None, "Description": description})
    clean = "\n".join(line.rstrip() for line in image.getvalue().split("\n"))
    (output / f"{name}.svg").write_text(clean, encoding="utf-8", newline="\n")
    plt.close(figure)


def derive(block, replay):
    reference_a2 = block["calibration"]["A2_pre_220_au_d2"]
    phase_ranges = []
    for key in VARIANTS:
        variant = block["variants"][key]
        low, high = variant["delta_A2_npa"]
        phase_ranges.append({
            "variant": key, "phase_count": variant["n_phases"],
            "a2_reference_au_per_day2": reference_a2,
            "a2_post_min_au_per_day2": variant["A2_post_npa"][0],
            "a2_post_max_au_per_day2": variant["A2_post_npa"][1],
            "delta_a2_min_au_per_day2": low, "delta_a2_max_au_per_day2": high,
        })

    de441 = block["de441_2036"]
    reference_distance = de441["nominal_dispersion"]["baseline_d_2036_km"]
    response = []
    for run in de441["runs"]:
        label = run["label"]
        kind = "nominal_phase_quantile" if label.startswith("q_") else (
            "variant_envelope_endpoint" if label.startswith("envelope") else "control"
        )
        response.append({
            "case": label, "case_group": kind,
            "input_a2_percentile": int(label[2:]) if kind == "nominal_phase_quantile" else None,
            "a2_post_au_per_day2": run["A2_post"],
            "delta_a2_au_per_day2": run["A2_post"] - reference_a2,
            "minimum_geocentric_range_km": run["d_2036_km"],
            "reference_geocentric_range_km": reference_distance,
            "range_shift_km": run["d_2036_km"] - reference_distance,
        })
    by_label = {row["case"]: row for row in response}
    baseline = by_label["baseline_pre220"]
    assert baseline["delta_a2_au_per_day2"] == baseline["range_shift_km"] == 0
    assert len(phase_ranges) == 6 and all(row["phase_count"] == 128 for row in phase_ranges)
    assert len(by_label) == 13
    ordered = sorted(response, key=lambda row: row["a2_post_au_per_day2"])
    assert all(a["minimum_geocentric_range_km"] > b["minimum_geocentric_range_km"]
               for a, b in zip(ordered, ordered[1:]))

    def span(first, second):
        return abs(by_label[first]["range_shift_km"] - by_label[second]["range_shift_km"])

    nominal_span = span("q_000", "q_100")
    envelope_span = span("envelope_min", "envelope_max")
    assert math.isclose(nominal_span, de441["nominal_dispersion"]["full_range_km"], abs_tol=1e-10)
    assert math.isclose(envelope_span, de441["nominal_dispersion"]["envelope_full_range_km"], abs_tol=1e-10)
    group_labels = {
        "nominal_phase_range": {"q_000", "q_100"},
        "six_variant_envelope": {"envelope_min", "envelope_max"},
    }
    horizons = []
    for year in (2036, 2044, 2051):
        for group, labels in group_labels.items():
            minima = [
                row["profiles"]["archived"][str(year)]["minimum_geocentric_range_km"]
                for row in replay["cases"] if labels.intersection(row["labels"])
            ]
            if len(minima) != 2:
                raise ValueError(f"{year} {group} must have two distinct endpoint runs")
            horizons.append({"year_tdb": year, "ephemeris": "DE442s", "group": group,
                             "range_span_km": max(minima) - min(minima)})
    return phase_ranges, response, horizons


def plot_phase_ranges(output, rows):
    fig, ax = plt.subplots(figsize=(7.3, 3.6), layout="constrained")
    ax.axvline(0, color=MUTED, linewidth=1.1, linestyle="--")
    positions = range(len(rows))
    for pos, row in zip(positions, rows):
        low, high = (row[f"delta_a2_{side}_au_per_day2"] * 1e15 for side in ("min", "max"))
        color = BLUE if pos == 0 else MUTED
        ax.hlines(pos, low, high, color=color, linewidth=3)
        ax.scatter((low, high), (pos, pos), s=32, color=color, zorder=3)
    ax.set_yticks(positions, [VARIANTS[row["variant"]] for row in rows])
    ax.set(xlabel=r"Change in transverse coefficient $\Delta A_2$ ($10^{-15}$ au/day$^2$)",
           xlim=(-2.8, 7.2))
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.grid(axis="x", alpha=0.25)
    save_plot(output, fig, "apophis-phase-ranges", "Six sampled post-flyby transverse coefficient ranges.")


def plot_response(output, rows):
    fig, ax = plt.subplots(figsize=(7.3, 3.85), layout="constrained")
    ax.axhline(0, color=MUTED, linewidth=1, linestyle="--")
    for group, marker, color, name in (
        ("nominal_phase_quantile", "o", BLUE, "Nominal phase quantiles"),
        ("variant_envelope_endpoint", "D", ORANGE, "Six-variant endpoints"),
        ("control", "s", MUTED, "Unchanged coefficient"),
    ):
        subset = [row for row in rows if row["case_group"] == group and row["case"] != "zero_yarkovsky"]
        ax.scatter([row["delta_a2_au_per_day2"] * 1e15 for row in subset],
                   [row["range_shift_km"] for row in subset], marker=marker, s=36,
                   color=color, label=name, zorder=3)
    ax.set(xlabel=r"Change in transverse coefficient $\Delta A_2$ ($10^{-15}$ au/day$^2$)",
           ylabel="Shift in 2036 geocentric minimum (km)", xlim=(-2.85, 7.15), ylim=(-10, 4))
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    save_plot(output, fig, "apophis-2036-response", "Post-flyby coefficient changes mapped to 2036 distance shifts.")


def plot_horizons(output, rows):
    fig, ax = plt.subplots(figsize=(7.3, 3.4), layout="constrained")
    groups = {
        "nominal_phase_range": (BLUE, -0.15, "Nominal phase range"),
        "six_variant_envelope": (ORANGE, 0.15, "Six-variant endpoints"),
    }
    years = (2036, 2044, 2051)
    for group, (color, offset, label) in groups.items():
        subset = [row for row in rows if row["group"] == group]
        positions = [years.index(row["year_tdb"]) + offset for row in subset]
        bars = ax.bar(positions, [row["range_span_km"] for row in subset], 0.28, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=10)
    ax.set_xticks(range(len(years)), years)
    ax.set(xlabel="Encounter year (TDB)", ylabel="Span of geocentric minima (km)", ylim=(0, 94))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    save_plot(output, fig, "apophis-encounter-spans", "Sampled geocentric minimum range spans across three encounters.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = ROOT.parent / "wave2-studies.json"
    archive = json.loads(source.read_bytes())["w2_d3_spin_yarkovsky"]
    replay_path = ROOT / "apophis-de442s-replay.json"
    replay = json.loads(replay_path.read_bytes())
    tables = derive(archive, replay)
    artifacts = {}
    for name, rows, draw in zip(
        ("apophis-phase-ranges", "apophis-2036-response", "apophis-encounter-spans"), tables,
        (plot_phase_ranges, plot_response, plot_horizons), strict=True,
    ):
        write_csv(args.output_dir, name, rows)
        draw(args.output_dir, rows)
        for extension in ("csv", "svg"):
            filename = f"{name}.{extension}"
            artifacts[filename] = hashlib.sha256((args.output_dir / filename).read_bytes()).hexdigest()
    manifest = {
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (source, replay_path)},
        "matplotlib_version": matplotlib.__version__,
        "generated_sha256": artifacts,
    }
    (args.output_dir / "SHA256.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="ascii", newline="\n"
    )
    print("Rebuilt six data and figure files plus SHA256.json")


if __name__ == "__main__":
    main()
