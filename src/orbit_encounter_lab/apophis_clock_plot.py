"""Generate the static web plot from the archived Apophis IAS15 samples."""

import argparse
import json
import math
from datetime import date
from pathlib import Path


def render_plot(archive):
    samples = archive["samples"]
    positive = [sample for sample in samples if sample["position_gap_km"] > 0]
    log_gaps = [math.log10(sample["position_gap_km"]) for sample in positive]
    min_log, max_log = math.floor(min(log_gaps)), math.ceil(max(log_gaps))
    first, last = samples[0]["days_from_2029"], samples[-1]["days_from_2029"]
    left, right, top, bottom = 54, 490, 28, 222

    def x(days):
        return left + (days - first) / (last - first) * (right - left)

    def y(log_gap):
        return bottom - (log_gap - min_log) / (max_log - min_log) * (bottom - top)

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="520" height="270" viewBox="0 0 520 270">',
        '  <title>Apophis IAS15 position separation, 2021–2036</title>',
        '  <desc>Archived samples with positive separation. The dashed marker at 2029-04-13 is the Earth flyby.</desc>',
        '  <rect width="520" height="270" rx="6" fill="#172531"/>',
        '  <g fill="#b7c9d1" font-family="system-ui, sans-serif" font-size="16">',
        '    <text x="54" y="19">km</text>',
    ]
    for exponent in range(min_log, max_log + 1):
        label = "10" + str(exponent).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
        row = y(exponent)
        svg.extend([
            f'    <path d="M {left} {row:.2f} H {right}" stroke="#334c5b"/>',
            f'    <text x="{left - 8}" y="{row + 5:.2f}" text-anchor="end">{label}</text>',
        ])
    svg.extend([
        f'    <path d="M {left} {top} V {bottom} H {right}" fill="none" stroke="#8aa7b0"/>',
        f'    <path d="M {x(0):.2f} {top} V {bottom}" stroke="#ffc696" stroke-dasharray="4 5"/>',
        f'    <text x="{x(0):.2f}" y="19" text-anchor="middle" fill="#ffc696">2029-04-13</text>',
        '    <text x="270" y="264" text-anchor="middle">TDB</text>',
    ])
    start_jd = 2451544.5  # 2000-01-01 at 00:00
    for year in (2021, 2025, 2029, 2033, 2036):
        day = start_jd + (date(year, 1, 1) - date(2000, 1, 1)).days - archive["events"][0]["jd_tdb"]
        svg.append(f'    <text x="{x(day):.2f}" y="243" text-anchor="middle">{year}</text>')
    coordinates = [
        (x(sample["days_from_2029"]), y(log_gap)) for sample, log_gap in zip(positive, log_gaps)
    ]
    path = " ".join(f"{px:.2f},{py:.2f}" for px, py in coordinates)
    svg.extend([
        "  </g>",
        f'  <polyline points="{path}" fill="none" stroke="#a1e4d8" stroke-width="1.5"/>',
        '  <g fill="#a1e4d8">',
    ])
    svg.extend(f'    <circle cx="{px:.2f}" cy="{py:.2f}" r="2"/>' for px, py in coordinates)
    svg.extend(["  </g>", "</svg>"])
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("plot", type=Path)
    args = parser.parse_args()
    args.plot.write_bytes(render_plot(json.loads(args.archive.read_text(encoding="utf-8"))).encode("utf-8"))
