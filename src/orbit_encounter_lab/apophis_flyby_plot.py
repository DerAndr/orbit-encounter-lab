"""Reproduce the homepage trajectory from the pinned JPL Apophis and DE441 SPKs."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from jplephem.spk import SPK
from scipy.optimize import brentq

APOPHIS_URL = "https://ssd.jpl.nasa.gov/ftp/eph/small_bodies/apophis/sb-99942-220.tsp"
APOPHIS_SHA256 = "03cb455a0752e7c6d22604287cf0ed5efe9a32d2aa6a31d0a4a40742d633aae8"
DE441_SHA256 = "1e98d6f2d9b756e5d02aa12a22a5edc4511e54a49d236a7baedecdfe63d3c413"
EARTH_RADIUS_KM = 6378.1363
MIDNIGHT_JD_TDB = 2462240.5


def check_kernel(path, expected):
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{path.name} SHA-256 mismatch: {actual}")


def reference_orbits(axes, closest):
    """Express nominal circular-orbit bases in the flyby coordinate frame."""
    import erfa

    # TT and TDB differ by less than 2 ms for this frame transformation.
    equator = axes @ erfa.pmat06(MIDNIGHT_JD_TDB, closest).T
    fk5 = axes @ erfa.fk5hip()[0]

    def circular(family, radius, inclination, node, rotation):
        inc, asc = np.radians([inclination, node])
        along_node = [np.cos(asc), np.sin(asc), 0.0]
        quarter_turn = [-np.sin(asc) * np.cos(inc),
                        np.cos(asc) * np.cos(inc), np.sin(inc)]
        return {
            "family": family,
            "radius_km": radius,
            "inclination_deg": inclination,
            "ascending_node_deg": round(node, 8),
            "u": (rotation @ along_node).round(12).tolist(),
            "v": (rotation @ quarter_turn).round(12).tolist(),
        }

    # GPS SPS Performance Standard, fifth edition, tables 3.2-1 and 3.2-3
    # and appendix A.2. The nominal rates are on the day scale of that model.
    gps_epoch_utc = 2457754.5
    days = MIDNIGHT_JD_TDB - gps_epoch_utc + closest - 69.184 / 86400
    gps_nodes = [288.85, 348.85, 48.85, 108.85, 168.85, 228.85]
    return [
        circular("leo", EARTH_RADIUS_KM + 500, 51.6, 0.0, equator),
        circular("geo", EARTH_RADIUS_KM + 35786, 0.0, 0.0, equator),
        *[circular("gps", 26559.8, 55.0, (node - 0.0402 * days) % 360, fk5)
          for node in gps_nodes],
    ]


def sample_flyby(apophis_path, planets_path, *, include_spatial=False):
    check_kernel(apophis_path, APOPHIS_SHA256)
    check_kernel(planets_path, DE441_SHA256)
    asteroid, planets = SPK.open(str(apophis_path)), SPK.open(str(planets_path))
    try:
        # The asteroid segment is heliocentric. The Earth and Sun are placed
        # on the same ICRF frame and queried at the same TDB epoch.
        segments = [
            segment
            for segment in reversed(asteroid.segments)
            if (segment.center, segment.target, segment.frame, segment.data_type)
            == (10, 2099942, 1, 2)
        ]

        def relative(offset):
            epoch = MIDNIGHT_JD_TDB + offset
            body = next(
                segment
                for segment in segments
                if segment.start_jd <= epoch <= segment.end_jd
            )

            def state(segment):
                return np.asarray(
                    segment.compute_and_differentiate(MIDNIGHT_JD_TDB, offset)
                )

            return (
                state(body)
                + state(planets[0, 10])
                - state(planets[0, 3])
                - state(planets[3, 399])
            )

        def radial(offset):
            position, velocity = relative(offset)
            return position @ velocity

        closest = brentq(radial, -0.5, 0.5, xtol=1e-13)
        position, velocity = relative(closest)
        y_axis = position / np.linalg.norm(position)
        tangent = velocity - (velocity @ y_axis) * y_axis
        x_axis = tangent / np.linalg.norm(tangent)
        elapsed = np.arange(-240, 241, 5)
        positions = np.array(
            [relative(closest + minute / 1440)[0] for minute in elapsed]
        )
        trajectory = {
            "source_jpl_orbit_220_tsp": APOPHIS_URL,
            "source_jpl_orbit_220_tsp_sha256": "c2b392e363ebfe639c658da587737a90c15e97d4cb49529bd5b2f452c7e21907",
            "source_apophis_spk_sha256": APOPHIS_SHA256,
            "source_de441_subset_sha256": DE441_SHA256,
            "closest_jd_tdb": MIDNIGHT_JD_TDB + closest,
            "minimum_geocentric_distance_km": float(np.linalg.norm(position)),
            "earth_reference_radius_km": EARTH_RADIUS_KM,
            "projection": "Orthographic geocentric projection. At closest approach, +x follows the tangential relative velocity and +y points from Earth to Apophis.",
            "columns": ["minutes_from_closest_approach_tdb", "x_km", "y_km"],
            "samples": np.column_stack(
                (elapsed, positions @ x_axis, positions @ y_axis)
            )
            .round(6)
            .tolist(),
        }
        if include_spatial:
            axes = np.stack((x_axis, y_axis, np.cross(x_axis, y_axis)))
            def lunar_position(offsets):
                return (
                    planets[3, 301].compute(MIDNIGHT_JD_TDB, offsets)
                    - planets[3, 399].compute(MIDNIGHT_JD_TDB, offsets)
                ).T

            moon = lunar_position(closest + elapsed / 1440)
            lunar_arc = lunar_position(closest + np.arange(-14, 14.01, 0.25))
            trajectory["spatial"] = {
                "closest_jd_tdb": trajectory["closest_jd_tdb"],
                "source_apophis_spk_sha256": APOPHIS_SHA256,
                "source_de441_subset_sha256": DE441_SHA256,
                "earth_reference_radius_km": EARTH_RADIUS_KM,
                "columns": [
                    "minutes_from_closest_approach_tdb",
                    "apophis_x_km", "apophis_y_km", "apophis_z_km",
                    "moon_x_km", "moon_y_km", "moon_z_km",
                ],
                "reference_orbits": reference_orbits(axes, closest),
                "lunar_arc": {
                    "first_day_from_closest_tdb": -14,
                    "step_days": 0.25,
                    "xyz_km": (lunar_arc @ axes.T).round(6).tolist(),
                },
                "samples": np.column_stack((elapsed, positions @ axes.T, moon @ axes.T))
                .round(6)
                .tolist(),
            }
        return trajectory
    finally:
        asteroid.close()
        planets.close()


def render(trajectory, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from matplotlib.ticker import FixedLocator

    minutes, x_km, y_km = np.asarray(trajectory["samples"]).T
    x, y = x_km / 1000, y_km / 1000
    background, line, muted = "#0e1b2e", "#8dbaff", "#b6c6d9"
    fig, axis = plt.subplots(figsize=(7.8, 3.25), dpi=180, facecolor=background)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.99, bottom=0.22)
    axis.set_facecolor(background)
    axis.set_aspect("equal")
    axis.set_xlim(-112, 112)
    axis.set_ylim(-14, 58)
    axis.xaxis.set_major_locator(FixedLocator([-80, -40, 0, 40, 80]))
    axis.yaxis.set_major_locator(FixedLocator([0, 20, 40]))
    axis.grid(color="#334762", linewidth=0.65, alpha=0.75)
    axis.set_axisbelow(True)
    axis.tick_params(axis="both", colors=muted, length=0, pad=5, labelsize=15)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_xlabel("x (10³ km)", color=muted, fontsize=15, labelpad=5)
    axis.set_ylabel("y (10³ km)", color=muted, fontsize=15, labelpad=6)
    axis.axvline(0, color="#516884", linewidth=0.85)
    axis.axhline(0, color="#516884", linewidth=0.85)
    axis.add_patch(
        Circle(
            (0, 0),
            trajectory["earth_reference_radius_km"] / 1000,
            facecolor="#275580",
            edgecolor=line,
            linewidth=1.2,
            zorder=3,
        )
    )
    axis.plot(x, y, color=line, linewidth=2.1, solid_capstyle="round", zorder=4)
    marks = (minutes % 120 == 0) & (minutes != 0)
    axis.scatter(x[marks], y[marks], s=18, color=line, edgecolor=background, zorder=5)
    for time in (-240, -120, 120, 240):
        index = int(np.flatnonzero(minutes == time)[0])
        label = f"{time // 60:+d} h".replace("-", "\u2212")
        axis.annotate(
            label,
            (x[index], y[index]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            color=muted,
            fontsize=14,
        )
    closest_y = trajectory["minimum_geocentric_distance_km"] / 1000
    axis.vlines(
        0,
        0,
        closest_y,
        color="#ffd18c",
        linewidth=1,
        linestyles=(0, (3, 4)),
        zorder=3,
    )
    axis.scatter(
        [0],
        [closest_y],
        s=55,
        color="#ffd18c",
        edgecolor=background,
        linewidth=1.4,
        zorder=6,
    )
    fig.savefig(output, facecolor=background)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apophis",
        required=True,
        type=Path,
        help="Binary SPK converted from JPL sb-99942-220.tsp",
    )
    parser.add_argument(
        "--de441",
        required=True,
        type=Path,
        help="The DE441 subset created by orbit-lab fetch",
    )
    parser.add_argument(
        "--data", required=True, type=Path, help="Destination JSON samples"
    )
    parser.add_argument("--plot", type=Path, help="Optional destination PNG plot")
    parser.add_argument("--spatial-data", type=Path, help="Optional 3D Apophis and Moon sample JSON")
    args = parser.parse_args()
    trajectory = sample_flyby(args.apophis, args.de441, include_spatial=args.spatial_data is not None)
    if args.spatial_data is not None:
        spatial = trajectory.pop("spatial")
        args.spatial_data.write_text(
            json.dumps(spatial, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    if args.plot is not None:
        render(trajectory, args.plot)
    args.data.write_text(
        json.dumps(trajectory, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
