# Apophis, satellite orbit radii, and the Moon

The [flyby samples](../apophis-flyby-2029.json) come from the JPL orbit 220 reference SPK used in the published encounter comparison. At closest approach the orthographic projection places Apophis on the positive vertical axis and aligns the horizontal axis with the tangential relative velocity. The geocentric distance at that point is 38,011.453522 km. [JPL Goldstone planning](https://echo.jpl.nasa.gov/asteroids/apophis.2029.goldstone.planning.html)

[Distances](distances.csv) use the same 6,378.1363 km Earth radius as the flyby drawing. The low Earth orbit guide assumes a 500 km altitude. GPS and geostationary guide radii use 20,200 and 35,786 km altitude, respectively. The Moon marker uses the mean Earth–Moon distance of 384,400 km. [GPS space segment](https://www.gps.gov/space-segment) · [NASA geostationary example](https://ntrs.nasa.gov/api/citations/20205004141/downloads/Introduction%20to%20Orbitalaft%20Engineers%20CHARTS%20REV%20A.pdf#page=95) · [NASA Moon facts](https://science.nasa.gov/moon/facts/)

The circular overlays are radial distance guides placed in the flyby projection plane. Satellite orbital planes, individual spacecraft positions, and the Moon's position at the flyby require their own ephemerides. The lower scale marks geocentric distances along one axis. Its markers use symbols of readable size.

Run python plot.py with Matplotlib in this directory to rebuild the figure.

## Interactive flyby

[Three-dimensional samples](ephemeris.json) give simultaneous geometric positions of Apophis and the Moon relative to Earth's center at 97 five-minute TDB epochs, from four hours before to four hours after closest approach. Apophis uses the same solution 220 reference SPK and DE441 subset as the static plot. Lunar positions use the Moon and Earth segments of that subset, both relative to the Earth–Moon barycenter. The third axis is the cross product of the existing projection axes. [JPL planetary and lunar ephemerides](https://ssd.jpl.nasa.gov/planets/eph_export.html) · [Reproduction command](https://github.com/DerAndr/orbit-encounter-lab#homepage-flyby-figure)

The display draws the two in-plane coordinates and computes both distance readouts from all three coordinates. The Moon marker in the interactive view follows the sampled ephemeris. The static diagram retains the mean lunar distance. The slider selects the saved samples at five-minute intervals. The lines between sampled positions are visual guides.
