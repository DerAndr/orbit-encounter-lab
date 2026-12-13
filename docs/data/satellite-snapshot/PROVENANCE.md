# Satellite snapshot, 11 December 2026 at 18:00 UTC

The snapshot contains 178 Earth-orbiting objects from the public CelesTrak GP catalog. Positions are SGP4 estimates at the same instant, in Earth-centered True Equator, Mean Equinox (TEME) coordinates and kilometers. The view along TEME +Z gives the 2D equatorial projection. The 3D view rotates the same Cartesian data. The selected satellite displays all three coordinates and the original element epoch. [CelesTrak GP catalog](https://celestrak.org/NORAD/elements/index.php?FORMAT=csv) · [GP frame and element conventions](https://celestrak.org/NORAD/documentation/gp-data-formats.php)

The source groups were Starlink, GPS Operational, GLONASS Operational, Galileo, Space Stations, and Active Geosynchronous. Elements had to be at most 72 hours old at the plotted instant, with no post-epoch elements. The selection retains 72 Starlink entries spaced by catalog ascending node, 32 GPS entries, 25 GLONASS entries, 31 Galileo entries, two space stations (ISS and Tiangong), and 16 geosynchronous satellites from the GOES, Meteosat, Himawari, and Eutelsat names. The geosynchronous subset uses descending catalog numbers after filtering. Dates and grouping are preserved in [the frozen selection](elements.csv). The catalog groups can include objects at different operational stages.

Each contextual orbit track covers one mean-motion period, centered on the snapshot. Its 65 samples use SGP4 with the same element set as the snapshot point. For this short interval, the plot uses the native TEME coordinates at each sample as one axes convention and does not apply the small change in equator and equinox over the track. The center sample is the plotted point. Coordinates are stored to 0.1 km for display. Catalog position errors depend on the element age, orbit, and maneuvers, and the archive does not provide precision orbit products or position covariances. Use the UTC timestamp and element epochs when interpreting the positions. The April 2029 asteroid scene has its own TDB time axis and separate nominal satellite guides.

## Globe in the 3D view

The surface comes from the [NASA Earth Observatory Blue Marble collection](https://science.nasa.gov/earth/earth-observatory/blue-marble-next-generation/base-topography-bathymetry/), produced by Reto Stöckli. The [December 2004 mosaic with topography and bathymetry](https://assets.science.nasa.gov/content/dam/science/esd/eo/images/bmng/bmng-topography-bathymetry/december/world.topo.bathy.200412.3x5400x2700.jpg) is a geographic reference. It does not show weather or illumination at the satellite snapshot time. The site uses a 2048 × 1024 WebP copy of the 5400 × 2700 JPEG (source SHA-256 `a9f0088972dee0254610af851c4d6838ca3f2cf79176987e0a5713e2c15ec042`).

The renderer inverts the satellite camera projection on the visible hemisphere of a sphere of radius 6,378.1363 km. It subtracts Greenwich mean sidereal time from the TEME azimuth to obtain east longitude, following the [TEME to pseudo-Earth-fixed rotation](https://celestrak.org/publications/AIAA/2006-6753/AIAA-2006-6753-Rev2.pdf#page=32). For display it approximates UT1 with UTC and omits polar motion. The globe stays at the snapshot time. The orbit curve is a path in space, not a ground track. The 2D equatorial projection combines both hemispheres and uses a plain disk.

## Reproduction

Install Python sgp4 2.25 and run the following command from this directory to reproduce the [positions and tracks](snapshot.json) without fetching the catalog again.

```sh
python build.py --elements elements.csv --utc 2026-12-11T18:00:00Z --output snapshot.json
```
