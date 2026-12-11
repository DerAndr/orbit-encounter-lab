# Satellite snapshot, 11 December 2026 at 18:00 UTC

The snapshot contains 178 Earth-orbiting objects from the public CelesTrak GP catalog. Positions are SGP4 estimates at the same instant, in Earth-centered True Equator, Mean Equinox (TEME) coordinates and kilometers. The view along TEME +Z gives the 2D equatorial projection. The 3D view rotates the same Cartesian data. The selected satellite displays all three coordinates and the original element epoch. [CelesTrak GP catalog](https://celestrak.org/NORAD/elements/index.php?FORMAT=csv) · [GP frame and element conventions](https://celestrak.org/NORAD/documentation/gp-data-formats.php)

The source groups were Starlink, GPS Operational, GLONASS Operational, Galileo, Space Stations, and Active Geosynchronous. Elements had to be at most 72 hours old at the plotted instant, with no post-epoch elements. The selection retains 72 Starlink entries spaced by catalog ascending node, 32 GPS entries, 25 GLONASS entries, 31 Galileo entries, two space stations (ISS and Tiangong), and 16 geosynchronous satellites from the GOES, Meteosat, Himawari, and Eutelsat names. The geosynchronous subset uses descending catalog numbers after filtering. Dates and grouping are preserved in [the frozen selection](elements.csv). The catalog groups can include objects at different operational stages.

Each contextual orbit track covers one mean-motion period, centered on the snapshot. Its 65 samples use SGP4 with the same element set as the snapshot point. For this short interval, the plot uses the native TEME coordinates at each sample as one axes convention and does not apply the small change in equator and equinox over the track. The center sample is the plotted point. Coordinates are stored to 0.1 km for display. Catalog position errors depend on the element age, orbit, and maneuvers, and the archive does not provide precision orbit products or position covariances. Use the UTC timestamp and element epochs when interpreting the positions. The April 2029 asteroid scene has its own TDB time axis and separate nominal satellite guides.

Install Python sgp4 2.25 and run the following command from this directory to reproduce the [positions and tracks](snapshot.json) without fetching the catalog again.

```sh
python build.py --elements elements.csv --utc 2026-12-11T18:00:00Z --output snapshot.json
```
