# CPU data provenance

The small frozen inputs are in `src/orbit_encounter_lab/data/`. The [snapshot manifest](../../src/orbit_encounter_lab/data/snapshot-manifest.json) records each file's JPL source URL and SHA-256. The Eros snapshot uses SBDB orbit 659 and the Apophis snapshot uses orbit 220. The underlying services are [JPL SBDB](https://ssd-api.jpl.nasa.gov/doc/sbdb.html), [JPL Close-Approach Data](https://ssd-api.jpl.nasa.gov/doc/cad.html), and [JPL Horizons](https://ssd.jpl.nasa.gov/horizons/). API responses change as orbits are revised.

The independent Eros minimum is an archived measurement interpolated from the five-minute Horizons geometric Earth-centered states. The independent Apophis minima are archived measurements from JPL's public Apophis solution-220 reference transfer SPK (prepared for OSIRIS-APEX, `sb-99942-220.tsp`). They are used for comparison after propagating the SBDB-derived initial state. The Apophis source is the [JPL reference transfer SPK](https://ssd.jpl.nasa.gov/ftp/eph/small_bodies/apophis/sb-99942-220.tsp). Propagation uses [DE441](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de441_part-2.bsp) and [SB441-N16](https://ssd.jpl.nasa.gov/ftp/eph/small_bodies/asteroids_de441/sb441-n16.bsp). The [DE441 manifest](../../src/orbit_encounter_lab/data/de441-manifest.json) records the fetched byte ranges, including coefficient hashes and the reconstructed subset hash.

The [CPU archive manifest](cpu-archive-manifest.json) lists SHA-256 digests of the published result files and records the hashes of the original calculation reports. The archived HTTP job reports omit job identifiers and timestamps. Original input and source checksums within archive reports refer to the calculation as run, including historical source filenames. Installed package paths and result envelopes may differ. The experiments use nominal initial conditions, and each reproduction command performs a new integration.

| Archived report | Reproduction command |
| --- | --- |
| [Eros isolation](everhart27_isolation_eros.json) | `orbit-lab run Eros --method isolation --output eros.json` |
| [Apophis isolation](everhart27_isolation_apophis.json) | `orbit-lab run Apophis --method isolation --output apophis.json` |
| [Apophis adaptive steps](everhart27_adaptive_apophis.json) | `orbit-lab run Apophis --method adaptive --output adaptive.json` |
| [Apophis strict IAS15 controls](ias15_modes_strict_result.json) | `orbit-lab run Apophis --method ias15 --output ias15.json` |
| [Apophis IAS15 time-rounding trace and floor controls](apophis-clock-trace.json) | `orbit-lab apophis-clock-trace --output apophis-clock-trace.json` |
| [Two-part time-origin benchmark](everhart27_clock_benchmark.json) | `orbit-lab clocks --output clocks.json` |
| [Apophis post-flyby step control](everhart27_postflyby.json) | `orbit-lab postflyby --output postflyby.json` |

## Apophis IAS15 clock trace

The compact JSON uses 147 same-epoch snapshots of a forward propagation from JD 2459215.5 TDB. Both trajectories start at the stored barycentric state in `initial_ssb_icrf_au_aud` from frozen SBDB solution 220 and use ASSIST 1.2.3, REBOUND 4.5.0, IAS15 `global`, ε = 10⁻¹² and a floor of 0.0001 days. Forces are identical across the pair, including the SBDB A₁/A₂ terms, the 11-source EIH configuration and the Earth J₂ gate with the pole of date. The independent variable uses a numerical origin of JD 2451545.0 or JD 2462240.5. Every signed pair difference is the J2000 result minus the encounter-near result.

`samples` uses TDB throughout and gives the position and velocity separation norms and cumulative signed time-rounding drifts. The signed drift on one accepted step is the change in the stored FP64 time minus the step size used for the state update. Each sample sums complete steps ending at or before that epoch. The passive observer computes the added samples in a separate buffer while preserving the original 751 requests, including the starting state. The archived replay returned exact matches at the original requests and at the archived heliocentric checkpoints. The fresh command validates equality with standard ASSIST dense output at the original requests and recomputes the 147 plotted samples without consuming the archive. The manifest preserves the SHA-256 digests of the original passive trace, floor runs, and fixed-epoch baseline.

`events` uses the 2029 and 2036 JPL CAD epochs for comparisons of fixed-epoch geocentric range and the norm of the position difference. The minima use independently located stationary points on each trajectory, with cubic Hermite interpolation on a 30-second grid and a bracket of ±1,200 seconds around each CAD epoch. In 2036, the fixed-epoch range difference is −5,570.841 km, the position difference norm is 5,889.280 km, and the difference between minimum ranges is −5,570.874 km.

`controls` compares the original floor with the adjacent multiples of the binary FP64 tick at the 2029 flyby. Shifting that floor by −61.104 ns or +96.057 ns changes the signed 2036 minimum-range difference to +0.578493 km or +0.894176 km. These controls quantify a numerical mechanism for this pair of integrations. The difference between the JPL reference SPK ephemeris and the CAD range is a separate comparison.

On the checked WSL2 x86-64 build, a fresh run matched the published initial vector, all sample fields, both event comparisons, all control results and all step statistics it measured exactly. `archive_state_max_abs_AU_or_AUd` records the historical replay check against saved states. The public command regenerates the data from the frozen inputs without those saved states.
