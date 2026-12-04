# CPU data provenance

The small frozen inputs are in `src/orbit_encounter_lab/data/`. The [snapshot manifest](../../src/orbit_encounter_lab/data/snapshot-manifest.json) records each file's JPL source URL and SHA-256. The Eros snapshot uses SBDB orbit 659 and the Apophis snapshot uses orbit 220. The underlying services are [JPL SBDB](https://ssd-api.jpl.nasa.gov/doc/sbdb.html), [JPL Close-Approach Data](https://ssd-api.jpl.nasa.gov/doc/cad.html), and [JPL Horizons](https://ssd.jpl.nasa.gov/horizons/). API responses change as orbits are revised.

The independent Eros minimum is an archived measurement interpolated from the five-minute Horizons geometric Earth-centered states. The independent Apophis minima are archived measurements from the public OSIRIS-APEX mission transfer SPK for solution 220. They are used for comparison after propagating the SBDB-derived initial state. The Apophis source is the [JPL mission transfer SPK](https://ssd.jpl.nasa.gov/ftp/eph/small_bodies/apophis/sb-99942-220.tsp). Propagation uses [DE441](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de441_part-2.bsp) and [SB441-N16](https://ssd.jpl.nasa.gov/ftp/eph/small_bodies/asteroids_de441/sb441-n16.bsp). The [DE441 manifest](../../src/orbit_encounter_lab/data/de441-manifest.json) records the fetched byte ranges, including coefficient hashes and the reconstructed subset hash.

The [CPU archive manifest](cpu-archive-manifest.json) lists SHA-256 digests of the published result files and records the hashes of the original calculation reports. The archived HTTP job reports omit job identifiers and timestamps. Original input and source checksums within archive reports refer to the calculation as run, including historical source filenames. Installed package paths and result envelopes may differ. The experiments use nominal initial conditions, and each reproduction command performs a new integration.

| Archived report | Reproduction command |
| --- | --- |
| [Eros isolation](everhart27_isolation_eros.json) | `orbit-lab run Eros --method isolation --output eros.json` |
| [Apophis isolation](everhart27_isolation_apophis.json) | `orbit-lab run Apophis --method isolation --output apophis.json` |
| [Apophis adaptive steps](everhart27_adaptive_apophis.json) | `orbit-lab run Apophis --method adaptive --output adaptive.json` |
| [Apophis strict IAS15 controls](ias15_modes_strict_result.json) | `orbit-lab run Apophis --method ias15 --output ias15.json` |
| [Local clocks](everhart27_clock_benchmark.json) | `orbit-lab clocks --output clocks.json` |
| [Apophis post-flyby step control](everhart27_postflyby.json) | `orbit-lab postflyby --output postflyby.json` |
