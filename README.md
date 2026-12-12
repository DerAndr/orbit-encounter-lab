# Orbit Encounter Lab

Numerical experiments on the nominal trajectories of 433 Eros and 99942 Apophis. The [project site](https://derandr.github.io/orbit-encounter-lab/) presents archived results and their limitations.

## Website and translation versions

The [site footer](https://derandr.github.io/orbit-encounter-lab/#site-release) shows the GitHub Pages release and the revisions of the English, Russian, and German editions. The numbers are maintained in the `site-release` section of [`docs/index.html`](docs/index.html). The first numbered site release is `1.0.0`.

- Develop the project and revise the source website text in English first. When English website content changes, increment its revision and set its source revision to the same number.
- Update translations after the English source is ready. For each updated translation, increment its own revision and record the English revision it was checked against. A translation that has yet to be updated keeps both of its previous numbers.
- Increment the site version for each GitHub Pages release, including a translation-only release. The site version is independent of the Python package version. When changing a number, update both its displayed text and the corresponding `data` element's `value` attribute.

Run `python tests/check_site.py` with Playwright and Chromium installed to check the site.

## Install

Use Linux x86-64 or WSL2 x86-64 with Python 3.11 or newer. The native collocation implementation uses the platform's C `long double`. The reference runs used 64-bit significands. On Ubuntu 24.04, install the compiler and venv support first with `sudo apt-get update && sudo apt-get install build-essential python3-venv`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install setuptools wheel rebound==4.5.0
python -m pip install --no-build-isolation -r requirements.txt
python -m pip install .
orbit-lab verify --archives docs/data
orbit-lab fetch
```

The check is offline after Python dependencies have been installed. It exercises the collocation table and synthetic polynomial root isolation and checks SHA-256 digests of the frozen inputs and published result files. For the check alone, `python -m pip install .` is sufficient. Install REBOUND first and build ASSIST in the same environment so its native library is available at runtime.

The fetch command reconstructs two short ephemeris kernels using HTTP byte ranges and retrieves three versioned ASSIST headers. Every resulting file is checked against a pinned digest. Files default to `~/.cache/orbit-encounter-lab`, or set `ORBIT_LAB_CACHE` to an alternate directory before running commands. Native shared objects are built on first use with `cc`, or the compiler specified by `CC`. Fetch uses [JPL NAIF DE441 Part 2](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de441_part-2.bsp), [JPL SB441-N16](https://ssd.jpl.nasa.gov/ftp/eph/small_bodies/asteroids_de441/sb441-n16.bsp), and [ASSIST source headers at the versioned commit](https://github.com/matthewholman/assist/tree/69e003ea075511dfdeb122c7c87787296ba08e88/src). Downloaded files are stored outside the clone by default.

If WSL cannot reach the JPL hosts but Windows can, install the package on Windows with `python -m pip install .` and run `python -m orbit_encounter_lab fetch` there. Set `ORBIT_LAB_CACHE` to a directory accessible from both systems and use its Linux path in WSL for the integration.

## Reproduce the CPU experiments

```bash
orbit-lab run Eros --method isolation --output eros.json
orbit-lab run Apophis --method isolation --output apophis.json
orbit-lab run Apophis --method adaptive --output adaptive.json
orbit-lab run Apophis --method ias15 --output ias15.json
orbit-lab apophis-clock-trace --output apophis-clock-trace.json
orbit-lab clocks --output clocks.json
orbit-lab postflyby --output postflyby.json
```

Each command integrates anew from the frozen SBDB covariance epoch using JPL ephemeris coefficients and reports its measured results. The Eros locator run is short. The Apophis isolation run uses a 45-minute step after November 25, 2028 and can take minutes. The time-origin and post-flyby comparisons repeat complete integrations and take longer. The adaptive profile uses two-part local time origins, an eight-subinterval event scan, and absolute full-step versus two-half-step discrepancy tolerances of 2e-7 m in position and 5e-8 mm/s in velocity. The IAS15 command compares `global` and `prs23` control modes at a strict 1e-12 tolerance for Apophis, two time origins, and two sampling protocols. `orbit-lab run --help` lists profile controls. `python -m orbit_encounter_lab` is equivalent to `orbit-lab`.

The frozen data and published archives are described in [CPU data provenance](docs/data/CPU-PROVENANCE.md). The pipeline compares nominal minima of the Earth-relative distance with JPL CAD and independent Horizons or JPL reference SPK measurements. Differences also reflect force models and input precision. Agreement on one numerical trajectory does not establish a general completeness guarantee, and nominal distances cannot estimate impact probability. Timing and low-order floating-point digits may vary across machines and builds.

The Apophis clock trace command runs the strict IAS15 pair and four floor controls from the same frozen SBDB orbit 220 initial state. Compare the output with the [Apophis clock trace archive](docs/data/apophis-clock-trace.json). It reports the same 147 TDB samples, the two types of encounter comparison and the control runs. The command performs six propagations and requires the ASSIST and REBOUND runtimes and assets from the installation steps.

Regenerate the site's static plot from the published archive with
`python src/orbit_encounter_lab/apophis_clock_plot.py docs/data/apophis-clock-trace.json docs/apophis-clock-trace.svg`.

## Homepage flyby figure

The homepage shows the Earth-relative trajectory predicted by JPL orbit 220 around the 13 April 2029 closest approach. The projection uses an equal distance scale on both axes. At the minimum, the positive x-axis follows the tangential relative velocity and the positive y-axis points from Earth's center to Apophis. The [plotted samples](docs/data/apophis-flyby-2029.json) cover four hours on each side of the minimum at five-minute intervals on the TDB time scale.

In the installed package environment, add Matplotlib with `python -m pip install matplotlib` and run `orbit-lab fetch` to prepare the verified DE441 subset. Convert the [JPL orbit 220 transfer kernel](https://ssd.jpl.nasa.gov/ftp/eph/small_bodies/apophis/sb-99942-220.tsp) with the [NAIF TOBIN utility](https://naif.jpl.nasa.gov/pub/naif/toolkit_docs/MATLAB/ug/tobin.html). The published figure uses the little-endian binary SPK produced by Windows x64 TOBIN. On Windows, first write a CRLF copy of the downloaded transfer file. For a native TOBIN that accepts the downloaded line endings, pass the transfer file directly.

~~~powershell
python -c "from pathlib import Path; text = Path('sb-99942-220.tsp').read_text(encoding='ascii'); Path('sb-99942-220-crlf.tsp').write_text(text, encoding='ascii', newline='\r\n')"
tobin sb-99942-220-crlf.tsp sb-99942-220.bsp
python -m orbit_encounter_lab.apophis_flyby_plot `
  --apophis sb-99942-220.bsp --de441 'path/to/apophis_eph_de441.bsp' `
  --data docs/data/apophis-flyby-2029.json --plot docs/apophis-flyby-2029.png
~~~

With PyERFA 2.0.1.5 installed, add `--spatial-data docs/data/apophis-orbit-scales/ephemeris.json` to regenerate the interactive samples of Apophis and the Moon. Omit `--plot` for JSON-only regeneration.

The generator checks both kernel digests before sampling the trajectory. The minimum geocentric distance is 38,011.453522 km, consistent with the previously [archived JPL reference event](src/orbit_encounter_lab/data/apophis_mission_events.json).

## Windows CPU/CUDA benchmark

The standalone benchmark requires Windows x64, MSVC Build Tools with Windows SDK, and CUDA Toolkit. The archived run used CUDA 12.8 with an NVIDIA GeForce RTX 2060. It uses a different, historical uncertainty input and force configuration. See the [benchmark setup and reproduction guide](hardware/README.md).

```powershell
python -m pip install -r hardware/requirements.txt
python hardware/ephemeris.py
python hardware/build.py
$env:OMP_NUM_THREADS = '6'
python hardware/benchmark.py --cpu-model 'Intel Core i7-10750H' --output hardware-result.json
```

## Archived turnover and second-wave studies

The site's *Force-model sensitivity of impact ensembles*, *Second-wave studies*, *Mathematical formulation*, and *Calculation flow* sections describe how many impact orbits change class when the dynamical force model or numerical settings change, how much of that shift is absorbed by orbit refitting, how short-arc non-Gaussianity and 2029 spin–orbit torques contribute, and how 6D Bernstein range bounds and two-part-time GPU screening reduce full-model integration cost. The verified aggregates are in [docs/data/turnover-studies.json](docs/data/turnover-studies.json) ([provenance](docs/data/TURNOVER-PROVENANCE.md)) and [docs/data/wave2-studies.json](docs/data/wave2-studies.json) ([provenance](docs/data/WAVE2-PROVENANCE.md)). Recompute their identities offline with `python -m unittest tests.test_turnover_archive tests.test_wave2_archive`. The current W2-D1 runner has a separate [provisional two-way comparison](docs/data/wave2-studies-two-way.json) checked by `python -m unittest tests.test_wave2_two_way_archive`. Completed results and open directions are documented in [RESEARCH-LOG.md](RESEARCH-LOG.md).

To regenerate the second-wave calculations, follow the [study runners and platform-specific setup instructions](studies/wave2/README.md).

## Scientific software and methods

The CPU experiments call [ASSIST](https://doi.org/10.3847/PSJ/acc9a9) and [REBOUND](https://rebound.readthedocs.io/en/latest/) at runtime. Dense event isolation uses Bernstein subdivision and sign variation as described by [Biscani and Izzo (2022)](https://doi.org/10.1093/mnras/stac1092). The native integrator implements an Everhart-type collocation reconstruction.


