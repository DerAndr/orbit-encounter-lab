# W2-D3 Apophis attitude and Yarkovsky calculations

Run the commands below from the repository root. Each writes a new JSON result at the supplied path.

## Torque-free conservation

Install the base package with `python -m pip install .`, then run:

```bash
output_dir=$(mktemp -d)
python -m studies.wave2.spin.yarkovsky --offline-only --output "$output_dir/conservation.json"
```

The four-day rigid-body integration requires NumPy and SciPy. It checks a quaternion norm error below `1e-14` and relative errors below `1e-12` for rotational energy, angular momentum magnitude, and the inertial angular momentum vector.

## Flyby, spin sweep, and post-flyby propagation

Set up the Linux x86-64 or WSL2 x86-64 CPU environment from the [repository installation instructions](../../../README.md#install), including ASSIST, REBOUND, and a C compiler. Fetch the digest-verified ephemeris and native build inputs:

```bash
output_dir=$(mktemp -d)
orbit-lab fetch
python -m studies.wave2.spin.yarkovsky --fetch-assets
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m studies.wave2.spin.yarkovsky \
    --workers 2 --output "$output_dir/w2_d3_result.json"
```

The default calculation integrates 128 rotational phases for each of the six shape and pole variants. It then propagates selected post-flyby nongravitational coefficients through the 2036, 2044, and 2051 encounters and recomputes the 2036 keyhole displacement in the first one-dimensional fiber of the historical 2009 solution. `--spin-only` ends after the flyby and spin sweep and requires only the `orbit-lab fetch` inputs. Use it with a smaller `--phases` value for a short live check.

[Frozen inputs](inputs.json) contain the heliocentric ICRF state of JPL orbit 220 at JD 2459215.5 TDB and three scalar calibrations from the historical 2009 force-model comparison. The full run uses the repository's DE441 and SB441-N16 subsets through 2036. The 2044 and 2051 integrations use DE442s with the archived solar, planetary, Earth harmonics, relativistic, and nongravitational force terms. The [NAIF planetary SPK directory](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/) supplies the DE442s kernel, and the [JPL planetary ephemeris export](https://ssd.jpl.nasa.gov/ftp/eph/planets/ascii/de442/header.442) supplies its constants header.

The [published aggregate](../../../docs/data/wave2-studies.json) has the comparison fields under `w2_d3_spin_yarkovsky`. Compare the 2029 closest-approach range, the long-axis-mode phase counts, the 2036, 2044, and 2051 nominal dispersions, and the keyhole displacement. The original 2036 keyhole flank brackets are resolved to about 1.2 mm in initial semimajor axis. Low-order digits can vary across builds.
