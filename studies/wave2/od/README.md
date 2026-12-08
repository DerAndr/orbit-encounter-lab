# Orbit determination and short-arc calculations

Run these commands from the repository root on Linux x86-64 or WSL2 x86-64. Follow the [CPU installation instructions](../../../README.md#install) and run `orbit-lab fetch` to prepare the SHA-256-verified DE441 subset, SB441-N16 perturber subset, and ASSIST headers. These calculations used NumPy 2.4.6, SciPy 1.17.1, ASSIST 1.2.3, and REBOUND 4.5.0. The installed package provides the ASSIST interface and compiles the Earth-harmonics gate on first use.

```bash
output_dir=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

python -m studies.wave2.od.joint_od_turnover \
  --n 256 --workers 2 --output "$output_dir/w2-d1.json"
python -m studies.wave2.od.short_arc_nongaussian \
  --workers 2 --output "$output_dir/w2-d2.json"
```

W2-D1 fits the two real optical arcs, repeats the orbit determination and propagation comparisons in four synthetic observing regimes, and estimates the paired impact-probability masses. W2-D2 checks the attributable transformation and its Jacobian, runs the 64-trial synthetic impactor calibration, and decomposes the paired probability differences for the 2026 OS short arc.

For shorter runs, add `--validation-only` to either command. Use separate output paths to retain both validation and full-run files. The W2-D1 check fits 12 and 63 optical observations for 2026 OS and 2013 GM3, respectively, and should recover the archived reduced chi-square values of 1.404 and 0.646 to the precision shown. The W2-D2 check repeats the attributable round trip and numerical Jacobian comparison with the frozen 2026 OS orbit. Compare the output with [the published second-wave aggregates](../../../docs/data/wave2-studies.json) and their [provenance](../../../docs/data/WAVE2-PROVENANCE.md). Wall-clock times and low-order floating-point digits may vary.

## Frozen inputs

- The two ADES JSON files preserve the frozen optical observations obtained from the Minor Planet Center (MPC). Both SHA-256 digests match the published archive. A new query can return a revised observation snapshot. [MPC Observations API](https://docs.minorplanetcenter.net/mpc-ops-docs/apis/get-obs/)
- `ObsCodes.txt` preserves the fixed-width code, longitude, and parallax constants used for the real and synthetic observations. It includes the relevant rows only. [MPC Observatory Codes API](https://docs.minorplanetcenter.net/mpc-ops-docs/apis/obscodes/)
- The SBDB files preserve the elements and covariance at JD 2461241.5 TDB for 2026 OS and JD 2456388.5 TDB for 2013 GM3. [JPL SBDB API](https://ssd-api.jpl.nasa.gov/doc/sbdb.html)
- `calibration.json` preserves the six values or vectors consumed from the earlier turnover calculations. These are the principal line-of-variations direction, gravity-model strip center, and proposal center for 2026 OS, the branch anchor for 2013 GM3, and the strip center and transverse coordinates on the first Apophis fiber. [Turnover provenance](../../../docs/data/TURNOVER-PROVENANCE.md)
- The full Apophis MPC response appears in the published provenance manifest. W2-D1 generates its Apophis observations from a synthetic cadence and the frozen 2009 orbital solution. The two runners use the ADES files bundled here.

Both runners check the fixture digests in `data/sha256.json` before executing calculations.
