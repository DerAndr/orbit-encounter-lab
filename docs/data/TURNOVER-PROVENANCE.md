# Turnover studies: data provenance

`turnover-studies.json` condenses the single-force, validation-object, estimator, GRSS/ASSIST, and CAD studies shown in the *Force-model sensitivity of impact ensembles* section of the site (archived 5 December 2026). It holds verified aggregates only; per-clone arrays stay in the local laboratory that produced them.

## What is in the file

| Key | Content |
|---|---|
| `turnover_law` | 20 force steps on Apophis (2009 archive), 2013 GM3 and 2026 OS: keyhole shift Δa₀, strip width w, R = abs(Δa₀)/w, observed loss fraction b/P₀ and the prediction min(1, R). `max_deviation` is the largest absolute difference (0.000431). |
| `apophis_2009` | Ten cumulative DE441 dynamical models, 16 independent 1D fibers, strip edges bracketed to 1.2 mm in a₀, exact normal-distribution masses, class counts of the 1,536-clone archive, strict re-integration result. |
| `gm3_2013`, `os2026` | Frozen-snapshot checks against Horizons and CAD, a priori LOV branch-discovery results, ensemble estimates, 16-fiber keyhole geometry per step. |
| `sx55_2022` | Direct impactor without an earlier encounter: 232 shared impacts, no class change. |
| `blind_discovery` | Propagation counts and outcomes of the searches and their baselines. |
| `multifidelity` | Same-session wall-clock, effective sample size and probability for strategies S1, S3, S4 and S5, plus the verified audit results and simulated coverage. |
| `analytic_coverage` | Output of `hardware/analytic_coverage.py` for the two-interval benchmark. |
| `grss_vs_assist`, `cad_vs_mission_spk` | Agreement bounds of the independent codes and the diagnostics of the 214 km CAD difference. |
| `source_result_sha256`, `kernels_sha256` | SHA-256 digests of the original local result files and of the DE441 and SB441-N16 kernels the calculations used. |

## What can be rechecked from this repository

`python -m unittest tests.test_turnover_archive` recomputes the turnover law, the mass-balance identities (P_B − P_A = a − b, F = a + b), the class-count totals, the speed-up and effective-sample ratios, and the agreement bounds from the stored numbers. `python hardware/paired_transitions.py` and `python hardware/analytic_coverage.py` reproduce the two calculations that need no ephemeris.

The integrations behind the remaining numbers use ASSIST, REBOUND and a locally patched copy of GRSS 4.6.0 with the DE441 and SB441-N16 kernels. They are not part of the public package. The digests above identify the original result files so that a future export can be compared with this archive.

## Conventions

- Probabilities describe frozen Gaussian orbit solutions, not current impact risk.
- Event: first entry into a sphere of 6,378.1363 km around Earth's center inside the stated window; an earlier entry is reported separately and never occurred in these studies.
- Dimensionless probability masses are reported as fractions of initial probability. Shifts and widths are in meters of the initial semi-major axis.
- Signs: Δa₀ is the position of the strip after the change minus before it.
