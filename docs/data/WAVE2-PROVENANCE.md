# Second-wave studies: data provenance

`wave2-studies.json` condenses five second-wave studies archived on 5 December 2026 (`W2-D1` through `W2-D5`). It stores verified aggregate quantities only; per-clone trajectories and per-phase attitude time series remain in the local laboratory.

## What is in the file

| Key | Content |
|---|---|
| `w2_d1_joint_od` | Real MPC ADES validation against JPL SBDB (`2026 OS`, `2013 GM3`), WLS covariance diagnostics across four synthetic observation arc regimes (`1 d`, `12 d`, `180 d`, `1,500 d + 2 radar`), observational absorption $\kappa_{\mathrm{OD}}$, and `N = 256` paired turnover masses (`frozen` vs. `refit`). |
| `w2_d2_short_arc` | Attributable-plus-range Jacobian verification (`roundtrip`, central-difference determinant check), `64`-trial synthetic Rubin 1-night direct impactor benchmark (`X05`), and `2026 OS` 1-day exact two-factor decomposition (`posterior` vs. `dynamics`) on both Horizon-consistent synthetic and public MPC ADES observations. |
| `w2_d3_spin_yarkovsky` | Torque-free quaternion `DOP853` conservation check, `128`-phase $\times$ `6`-variant 2029 Apophis flyby spin sweep, monotonic `DE441` 2036 range dispersion (`de442s` extension to 2044 and 2051), and post-2029 vs. pre-flyby-equivalent 2036 keyhole shifts. |
| `w2_d4_bernstein_audit` | 2D/6D Chebyshev–Bernstein convex-hull enclosure unit tests, `1,024`-repeat offline coverage across accurate (`d_par = 6`) and under-resolved (`d_par = 2, 1`) surrogates, and live `DE441` `gravity_mission` `S6` benchmark (`48` fit + `38` audit calls) against same-session `S1` and `S5`. |
| `w2_d5_cuda_s5` | Two-part FP64 `SplitTime` (`T_ref + δt`) vs. single-`double` time-rounding drift and 2-day close-encounter tests, plus `N = 4,096` and `N = 16,384` OpenMP CPU vs. CUDA RTX 2060 benchmarks on `DE440s` (`S1` vs. warp-compacted `S5`). |
| `source_result_sha256`, `ades_input_sha256`, `kernels_sha256` | SHA-256 digests of the five original local result files, the three public MPC ADES files used to validate the fitting code, and the `DE441`, `SB441-N16`, and `DE442s` kernels. |

## What can be rechecked from this repository

`python -m unittest tests.test_wave2_archive` recomputes all observational absorption $\kappa_{\mathrm{OD}}$ identities, paired mass balances ($P_{\mathrm{after}} - P_{\mathrm{before}} = a - b$, $F = a + b$), two-factor probability decompositions, separatrix `LAM` thresholds, `DE441` call reductions, `ESS/s`, and `Time-to-1%-SE` ratios directly from the stored JSON aggregates.

## Recompute the calculations

The [second-wave reproduction guide](../../studies/wave2/README.md) provides the five executable runners, setup instructions, and comparison quantities. It includes a seeded offline reproduction of the D4 coverage calculation and a CUDA benchmark that compares scientific outputs with the archive.

## Conventions

- Probabilities describe frozen mathematical models and are not operational impact hazard assessments.
- Event criterion: first entry into a sphere of radius `6,378.1363 km` around Earth's center inside the stated window.
- Directional notation: `a` = gain (`miss -> hit`), `b` = loss (`hit -> miss`), $F = a + b$, $\Delta = a - b$.
