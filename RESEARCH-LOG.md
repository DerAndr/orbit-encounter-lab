# Research Log: Baseline, Second-Wave Results, and Open Directions (2026)

This document records the scientific progression of the **Orbit Encounter Lab** repository: the completed baseline studies (Part I), the five completed second-wave studies archived on 5 December 2026 (`W2-D1` through `W2-D5`, Part II, verified in [docs/data/wave2-studies.json](docs/data/wave2-studies.json) and [WAVE2-PROVENANCE.md](docs/data/WAVE2-PROVENANCE.md)), and the remaining open extensions (Part III).

All probability statements in this log refer to well-defined mathematical models (specified observation sets, force profiles, and encounter sphere criteria) and do not represent operational impact hazard assessments.

---

## Part I — Completed Baseline Log

### 2026-12-04 · High-Order Nominal Propagation, Clock-Origin Forensics, and Hardware Replay

- **Nominal close-approach reconstruction (`433 Eros`, `99942 Apophis`):** Implemented an order-27 Radau collocation integrator (`14` stages, fixed, variable, and step-doubling adaptive schedules) alongside an `ASSIST 1.2.3` / `REBOUND 4.5.0` `IAS15` reference on `DE441` and `SB441-N16` ([README.md](README.md), [CPU-PROVENANCE.md](docs/data/CPU-PROVENANCE.md)).
- **Certified dense event location:** Compared an 8-subinterval grid scan against polynomial root isolation by Bernstein subdivision across Chebyshev ephemeris record boundaries (`src/orbit_encounter_lab/everhart27_isolation.py`), matching all `5` geocentric minima on Eros and `17` on Apophis while resolving closely spaced synthetic extrema missed by coarse grids.
- **FP64 time-origin amplification across the 2029 Apophis flyby:** Demonstrated that shifting only the numerical `IAS15` time origin from `J2000` (`JD 2451545.0`) to an encounter-local epoch (`JD 2462240.5`) under identical forces and initial states produces a `−5,570.874 km` difference in the March 2036 minimum range (`docs/data/apophis-clock-trace.json`), driven by nanosecond rounding at the `10⁻⁴ d` step floor during the 2029 flyby and reduced below `1 km` by binary-aligned floor controls or split two-word clocks $t = T_{\mathrm{ref}} + \delta t$.
- **Paired CPU/CUDA ensemble replay:** Verified deterministic seed regeneration (`hardware/reproduce_proposal.py`) and identical per-clone classifications between OpenMP CPU and CUDA FP64 `DOP853` (`hardware/orbit.cu`, `5.59×`–`6.40×` warm GPU speedup on `1,536` historical Apophis clones).

### 2026-12-05 · Single-Force Keyhole Turnover, Blind Branch Discovery, Multi-Fidelity Auditing, and Cross-Code Parity

- **Paired directional transition accounting:** Formulated clone-paired gain mass $a$, loss mass $b$, net probability shift $\Delta P = a - b$, total class turnover $F = a + b$, and bounded-weight zero-hit upper bounds (`hardware/paired_transitions.py`).
- **Universal geometric keyhole turnover law across four objects:** Over `20` single-force transitions on `99942 Apophis` (2009 archive on `DE441`), held-out resonant return objects `2013 GM3` (`2026 → 2034`, `9:8` resonance, keyhole width $w = 97.50\text{ m}$ in $a_0$, keyhole-clone 2026 flyby at `7.71 R_E` versus `40.93 R_E` nominal) and `2026 OS` (`2026 → 2036`, $w = 260\text{ km}$), plus direct impactor control `2022 SX55` (`0` class flips across `232` shared impacts), verified that the conditional fraction of impacting orbits losing their impact classification obeys
  $$\frac{b}{P_0} = \frac{a}{P_1} = \min\!\left(1, \frac{|\Delta a_0|}{w}\right)$$
  within `0.043` percentage points (`docs/data/turnover-studies.json`, [TURNOVER-PROVENANCE.md](docs/data/TURNOVER-PROVENANCE.md)).
- **Force-by-force attribution on Apophis (`2009 → 2029 → 2036`):** Bracketed keyhole edges to `1.20 mm` in $a_0$ across `16` independent 1D fibers (`w = 4.12 m`). Showed that 11-body Einstein–Infeld–Hoffmann (EIH) relativity (`−2.052 m`) and the `16` massive asteroids (`+2.040 m`) nearly cancel in net probability (`−0.012 m`) while each individually replaces ~`50%` of the impacting orbits; Earth's $J_2$ during the 2029 flyby shifts the strip by `+3.205 m` (`78%` turnover); and nongravitational terms $A_1, A_2$ shift it by `+1.89 km` (`100%` turnover).
- **A priori curved-LOV discovery and interval-coverage calibration:** Using the leading right-singular vector of the post-flyby velocity Jacobian $\partial \mathbf{v}_{\mathrm{post}}/\partial \mathbf{z}$, commensurability scans $a_{\mathrm{res}} = (m/k)^{2/3}\text{ au}$, local LOV densification, and b-plane Newton refinement, recovered the resonant impact branches on Apophis, `2013 GM3`, and `2026 OS` without prior branch centers. On an exact two-branch normal benchmark (`hardware/analytic_coverage.py`), showed `126×` RMSE reduction at nominal `93.8%–95.3%` coverage when both branches are covered versus `10.9%` coverage (`7/64`) when one branch is missed.
- **Audited multi-fidelity importance sampling (`S5`):** Combined a low-fidelity solar-1PN pilot (`207` trajectories), a `12`-trajectory full-model shift calibration $\Delta z_0$, a recentered defensive proposal, a signed b-plane screen, and randomized Horvitz–Thompson / Prescott–Baker tail auditing with inverse inclusion weights $1/\pi_i$ and Neyman-optimal $\pi^*$. Achieved `1.48×` and `2.27×` wall-clock speedups and `1.20×` and `2.02×` higher `ESS/s` than direct full-model importance sampling (`S1`), with `94.1%–95.6%` empirical 95% CI coverage across `1,024` simulated replicates.
- **Independent continuous-arc cross-check (`GRSS 4.6.0` vs. `ASSIST 1.2.3`) and `214 km` CAD diagnostics:** Verified `0 m/s²` acceleration parity on `15` states, `≤ 0.10 m` agreement over `8` years on Eros, `≤ 0.19 m` pre-2029 agreement on Apophis, and `≤ 1.21 m` post-2029 7-year agreement once `GRSS`'s fixed `MJD` time origin (`3.8 km` scatter across 2029) and `1 d` initial step floor (`1.4 km` jump) are accounted for. Checked `51` force and ephemeris variants against the `214.394 km` offset between the Apophis `#220` JPL reference SPK and JPL CAD in March 2036, showing that `(SPK − CAD)` and `(Horizons − SPK)` share a single 8-encounter stretching mode (`weighted cosine similarity 0.994`) rather than a single omitted acceleration term.

### Open Scientific Boundaries of the Baseline

1. **Frozen epoch covariance:** All turnover studies above hold the initial Gaussian orbit distribution $(\hat{\mathbf{x}}_0, \Sigma_0)$ fixed while varying the forward propagation force model. In operational orbit determination, changing the dynamical model also shifts the best-fit state and covariance when refitted to astrometric and radar observations.
2. **Gaussian approximation on ultra-short arcs:** On 1-day discovery arcs such as `2026 OS` (`12` optical observations), linear Gaussian covariance approximations diverge by ~`20%` from nonlinear impact monitoring because the posterior in topocentric range and range-rate $(\rho, \dot{\rho})$ is strongly curved.
3. **Time-invariant $A_2$ across deep planetary flybys:** Standard ephemeris profiles treat the Yarkovsky secular drift parameter $A_2$ as constant across the `5.96 R_E` April 2029 Apophis encounter, neglecting gravitational spin-state reshaping during the flyby.
4. **Fiber-wise versus full 6D topological range bounds:** Bracketing keyhole intervals on `16` independent 1D fibers leaves open the formal possibility of detached micro-branches or sheet folding between fibers in 6D phase space.
5. **Fixed-grid simplified physics on GPU:** The current CUDA kernel (`hardware/orbit.cu`) evaluates a shared explicit `DOP853` mesh under `DE440s`, whereas adaptive close-encounter stepping and two-part-time `DE441 + EIH + J2` physics run only on CPU.

---

## Part II — Completed Second-Wave Studies (2026-12-05)

All five directions outlined for 2026 were implemented, independently verified against `0` NaN/Inf tokens and exact algebraic identities (`tests/test_wave2_archive.py`), and published in aggregate form in [docs/data/wave2-studies.json](docs/data/wave2-studies.json).

### D1 update of 12 December 2026 · Provisional two-way calculation

The [two-way calculation](docs/data/wave2-studies-two-way.json) repeats all 14 synthetic fits and ten force-model transitions with 256 weighted draws per transition. The 1,500-day Apophis arc uses 180 optical observations and two synthetic radar epochs. At each reception epoch the solver finds the earlier reflection and transmission times. It predicts half the total geometric light path and its derivative with respect to reception time. The [calculation guide](studies/wave2/od/README.md) describes the station approximation and omitted delays.

| Change of force model | Frozen shift (m) | Refit residual (m) | κ | Frozen turnover ± SE | Refit turnover ± SE |
|---|---:|---:|---:|---:|---:|
| Newtonian to solar 1PN | -3063.887 | +196.025 | +0.936021 | 1.07e-08 ± 3.4e-09 | 5.76e-07 ± 3.7e-07 |
| Solar 1PN to full gravity | +2.907 | +10.207 | -2.511373 | 3.8e-07 ± 2.2e-07 | 1.18e-07 ± 2.9e-08 |
| Full gravity to gravity with A1 and A2 | +1703.823 | +2389.201 | -0.402259 | 3.11e-05 ± 1.8e-05 | 0.000198 ± 9.5e-05 |

For each model, the offset is the keyhole-center semimajor axis minus the fitted semimajor axis. The refit residual is the change in that offset. The coefficient κ is one minus the absolute refit residual divided by the absolute frozen shift. A negative value means that refitting increased the magnitude of the residual relative to the frozen shift. Turnover is the weighted mass of gains plus losses. Each uncertainty is one Monte Carlo standard error conditional on the fitted model and selected proposal. Large relative errors limit comparisons of turnover ratios.

**Fit sensitivity.** The solar 1PN fit for this arc reached the eight-iteration limit. In the two-draw sensitivity run, increasing the limit to 24 left its stored state and covariance unchanged. Stationarity remains unresolved. The full-gravity fit on the one-day synthetic 2026 OS arc also reached the limit. With the larger allowance its fitted semimajor axis increased by 209 m, more than the 107 m magnitude of the frozen solar-to-full-gravity shift. Both other one-day fits depend on that starting solution. The 209 m measures sensitivity of the orbit fit. The change in the keyhole under this perturbation remains unmeasured. The separate real 2026 OS validation fit also reached its limit. These results remain provisional.

The transitions compare sets of forces. They cannot isolate Earth's quadrupole or the transverse acceleration alone. The older archive uses an earlier time conversion and another radar model. Sampling distributions also differ. Neither table provides a revised impact probability for Apophis.

### D1 · Historical 5 December proxy calculation · Joint Orbit Determination and Propagation Turnover ($\kappa_{\mathrm{OD}}$)

- **Code validation on real MPC ADES observations:** Using topocentric `DE441` light-time astrometry, MPC `ObsCodes.txt` station parallax, and IAU 2006 Earth orientation, weighted nonlinear least-squares (WLS) fits reproduce JPL SBDB solutions to **`0.304 σ`** on `2026 OS` (`12` exposures, `χ²/dof = 1.404`, RMS `0.066"`) and **`0.326 σ`** on `2013 GM3` (`63` exposures, `χ²/dof = 0.646`, RMS `0.653"`).
- **Observational absorption across four synthetic arc-length regimes (`N = 256` paired draws per transition, `14` symmetric positive-definite covariances):**
  $$\kappa_{\mathrm{OD}} = 1 - \frac{\left|\left(a_0^{\mathrm{kh}}(\mathcal{M}_B) - \hat{a}_{0,B}\right) - \left(a_0^{\mathrm{kh}}(\mathcal{M}_A) - \hat{a}_{0,A}\right)\right|}{\left|\Delta a_0^{\mathrm{frozen}}\right|}$$
  1. **Newtonian to solar 1PN.** The archived values were −0.018, +0.026, +0.361 and +0.936 on the four arcs. The objects and observation geometries differ, so arc length alone cannot explain this sequence.
  2. **Solar 1PN to full gravity.** On the 1,500-day arc the archived coefficient was −2.52. There were 13 shared hits with the orbit frozen and none after refitting.
  3. **Full gravity to gravity with A1 and A2.** The archived coefficients were −0.172 at 180 days and −0.402 at 1,500 days. The latter turnover estimates were 1.985 × 10⁻⁴ after refitting and 3.114 × 10⁻⁵ with the orbit frozen. Their ratio describes this sample.

### D2 · Non-Gaussian Short-Arc Posteriors (Rubin / LSST Regime)

- **Exact attributable-plus-range parameterization:** The mapping $(\alpha, \delta, \dot{\alpha}, \dot{\delta}, \rho, \dot{\rho}) \leftrightarrow \mathbf{x}_{\mathrm{SSB}}$ inside the bound heliocentric Admissible Region ($\mathcal{E}_{\mathrm{helio}} < 0$, $\rho > 0$) has exact Jacobian determinant $|\det \partial\mathbf{x}_0 / \partial(\mathcal{A}, \rho, \dot{\rho})| = \rho^4 \cos^2\delta$, verified against central finite differences to **`4.60 × 10⁻¹⁰`** (`roundtrip 1.73 × 10⁻¹⁸`).
- **Synthetic 1-night Rubin `X05` direct impactor (`0.30 d`, `6` exposures, `64` noise trials):** Exact astrometric likelihood $p_{\mathrm{exact}}$ cuts RMSE by `1.37×` ($\rho$), `2.22×` ($\dot{\rho}$, 95% CI coverage `95.3%` vs. `89.1%`), `3.82×` ($e$, `0.201` vs. `0.770`), and `3.95×` ($1/a$), shifts mean impact probability by `+17.6%`, and achieves **`95.3%` (`61/64`)** empirical 95% CI coverage across `64` defensive-IS replicates against a `4,096`-clone reference.
- **`2026 OS` 1-day arc (`N = 512`, `185` hits, `0/64` strict `1e-10` flips):** Linearized Keplerian keyhole coordinates depart from the sky manifold ($\chi^2_{\mathrm{exact}} = 1.28 \times 10^6$), whereas the attributable LOV stays on-manifold (`−1.388 σ`). Exact two-factor paired decomposition (`identity error = 0.0`) shows that the entire probability shift ($\Delta P_{\mathrm{total}} = -1.806 \times 10^{-6}$ on synthetic `0.21"`, `−1.650 × 10⁻⁶` on public MPC ADES) comes from posterior non-Gaussianity ($F_{\mathrm{posterior}} = 2.405 \times 10^{-6}$), while `solar → gravity_mission` produces `0` flips (`0 / 512`).

### D3 · Spin–Orbit Tidal Reshaping at the 2029 Apophis Flyby and $\Delta A_2$

- **Rigid-body quaternion `DOP853` validation:** Conserves torque-free energy to `4.52 × 10⁻¹⁶`, angular momentum magnitude to `3.69 × 10⁻¹⁶`, and unit quaternion norm to `2.22 × 10⁻¹⁶` across all `768` flyby runs (`128` rotational phases × `6` shape/pole variants along the `DE441` `#220` `38,011 km = 5.96 R_E` encounter).
- **Post-flyby spin & $A_2$ dispersion:** Nominal tumbling period shifts from `30 h` to `[18.59, 48.95] h`, effective obliquity spans `[148.4°, 174.7°]`, and scaled $A_2^{\mathrm{post}}$ spans `[−2.979, −2.432] × 10⁻¹⁴ au/d²` (`[−3.135, −2.237] × 10⁻¹⁴ au/d²` envelope; `11/128` elongated and `26/128` rounded phases cross the $I_3/I_2$ separatrix into Long-Axis Mode tumbling).
- **Range spread vs. keyhole timing (`DE441` → 2036, `DE442s` → 2044/2051):** Unknown 2029 spin phase spreads the nominal 2036 close-approach distance monotonically by **`7.19 km`** (`11.81 km` envelope), growing to `26.20 km` in `2044` and **`51.81 km`** (`85.06 km` envelope) in `2051`. Because the `2029` flyby amplification precedes the post-flyby $\Delta A_2$ jump, the 2009-referenced 2036 keyhole shifts by only **`1.26 mm`** (`0.00031 w`), versus **`405.7 m` (`98.5 w`)** had the same $\Delta A_2$ acted pre-2029.

### D4 · Hybrid 6D Chebyshev–Bernstein Surrogate + Unbiased $1/\pi_i$ Audit (`S6`)

- The 6D polynomial fits a signed projection at a fixed epoch. In exact arithmetic, Bernstein coefficients enclose the fitted scalar s. The [classifier](studies/wave2/bernstein.py#L268-L283) separately bounds g = (s/w)² − 1. Its lower bound is −1 whenever the interval for s contains zero. The 2D and 6D checks found no enclosure violations in the tested sub-boxes. Maximum observed basis discrepancies were below 2 × 10⁻¹⁴. These checks do not bound trajectory or fit errors.
- **Unbiasedness under severe polynomial degradation (`1,024` repeats × `512` clones, $\pi_{\mathrm{cert}} = 0.05$):** Empirical 95% CI coverage holds at **`94.53%`** (`d_par = 6`, `0.0` wrong certifications), **`93.26%`** (`d_par = 2`, `113.5` wrong certifications/512), and **`95.31%`** (`d_par = 1` linear surrogate, `154.9` wrong certifications/512).
- In the historical DE441 gravity benchmark, setup took 48 calls (3 for the local direction, 10 for bracketing and 35 for fitting). Of 512 draws, S6 screened 502 and checked 10 unresolved cases plus 28 randomly selected screened cases. The archive reports no disagreement among the 502 preliminary labels against the stored direct outcomes. Independently weighting the 512 stored flags gives (1.080 ± 0.054) × 10⁻⁵, with one Monte Carlo standard error. This is a historical model result. S1 and S6 used different proposals. The ratio 719/86 = 8.36 compares full-model calls. Uneven CPU load limits the timing comparison.

### D5 · Two-Part-Time `SplitTime` CUDA Integration and Warp-Compacted `S5` on GPU

- **Two-part FP64 time (`t = T_ref + δt`, `2⁻¹⁶ d` grid):** At sub-ULP `2⁻³² d` steps near `JD 2461000.5`, single-`double` JD stalls (`2.012 s` cumulative time-rounding drift), whereas `SplitTime` achieves **`0.000000 ns`** drift on both CPU and RTX 2060 GPU; over `200,000` `1e-5 d` close-encounter steps, single-`double` JD accumulates a `44.68 km` position residual relative to `SplitTime`.
- **Warp-compacted `GPU-S5` (`DE440s` 10-body + solar 1PN + Earth $J_2$):** Matches OpenMP CPU classifications identically (`0` flips, `max |d_cpu − d_gpu| = 0.0 km`, `0` outside-core oracle hits at `N = 4,096` and `N = 16,384`). At `N = 16,384`, compacting `3,885/16,384` (`23.7%`) active clones via Volta+ `__ballot_sync`/`__shfl_sync` runs in **`6.301 s`** (`313.06 ESS/s`, `Time-to-1%-SE = 28.10 s`), achieving **`1.62×`** speedup over uncompacted `GPU-S1` (`10.183 s`), **`7.84×`** over `CPU-S5`, and **`8.44×`** over `CPU-S1`.

---

## Part III — Summary of Second-Wave Deliverables & Remaining Open Extensions

| # | Study | Headline Verified Result | Public Archive & Test | Remaining Open Extension |
|---|---|---|---|---|
| **D1** | **Joint OD + Propagation Turnover ($\kappa_{\mathrm{OD}}$)** | $\kappa_{\mathrm{OD}}$ for Newtonian to solar 1PN was `-0.018` at 1 d and `+0.936` at 1,500 d with the historical proxy. Adding A1 and A2 gave `-0.402` on the long arc | `wave2-studies.json` (`test_joint_od_absorption_is_recomputed`) | Full multi-year raw MPC ADES + radar archival refit (pre-2021 Apophis cutoff & `2024 YR4`) and post-2029 recovery scheduling |
| **D2** | **Non-Gaussian Short-Arc Posteriors (LSST)** | `3.8×–4.0×` lower $e, 1/a$ RMSE; `95.3%` CI coverage; `100%` of `2026 OS` shift is non-Gaussian (`0` dynamics flips) | `wave2-studies.json` (`test_short_arc_identities`) | Multi-night (`1–14 d`) tracklet linking and SMC crossover where force-model shifts overtake posterior non-Gaussianity |
| **D3** | **2029 Tidal Spin Torque & $\Delta A_2$** | `7.19 km` 2036 & `51.81 km` 2051 range spread; `1.26 mm` post-2029 2036 keyhole shift (`< 10⁻¹⁵` conservation) | `wave2-studies.json` (`test_spin_orbit_flyby`) | Post-2029 $(a_{\mathrm{post}}, A_{2,\mathrm{post}})$ observability via radar and `Ramses`/`OSIRIS-APEX` tracking, lunar flyby terms, and `2051+` secondary keyholes |
| **D4** | **6D Bernstein Range Bounds + $1/\pi_i$ Audit (`S6`)** | `8.36×` fewer `DE441` runs (`86` vs `719`), `0` audit discrepancies, `93.3%–95.3%` coverage even at $d_\parallel=1$ | `wave2-studies.json` (`test_bernstein_audit`) | Multi-patch 6D Bernstein atlas across disconnected resonant strips along curved LOVs |
| **D5** | **Two-Part-Time Warp-Compacted CUDA (`S5`)** | `0.0 ns` `SplitTime` drift; `0` CPU/GPU flips; `8.44×` vs `CPU-S1` (`1.62×` vs `GPU-S1`) at `N = 16,384` | `wave2-studies.json` (`test_split_clock_cuda`) | Porting full 27-body `DE441` + 11-body `EIH` + `SB441-N16` Chebyshev tables onto device |

---

## Selected References

- Benson, C. J., Scheeres, D. J., Brozović, M., Chesley, S. R., Pravec, P., & Benner, L. A. M. (2023). Spin state evolution of (99942) Apophis during its 2029 Earth encounter. *Icarus*, 390, 115324. https://doi.org/10.1016/j.icarus.2022.115324
- Biscani, F., & Izzo, D. (2022). Reliable event detection for Taylor methods in astrodynamics. *Monthly Notices of the Royal Astronomical Society*, 513(4), 4833–4844. https://doi.org/10.1093/mnras/stac1092
- Del Vigna, A., Roa, J., Farnocchia, D., Micheli, M., Chesley, S. R., Milani, A., & Valsecchi, G. B. (2019). Completeness of impact monitoring. *Icarus*, 321, 647–660. https://doi.org/10.1016/j.icarus.2018.12.018
- Farnocchia, D., Chesley, S. R., Chodas, P. W., Micheli, M., Tholen, D. J., Milani, A., Elliott, G. T., & Bernardi, F. (2013). Yarkovsky-driven impact risk analysis for asteroid (99942) Apophis. *Icarus*, 224(1), 192–200. https://doi.org/10.1016/j.icarus.2013.02.020
- Holman, M. J., Akmal, A., Farnocchia, D., Rein, H., Payne, M. J., Weryk, R., Tamayo, D., & Hernandez, D. M. (2023). ASSIST: An ephemeris-quality test-particle integrator. *The Planetary Science Journal*, 4(4), 69. https://doi.org/10.3847/PSJ/acc9a9
- Losacco, M., Di Lizia, P., Armellin, R., & Wittig, A. (2018). A differential algebra-based importance sampling method for impact probability estimation on Earth resonant returns of near-Earth objects. *Monthly Notices of the Royal Astronomical Society*, 479(4), 5474–5490. https://doi.org/10.1093/mnras/sty1832
- Makadia, R., Farnocchia, D., Chesley, S. R., & Eggl, S. (2024). Gauss-Radau Small-body Simulator (GRSS): An open-source library for planetary defense based on NASA JPL tools. *arXiv:2412.06094*. https://doi.org/10.48550/arXiv.2412.06094
- Milani, A., Gronchi, G. F., De' Michieli Vitturi, M., & Knežević, Z. (2004). Orbit determination with very short arcs. I. Admissible regions. *Celestial Mechanics and Dynamical Astronomy*, 90, 57–85. https://doi.org/10.1007/s10569-004-6593-5
- Roa, J., Farnocchia, D., & Chesley, S. R. (2021). A novel approach to asteroid impact monitoring. *The Astronomical Journal*, 162(6), 277. https://doi.org/10.3847/1538-3881/ac193f
- Vavilov, D. E., & Hestroffer, D. (2025). Semilinear and Monte Carlo methods for asteroid impact monitoring. *Astronomy & Astrophysics*, 693, A195. https://doi.org/10.1051/0004-6361/202449310
- Vereš, P., Farnocchia, D., Chesley, S. R., & Chamberlin, A. B. (2017). Statistical analysis of astrometric errors for the most productive asteroid surveys. *Icarus*, 296, 139–149. https://doi.org/10.1016/j.icarus.2017.05.021

### 2026-12-19 - Bernstein screening and six-asteroid proposal comparisons

The [comparative report](studies/bernstein-six-asteroids/REPORT.md), [Russian edition](studies/bernstein-six-asteroids/REPORT-RU.md), and [aggregate evidence](studies/bernstein-six-asteroids/evidence.json) distinguish the closed same-draw screen from conditional proposal-sampling results. Outcomes vary by historical workload and cost allocation. No general speed advantage or present-day hazard inference follows.
