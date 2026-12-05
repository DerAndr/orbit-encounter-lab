# Research Log and Open Directions (2026)

This document records the scientific progression of the **Orbit Encounter Lab** repository and sets out five open research directions for 2026 in near-Earth asteroid close-encounter dynamics, rare-event impact probability estimation, and numerical verification.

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
- **Force-by-force attribution on Apophis (`2009 → 2029 → 2036`):** Bracketed keyhole edges to `1.20 mm` in $a_0$ across `16` independent 5D slices (`w = 4.12 m`). Showed that 11-body Einstein–Infeld–Hoffmann (EIH) relativity (`−2.052 m`) and the `16` massive asteroids (`+2.040 m`) nearly cancel in net probability (`−0.012 m`) while each individually replaces ~`50%` of the impacting orbits; Earth's $J_2$ during the 2029 flyby shifts the strip by `+3.205 m` (`78%` turnover); and nongravitational terms $A_1, A_2$ shift it by `+1.89 km` (`100%` turnover).
- **Blind curved-LOV discovery and interval-coverage calibration:** Using the leading right-singular vector of the post-flyby velocity Jacobian $\partial \mathbf{v}_{\mathrm{post}}/\partial \mathbf{z}$, commensurability scans $a_{\mathrm{res}} = (m/k)^{2/3}\text{ au}$, local LOV densification, and B-plane Newton refinement, recovered the resonant impact branches on Apophis, `2013 GM3`, and `2026 OS` without prior branch centers. On an exact two-branch normal benchmark (`hardware/analytic_coverage.py`), showed `126×` RMSE reduction at nominal `93.8%–95.3%` coverage when both branches are covered versus `10.9%` coverage (`7/64`) when one branch is missed.
- **Audited multi-fidelity importance sampling (`S5`):** Combined a cheap solar-1PN pilot (`207` trajectories), a `12`-trajectory full-physics shift calibration $\Delta z_0$, a recentered defensive proposal, a signed B-plane screen, and randomized Horvitz–Thompson / Prescott–Baker tail auditing with inverse inclusion weights $1/\pi_i$ and Neyman-optimal $\pi^*$. Achieved `1.48×` and `2.27×` wall-clock speedups and `1.20×` and `2.02×` higher `ESS/s` than direct full-physics importance sampling (`S1`), with `94.1%–95.6%` empirical 95% CI coverage across `1,024` simulated repeats.
- **Independent continuous-arc cross-check (`GRSS 4.6.0` vs. `ASSIST 1.2.3`) and `214 km` CAD diagnostics:** Verified `0 m/s²` acceleration parity on `15` states, `≤ 0.10 m` agreement over `8` years on Eros, `≤ 0.19 m` pre-2029 agreement on Apophis, and `≤ 1.21 m` post-2029 7-year agreement once `GRSS`'s fixed `MJD` clock origin (`3.8 km` scatter across 2029) and `1 d` initial step floor (`1.4 km` jump) are accounted for. Checked `51` force and ephemeris variants against the `214.394 km` offset between the Apophis `#220` mission SPK and JPL CAD in March 2036, showing that `(Mission − CAD)` and `(Horizons − Mission)` share a single 8-encounter stretching mode (`weighted cosine 0.994`) rather than a single omitted acceleration term.

### Open Scientific Boundaries of the Baseline

1. **Frozen epoch covariance:** All turnover studies above hold the initial Gaussian orbit distribution $(\hat{\mathbf{x}}_0, \Sigma_0)$ fixed while varying the forward propagation force model. In operational orbit determination, changing the dynamical model also shifts the best-fit state and covariance when refitted to astrometric and radar observations.
2. **Gaussian approximation on ultra-short arcs:** On 1-day discovery arcs such as `2026 OS` (`12` optical observations), linear Gaussian covariance approximations diverge by ~`20%` from nonlinear impact monitoring because the posterior in topocentric range and range-rate $(\rho, \dot{\rho})$ is strongly curved.
3. **Time-invariant $A_2$ across deep planetary flybys:** Standard ephemeris profiles treat the Yarkovsky secular drift parameter $A_2$ as constant across the `5.96 R_E` April 2029 Apophis encounter, neglecting gravitational spin-state reshaping during the flyby.
4. **Slice-wise versus full 6D topological certification:** Bracketing keyhole intervals on `16` independent fibres leaves open the formal possibility of detached micro-branches or sheet folding between fibres in 6D phase space.
5. **Fixed-grid simplified physics on GPU:** The current CUDA kernel (`hardware/orbit.cu`) evaluates a shared explicit `DOP853` mesh under `DE440s`, whereas adaptive close-encounter stepping and split-clock `DE441 + EIH + J2` physics run only on CPU.

---

## Part II — Open Research Directions for 2026

### Direction 1 · Joint Orbit Determination and Propagation Turnover ("The Frozen-Covariance Paradox")

#### 1. Motivation
When a force term $\delta \mathbf{f}$ (such as the `16` massive main-belt perturbers, full 11-body EIH relativity, or transverse nongravitational acceleration $A_2$) is added to a forward propagation from a *frozen* epoch state $\hat{\mathbf{x}}_0$, the initial semi-major axis of a resonant keyhole shifts by $\Delta a_0^{\mathrm{frozen}}$. However, if the orbit is **refitted to the raw optical and radar observations** under the updated force model $\mathcal{M}_B$, the least-squares solution $(\hat{\mathbf{x}}_0(\mathcal{M}_B), \Sigma_0(\mathcal{M}_B))$ adjusts to absorb the secular and long-period signature of $\delta \mathbf{f}$ over the observation arc. Quantifying how much keyhole turnover survives full orbit re-determination is essential for interpreting force-model sensitivity in real impact monitoring pipelines (`Sentry-II`, `Aegis`, `GRSS`).

#### 2. Mathematical Formulation
Let $\mathbf{r}(\mathbf{x}_0; \mathcal{M})$ denote the whitened astrometric/radar residual vector on an observation arc $[t_{\mathrm{obs,1}}, t_{\mathrm{obs,m}}]$ under force model $\mathcal{M} \in \{\mathcal{M}_A, \mathcal{M}_B\}$, with differentially corrected Gaussian posteriors $p_A = \mathcal{N}(\hat{\mathbf{x}}_{0,A}, \Sigma_{0,A})$ and $p_B = \mathcal{N}(\hat{\mathbf{x}}_{0,B}, \Sigma_{0,B})$ at a common reference epoch $t_0$.

Define a common standardized latent vector $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, I_6)$ mapped into each model's physical state via Cholesky factors $\mathbf{x}_{0,m}(\mathbf{z}) = \hat{\mathbf{x}}_{0,m} + L_m \mathbf{z}$, or evaluate both posteriors on a shared defensive proposal $q(\mathbf{x}_0)$ with paired weights $w_A(\mathbf{x}_0) = p_A(\mathbf{x}_0)/q(\mathbf{x}_0)$ and $w_B(\mathbf{x}_0) = p_B(\mathbf{x}_0)/q(\mathbf{x}_0)$. Measuring the effective shift of the keyhole strip relative to the posterior mean in $a_0$ defines the **observational absorption (shielding) coefficient**:
$$\kappa_{\mathrm{OD}} = 1 - \frac{\left|\left(a_0^{\mathrm{keyhole}}(\mathcal{M}_B) - \hat{a}_{0,B}\right) - \left(a_0^{\mathrm{keyhole}}(\mathcal{M}_A) - \hat{a}_{0,A}\right)\right|}{\left|\Delta a_0^{\mathrm{frozen}}\right|}$$
- $\kappa_{\mathrm{OD}} \approx 1$: the observation arc absorbs the force perturbation into the fitted epoch state, suppressing keyhole turnover;
- $\kappa_{\mathrm{OD}} \approx 0$: the observation arc is too short or geometrically degenerate to constrain $\delta \mathbf{f}$, so the frozen-covariance turnover law applies almost unattenuated;
- $\kappa_{\mathrm{OD}} < 0$: differential refitting amplifies the post-encounter keyhole shift via lever-arm projection.

#### 3. Experimental Design
Use the `GRSS 4.6.0` orbit-determination filter (with ADES optical weights following Vereš et al. 2017 and debiasing tables) coupled to our verified `DE441` force ladder across three arc-length regimes:
1. **Ultra-short discovery arc (`1 d`, optical only):** `2026 OS` (`12` exposures).
2. **Intermediate single-apparition arc (`12 d`, optical only):** `2013 GM3` (`61` exposures prior to the 2026 flyby).
3. **Multi-year optical + delay-Doppler radar arc:** `99942 Apophis` (truncating observation cutoffs at `2004`, `2006`, `2009`, and `2013` to trace $\kappa_{\mathrm{OD}}(T_{\mathrm{arc}})$ as a function of arc length and radar inclusion).

#### 4. Verification Criteria
- Exact agreement between `GRSS` differential correction covariance and finite-difference Fisher information $J_{\mathrm{obs}}^\top W J_{\mathrm{obs}}$ at the converged minimum.
- Conservation of probability identities $P_B - P_A = a - b$ under both latent-coupled ($\mathbf{z}$-paired) and physical-state-paired ($\mathbf{x}_0$-paired) coupling definitions.

---

### Direction 2 · Non-Gaussian Short-Arc Posteriors for Survey-Era Discoveries (Vera C. Rubin / LSST Regime)

#### 1. Motivation
In 2026, first-year operations of the **Vera C. Rubin Observatory Legacy Survey of Space and Time (LSST)** dramatically expand the rate of near-Earth objects discovered on short tracklets and 1–3 night arcs. In this regime (`2026 OS` in our archive), the mapping from attributable observables $\mathcal{A} = (\alpha, \delta, \dot{\alpha}, \dot{\delta})$ and unconstrained topocentric range/range-rate $(\rho, \dot{\rho})$ inside the **Admissible Region** (Milani et al. 2004) to Cartesian or Keplerian elements is strongly nonlinear. Epoch-frozen Gaussian covariances assign unphysical probability mass to unbound orbits or misweight curved filaments, producing ~`20%` discrepancies against nonlinear impact monitors even under identical dynamics.

#### 2. Mathematical Formulation
Instead of adopting $p_{\mathrm{Gauss}}(\mathbf{x}_0) = \mathcal{N}(\hat{\mathbf{x}}_0, \Sigma_0)$, define the exact Bayesian short-arc target posterior directly from the ADES astrometric likelihood and an explicit admissible-region prior $\pi_{\mathrm{AR}}(\mathcal{A}, \rho, \dot{\rho})$:
$$p_{\mathrm{exact}}(\mathbf{x}_0 \mid \mathbf{y}_{\mathrm{obs}}) = \frac{1}{Z} \, \pi_{\mathrm{AR}}(\mathbf{x}_0) \exp\!\left(-\frac{1}{2} \mathbf{r}(\mathbf{x}_0)^\top W \mathbf{r}(\mathbf{x}_0)\right) \left|\det \frac{\partial(\mathcal{A}, \rho, \dot{\rho})}{\partial \mathbf{x}_0}\right|$$
where the normalizing constant $Z$ is estimated simultaneously via self-normalized defensive importance sampling or Sequential Monte Carlo (SMC) bridging from $\pi_{\mathrm{AR}}$ to $p_{\mathrm{exact}}$.

Evaluating impact indicators $I_{\mathcal{M}}(\mathbf{x}_0)$ on paired draws allows an **exact two-factor decomposition** between Gaussian short-arc error and dynamical force-model error:
$$P(p_{\mathrm{exact}}, \mathcal{M}_{\mathrm{full}}) - P(p_{\mathrm{Gauss}}, \mathcal{M}_{\mathrm{solar}}) = \underbrace{\left[P(p_{\mathrm{exact}}, \mathcal{M}_{\mathrm{solar}}) - P(p_{\mathrm{Gauss}}, \mathcal{M}_{\mathrm{solar}})\right]}_{\Delta P_{\mathrm{posterior\,(non\text{-}Gaussian)}}} + \underbrace{\left[P(p_{\mathrm{exact}}, \mathcal{M}_{\mathrm{full}}) - P(p_{\mathrm{exact}}, \mathcal{M}_{\mathrm{solar}})\right]}_{\Delta P_{\mathrm{dynamics}}}$$
together with the corresponding directional turnovers $F_{\mathrm{posterior}}$ and $F_{\mathrm{dynamics}}$.

#### 3. Experimental Design
- Construct an offline ADES likelihood module (two-body/perturbed light-time-corrected topocentric astrometry validated against `GRSS` residuals to `< 1 mas`).
- Benchmark on `2026 OS` (`1 d` arc) and synthetic 1-, 2-, and 4-night sub-arcs extracted from multi-week NEO discoveries, comparing Gaussian covariance IS, systematic ranging / semilinear boundary methods (Vavilov & Hestroffer 2025), and SMC + curved-LOV defensive IS.

#### 4. Verification Criteria
- Recover JPL `Sentry-II` published impact probability on `2026 OS` within Monte Carlo standard error once non-Gaussian ranging replaces the SBDB linear covariance.
- Empirical 95% confidence interval coverage verified on a synthetic short-arc impactor with a known ground-truth trajectory and injected Gaussian astrometric noise.

---

### Direction 3 · Spin–Orbit Tidal Reshaping at the 2029 Apophis Flyby and the Post-Encounter Yarkovsky Jump $\Delta A_2$ (`OSIRIS-APEX` / `ESA Ramses` Context)

#### 1. Motivation
During its `38,012 km` (`5.96 R_E`) closest approach on `13 April 2029`, `99942 Apophis` experiences terrestrial gravitational tidal torques strong enough to alter its non-principal-axis (tumbling) rotation state — a primary measurement objective of **NASA OSIRIS-APEX** and **ESA Ramses**. Because the diurnal Yarkovsky transverse parameter $A_2$ depends on the obliquity, spin rate, and non-principal-axis excitation state, $A_2$ undergoes a **physical step change across the 2029 flyby**:
$$A_2(t) = \begin{cases} A_2^{\mathrm{pre}}, & t < t_{2029} \\ A_2^{\mathrm{pre}} + \Delta A_2(\boldsymbol{\omega}_0, \mathbf{q}_0), & t > t_{2029} \end{cases}$$
Our force-ladder study established that constant baseline $A_2$ (`−2.901 × 10⁻¹⁴ au/d²`) shifts the 2036 keyhole strip by `+2,151.4 m` in $a_0$ (`522.6` strip widths!). Consequently, even a `10%–30%` tidal jump $\Delta A_2$ induced by the 2029 flyby shifts post-2029 resonant keyholes by many tens to hundreds of keyhole widths, coupling unknown rotational phase at the 2029 entry to post-2029 orbital encounter dispersion.

#### 2. Mathematical Formulation
Couple the translational equations of motion during $t \in [t_{2029} - 2\text{ d}, t_{2029} + 2\text{ d}]$ to rigid-body Euler–Poinsot attitude equations in body-fixed principal axes $(I_1 \le I_2 \le I_3)$ with unit quaternion $\mathbf{q}$ and angular velocity $\boldsymbol{\omega}$:
$$\mathbf{I}\dot{\boldsymbol{\omega}} + \boldsymbol{\omega} \times (\mathbf{I}\boldsymbol{\omega}) = \frac{3 GM_\oplus}{\|\mathbf{r}_\oplus\|^5} \, \mathbf{r}_{\oplus,\mathrm{body}} \times (\mathbf{I}\,\mathbf{r}_{\oplus,\mathrm{body}})$$
Using published radar shape principal-moment ratios $(I_1/I_3, I_2/I_3)$ and pre-encounter tumbling period parameters for Apophis (Pravec et al. 2014; Benson et al. 2023), propagate an ensemble of uniform initial rotational phases $\phi_{\mathrm{spin}} \in [0, 2\pi)$ across the 2029 encounter, map the post-flyby effective obliquity and excitation energy to $A_2^{\mathrm{post}}(\phi_{\mathrm{spin}})$ via a linearized thermal lag model, and propagate the joint 7D distribution $(\mathbf{x}_0, \phi_{\mathrm{spin}})$ to post-2029 close approaches (`2036`, `2051`).

#### 3. Experimental Design
- Add a standalone, dependency-free C/Python rigid-body attitude + gravity-gradient torque module validated by exact conservation of total spin-orbit angular momentum and rotational energy in the torque-free limit (`< 10⁻¹⁴` relative drift).
- Compute:
  1. Nominal Apophis 2036 and 2051 geocentric minimum-distance distributions induced purely by unknown 2029 rotational phase $\phi_{\mathrm{spin}}$ (`#220` orbital state held fixed);
  2. Joint keyhole smearing and turnover in the historical/hypothetical resonant benchmark when $\Delta A_2(\phi_{\mathrm{spin}})$ is marginalized versus fixed.

#### 4. Verification Criteria
- Reproduce published orders of magnitude for Apophis 2029 spin-period and spin-axis changes (`~hours` in apparent period, tens of degrees in orientation) across principal-moment uncertainty bounds.
- Quantify the minimum post-2029 tracking baseline (or spacecraft radio-science precision from `OSIRIS-APEX` / `Ramses`) needed to re-converge $A_2^{\mathrm{post}}$.

---

### Direction 4 · Hybrid Algebra-Statistical Keyhole Certification (Multivariate Taylor / Bernstein Jet Transport + Unbiased $1/\pi_i$ Residual Audit)

#### 1. Motivation
High-order Differential Algebra (DA) / Taylor jet transport represents the post-encounter B-plane coordinates $(\xi, \zeta, t_{\mathrm{min}})$ as degree-$d$ multivariate polynomials $\mathcal{P}_d(\delta \mathbf{z})$ over initial uncertainty boxes, enabling rapid algebraic root bounding. However, pure Taylor maps suffer radius-of-convergence breakdown across very deep planetary encounters (`< 6 R_E`), lunar double flybys, or piecewise force gates (such as the `1 au` Earth $J_2$ cutoff). Conversely, pure Monte Carlo / importance sampling is immune to smoothness breakdown but cannot algebraically certify the absence of narrow inter-fibre folds without dense propagation.

Combining **multivariate Bernstein polynomial enclosure** with **Strategy `S5` randomized $1/\pi_i$ N-body auditing** solves both limitations simultaneously.

#### 2. Mathematical Formulation
Partition the standardized 6D domain $B_0 \subset \mathbb{R}^6$ (e.g., $\|\mathbf{z}\|_\infty \le 5$) into subdomains $\{B_k\}$ along the curved LOV. On each subdomain, construct a degree-$d$ polynomial surrogate $\tilde{g}_k(\mathbf{z}) \approx \|\mathbf{r}_\oplus(\mathbf{z})\|_{\min} - R_\oplus$ via variational/Chebyshev interpolation and convert $\tilde{g}_k$ into the **multivariate tensor-product Bernstein basis**. By the Bernstein convex-hull property:
$$\min_{\alpha} b_\alpha(B_k) > \tau_k \implies \text{certified surrogate miss}, \qquad \max_{\alpha} b_\alpha(B_k) < -\tau_k \implies \text{certified surrogate hit}$$
Define the algebraic surrogate indicator $\tilde{I}(\mathbf{z}) \in \{0, 1\}$ from the Bernstein classification. Instead of trusting the Taylor truncation bound $\tau_k$ deterministically, attach our **unbiased Horvitz–Thompson / Prescott–Baker $1/\pi(\mathbf{z})$ N-body audit**:
$$Y_i = w(\mathbf{z}_i) \left[\tilde{I}(\mathbf{z}_i) + \frac{\xi_i}{\pi(\mathbf{z}_i)} \left(I_{\mathrm{N\text{-}body}}(\mathbf{z}_i) - \tilde{I}(\mathbf{z}_i)\right)\right], \qquad \xi_i \sim \mathrm{Bernoulli}(\pi(\mathbf{z}_i))$$
where $\pi(\mathbf{z}) = 1$ inside the thin Bernstein boundary layer $|\tilde{g}_k(\mathbf{z})| \le \tau_k$, and $\pi(\mathbf{z}) = \pi_{\mathrm{cert}} \ll 1$ inside algebraically certified interior/exterior cells.

- **Exactness regardless of Taylor convergence:** Even if $\mathcal{P}_d$ suffers unexpected truncation error, $\mathbb{E}[Y_i] = P_{\mathrm{N\text{-}body}}$ remains **strictly unbiased**, and the single-sample variance of $Y_i$ rigorously accounts for both Monte Carlo and surrogate-discrepancy variance.
- **Order-of-magnitude speedup:** When $\mathcal{P}_d$ is accurate (`I = \tilde{I}` everywhere outside the ultra-thin boundary), $Y_i - w_i \tilde{I}_i = 0$ almost surely in the exterior/interior, collapsing variance and reducing full N-body propagations to the boundary layer plus a small audit fraction (`10×–30×` fewer N-body runs than `S1`).

#### 3. Experimental Design
- Extend `src/orbit_encounter_lab/everhart27_isolation.py` from 1D Bernstein root isolation to low-rank / anisotropic 6D Chebyshev–Bernstein patches (1 high-order degree along $u_1$ LOV $\times$ quadratic/cubic transverse fibres).
- Benchmark against `S1` and `S5` on `Apophis 2009` and `2013 GM3` at matched target standard error.

#### 4. Verification Criteria
- Zero bias and `95%` empirical coverage across `1,024` trials even under deliberately under-resolved polynomial degree ($d = 2$ stress test).
- At least `5×` improvement in `ESS / wall-clock second` over `S5` (`> 10×` over `S1`) under full `DE441` mission physics.

---

### Direction 5 · Split-Clock Adaptive CUDA Integration and Warp-Compacted Multi-Fidelity Screening on GPU

#### 1. Motivation
Scaling full-physics rare-event verification (`DE441 + 11-body EIH + SB441-N16 + gated Earth J₂`) to thousands of survey-era candidates requires bringing adaptive close-encounter integration onto GPUs without sacrificing either the sub-metre accuracy of split local clocks or SIMT execution efficiency when only a small subset of clones enters Earth's `4 R_E` encounter sphere.

#### 2. Technical Architecture
Extend the `hardware/` CUDA suite with three algorithmic components:
1. **Two-word FP64 time representation on device (`double2` clock $t = T_{\mathrm{ref}} + \delta t$):** Anchor $T_{\mathrm{ref}}$ to Chebyshev segment midpoints or encounter epochs so stage time increments $c_i h$ retain full 53-bit significand precision throughout 15-year integrations on GPU, eliminating the MJD/J2000 clock drift quantified on CPU.
2. **Device-resident `DE441` + `SB441-N16` Chebyshev evaluator and EIH kernel:** Compact binary Chebyshev tables in read-only global/constant memory with shared-memory planet state staging per warp when clone epochs remain synchronized during interplanetary cruise.
3. **Two-phase warp compaction for Strategy `S5`:**
   - *Phase A (Cruise & cheap B-plane screen):* Advance large clone batches (`4,096–65,536` clones) synchronously up to the pre-encounter sphere boundary (`4 R_E`), applying the calibrated `S5` signed B-plane screen on GPU.
   - *Phase B (Compacted adaptive flyby & $1/\pi_i$ audit):* Stream-compact only the `core` clones ($\pi = 1$) and Bernoulli-selected `tail` audit clones ($\xi_i = 1$) into dense active warps for fine adaptive sub-stepping and Hermite/Bernstein minimum bracketing through the encounter window.

#### 3. Verification Criteria
- Clone-by-clone position agreement `< 1 m` over `2021 → 2036` and `0` impact classification differences against the CPU `ASSIST` `DE441` mission reference (`ε = 10⁻¹⁰` strict baseline).
- End-to-end **wall-clock time to 1% relative standard error** (`Time-to-1%-SE`) curve comparing multi-core CPU (`S1` and `S5`) against CUDA (`S1-GPU` and `S5-GPU`), including host–device transfer and pilot calibration overhead.

---

## Part III — Summary Prioritization Matrix

| # | Direction | Primary Scientific Novelty | Main Dependencies in Repository | Target Deliverable |
|---|---|---|---|---|
| **1** | **Joint OD + Propagation Turnover ($\kappa_{\mathrm{OD}}$)** | Bridges frozen-covariance sensitivity and operational orbit re-determination across arc lengths | `DE441` force ladder, `paired_transitions.py`, `GRSS` OD filter | Curve of $\kappa_{\mathrm{OD}}(T_{\mathrm{arc}})$ across `1 d`, `12 d`, and multi-year radar arcs |
| **2** | **Non-Gaussian Short-Arc Posteriors (LSST Regime)** | Exact separation of short-arc non-Gaussianity vs. force-model turnover via paired $(a,b,F,\Delta)$ | `paired_transitions.py`, `analytic_coverage.py`, ADES residual evaluator | Exact vs. Gaussian turnover audit on `2026 OS` and 1–3 night discovery arcs |
| **3** | **2029 Tidal Spin Torque & $\Delta A_2$ Jump** | Links unknown 2029 rotational phase to post-2029 Yarkovsky shift and keyhole dispersion | Apophis `DE441` nominal & keyhole pipelines, rigid-body Euler–Poinsot module | Post-2029 range/keyhole dispersion predictions for `OSIRIS-APEX` / `Ramses` |
| **4** | **Multivariate Bernstein Jets + $1/\pi_i$ Audit** | Mathematically unbiased rare-event probabilities from Taylor maps even past convergence breakdown | `everhart27_isolation.py`, `S5` $1/\pi_i$ estimator | Certified 6D surrogate + audit achieving `> 10×` `ESS/s` over direct IS |
| **5** | **Split-Clock Warp-Compacted CUDA `S5`** | Eliminates FP64 clock drift and SIMT flyby divergence for full `DE441` EIH ensembles on GPU | `hardware/orbit.cu`, `apophis-clock-trace` split-clock design | `Time-to-1%-SE` benchmark on full `DE441` physics (CPU vs. CUDA) |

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
