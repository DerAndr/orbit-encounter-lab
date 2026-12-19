# Bernstein screening and proposal sampling across six asteroids

English report revision 2 / 19 December 2026

## Abstract

Estimating an asteroid's modeled Earth-impact probability requires propagating orbital states drawn from an uncertain orbit. A fitted polynomial approximates the return-impact score in selected orbital coordinates. We compare two ways to evaluate it on the same sampled states, then examine importance sampling with different proposal distributions. Evaluating the fitted polynomial point by point was faster than building a Bernstein tree for the same sampled states. The original screening comparison found no speed advantage for Bernstein screening. Separate importance-sampling tests changed how draws were generated. Fixed Bernstein sampling performed better than width-based sampling for Apophis. The 2026 OS result was inconclusive, and the first 2013 GM3 test stopped before production. A later GM3 test and the XQ5 test favored fixed over adaptive sampling. GE2 favored adaptive sampling when calibration was included, but the CUDA result changed when shared calibration was excluded. JL3 remained inconclusive. The findings apply to the historical orbital models tested and provide no present-day impact hazard assessment.

The [aggregate evidence](evidence.json) gives the accepted numerical summaries, including device-specific ratios and intervals. Protocol identifiers below identify the corresponding entries. This report summarizes previously reviewed results without new integrations or statistical analysis.

## Two distinct comparisons

Bernstein coefficients bound the fitted polynomial over rectangular cells, allowing a whole group of states to be screened together. Unresolved cells can be subdivided or checked at individual states. The bounds apply only to the fitted polynomial.

APO-P1 and APO-P2 evaluate the same fitted polynomial on the same sampled orbital states. P evaluates it point by point. B uses Bernstein bounds to classify groups of draws in a tree. The ratio P/B divides elapsed P time by elapsed B time, so values below one favor P. The bounds apply to the polynomial. Both screens classify draws outside the fitted axial range as misses, a convention that limits their physical interpretation.

| Study | Evidence and decision |
| --- | --- |
| APO-P1 | The archived 512 draws and 20 timing pairs gave median P/B 0.00417. The replay used 48 fit calls and no new direct verification trajectories. P and B required 37 and 38 direct checks. Aggregate D4 controls were available, but draw-level S6 audit indices were unavailable. |
| APO-P2 | On 128 fresh draws after 48 trajectory calculations used to fit the polynomial, the median pointwise time was 0.148300 ms and the median time for constructing and evaluating the B tree was 18.516170 ms. The median paired P/B ratio was 0.00804363, and all 20 paired ratios were at most one. Each method used eight direct checks. The cold B time includes coefficient conversion and tree construction. Traversing the prebuilt tree took 0.590450 ms at the median, measured later on the same batch. Building the tree for each batch was slower in this test. |

On the fresh P2 batch, both corrected probability estimates were 1.1660376077429223e-5 with estimated standard error 1.0014421608578408e-6. All 128 labels were directly evaluated. The 20 timing pairs use the same batch. They include fresh tree construction in the cold B comparison and cannot establish time to matched probability precision on new samples.

APO-P3 and subsequent comparisons change the importance-sampling proposal, the distribution used to draw orbital states. Width-based sampling retains intervals along the chosen local coordinate, forming slabs around a locally estimated impact interval. Fixed B selects slabs using polynomial bounds. Adaptive B subdivides the region along six coordinates. The nominal distribution describes the original orbital uncertainty. Each modified proposal includes a defensive component covering that full distribution. The production calculation directly classifies each sampled trajectory and weights its contribution using the ratio of nominal to full proposal density. The proposal density is at least 0.01 times the nominal density, giving a weight bound of 100. Polynomial bounds apply to the fitted polynomial and cannot rule out impacts outside the selected region.

The efficiency metric is the estimated variance of the weighted probability estimate multiplied by elapsed time in seconds. Each ratio divides the first method's variance-times-time product by the second method's product. A ratio below one favors the first method. The empirical 95% bootstrap intervals resample paired trajectories while holding observed costs fixed. CPU and CUDA use the same sampled trajectories and therefore provide one statistical comparison. Unobserved high-weight impacts can change the true variance.

## Apophis and 2026 OS

APO-P3 used 42 draws per arm. The variance-times-time ratio for the original proposal relative to fixed B was 1.359 (0.624–3.928), and width/B was 0.428 (0.165–1.341). Both intervals crossed one. The valid pilot closed without resolving the efficiency comparison.

APO-P4 and OS-P1 used 4096 fresh paired draws per arm and device. The primary comparison is fixed B/width. Complete cost includes the recorded shared preparation and each arm's work. The marginal comparison excludes shared preparation and calibration where applicable.

| Study | CPU complete ratio (95% interval) | CUDA complete ratio (95% interval) | Decision |
| --- | --- | --- | --- |
| APO-P4 | 0.177 (0.110–0.341) | 0.216 (0.135–0.416) | Fixed B favored |
| OS-P1 | 0.710 (0.359–1.565) | 0.701 (0.355–1.546) | Inconclusive |

Apophis reused the fitted local coordinate model. Charging the prior fit to both arms gave ratios 0.1882 and 0.2097. The B sample included 239 modeled hits in cells outside width, with weighted contribution 1.183e-6. Neither arm had observed hits outside B. OS used fresh calibration and its marginal ratios were 0.7446 and 0.7438. Three shared defensive hits outside B contributed 7.108e-7 to the estimate. The observed tails do not establish completeness of either region.

## 2013 GM3

GM3-P1 completed calibration but failed a check on separate states reserved for calibration validation using the intended grid coordinates. Seven of 144 reserved calibration-check states were modeled hits in excluded intended slabs. All seven lie at intended axial coordinate +0.25, the left endpoint of excluded slab 20. The residual computed in double precision, 0.24999999999654002, places them in retained slab 19. The test used the intended coordinates, so the planned production comparison remains untested.

GM3-V1 compared the 144 archived CPU states with one new CUDA batch. There were 27 return hits, zero prior, return, or combined-label mismatches, and zero recorded differences in distance and the epoch of minimum geocentric distance. This supports implementation consistency on those states. It provides no matched efficiency timing or independent integration convergence result.

GM3-A1 separately compared fixed and adaptive full-support proposals using 4096 fresh draws per arm and device. Adaptive/fixed was 2.598 (1.787–4.467) on CPU and 2.406 (1.655–4.137) on CUDA. Both intervals favor fixed. The adaptive arm had 3719 raw hits versus 3446 for fixed, yet its estimated variance was higher. Its 31 hits outside the adaptive region contributed 2.088e-7, compared with 259 such hits and 1.791e-7 from fixed sampling. The defensive tail can dominate variance even when the raw hit count increases. This result applies to the historical D5 workload.

## Three further asteroids

TC-P1 used 1024 fresh paired draws per method and device for width, fixed B, and adaptive B. The 12,741 calibration and 18,432 final-evaluation trajectory calculations totaled 31,173. The 9,216 production states were matched across devices. Complete costs include shared calibration and setup for each method. The adaptive hypothesis required intervals wholly below one on both devices for both comparisons.

| Object and ratio | CPU complete (95% interval) | CUDA complete (95% interval) | Decision |
| --- | --- | --- | --- |
| 2026 XQ5 adaptive/fixed | 11.644 (2.927–23.990) | 9.224 (2.319–19.003) | Adaptive refuted |
| 2026 XQ5 adaptive/width | 11.568 (2.908–23.834) | 11.673 (2.934–24.048) | Adaptive refuted |
| 2021 GE2 adaptive/fixed | 0.541 (0.467–0.621) | 0.615 (0.530–0.706) | Adaptive supported on complete cost |
| 2021 GE2 adaptive/width | 0.546 (0.471–0.627) | 0.617 (0.532–0.708) | Adaptive supported on complete cost |
| 2008 JL3 adaptive/fixed | 2.737 (0.156–7.714) | 2.904 (0.166–8.184) | Inconclusive |
| 2008 JL3 adaptive/width | 2.129 (0.109–7.565) | 2.301 (0.118–8.175) | Inconclusive |

XQ5 had 972 adaptive hits versus 890 fixed hits. Four adaptive hits outside its region contributed 4.442e-4 with standard error 2.218e-4. Fixed and width were identical samples for XQ5 and GE2. Their cost ratios describe observed timing only. XQ5's fixed-method CUDA propagation call took 92.08 s and its adaptive call 65.90 s. These were sequential measurements on one device session.

For GE2 the marginal adaptive/fixed ratios were 0.670 (0.578–0.769) on CPU and 2.316 (1.997–2.657) on CUDA. Adaptive/width marginal ratios were 0.728 (0.628–0.835) and 2.447 (2.109–2.807). Removing the common 32.343 s charge reverses the CUDA comparison. Fixed and width had identical statistical samples. For JL3 fixed/width complete ratios were 0.778 (0.335–1.290) and 0.792 (0.341–1.314), also inconclusive.

JL3 used the predefined half-scale transverse calibration fallback. Its adaptive effective weighted-hit count was 30.07 and the largest weighted contribution was 17.25% of its estimate. The local estimate differed from the frozen catalog reference, without establishing physical validation. Its adaptive tree had 2048 terminal leaves, of which 1665 were retained and 383 excluded. The initial full-scale calibration found minima at the edge of the search interval. No pooled efficiency claim follows from these three cases.

## D5 simulation results

Each row reports one statistical sample shared by CPU and CUDA. Hits count modeled returns before weighting. The estimate and its standard error (SE) use the weighted contributions, so more hits need not yield greater precision. Both quantities are dimensionless. Elapsed seconds include the shared costs allocated to each method. Apophis and GM3-A1 reuse prior calibration, while OS and TC-P1 charge fresh calibration. The host was an Intel Core i7-10750H with six OpenMP threads, and CUDA ran on an NVIDIA GeForce RTX 2060. Sequential times describe this session. The evidence file retains the full recorded precision.

| Study | Method | Modeled hits / draws | Probability estimate | SE | CPU (s) | CUDA (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| APO-P4 | B | 3275 / 4096 | 1.11004e-05 | 1.21156e-07 | 15.4139 | 4.0414 |
| APO-P4 | width | 3488 / 4096 | 1.08603e-05 | 2.66108e-07 | 18.0529 | 3.8763 |
| OS-P1 | B | 3051 / 4096 | 4.74612e-05 | 5.99385e-07 | 26.7436 | 21.3394 |
| OS-P1 | width | 3489 / 4096 | 4.80195e-05 | 7.21235e-07 | 26.0323 | 21.0238 |
| GM3-A1 | adaptive | 3719 / 4096 | 1.20682e-06 | 3.6758e-08 | 38.4414 | 68.1166 |
| GM3-A1 | fixed | 3446 / 4096 | 1.18223e-06 | 2.32195e-08 | 37.0791 | 70.9453 |
| TC-P1-XQ5 | adaptive | 972 / 1024 | 0.0049585 | 0.000215934 | 51.9238 | 111.4581 |
| TC-P1-XQ5 | fixed | 890 / 1024 | 0.0050395 | 6.42013e-05 | 50.4432 | 136.6948 |
| TC-P1-XQ5 | width | 890 / 1024 | 0.0050395 | 6.42013e-05 | 50.7746 | 108.0190 |
| TC-P1-GE2 | adaptive | 951 / 1024 | 0.0007029 | 6.60253e-06 | 37.6270 | 39.9259 |
| TC-P1-GE2 | fixed | 890 / 1024 | 0.000714835 | 9.11272e-06 | 36.4805 | 34.0615 |
| TC-P1-GE2 | width | 890 / 1024 | 0.000714835 | 9.11272e-06 | 36.1528 | 33.9699 |
| TC-P1-JL3 | adaptive | 887 / 1024 | 5.94738e-05 | 1.06908e-05 | 43.5448 | 57.6261 |
| TC-P1-JL3 | fixed | 779 / 1024 | 6.36455e-05 | 6.55106e-06 | 42.3695 | 52.8486 |
| TC-P1-JL3 | width | 889 / 1024 | 6.84236e-05 | 7.43652e-06 | 42.2636 | 51.7538 |

## Model and provenance

JD denotes Julian date, and TDB denotes barycentric dynamical time.

The Apophis screen used the historical 18 June 2009 TDB distribution from [Losacco et al., Table 1](https://doi.org/10.1093/mnras/sty1832), with a diagonal covariance approximation and the 2036 return under D4. D4 used local DE441 and SB441 subsets, Sun and planetary gravity, 16 asteroid perturbers, Einstein–Infeld–Hoffmann relativity, Earth's J2 gravity term, and IAS15. Its direct event test used the first entry into the Earth sphere of radius 6378.1363 km. The D4 score is g = (s/h)^2 − 1, where s is the fitted axial offset and h is the fitted half-width. OS, GM3, and TC use the local D5 distance score g = (d_return/R)^2 − 1, where d_return is the modeled minimum geocentric distance in the return window and R is the Earth radius. The Apophis P3/P4 proposals reuse the D4 chart. The D5 comparisons use the [baseline revision](https://github.com/derandr/orbit-encounter-lab/tree/dd805d9fdaa563a4ba301f40d4ca7b315808786e), the double-precision Dormand–Prince scheme (DOP853), DE440s ten-body Newtonian gravity, solar first post-Newtonian acceleration, and Earth's J2 gravity term evaluated with the pole of date. The fine grid and adaptive substeps locate window minima by cubic Hermite interpolation. A modeled return counts as a hit when the minimum geocentric distance is below 6378.1363 km, with no modeled prior-window minimum below the same Earth radius. This window-minimum observable does not establish global first entry or step convergence.

The Apophis initial epoch was JD 2455000.5 TDB, with 2029 and 2036 windows of plus or minus 100 days. OS used JPL solution 1, covariance epoch JD 2461241.5 TDB, and 2026 and 2036 windows. GM3 used solution 20, covariance epoch JD 2456388.5 TDB, and 2026 and 2034 windows. The latter two use full correlated six-element historical covariances. The osculating epoch can differ from the covariance epoch.

| Object | JPL solution | Covariance epoch (JD TDB) | Target center (JD TDB) | Calibration calls |
| --- | ---: | ---: | ---: | ---: |
| 2026 XQ5 | 2 | 2461377.5 | 2463938.64 | 3964 |
| 2021 GE2 | 5 | 2459312.5 | 2462595.0 | 3962 |
| 2008 JL3 | 13 | 2454589.5 | 2461526.88 | 4815 |

The three TC-P1 targets use plus or minus 35 days around the frozen Sentry date to center the return window. Pretarget minima are scored only forward from the covariance epoch to the window start. The centers do not assert exact UTC/TDB event agreement. GE2 and JL3's nominal historical prior encounters predate their covariance epochs. JL3 lacked a corresponding nominal target CAD record. The snapshots use full correlated six-element gravitational covariances without fitted nongravitational coefficients.

The source services are [JPL Small-Body Database (SBDB)](https://ssd-api.jpl.nasa.gov/doc/sbdb.html), [Horizons](https://ssd-api.jpl.nasa.gov/doc/horizons.html), [Close-Approach Data (CAD)](https://ssd-api.jpl.nasa.gov/doc/cad.html), and [Sentry](https://cneos.jpl.nasa.gov/sentry/). Live service responses may change. The historical solution identifiers and epochs identify the analyzed snapshots where recorded. The [aggregate evidence](evidence.json) preserves accepted values and study identifiers. It does not contain individual states or allow independent regeneration of every historical input and result.

## Interpretation

The same-draw test found no useful screening advantage. The proposal-sampling results depend on the orbital model, sample, and costs included. They support the case-specific comparisons above.
