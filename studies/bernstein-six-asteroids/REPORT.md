# Bernstein screening and proposal sampling across six asteroids

English report revision 1 / 19 December 2026

## Result

The original same-draw screening comparison did not support a standalone article claiming a speed advantage for Bernstein screening. A separate set of proposal-sampling comparisons found conditional advantages and disadvantages. Apophis favored fixed Bernstein over width, 2026 OS was inconclusive, and 2013 GM3 stopped before production. A separately authorized GM3 adaptive comparison and the XQ5 comparison favored the fixed alternative over adaptive sampling. GE2 favored adaptive sampling on complete cost, with a different CUDA conclusion after removing shared calibration. JL3 remained inconclusive. These historical model results do not establish a universal advantage or a present-day impact hazard.

The [aggregate evidence](evidence.json) gives the accepted numerical summaries, including device-specific ratios and intervals. Protocol identifiers below identify the corresponding entries. This report summarizes previously reviewed results without new integrations or statistical analysis.

## Two distinct comparisons

APO-P1 and APO-P2 compare pointwise evaluation P with Bernstein tree evaluation B of the same fitted polynomial on the same draws. The ratio is elapsed P time divided by B time. Values below one favor P. Bounds concern the fitted polynomial and do not guarantee physical impact exclusion. The common out-of-axial-box miss convention limits the screen.

| Study | Evidence and decision |
| --- | --- |
| APO-P1 | The archived 512 draws and 20 timing pairs gave median P/B 0.00417. The replay used 48 fit calls and no new direct verification trajectories. P and B required 37 and 38 direct checks. Aggregate D4 controls were available, but draw-level S6 audit indices were unavailable. |
| APO-P2 | On 128 fresh draws after 48 fit calls, the median cold P and B times were 0.148300 and 18.516170 ms. The median paired P/B ratio was 0.00804363, and all 20 paired ratios were at most one. Each method used eight direct checks. Prebuilt B traversal took 0.590450 ms at the median, measured later on the same batch. Close the cold-screen workload. |

On the fresh P2 batch, both corrected estimates were 1.1660376077429223e-5 with estimated standard error 1.0014421608578408e-6. All 128 labels were directly evaluated. The timings repeatedly use one batch. They include fresh tree construction in the cold B comparison and cannot establish time to matched probability precision on new samples.

APO-P3 and subsequent comparisons change the proposal distribution. Width retains axial slabs around a locally estimated width. Fixed B retains slabs using polynomial bounds. Adaptive B subdivides along six coordinates. Each modified proposal retains a defensive component with full nominal support. All production states are directly classified and weighted by the full mixture density. The nominal-density floor is 0.01 and the weight bound is 100. Polynomial bounds describe the surrogate and cannot prove that excluded physical trajectories are misses.

The efficiency metric is the estimated variance of the weighted probability mean multiplied by elapsed cost in seconds. Ratios divide the numerator method's variance-cost by the denominator method's value. A ratio below one favors the numerator. The intervals are empirical 95% paired-row bootstrap intervals with observed costs held fixed. CPU and CUDA reuse the same statistical rows, so device agreement does not provide independent statistical replication. Unobserved high-weight impacts can change the true variance.

## Apophis and 2026 OS

APO-P3 used 42 draws per arm. Original/B was 1.359 (0.624–3.928), and width/B was 0.428 (0.165–1.341). Both intervals crossed one. The valid pilot closed without resolving the efficiency comparison.

APO-P4 and OS-P1 used 4096 fresh paired draws per arm and device. The primary comparison is fixed B/width. Complete cost includes the recorded shared preparation and each arm's work. The marginal comparison excludes shared preparation and calibration where applicable.

| Study | CPU complete ratio (95% interval) | CUDA complete ratio (95% interval) | Decision |
| --- | --- | --- | --- |
| APO-P4 | 0.177 (0.110–0.341) | 0.216 (0.135–0.416) | Fixed B favored |
| OS-P1 | 0.710 (0.359–1.565) | 0.701 (0.355–1.546) | Inconclusive |

Apophis reused the fitted chart. Charging the prior fit to both arms gave ratios 0.1882 and 0.2097. The B sample included 239 modeled hits in cells outside width, with weighted contribution 1.183e-6. Neither arm had observed hits outside B. OS used fresh calibration and its marginal ratios were 0.7446 and 0.7438. Three shared defensive hits outside B contributed 7.108e-7 to the estimate. The observed tails do not establish completeness of either region.

## 2013 GM3

GM3-P1 completed calibration and stopped at its intended-coordinate holdout gate. Seven of 144 holdout states were modeled hits in excluded intended slabs. All seven lie at intended axial coordinate +0.25, the left endpoint of excluded slab 20. The realized binary64 residual, 0.24999999999654002, places them in retained slab 19. The intended gate remains failed and the planned production comparison remains untested.

GM3-V1 compared the 144 archived CPU states with one new CUDA batch. There were 27 return hits, zero prior, return, or combined-label mismatches, and zero recorded distance and closest-time differences. This supports implementation consistency on those states. It provides no matched efficiency timing or independent integration convergence result.

GM3-A1 separately compared fixed and adaptive full-support proposals using 4096 fresh draws per arm and device. Adaptive/fixed was 2.598 (1.787–4.467) on CPU and 2.406 (1.655–4.137) on CUDA. Both intervals favor fixed. The adaptive arm had 3719 raw hits versus 3446 for fixed, yet its estimated variance was higher. Its 31 hits outside the adaptive region contributed 2.088e-7, compared with 259 such hits and 1.791e-7 from fixed sampling. The defensive tail can dominate variance even when the raw hit count increases. This result applies to the historical D5 workload.

## Three further asteroids

TC-P1 used 1024 fresh paired draws per method and device for width, fixed B, and adaptive B. The 12,741 calibration and 18,432 production calls totaled 31,173. The 9,216 production states were matched across devices. The primary comparisons below charge shared calibration and setup to each method. The adaptive hypothesis required intervals wholly below one on both devices for both comparisons.

| Object and ratio | CPU complete (95% interval) | CUDA complete (95% interval) | Decision |
| --- | --- | --- | --- |
| 2026 XQ5 adaptive/fixed | 11.644 (2.927–23.990) | 9.224 (2.319–19.003) | Adaptive refuted |
| 2026 XQ5 adaptive/width | 11.568 (2.908–23.834) | 11.673 (2.934–24.048) | Adaptive refuted |
| 2021 GE2 adaptive/fixed | 0.541 (0.467–0.621) | 0.615 (0.530–0.706) | Adaptive supported on complete cost |
| 2021 GE2 adaptive/width | 0.546 (0.471–0.627) | 0.617 (0.532–0.708) | Adaptive supported on complete cost |
| 2008 JL3 adaptive/fixed | 2.737 (0.156–7.714) | 2.904 (0.166–8.184) | Inconclusive |
| 2008 JL3 adaptive/width | 2.129 (0.109–7.565) | 2.301 (0.118–8.175) | Inconclusive |

XQ5 had 972 adaptive hits versus 890 fixed hits. Four adaptive hits outside its region contributed 4.442e-4 with standard error 2.218e-4. Fixed and width were identical samples for XQ5 and GE2. Their cost ratios describe observed timing only. XQ5's CUDA fixed full call took 92.08 s and its adaptive call 65.90 s. These were sequential measurements on one device session.

For GE2 the marginal adaptive/fixed ratios were 0.670 (0.578–0.769) on CPU and 2.316 (1.997–2.657) on CUDA. Adaptive/width marginal ratios were 0.728 (0.628–0.835) and 2.447 (2.109–2.807). Removing the common 32.343 s charge reverses the CUDA comparison. Fixed and width had identical statistical samples. For JL3 fixed/width complete ratios were 0.778 (0.335–1.290) and 0.792 (0.341–1.314), also inconclusive.

JL3 used the predefined half-scale transverse calibration fallback. Its adaptive effective weighted-hit count was 30.07 and the largest weighted contribution was 17.25% of its estimate. The local estimate differed from the frozen catalog reference, without establishing physical validation. Its adaptive tree had 2048 terminal leaves, of which 1665 were retained and 383 excluded. The initial full-scale calibration reached its boundary gate. No pooled efficiency claim follows from these three cases.

## D5 production summaries

Each row reports one statistical sample shared by CPU and CUDA. Estimates and standard errors are dimensionless. Elapsed seconds are complete charged costs. Apophis and GM3-A1 reuse prior calibration, while OS and TC-P1 charge fresh calibration. The host was an Intel Core i7-10750H with six OpenMP threads, and CUDA ran on an NVIDIA GeForce RTX 2060. Sequential times describe this session. The evidence file retains the full recorded precision.

| Study | Method | Hits / draws | Estimate | SE | CPU s | CUDA s |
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

The Apophis screen used the historical 18 June 2009 TDB distribution from Losacco et al., Table 1, with a diagonal covariance approximation and the 2036 return under D4. D4 used local DE441 and SB441 subsets, Sun and planetary gravity, 16 perturbers, EIH and Earth J2, and IAS15. Its direct event test used first entry at 6378.1363 km. The D5 results instead use window minima. The D5 comparisons use the [baseline revision](https://github.com/derandr/orbit-encounter-lab/tree/dd805d9fdaa563a4ba301f40d4ca7b315808786e), FP64 DOP853, DE440s ten-body Newtonian gravity, solar first post-Newtonian acceleration, and Earth pole-of-date J2. The fine grid and adaptive substeps locate window minima by cubic Hermite interpolation. The label uses a modeled minimum geocentric distance below 6378.1363 km, with no modeled prior-window minimum below the same Earth radius. This window-minimum observable does not establish global first entry or step convergence.

The Apophis initial epoch was JD 2455000.5 TDB, with 2029 and 2036 windows of plus or minus 100 days. OS used JPL solution 1, covariance epoch JD 2461241.5 TDB, and 2026 and 2036 windows. GM3 used solution 20, covariance epoch JD 2456388.5 TDB, and 2026 and 2034 windows. The latter two use full correlated six-element historical covariances. The osculating epoch can differ from the covariance epoch.

| Object | JPL solution | Covariance epoch (JD TDB) | Target center (JD TDB) | Calibration calls |
| --- | ---: | ---: | ---: | ---: |
| 2026 XQ5 | 2 | 2461377.5 | 2463938.64 | 3964 |
| 2021 GE2 | 5 | 2459312.5 | 2462595.0 | 3962 |
| 2008 JL3 | 13 | 2454589.5 | 2461526.88 | 4815 |

The three TC-P1 targets use plus or minus 35 days around the frozen catalog date to center the return window. Pretarget minima are scored only forward from the covariance epoch to the window start. The centers do not assert exact UTC/TDB event agreement. GE2 and JL3's nominal historical prior encounters predate their covariance epochs. JL3 lacked a corresponding nominal target CAD record. The snapshots use full correlated six-element gravitational covariances without fitted nongravitational coefficients.

The source services are [JPL SBDB](https://ssd-api.jpl.nasa.gov/doc/sbdb.html), [Horizons](https://ssd-api.jpl.nasa.gov/doc/horizons.html), [CAD](https://ssd-api.jpl.nasa.gov/doc/cad.html), and [Sentry](https://cneos.jpl.nasa.gov/sentry/). Live service responses may change. The historical solution identifiers and epochs identify the analyzed snapshots where recorded. The [aggregate evidence](evidence.json) preserves accepted values and study identifiers. It does not contain individual states or allow independent regeneration of every historical input and result.

## Interpretation and publication

The pointwise-screen article criterion remains unmet. The conditional proposal-sampling results merit a comparative technical report, with the tested models, costs, and uncertainty limits attached. A standalone peer-reviewed claim of general improvement is not mature under the original criterion. No new literature search or general transfer study is reported here.
