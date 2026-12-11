# Asteroid and satellite calculation review, 11 December 2026

## Apophis thermal sensitivity

[Comparison data](apophis-yorp.csv) summarize 64 matched orbit and thermal draws for each of three thermal treatments. The initial orbit and transverse Yarkovsky coefficient are drawn jointly in the full ensemble. The fixed-orbit comparison retains one initial orbit and isolates the contribution of the physical draws. Both comparisons use strict DE442s propagation through the April 2029 Earth flyby and paired uniform and photometry-derived phase assignments.

The photometric fits use two admissible non-principal-axis spin families, A and A*, and include DK154 and TESS Sector 35 light curves. Both radar models use the same preliminary PDS mesh with 2,000 vertices and 3,996 facets, scaled to a 400 m equivalent diameter at 2,000 kg/m³. The finest nonlinear model uses one-dimensional conduction with finite thermal inertia and a nonlinear thermal emission boundary proportional to the fourth power of temperature. It includes directional shadowing, diffuse scattering of sunlight, and mutual thermal irradiation of the facets. The fine solve uses 11 × 23 × 27 angular samples and 2,048 rays per facet. The coarse check uses 7 × 15 × 19 samples and 128 rays per facet. The comparison varies both numerical settings together.

[PDS radar shape v1.0](https://doi.org/10.26033/ydyq-5756) · [Durech et al., spin and photometry](https://arxiv.org/abs/2604.24566) · [MAST TESScut](https://mast.stsci.edu/tesscut/) · [Breiter et al., one-dimensional thermal model](https://arxiv.org/abs/1006.4001) · [Rozitis and Green, mutual heating](https://arxiv.org/abs/1304.7656).

Widths are the 95th minus the 5th percentile of each trajectory's minimum geocentric distance. In the CSV, the `physical_` prefix marks fixed-orbit widths. A positive fixed-orbit reduction means the photometry-derived phases give a smaller width, computed as 100 × (1 − photometric width / uniform width). A positive full-width or full projected-area change means an increase under the photometry-derived phases. Area changes use projected 90% regions in the full ensemble. The leave-one-scramble columns summarize fixed-orbit sensitivity to excluding a Sobol scramble. Blank coarse fields mark metrics outside the released resolution check. The model comparison provides conditional sensitivity estimates. A calibrated forecast region would require additional validation of the adopted spin, orbit, and thermal distributions.

Run `python plot.py` with Matplotlib to rebuild the 2036 figure from the CSV. The table contains the 2044 and 2051 results as well.

## Optical and resonant-return checks

The [optical and search tables and source inventory](../wave3/PROVENANCE.md) document the frozen MPC observations and JPL orbit and covariance used for the asteroid calculations. The 2024 YR4 strict repeat refitted the four weighted least-squares cases with a halved integration step and halved forecast-Jacobian step. The 2013 GM3 optical split is retrospective. Historical availability at the nominal cutoffs is unknown.

The search tests reproduce an archived entry for 2026 OS at a cap of 117 search propagations. For 2013 GM3, each of two targeted searches at that cap found zero entries. The reference trajectory was checked separately from the search budget and crossed the adopted geocentric sphere within 0.006 s of its archived time. The fixed-budget results concern recovery of particular archived trajectories. Search completeness and probability mass over the full orbit domain remain open.

## Satellite conjunction check

The public [NASA CARA Example 1 fixture](https://github.com/nasa/CARA_Analysis_Tools/blob/4d1d54e69f8c425084c6b9dba0ff76ed9201badd/DistributedMatlab/ProbabilityOfCollision/Pc3D_Hall_Utils/Pc3D_Hall_Example1.m) gives a combined hard-body radius of 20 m and a printed two-dimensional encounter-plane collision probability of 0.010281653. Independent radial Gauss–Legendre and periodic angular trapezoidal quadrature of the projected Gaussian returned 0.010281653382288893. The absolute difference from the print value is 3.82 × 10⁻¹⁰. The fixture's three-dimensional result is a separate benchmark.

Two simulated repeated-conjunction geometries were prepared for subsequent development and evaluation. Twelve nominal branches and four analytic event-location controls were checked. With Earth J2 and drag enabled and no maneuver, four minima in each geometry are within 50 m. The fifth evaluation minimum is 64.667 m. These are deterministic geometry checks. The whole-horizon collision probability remains to be calculated.
