# Apophis prediction on the March 2021 Goldstone holdout

This is a retrospective observation-time split. The cutoff is 1 January 2021 at 00:00 UTC, exclusive. The observations are real optical astrometry from the [MPC Observations API](https://docs.minorplanetcenter.net/tutorials/notebooks/mpc_tutorial_api_observations/) and [JPL radar astrometry for Apophis](https://ssd-api.jpl.nasa.gov/sb_radar.api?des=99942&coords=1&notes=1&ref=1). See [JPL's measurement conventions](https://ssd-api.jpl.nasa.gov/doc/sb_radar.html).

- The two arms use the same 4,650 ground-based CCD observations through 2020. A common exclusion removes one observation with a radial residual above 4 arcseconds in an initial optical fit. The joint arm adds 17 round-trip delays and 29 Doppler shifts measured before the cutoff.
- The evaluation uses three Goldstone delays, one Goldstone Doppler measurement, and 1,888 March 2021 MPC observations. The delay uncertainties are 1 microsecond per measurement. The March 3 Doppler uncertainty is 0.4 Hz. JPL reports this Doppler point as an average of eight observation runs. The model evaluates it at the tabulated epoch.
- Both fits adjust six Cartesian position and velocity parameters, in barycentric ICRF-aligned coordinates at JD 2454733.5 TDB. GRSS 4.6.0 uses DE441 and SB441-N16 subsets, Earth orientation kernels, and two-way light-time with JPL's center-of-mass radar convention. The gravity-only fit fixes the thermal recoil terms to zero. The optical weight uses a 1 arcsecond uncertainty per tangent-plane coordinate, multiplied by the square root of that station's count for the UTC date. The weighting has no catalog debiasing. The radar fit uses JPL's measurement uncertainties.
- The numerical starting state uses the pre-holdout JPL solution 197, which used early radar. The optical fit uses no prior penalty. The published start and a perturbed start converged to the same optical solution within 4.54e-6 in dimensionless scaled coordinates. The final fits both start from that optical solution. [Brozovic et al. (2018), table 6](https://echo.jpl.nasa.gov/asteroids/brozovic.etal.apophis.2018.pdf#page=12)
- The tighter run refits both arms with tolerance 3e-14 instead of 1e-12 and halves the centered finite-difference step used for the fit Jacobian. The maximum change in the two delay RMS figures, expressed as one-way range, is 0.007 km. Neither fit used the evaluation values or a post-cutoff solution.

The range equivalent of an observed-minus-predicted or computed-minus-observed round-trip delay is that delay times half the speed of light, 0.149896229 km per microsecond. The CSVs use the computed-minus-observed sign convention. Their formal model standard deviations come from linear transport of the weighted least-squares state covariance. The plot error bars represent JPL's measurement uncertainties. The three delays and one Doppler measurement are from one observing campaign. These results measure the behavior of the stated data and force model.

| Input | SHA-256 |
| --- | --- |
| MPC Apophis ADES_DF archive | `d16d927107258332aab6f0b247f60aa10132fdf4177318346e9e63dfce420359` |
| JPL Apophis radar archive | `75a80d10646c3c06545251bf7167fe3156f6b142e609fe6bb94456cef62074fa` |
| MPC observatory codes | `40d7ba73cc918a9f0365b6e0e3fc4044eba7feb17139c355d7049989c66def57` |
| Used DE441 subset | `1e98d6f2d9b756e5d02aa12a22a5edc4511e54a49d236a7baedecdfe63d3c413` |
| Used SB441-N16 subset | `fdbeb67641fb43d4ceef84880fde5ecffa2ceaa16443399fa393bbdbee22b617` |

The [per-measurement CSV](march-2021-radar-residuals.csv) contains the fit and tighter-refit radar data. The [summary CSV](march-2021-summary.csv) also gives the optical angular RMS. Rebuild the figure with `python docs/data/apophis-radar/plot.py` using Matplotlib 3.11.1.
