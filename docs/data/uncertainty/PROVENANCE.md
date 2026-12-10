# Apophis post-flyby coefficient and distance dispersion

These figures use the [public Wave 2 aggregate](../wave2-studies.json), section `w2_d3_spin_yarkovsky`. The [Wave 2 provenance](../WAVE2-PROVENANCE.md) identifies the archived result and kernel digests. The [spin and Yarkovsky reproduction guide](https://github.com/DerAndr/orbit-encounter-lab/blob/f513a83861b0496f9613a88ad27e2fb5a3545a9e/studies/wave2/spin/README.md) provides the underlying computational commands and [frozen JPL orbit 220 input](https://github.com/DerAndr/orbit-encounter-lab/blob/f513a83861b0496f9613a88ad27e2fb5a3545a9e/studies/wave2/spin/inputs.json). The orbit is initialized with a heliocentric ICRF-aligned Cartesian state at JD 2459215.5 TDB, in au and au/day, then converted to the barycentric state for propagation.

The 2029 passage reaches 38,011.4544276 km from Earth's center at JD 2462240.407091973 TDB. The orbital sensitivity runs share the barycentric state at JD 2462241.5 TDB (April 15, 2029). The post-flyby A2 coefficient stays constant within each run. Its contribution to acceleration is transverse and follows the inverse-square heliocentric distance law. The pre-flyby reference value is -2.901766637153165e-14 au/day². The fixed radial coefficient A1 is 5e-13 au/day².

| Export | Archive fields and interpretation |
| --- | --- |
| [Sampled phase ranges](apophis-phase-ranges.csv) | `variants.*.n_phases`, `A2_post_npa`, and `delta_A2_npa`. The six intervals show extrema across 128 sampled phases for each model variant. The tilted-pole variant uses the archived pole perturbation. The intervals carry no probability weights for the variants. |
| [2036 response](apophis-2036-response.csv) | `de441_2036.runs` and `nominal_dispersion.baseline_d_2036_km`. The nine nominal points propagate selected percentiles of the input A2 sample. Two additional responses use the extrema across the six variants. The unchanged and zero-coefficient runs are controls. The plot omits the zero-coefficient control to preserve resolution of the sampled physical range. `range_shift_km` is the minimum geocentric distance of the selected trajectory minus that of the unchanged-coefficient trajectory. |
| [Encounter spans](apophis-encounter-spans.csv) | `de441_2036.nominal_dispersion` and `de442s`. Each span is the largest minus the smallest archived range for the selected cases within one encounter. The nominal 2036 span uses nine input percentiles. The later nominal spans use three quantile cases. The public aggregate reports the across-variant endpoint span only for 2036 and 2051. |

The DE441 case uses the local DE441 and SB441-N16 subsets, asteroid perturbers, Earth harmonics, eleven-source Einstein–Infeld–Hoffmann relativity, and the A1/A2 terms. Selected coefficients are propagated with ASSIST and adaptive IAS15 at epsilon 1e-9, with stricter 1e-10 controls in the experiment. The 2044 and 2051 spans use DE442s, Earth harmonics, the relativistic and A1/A2 terms, and epsilon 1e-9, with no asteroid perturbers. Each reported value refers to the minimum distance from Earth's center around its own modeled encounter. The ephemeris and force differences matter when comparing the endpoint spans between years.

The selected phases form a deterministic sampling design. The plotted spans describe a fixed-orbit sensitivity experiment. A probabilistic regional prediction would additionally require a distribution for the fitted orbital state and the physical parameters, plus validation of uncertainty propagation across the encounter.

## Rebuild

From the repository root, run with Python and Matplotlib 3.11.1.

    python docs/data/uncertainty/plot.py

Use `--output-dir PATH` for a separate rebuild. The script regenerates the data tables and plots directly from the public aggregate without a new orbit integration. The [manifest](SHA256.json) records the source and output digests.
