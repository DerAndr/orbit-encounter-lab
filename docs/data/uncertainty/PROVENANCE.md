# Apophis post-flyby coefficient and distance dispersion

These figures use the [public Wave 2 aggregate](../wave2-studies.json), section `w2_d3_spin_yarkovsky`. The [Wave 2 provenance](../WAVE2-PROVENANCE.md) identifies the archived result and kernel digests. The [spin and Yarkovsky reproduction guide](https://github.com/DerAndr/orbit-encounter-lab/blob/f513a83861b0496f9613a88ad27e2fb5a3545a9e/studies/wave2/spin/README.md) provides the underlying computational commands and [frozen JPL orbit 220 input](https://github.com/DerAndr/orbit-encounter-lab/blob/f513a83861b0496f9613a88ad27e2fb5a3545a9e/studies/wave2/spin/inputs.json). The orbit is initialized with a heliocentric ICRF-aligned Cartesian state at JD 2459215.5 TDB, in au and au/day, then converted to the barycentric state for propagation.

The 2029 passage reaches 38,011.4544276 km from Earth's center at JD 2462240.407091973 TDB. The orbital sensitivity runs share the barycentric state at JD 2462241.5 TDB (April 15, 2029). The post-flyby A2 coefficient stays constant within each run. Its contribution to acceleration is transverse and follows the inverse-square heliocentric distance law. The pre-flyby reference value is -2.901766637153165e-14 au/day². The fixed radial coefficient A1 is 5e-13 au/day².

| Export | Archive fields and interpretation |
| --- | --- |
| [Sampled phase ranges](apophis-phase-ranges.csv) | `variants.*.n_phases`, `A2_post_npa`, and `delta_A2_npa`. The six intervals show extrema across 128 sampled phases for each model variant. The tilted-pole variant uses the archived pole perturbation. The intervals carry no probability weights for the variants. |
| [2036 response](apophis-2036-response.csv) | `de441_2036.runs` and `nominal_dispersion.baseline_d_2036_km`. The nine nominal points propagate selected percentiles of the input A2 sample. Two additional responses use the extrema across the six variants. The unchanged and zero-coefficient runs are controls. The plot omits the zero-coefficient control to preserve resolution of the sampled physical range. `range_shift_km` is the minimum geocentric distance of the selected trajectory minus that of the unchanged-coefficient trajectory. |
| [Encounter spans](apophis-encounter-spans.csv) | The common DE442s run data supply the absolute difference in minimum distance between the two nominal endpoint coefficients and between the two endpoints across all six variants. |
| [Common-model run data](apophis-de442s-replay.json) | Includes all 21 distinct coefficient values, each evaluated at three tolerances, with recorded event times, ranges, input ephemeris hashes, and the common split state. |

The DE441 case uses the local DE441 and SB441-N16 subsets, asteroid perturbers, Earth harmonics, eleven-source Einstein–Infeld–Hoffmann relativity, and the A1/A2 terms. Selected coefficients are propagated with ASSIST and adaptive IAS15 at epsilon 1e-9, with stricter 1e-10 controls in the experiment.

For the common-model replay, use the same split state and the [published DE442s worker](https://github.com/DerAndr/orbit-encounter-lab/blob/f513a83861b0496f9613a88ad27e2fb5a3545a9e/studies/wave2/spin/yarkovsky.py) with the coefficient in each case record. It uses DE442s across all three encounter windows, the native ASSIST Earth harmonics, eleven-source relativity, and the A1/A2 terms. The model omits asteroid perturbers. The replay uses ASSIST 1.2.3 and REBOUND 4.5.0. It brackets a negative-to-positive crossing of the relative position dot velocity in each ten-day window, surveying in 0.5-day steps. IAS15 repeats use epsilon 1e-9, 1e-10 and 5e-11 with step floors of 0.001, 0.0005 and 0.00025 day. The largest change in an individual minimum between consecutive settings was 0.067 m. A repeat with one worker reproduced the two-worker results byte for byte. The 14.58 km baseline difference in 2036 combines changes in the force model and ephemeris.

The selected phases form a deterministic sampling design. The plotted spans describe a fixed-orbit sensitivity experiment. A probabilistic regional prediction would additionally require a distribution for the fitted orbital state and the physical parameters, plus validation of uncertainty propagation across the encounter.

## Rebuild

From the repository root, run with Python and Matplotlib 3.11.1.

    python docs/data/uncertainty/plot.py

Use `--output-dir PATH` for a separate rebuild. The script regenerates the data tables and plots directly from the public aggregate and the replay JSON without a new orbit integration. The [manifest](SHA256.json) records the source and output digests.
