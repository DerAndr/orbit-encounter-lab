# Reproduce the second-wave studies

Run the commands from the repository root. Start with the [archived results and provenance](../../docs/data/WAVE2-PROVENANCE.md) to identify the published quantities for comparison.

The current D1 runner uses two-way geometric radar. Its [provisional comparison data](../../docs/data/wave2-studies-two-way.json) cover 14 synthetic fits and ten transitions. The [5 December archive](../../docs/data/wave2-studies.json) retains the previous D1 model. D2 through D5 have identical data in both files.

| Study | Reproduction instructions | Short check |
| --- | --- | --- |
| W2-D1 - Joint orbit determination and propagation | [D1 and D2 on Linux or WSL2](od/README.md) | Fit the frozen 2026 OS and 2013 GM3 optical arcs |
| W2-D2 - Non-Gaussian short-arc posteriors | [D1 and D2 on Linux or WSL2](od/README.md) | Recompute the real-orbit attributable transformation and its Jacobian |
| W2-D3 - Apophis spin and the Yarkovsky effect | [D3 on Linux or WSL2](spin/README.md) | Integrate the four-day torque-free control without ephemerides |
| W2-D4 - Bernstein range bounds and randomized auditing | [D4 below](#chebyshev-bernstein-enclosure-and-coverage) | Recompute the two- and six-dimensional enclosures without ephemerides |
| W2-D5 - Two-part FP64 time and warp compaction | [D5 on Windows with CUDA](cuda/README.md) | Check CLI inputs before the native build and benchmark |

## Chebyshev-Bernstein enclosure and coverage

Install the base package with `python -m pip install .`. The reference run used NumPy 2.4.6 and SciPy 1.17.1. Use a separate output directory for each run. The first command checks the equivalence of the Chebyshev and Bernstein bases and the range bounds on subdivided boxes. The second runs the full seeded offline simulation with 1,024 repetitions of 512 draws for each surrogate degree. It uses a frozen solar proposal and requires only NumPy and SciPy.

~~~bash
output_dir=$(mktemp -d)
python -m studies.wave2.audit --enclosure-only --output "$output_dir/enclosure.json"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m studies.wave2.audit \
  --offline-only --output "$output_dir/w2-d4-offline.json"
~~~

The offline calculation estimates the curved-keyhole reference probability from four million draws. For the archived seeds, the 95% normal intervals covered the reference value in 968, 955, and 976 of 1,024 repetitions at degrees 6, 2, and 1, respectively.

## Live DE441 audit

Complete the [CPU installation](../../README.md#install) on Linux or WSL2 and run `orbit-lab fetch`. The command below recomputes the enclosure and offline checks, fits the solar proposal, propagates the full-model fit and audit samples, and runs S1 and S5 in the same session. Use `--skip-baselines` to omit the same-session S1 and S5 runs.

~~~bash
output_dir=$(mktemp -d)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m studies.wave2.audit \
  --workers 2 --output "$output_dir/w2-d4-live.json"
~~~

The [frozen inputs](audit-inputs.json) capture the solar proposal for the synthetic calculation, the calibrated anchor shift and 512 oracle classifications for the live comparison, and the historical S1 and S5 timing measurements. The live audit regenerates the 512 proposal draws and re-integrates the selected subset. The surrogate uses a signed projection at a fixed incoming epoch as a b-plane proxy. Compare propagation counts, oracle agreement, probability estimates, and statistical diagnostics with the `w2_d4_bernstein_audit` entry in [the published archive](../../docs/data/wave2-studies.json). Wall-clock comparisons depend on the machine and should be made within the same session.

The [worked example](https://derandr.github.io/orbit-encounter-lab/archive.html#d4-example) separates the fitted displacement from the physical entry test. From the repository root, run the two exact arithmetic examples with the Python standard library. The final command uses the study dependencies to check the basis, strict margins, and reconstructed probability and standard error from the stored direct flags.

```bash
python studies/wave2/examples/01_interval.py
python studies/wave2/examples/02_cells.py
python -m unittest discover -s tests -p test_bernstein_decisions.py
```
