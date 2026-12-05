# Paired OpenMP and CUDA orbit benchmark

Replays 1,536 stored clones from a historical Apophis orbit solution with epoch 18 June 2009 TDB. The nominal elements and diagonal covariance are from [Table 1 of the historical study](https://arxiv.org/abs/1808.05154). The exact standardized clones, importance weights, and archived CUDA impact flags are in `apophis2009-clones.json`. The stored draw used NumPy seed 39061721 and a proposal mixing 10% of the original density with a 90% mixture of conditionally shifted normals targeted at four pilot branches. Stored weights are the original density divided by the mixture density. These inputs describe a historical numerical experiment. They do not represent the current impact risk of Apophis.

## Requirements

- Windows x64, Python 3.13, Visual Studio 2022 Build Tools with C++ x64 and a Windows SDK.
- NVIDIA CUDA-capable GPU, compatible NVIDIA driver and CUDA Toolkit. The archived replay was built with CUDA Toolkit 12.8 for an RTX 2060 (`sm_75`). Set `--arch` to the compute architecture of your card as needed. `build.py` prefers `CUDA_PATH_V12_8` when set and otherwise uses `CUDA_PATH`.
- Internet access for the first ephemeris generation. The [NAIF DE440s SPK](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp) and [GM constants](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/gm_de440.tpc) are cached after SHA-256 verification. The measured DE440s interpolation table has SHA-256 `4a44c22cb9f54eef3bc7043c4cc0facd2bddbcd43fd44b0dbcee29a9eda47ef2`.
- Exactly one NVIDIA GPU reported by `nvidia-smi` for unambiguous benchmark metadata.

From the repository root in PowerShell, with a Python 3.13 environment active:

```powershell
python -m pip install -r hardware/requirements.txt
python hardware/ephemeris.py
python hardware/build.py
$env:OMP_NUM_THREADS = '6'
python hardware/benchmark.py --repeats 5 --cpu-model 'Intel Core i7-10750H' --output hardware-result.json
```

The benchmark fails if the CUDA path fails. For a quicker reproduction, use `--scales 0.5 --repeats 2`. OpenMP uses static scheduling with dynamic adjustment disabled. The run writes per-clone minimum distances, raw timing repetitions, uncertainty estimates, and the input and ephemeris hashes. See the [archived measurement](../docs/data/gpu-benchmark.json).

Use python hardware/verify_archive.py from the repository root to recalculate class counts, weighted sampling errors, paired differences and warm timing ratios from the archived evidence. Use `python hardware/paired_transitions.py` to compute the paired directional transition counts and weighted probability-mass changes between mesh scales 0.50 and 0.25 (`598 -> 597` hits, zero-based clone 485 changing from impact to flyby with mass `4.601806385e-9`). Both offline consistency checks use only the Python standard library and run without a GPU.

For a standalone rare-event estimator calibration check against an exact standard-normal probability (`|z|` in `[3.80, 3.95]`, total mass `0.000066544895`), run `python hardware/analytic_coverage.py`. It compares direct Monte Carlo, known-branch defensive importance sampling, an intentionally omitted branch, and blind branch discovery across 64 independent repeats of 32,768 draws, including empirical 95% confidence-interval coverage and a paired `0.01` coordinate-rounding perturbation.

## Recreate the importance sample

Run `python hardware/reproduce_proposal.py` from the repository root with NumPy 2.4.6. The script embeds the first fitted branch from each of three archived pilot snapshots (solar, full force, and full force with a nongravitational term). These branch parameters were used to construct the proposal independently of the replay's force model. The fourth center is the coefficient-wise midpoint of the solar and full-force fits, with conditional width 0.00009. The source constants are transcribed in the script.

In standardized coordinates, write a clone as `z = (x, y)`, with first coordinate `x` and remaining five coordinates `y`. Every component draws `y` from the same five-dimensional standard normal. The original component draws `x` from the standard normal density `φ`. Branch `j` instead draws it from the normal density `φⱼ(x | y)` with width `σⱼ` and center given by the branch's quadratic polynomial in `y`. The polynomial basis contains an intercept, five linear terms, and fifteen pairwise products including squares. The conditional proposal is `q(x | y) = 0.10 φ(x) + 0.225 Σⱼ φⱼ(x | y)`, so the importance weight is `φ(x) / q(x | y)`. The original component gives the proposal full support and bounds the weight by 10.

The script uses seed 39061721 and verifies all 1,536 stored coordinates and weights without rewriting the archive. With NumPy 2.4.6, the maximum absolute coordinate difference was zero and the maximum absolute weight difference was 1.08 × 10⁻¹⁹.

## Numerical method

Both targets compile the same C++ orbit step and encounter routine. A clone is a massless test particle. The acceleration uses ten moving masses from DE440s and the first-order solar post-Newtonian term. Earth and Moon are separate, and Earth uses the uniform-sphere continuation below the event radius. Positions and velocities are interpolated on a 0.25-day ephemeris table. The DOP853 eighth-order step runs on a prescribed common mesh. Scale 0.50 uses steps up to 1.5 days far from the encounter centers and at most 0.003 days within one day of those centers. Scale 0.25 halves both limits. The encounter finder uses an intra-step cubic interpolant. Both builds use compensated FP64 with CUDA fused multiply-add disabled and strict host floating-point settings. This fixed-grid experiment has a force model and step schedule specific to the replay. The lab's adaptive CPU integrations are separate experiments.

Each CUDA thread advances one complete clone sequentially through chunks of 32 time steps, with 64 threads per block. OpenMP distributes independent clones across CPU threads. A common time grid lets all clones share precomputed planetary stage data. The event is a distance below 6,378.1363 km in the 2036 window with no earlier simulated entry. For the weighted estimate, each clone contributes its indicator multiplied by the archived weight. This gives the mean of the contributions, with their sample standard deviation divided by the square root of the number of clones as the Monte Carlo standard error. The standard error measures sampling variation for these inputs and the sampled proposal. It omits errors from force choices, time discretization and the event finder.

## Timing

Stages named `target` and `earlier` integrate through the 2036 window and screen the interval before it, respectively. Timing repetitions run on the same clones. The first call per stage is recorded independently. Only the first GPU upload in the full process includes CUDA context startup. Subsequent grid uploads can reuse the context. Warm summaries use the median of calls after the first. Every measured GPU batch includes host state conversion, device allocation, clone upload, CUDA execution, synchronous result download and result validation. Grid preparation and grid upload are recorded separately. CPU batch times include the same host state conversion and validation. The benchmark excludes ephemeris file loading and JSON output from the batch timings. It is a single workstation measurement, with desktop GPU activity and operating system scheduling left in their normal state.
