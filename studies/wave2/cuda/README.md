# W2-D5 two-part FP64 time and warp-compaction benchmark

This benchmark builds a single library for OpenMP CPU and CUDA. It integrates
the same frozen 2009 Apophis orbit sample with an uncompacted reference
strategy (S1) and a two-phase selective refinement strategy (S5). It also
runs time-rounding tests and a two-day close-encounter calculation.

## Run on Windows x64

Install Python 3.11 or newer, Visual Studio 2022 Build Tools with the C++
toolset and Windows SDK, CUDA Toolkit 12.8, and a compatible NVIDIA driver
and GPU. The archived run used a GeForce RTX 2060 (sm_75). Use the same
architecture for a reference run or pass the corresponding CUDA architecture
for another device. The device must support the Volta and later warp
synchronization intrinsics used by the benchmark.

Run from the repository root in PowerShell.

```powershell
python -m pip install numpy==2.4.6 jplephem==2.23
$run = Join-Path $env:TEMP 'orbit-lab-wave2-cuda'
python hardware/ephemeris.py --output (Join-Path $run 'de440s_025d.npz')
python studies/wave2/cuda/build.py --arch sm_75 --output (Join-Path $run 'w2_d5_cuda_s5.dll')
$env:OMP_NUM_THREADS = '6'
python studies/wave2/cuda/benchmark.py `
  --dll (Join-Path $run 'w2_d5_cuda_s5.dll') `
  --ephemeris (Join-Path $run 'de440s_025d.npz') `
  --output (Join-Path $run 'w2_d5_result.json') --check-archive
```

The ephemeris generator downloads the pinned DE440s SPK kernel and
gravitational parameters, verifies their SHA-256 digests, and generates
a quarter-day table of barycentric positions and velocities in ICRF.
The time scale is TDB. The checked-in solar pilot fixture contains the
21 coefficients and width consumed by the proposal sampler. Its source
file digest identifies the pilot calculation used in the archived run.
The ensemble sizes, random seeds, and audit inclusion probabilities are
fixed in the runner.

With `--check-archive`, the runner compares the new clock errors,
close-approach residuals, classification counts, weighted probability
estimates, and effective sample sizes with the published aggregates.
The comparison allows small floating-point differences. Timings and
throughput depend on the machine, compiler, driver, and OpenMP thread
count. The output reports the GPU selected at runtime.
