# Orbit determination and short-arc calculations

Run these commands from the repository root on Linux x86-64 or WSL2 x86-64. Follow the [CPU installation instructions](../../../README.md#install) and run `orbit-lab fetch` to prepare the SHA-256-verified DE441 subset, SB441-N16 perturber subset, and ASSIST headers. These calculations used NumPy 2.4.6, SciPy 1.17.1, ASSIST 1.2.3, and REBOUND 4.5.0. The installed package provides the ASSIST interface and compiles the Earth-harmonics gate on first use.

```bash
output_dir=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

python -m studies.wave2.od.joint_od_turnover \
  --n 256 --workers 2 --output "$output_dir/w2-d1.json"
python -m studies.wave2.od.short_arc_nongaussian \
  --workers 2 --output "$output_dir/w2-d2.json"
```

W2-D1 fits the two real optical arcs, repeats the orbit determination and propagation comparisons in four synthetic observing regimes, and estimates the paired impact-probability masses. W2-D2 checks the attributable transformation and its Jacobian, runs the 64-trial synthetic impactor calibration, and decomposes the paired probability differences for the 2026 OS short arc.

For shorter runs, add `--validation-only` to either command. Use separate output paths to retain both validation and full-run files. The W2-D1 check fits 12 and 63 optical observations for 2026 OS and 2013 GM3, respectively, and should recover the archived reduced chi-square values of 1.404 and 0.646 to the precision shown. The W2-D2 check repeats the attributable round trip and numerical Jacobian comparison with the frozen 2026 OS orbit. Compare the output with [the published second-wave aggregates](../../../docs/data/wave2-studies.json) and their [provenance](../../../docs/data/WAVE2-PROVENANCE.md). Wall-clock times and low-order floating-point digits may vary.

### Checking the final optical fit

For W2-D1, combine `--validation-only` and `--guarded-fit` to record the two real optical fits with a Cartesian budget of 24 iterations, strict objective decrease and independent final stationarity checks. Use a separate output file. The default estimator and synthetic study retain their original numerical path.

Each `optimizer` record contains the trial history, final state and covariance, and residual-space projections. The Cartesian and two covariance-coordinate Jacobians must have rank six. Each residual projection norm must be at most 1e-4. The two central differences use steps of 0.02 and 0.01 in covariance coordinates. On short arcs the inferred step norm must also be at most 1e-7 at both scales. Inspect `converged` and `termination_reason` for each fit. Successful file creation can record an unresolved fit.

Both absorption ratios use JSON `null` with a reason when the frozen shift is zero or the ratio overflows. Invalid nonfinite raw measurements still prevent output.

## Which results to compare

For the default W2-D1 command, compare all four arcs with the [two-way aggregate](../../../docs/data/wave2-studies-two-way.json). Its fit diagnostics are provisional. Check the stopping reason as well as the fitted values. The [5 December aggregate](../../../docs/data/wave2-studies.json) preserves the earlier radar and time conventions. The current proxy control retains the corrected UTC conversion. Exact reproduction of the earlier experiment also requires its original timestamp convention.

A fresh run constructs its own sampling distribution. A replay uses the saved sampling distribution. Compare the models with the same noise and draws in a replay when estimating the effect of the radar change. A fresh run measures the complete procedure, including the revised proposal.

## Paired W2-D1 capture and replay

W2-D1 can save the ordered synthetic schedule, truth state, observation-noise innovations, proposal sheets, latent draws, and importance weights to a separate replay sidecar. A replay uses those saved inputs while retaining the current arm's station states, fits, residuals, keyholes, and event classifications as arm-specific outcomes. The JSON sidecar records numeric array dtype, shape, and a SHA-256 digest over canonical contiguous little-endian bytes. The complete file is authenticated against `--replay-sha256` before it is parsed. Keep each sidecar immutable and use fresh, distinct paths for the replay input, capture output, and result output.

```bash
output_dir=$(mktemp -d)
source_revision=$(git rev-parse HEAD)

python -m studies.wave2.od.joint_od_turnover \
  --n 2 --workers 2 --apophis-only --source-revision "$source_revision" \
  --output "$output_dir/baseline.json" --capture "$output_dir/baseline-replay.json"

replay_sha256=$(sha256sum "$output_dir/baseline-replay.json" | cut -d ' ' -f 1)
python -m studies.wave2.od.joint_od_turnover \
  --n 2 --workers 2 --apophis-only --source-revision "$source_revision" \
  --output "$output_dir/replayed.json" --capture "$output_dir/replayed-capture.json" \
  --replay "$output_dir/baseline-replay.json" --replay-sha256 "$replay_sha256"
```

`--source-revision` is an explicit 40-character revision shared by the compared arms. Replay also checks the selected regime and transition order, observation schedule and uncertainties, noise and draw seeds, array dimensions, proposal configuration, and recomputed importance weights before evaluating any draws. `--apophis-only` selects regimes C and D and skips the 2026 OS and 2013 GM3 runs. The standard command remains unchanged when capture and replay options are omitted.

## Radar model selection

The two available predictors are `proxy` and `two-way`. `--radar-model` selects the model used for prediction and fit residuals and defaults to `two-way`. `--radar-generation-model` selects the model used to generate noiseless synthetic observations before adding the same noise innovations. On a fresh run, generation defaults to the prediction model. The result records model identities, versions and the solver digest. Use `--capture` to retain the two-way endpoints and light-time diagnostics.

The following command creates a proxy control.

```bash
python -m studies.wave2.od.joint_od_turnover \
  --n 2 --workers 2 --apophis-only --source-revision "$source_revision" \
  --radar-model proxy --radar-generation-model proxy \
  --output "$output_dir/proxy.json" --capture "$output_dir/proxy-replay.json"
```

To reproduce the corrected proxy control, select `--radar-model proxy`. The command above also sets proxy generation explicitly. The runner requires an output path. Choose a new one for each calculation.

For a fresh two-way run, pass `--radar-model two-way --radar-generation-model two-way`. Reuse the control above by authenticating its capture and selecting both two-way options explicitly.

```bash
proxy_sha256=$(sha256sum "$output_dir/proxy-replay.json" | cut -d ' ' -f 1)
python -m studies.wave2.od.joint_od_turnover \
  --n 2 --workers 2 --apophis-only --source-revision "$source_revision" \
  --radar-model two-way --radar-generation-model two-way \
  --output "$output_dir/two-way.json" --capture "$output_dir/two-way-replay.json" \
  --replay "$output_dir/proxy-replay.json" --replay-sha256 "$proxy_sha256"
```

The replay's authenticated noise innovations, proposal inputs, latent draws, and weights remain the common inputs. The current model identities are recorded separately from the replay source identity. If the replay source model and requested prediction model differ, omitting `--radar-generation-model` is an error. For a same-observation mismatch check, explicitly select both models, for example `--radar-generation-model two-way --radar-model proxy` to fit two-way-generated observations with the proxy. The original schema without model metadata is interpreted as proxy-generated.

## Station rotation and radar model scope

The IAU 2006/2000A label in `itrs_to_gcrs_matrix` identifies the intended reference framework. The implementation is not a full SOFA/ERFA IAU 2006/2000A realization. It uses Earth rotation angle, a low-order celestial-pole series with four nutation terms, and an approximate CIO locator. `station_gcrs_state` uses the UTC label as a UT1 proxy and passes the requested TDB epoch as its TT argument. A controlled comparison can evaluate the production matrix both with these as-called inputs and with TT matched to `erfa.c2t06a` with zero polar motion.

The `proxy` prediction preserves the historical receive-state approximation. The `two-way` prediction solves the downlink from reception to reflection and the uplink from reflection to emission using the propagated target worldline and the moving Earth-plus-station worldline. Its range rate is the implicit derivative with respect to receive time. The geometric model assumes instantaneous reflection and omits atmospheric, relativistic, instrument, and target-shape delays. It uses receive-relative TDB seconds, km, km/s, the ephemeris speed of light, the fixed UTC-as-UT1 station convention, and an explicit convergence gate. A missing station, unsupported UTC leap label, invalid state, or failed light-time solve raises an error. Solver failure stops the calculation.

## Historical W2-D1 timestamp results

The historical C and D synthetic results used a fixed 65.184-second UTC offset. For historical values, use revision `9de9c7c413030e6cf1b334601d246e7a1545439b`. The current source uses the corrected station times and produces changed numerical results.

## Frozen inputs

- The two ADES JSON files preserve the frozen optical observations obtained from the Minor Planet Center (MPC). Both SHA-256 digests match the published archive. A new query can return a revised observation snapshot. [MPC Observations API](https://docs.minorplanetcenter.net/mpc-ops-docs/apis/get-obs/)
- `ObsCodes.txt` preserves the fixed-width code, longitude, and parallax constants used for the real and synthetic observations. It includes the relevant rows only. [MPC Observatory Codes API](https://docs.minorplanetcenter.net/mpc-ops-docs/apis/obscodes/)
- The SBDB files preserve the elements and covariance at JD 2461241.5 TDB for 2026 OS and JD 2456388.5 TDB for 2013 GM3. [JPL SBDB API](https://ssd-api.jpl.nasa.gov/doc/sbdb.html)
- `calibration.json` preserves the six values or vectors consumed from the earlier turnover calculations. These are the principal line-of-variations direction, gravity-model strip center, and proposal center for 2026 OS, the branch anchor for 2013 GM3, and the strip center and transverse coordinates on the first Apophis fiber. [Turnover provenance](../../../docs/data/TURNOVER-PROVENANCE.md)
- The full Apophis MPC response appears in the published provenance manifest. W2-D1 generates its Apophis observations from a synthetic cadence and the frozen 2009 orbital solution. The two runners use the ADES files bundled here.

Both runners check the fixture digests in `data/sha256.json` before executing calculations.
