"""Track W2-D1: Joint Orbit Determination & Propagation Turnover (kappa_OD).

Evaluates how much of a force-model keyhole shift and paired directional
impact-probability turnover (a, b, F, Delta) is absorbed when the orbit
solution (x_hat_0, Sigma_0) is refitted to the SAME observations under the
upgraded force model M_B, across four observation arc regimes:
  - Regime A: 1 d optical arc, 12 obs, 0.15" noise (2026 OS cadence -> 2026->2036)
  - Regime B: 12 d optical arc, 63 obs, 0.20" noise (2013 GM3 cadence -> 2013->2026->2034)
  - Regime C: 180 d optical arc, 90 obs, 0.20" noise (Apophis pre-2029 -> 2029->2036)
  - Regime D: 1,500 d optical (180 obs) + 2 delay-Doppler radar epochs (Apophis -> 2029->2036)

Also validates the topocentric astrometry and weighted least-squares pipeline
against the frozen MPC ADES observations for 2026 OS and 2013 GM3.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from orbit_encounter_lab.apophis_forces_native import apply_gate
from orbit_encounter_lab.assist_reference import Reference, state
from orbit_encounter_lab.assets import digest, require_assets
from orbit_encounter_lab.model_paths import ASTEROIDS, AU, PLANETS, jd
from orbit_encounter_lab.modern_sbdb import Solution

from ..cpu.encounter import classify_state
from ..cpu.reference import archival_initial
from ..cpu.statistics import transition_report
from .inputs import DATA, read_calibration, verify_fixtures
from .two_way_radar import RadarSolution, solve_two_way_radar

OBSCODES_PATH = DATA / "ObsCodes.txt"
RE = 6378.1363

A1_220 = 5.0e-13
A2_220 = -2.901766637153165e-14

_WORKER_CACHE = {}
REPLAY_SCHEMA = "w2d1-replay-v1"
RADAR_PROXY_VERSION = "linear-one-way-proxy-v1"
RADAR_TWO_WAY_VERSION = "two-way-geometric-v1"


def _array_digest(name: str, values, dtype: str) -> str:
    array = np.asarray(values, dtype=np.dtype(dtype), order="C")
    digest_value = hashlib.sha256()
    for token in (name.encode("utf-8"), dtype.encode("ascii")):
        digest_value.update(len(token).to_bytes(4, "little"))
        digest_value.update(token)
    digest_value.update(len(array.shape).to_bytes(4, "little"))
    for dim in array.shape:
        digest_value.update(int(dim).to_bytes(8, "little", signed=False))
    digest_value.update(array.tobytes(order="C"))
    return digest_value.hexdigest()


def _array_record(name: str, values, dtype: str) -> dict:
    array = np.asarray(values, dtype=np.dtype(dtype), order="C")
    if array.dtype.kind == "S":
        serialized = [value.decode("ascii") for value in array.reshape(-1)]
        if array.ndim > 1:
            serialized = np.asarray(serialized, dtype=object).reshape(array.shape).tolist()
    else:
        serialized = array.tolist()
    return {"dtype":dtype,"shape":list(array.shape),"values":serialized,
            "sha256":_array_digest(name, array, dtype)}


def _read_array_record(name: str, record: dict, expected_dtype: str = None) -> np.ndarray:
    if not isinstance(record, dict) or set(record) != {"dtype", "shape", "values", "sha256"}:
        raise ValueError(f"Invalid array record for {name}")
    dtype = record["dtype"]
    if expected_dtype is not None and dtype != expected_dtype:
        raise ValueError(f"Unexpected dtype for {name}: {dtype}")
    if dtype not in ("<f8", "<i4", "|b1", "|S4", "|S8"):
        raise ValueError(f"Unsupported array dtype for {name}: {dtype}")
    array = np.asarray(record["values"], dtype=np.dtype(dtype), order="C")
    if list(array.shape) != record["shape"]:
        raise ValueError(f"Shape mismatch for {name}")
    if array.dtype.kind == "f" and not np.isfinite(array).all():
        raise ValueError(f"Non-finite values in {name}")
    if _array_digest(name, array, dtype) != record["sha256"]:
        raise ValueError(f"Array digest mismatch for {name}")
    return array


def _record_set_digest(records: dict) -> str:
    digest_value = hashlib.sha256()
    for name in sorted(records):
        name_bytes = name.encode("utf-8")
        item_digest = records[name]["sha256"].encode("ascii")
        digest_value.update(len(name_bytes).to_bytes(4, "little"))
        digest_value.update(name_bytes)
        digest_value.update(item_digest)
    return digest_value.hexdigest()


def _schedule_records(obs_specs: list, prefix: str = "schedule") -> dict:
    return {
        "jd_tdb":_array_record(f"{prefix}.schedule.jd_tdb", [o["jd_tdb"] for o in obs_specs], "<f8"),
        "uncertainties":_array_record(f"{prefix}.schedule.uncertainties",
                                       [[o["sig1"], o["sig2"]] for o in obs_specs], "<f8"),
        "station":_array_record(f"{prefix}.schedule.station", [o.get("stn", "") for o in obs_specs], "|S4"),
        "kind":_array_record(f"{prefix}.schedule.kind", [o["kind"] for o in obs_specs], "|S8"),
    }


def resolve_radar_generation_model(prediction_model: str, generation_model: str | None,
                                    replay_data: dict | None) -> tuple[str, str | None]:
    """Resolve model identities and require explicit intent for replay mixing.

    Replay noise, proposal, and draw arrays are model-independent. A caller may
    regenerate observations under another model, but must name that generation
    model explicitly when it differs from the authenticated replay source.
    """
    allowed = {"proxy", "two-way"}
    if prediction_model not in allowed or (generation_model is not None and generation_model not in allowed):
        raise ValueError("Radar model choices must be 'proxy' or 'two-way'")
    if replay_data is None:
        return generation_model or prediction_model, None
    regimes = replay_data.get("regimes")
    if not isinstance(regimes, dict) or not regimes:
        raise ValueError("Replay has no regime model metadata")
    source_models = set()
    for regime in regimes.values():
        inputs = regime.get("replay_inputs") or {}
        identity = regime.get("model_identity") or {}
        source = identity.get("radar_generation_model", inputs.get("radar_generation_model", "proxy"))
        if source not in allowed:
            raise ValueError(f"Unsupported replay radar generation model: {source!r}")
        source_models.add(source)
    if len(source_models) != 1:
        raise ValueError("Replay regimes have mixed radar generation models")
    source_model = next(iter(source_models))
    if generation_model is None and source_model != prediction_model:
        raise ValueError(
            "Replay generation and prediction models differ; explicitly set "
            "--radar-generation-model to authorize regeneration or a mixed-model check")
    return generation_model or source_model, source_model


def _absorption_ratio(refit_delta: float, frozen_delta: float, quantity: str) -> tuple[float | None, str | None]:
    """Return the absorption ratio, or an explicit reason when its denominator is undefined."""
    if not math.isfinite(frozen_delta) or frozen_delta == 0.0:
        return None, f"frozen {quantity} shift is zero or non-finite"
    value = 1.0 - abs(refit_delta) / abs(frozen_delta)
    if not math.isfinite(value):
        return None, "absorption ratio is non-finite"
    return value, None


def _format_absorption_ratio(value: float | None) -> str:
    return "undefined" if value is None else f"{value:+.4f}"


def _absorption_ratio_json_fields(name: str, value: float | None, reason: str | None) -> dict:
    """Build stable JSON keys while retaining the historical unavailable-reason alias."""
    if value is not None and not math.isfinite(value):
        value = None
        reason = reason or "absorption ratio is non-finite"
    fields = {name: None if value is None else float(value)}
    if reason is not None:
        fields[f"{name}_reason"] = reason
        fields[f"{name}_unavailable_reason"] = reason
    return fields


def load_replay(path: Path, expected_sha256: str) -> tuple[dict, str]:
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual.lower() != expected_sha256.lower():
        raise ValueError("Replay file SHA-256 does not match --replay-sha256")
    replay = json.loads(raw)
    if not isinstance(replay, dict) or replay.get("schema") != REPLAY_SCHEMA:
        raise ValueError(f"Replay schema must be {REPLAY_SCHEMA}")
    return replay, actual


def _validate_replay_root(replay: dict, source_revision: str, regime_order: list) -> None:
    if replay.get("source_revision") != source_revision:
        raise ValueError("Replay source revision does not match --source-revision")
    if replay.get("array_encoding") != "named-fields-little-endian-c-order-v1":
        raise ValueError("Unsupported replay array encoding")
    if replay.get("regime_order") != regime_order:
        raise ValueError("Replay regime order does not match the selected regimes")
    if list(replay.get("regimes", {})) != regime_order:
        raise ValueError("Replay regime records are incomplete or out of order")


def _proposal_sheets_from_keyholes(keyholes: list, prefix: str) -> list:
    sheets = []
    for index, keyhole in enumerate(keyholes):
        name = f"{prefix}.sheet{index}"
        sheets.append({
            "center_z0":_array_record(f"{name}.center_z0", keyhole["center_z0"], "<f8"),
            "width_z0":_array_record(f"{name}.width_z0", keyhole["width_z0"], "<f8"),
            "tangent_g_perp":_array_record(f"{name}.tangent_g_perp", keyhole["tangent_g_perp"], "<f8"),
            "quad_c_perp":_array_record(f"{name}.quad_c_perp", keyhole["quad_c_perp"], "<f8"),
        })
    return sheets


def _read_replay_transition(record: dict, prefix: str, n_draws: int,
                            expected_order: int, expected_key: str,
                            expected_profiles: list, expected_seed: int) -> dict:
    if (record.get("order") != expected_order or record.get("transition_key") != expected_key
            or record.get("profiles") != expected_profiles or record.get("draw_seed") != expected_seed):
        raise ValueError(f"Replay transition metadata mismatch for {expected_key}")
    proposal = record.get("proposal", {})
    if len(proposal.get("sheets", [])) != 3:
        raise ValueError(f"Replay proposal must contain three ordered sheets for {expected_key}")
    sheets = []
    proposal_records = {}
    for index, sheet in enumerate(proposal["sheets"]):
        name = f"{prefix}.sheet{index}"
        parsed = {}
        for field in ("center_z0", "width_z0", "tangent_g_perp", "quad_c_perp"):
            item = sheet.get(field)
            value = _read_array_record(f"{name}.{field}", item, "<f8")
            if field in ("center_z0", "width_z0") and value.shape != ():
                raise ValueError(f"Replay sheet scalar shape mismatch for {expected_key}")
            if field in ("tangent_g_perp", "quad_c_perp") and value.shape != (5,):
                raise ValueError(f"Replay sheet vector shape mismatch for {expected_key}")
            parsed[field] = float(value) if value.shape == () else value.tolist()
            proposal_records[f"sheet{index}.{field}"] = item
        if parsed["width_z0"] <= 0.0:
            raise ValueError(f"Replay sheet width must be positive for {expected_key}")
        sheets.append(parsed)
    sig_record = proposal.get("sig_perp")
    sig_perp = float(_read_array_record(f"{prefix}.sig_perp", sig_record, "<f8"))
    weights_record = proposal.get("component_weights")
    component_weights = _read_array_record(f"{prefix}.component_weights", weights_record, "<f8")
    if sig_perp != 0.40 or component_weights.shape != (4,):
        raise ValueError(f"Replay mixture metadata mismatch for {expected_key}")
    if not np.array_equal(component_weights, np.asarray([0.10, 0.30, 0.30, 0.30], dtype=np.float64)):
        raise ValueError(f"Replay mixture weights do not match the four-component proposal for {expected_key}")
    proposal_records["sig_perp"] = sig_record
    proposal_records["component_weights"] = weights_record
    if record.get("proposal_sha256") != _record_set_digest(proposal_records):
        raise ValueError(f"Replay proposal digest mismatch for {expected_key}")

    z_record = record.get("z_draws")
    weight_record = record.get("weights")
    z_draws = _read_array_record(f"{prefix}.z_draws", z_record, "<f8")
    weights = _read_array_record(f"{prefix}.weights", weight_record, "<f8")
    if z_draws.shape != (n_draws, 6) or weights.shape != (n_draws,):
        raise ValueError(f"Replay draw count or dimensions mismatch for {expected_key}")
    if np.any(weights <= 0.0) or np.any(weights > 10.0 + 1e-12):
        raise ValueError(f"Replay weights must be positive and no greater than 10 within rounding slack for {expected_key}")
    if record.get("z_draws_sha256") != z_record["sha256"] or record.get("weights_sha256") != weight_record["sha256"]:
        raise ValueError(f"Replay draw or weight digest mismatch for {expected_key}")
    computed_weights = defensive_mixture_weights(sheets, z_draws, sig_perp, component_weights.tolist())
    relative_error = np.max(np.abs(computed_weights - weights) / np.maximum(np.abs(weights), np.finfo(float).tiny))
    if not np.isfinite(relative_error) or relative_error > 1e-10:
        raise ValueError(f"Replay weights fail independent density verification for {expected_key}: {relative_error}")
    return {"proposal_sheets":sheets,"sig_perp":sig_perp,
            "component_weights":component_weights.tolist(),"z_draws":z_draws,
            "weights":weights,"relative_weight_error":float(relative_error)}


def _validate_replay_regime(record: dict, regime_id: str, epoch_jd: float,
                            truth_state: np.ndarray, obs_specs_clean: list,
                            noise_seed: int, draw_seed: int, n_draws: int,
                            transitions: list) -> tuple[np.ndarray, dict]:
    prefix = f"regime.{regime_id}"
    if (record.get("regime_id") != regime_id or record.get("epoch_jd_tdb") != float(epoch_jd)
            or record.get("noise_seed") != noise_seed or record.get("draw_seed") != draw_seed
            or record.get("n_draws") != n_draws):
        raise ValueError(f"Replay regime metadata mismatch for {regime_id}")
    truth = _read_array_record(f"{prefix}.truth_state", record.get("truth_state"), "<f8")
    if truth.shape != (6,) or not np.array_equal(truth, np.asarray(truth_state, dtype=np.float64)):
        raise ValueError(f"Replay truth state mismatch for {regime_id}")
    schedule_records = record.get("schedule", {})
    expected_schedule = _schedule_records(obs_specs_clean, prefix)
    for name in ("jd_tdb", "uncertainties", "station", "kind"):
        _read_array_record(f"{prefix}.schedule.{name}", schedule_records.get(name),
                           expected_schedule[name]["dtype"])
    if (record.get("truth_state_sha256") != record["truth_state"]["sha256"]
            or record.get("schedule_sha256") != _record_set_digest(schedule_records)
            or _record_set_digest(schedule_records) != _record_set_digest(expected_schedule)):
        raise ValueError(f"Replay truth state or ordered TDB schedule digest mismatch for {regime_id}")
    noise = _read_array_record(f"{prefix}.noise_innovations", record.get("noise_innovations"), "<f8")
    if noise.shape != (len(obs_specs_clean), 2) or record.get("noise_sha256") != record["noise_innovations"]["sha256"]:
        raise ValueError(f"Replay noise input shape or digest mismatch for {regime_id}")

    expected_keys = [f"{a}_to_{b}" for a, b in transitions]
    if record.get("transition_order") != expected_keys or list(record.get("transitions", {})) != expected_keys:
        raise ValueError(f"Replay transition order mismatch for {regime_id}")
    parsed_transitions = {}
    for index, ((prof_a, prof_b), key) in enumerate(zip(transitions, expected_keys, strict=True)):
        parsed_transitions[key] = _read_replay_transition(
            record["transitions"][key], f"{prefix}.transition.{key}", n_draws,
            index, key, [prof_a, prof_b], draw_seed + 100 * index)
    return noise, parsed_transitions


def _transition_replay_record(regime_id: str, order: int, transition_key: str,
                              profiles: list, draw_seed: int, keyholes: list,
                              z_draws: np.ndarray, weights: np.ndarray,
                              mix_meta: dict) -> dict:
    prefix = f"regime.{regime_id}.transition.{transition_key}"
    sheets = _proposal_sheets_from_keyholes(keyholes, prefix)
    proposal_fields = {}
    for index, sheet in enumerate(sheets):
        for field, value in sheet.items():
            proposal_fields[f"sheet{index}.{field}"] = value
    sig_record = _array_record(f"{prefix}.sig_perp", mix_meta["sig_perp"], "<f8")
    comp_record = _array_record(f"{prefix}.component_weights", mix_meta["comp_weights"], "<f8")
    proposal_fields["sig_perp"] = sig_record
    proposal_fields["component_weights"] = comp_record
    z_record = _array_record(f"{prefix}.z_draws", z_draws, "<f8")
    weights_record = _array_record(f"{prefix}.weights", weights, "<f8")
    return {
        "order":order,"transition_key":transition_key,"profiles":profiles,
        "draw_seed":draw_seed,
        "proposal":{"sig_perp":sig_record,"component_weights":comp_record,"sheets":sheets},
        "proposal_sha256":_record_set_digest(proposal_fields),
        "z_draws":z_record,"weights":weights_record,
        "z_draws_sha256":z_record["sha256"],"weights_sha256":weights_record["sha256"],
    }


def _regime_replay_input(regime_id: str, epoch_jd: float, truth_state: np.ndarray,
                         obs_specs_clean: list, noise_seed: int, draw_seed: int,
                         n_draws: int, noise_innovations: np.ndarray,
                         radar_generation_model: str = "proxy") -> dict:
    prefix = f"regime.{regime_id}"
    truth_record = _array_record(f"{prefix}.truth_state", truth_state, "<f8")
    schedule = _schedule_records(obs_specs_clean, prefix)
    noise_record = _array_record(f"{prefix}.noise_innovations", noise_innovations, "<f8")
    return {
        "regime_id":regime_id,"epoch_jd_tdb":float(epoch_jd),"noise_seed":int(noise_seed),
        "radar_generation_model":radar_generation_model,
        "draw_seed":int(draw_seed),"n_draws":int(n_draws),"truth_state":truth_record,
        "truth_state_sha256":truth_record["sha256"],"schedule":schedule,
        "schedule_sha256":_record_set_digest(schedule),"noise_innovations":noise_record,
        "noise_sha256":noise_record["sha256"],"transition_order":[],"transitions":{},
    }


def _native_observable_residuals(predictions: list, observations: list) -> tuple[np.ndarray, list]:
    residuals = []
    units = []
    for prediction, observation in zip(predictions, observations, strict=True):
        if observation["kind"] == "optical":
            dra = ((observation["val1"] - prediction[0] + math.pi) % (2.0 * math.pi) - math.pi)
            residuals.append([dra * math.cos(observation["val2"]), observation["val2"] - prediction[1]])
            units.append(["rad_tangent_plane", "rad"])
        else:
            residuals.append([observation["val1"] - prediction[0], observation["val2"] - prediction[1]])
            units.append(["km", "km/s"])
    return np.asarray(residuals, dtype=np.float64), units


# ---------------------------------------------------------------------------
# Time scales, MPC observatory parallax, and IAU 2006 Earth orientation
# ---------------------------------------------------------------------------

def parse_iso_utc_to_jd_utc(iso_str: str) -> float:
    dt = datetime.fromisoformat(iso_str.rstrip("Z")).replace(tzinfo=timezone.utc)
    return 2440587.5 + dt.timestamp() / 86400.0


_LEAP_SECOND_TRANSITIONS = (
    (2453736.5, 32.0, 33.0),
    (2454832.5, 33.0, 34.0),
    (2456109.5, 34.0, 35.0),
    (2457204.5, 35.0, 36.0),
    (2457754.5, 36.0, 37.0),
)


def leap_seconds_tai_minus_utc(jd_utc: float) -> float:
    for boundary_jd, _, offset_after in reversed(_LEAP_SECOND_TRANSITIONS):
        if jd_utc >= boundary_jd:
            return offset_after
    return _LEAP_SECOND_TRANSITIONS[0][1]


def _tdb_minus_tt_seconds(tt_jd: float) -> float:
    g = math.radians(357.5277233 + 0.9856002831 * (tt_jd - 2451545.0))
    return 0.001657 * math.sin(g) + 0.000014 * math.sin(2.0 * g)


def _utc_to_tdb_jd_with_offset(jd_utc: float, tai_minus_utc: float) -> float:
    tt_jd = jd_utc + (tai_minus_utc + 32.184) / 86400.0
    return tt_jd + _tdb_minus_tt_seconds(tt_jd) / 86400.0


def utc_to_tdb_jd(jd_utc: float) -> float:
    return _utc_to_tdb_jd_with_offset(jd_utc, leap_seconds_tai_minus_utc(jd_utc))


class UnrepresentableUtcLeapSecondError(ValueError):
    """Raised when a TDB instant falls in a UTC leap-second label gap."""


def tdb_to_utc_jd(jd_tdb: float) -> float:
    """Invert the project UTC-to-TDB approximation for representable UTC labels."""
    jd_tdb = float(jd_tdb)
    if not math.isfinite(jd_tdb):
        raise ValueError("TDB Julian date must be finite")

    for boundary_jd, offset_before, offset_after in _LEAP_SECOND_TRANSITIONS:
        gap_start = _utc_to_tdb_jd_with_offset(boundary_jd, offset_before)
        gap_end = _utc_to_tdb_jd_with_offset(boundary_jd, offset_after)
        if gap_start <= jd_tdb < gap_end:
            raise UnrepresentableUtcLeapSecondError(
                "TDB instant maps to a UTC leap-second label that a single UTC Julian date cannot represent"
            )

    solutions = []
    offsets = {before for _, before, _ in _LEAP_SECOND_TRANSITIONS}
    offsets.add(_LEAP_SECOND_TRANSITIONS[-1][2])
    for tai_minus_utc in sorted(offsets, reverse=True):
        trial_jd_utc = jd_tdb - (tai_minus_utc + 32.184) / 86400.0
        for _ in range(12):
            forward_trial = _utc_to_tdb_jd_with_offset(trial_jd_utc, tai_minus_utc)
            correction_days = math.fsum((jd_tdb, -forward_trial))
            next_jd_utc = trial_jd_utc + correction_days
            if next_jd_utc == trial_jd_utc:
                break
            trial_jd_utc = next_jd_utc
        candidates = (trial_jd_utc, math.nextafter(trial_jd_utc, -math.inf),
                      math.nextafter(trial_jd_utc, math.inf))
        for jd_utc in candidates:
            if leap_seconds_tai_minus_utc(jd_utc) != tai_minus_utc:
                continue
            residual_seconds = math.fsum((utc_to_tdb_jd(jd_utc), -jd_tdb)) * 86400.0
            if abs(residual_seconds) <= math.ulp(jd_tdb) * 86400.0:
                solutions.append((abs(residual_seconds), jd_utc))

    if solutions:
        solutions.sort()
        return solutions[0][1]

    raise ValueError("Could not invert the project UTC-to-TDB approximation within one Julian-date ULP")


@lru_cache(maxsize=2)
def load_obscodes(path: Path = OBSCODES_PATH) -> dict:
    obs = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if len(line) < 30 or line.startswith("<") or line.startswith("Code"):
                continue
            code = line[0:3].strip()
            try:
                lon = float(line[4:13])
                cosphi = float(line[13:21])
                sinphi = float(line[21:30])
                obs[code] = (lon, cosphi, sinphi)
            except ValueError:
                continue
    return obs


def itrs_to_gcrs_matrix(jd_ut1: float, jd_tt: float, offset_days: float = 0.0) -> np.ndarray:
    """IAU 2006/2000A CIO-based ITRS -> GCRS rotation matrix."""
    du = jd_ut1 - 2451545.0
    if offset_days == 0.0:
        # Preserve the historical reception-epoch arithmetic exactly.
        era = 2.0 * math.pi * ((0.7790572732640 + 1.00273781191135448 * du) % 1.0)
        t = (jd_tt - 2451545.0) / 36525.0
    else:
        # Add local receive-relative phase only after reducing the large base epoch.
        era_at_base = 2.0 * math.pi * ((0.7790572732640 + 1.00273781191135448 * du) % 1.0)
        era = (era_at_base + 2.0 * math.pi * 1.00273781191135448 * offset_days) % (2.0 * math.pi)
        t = (jd_tt - 2451545.0) / 36525.0 + offset_days / 36525.0
    om = math.radians(125.04455501 - 1934.1361849 * t)
    ls = math.radians(280.4665 + 36000.7698 * t)
    lm = math.radians(218.3165 + 481267.8813 * t)
    dpsi = -17.20 * math.sin(om) - 1.32 * math.sin(2.0 * ls) - 0.23 * math.sin(2.0 * lm) + 0.21 * math.sin(2.0 * om)
    deps = 9.20 * math.cos(om) + 0.57 * math.cos(2.0 * ls) + 0.10 * math.cos(2.0 * lm) - 0.09 * math.cos(2.0 * om)
    eps0 = math.radians(84381.406 / 3600.0)
    arc2rad = math.pi / (180.0 * 3600.0)
    x_a = -0.016617 + 2004.191898 * t - 0.4297829 * t * t + dpsi * math.sin(eps0)
    y_a = -0.0068192 - 0.02524 * t - 22.4072747 * t * t + deps
    s_a = -0.5 * x_a * y_a * arc2rad
    x_r, y_r, s_r = x_a * arc2rad, y_a * arc2rad, s_a * arc2rad
    ce, se = math.cos(era), math.sin(era)
    w_rot = np.array([[ce, -se, 0.0], [se, ce, 0.0], [0.0, 0.0, 1.0]])
    a = 1.0 / (1.0 + math.sqrt(max(0.0, 1.0 - x_r * x_r - y_r * y_r)))
    bpn = np.array([
        [1.0 - a * x_r * x_r, -a * x_r * y_r, x_r],
        [-a * x_r * y_r, 1.0 - a * y_r * y_r, y_r],
        [-x_r, -y_r, 1.0 - a * (x_r * x_r + y_r * y_r)],
    ]) @ np.array([[math.cos(s_r), math.sin(s_r), 0.0], [-math.sin(s_r), math.cos(s_r), 0.0], [0.0, 0.0, 1.0]])
    return bpn @ w_rot

def station_gcrs_state(lon_deg: float, cosphi: float, sinphi: float, jd_utc: float, jd_tdb: float, offset_days: float = 0.0):
    re_au = RE / AU
    lon = math.radians(lon_deg)
    r_itrs = re_au * np.array([cosphi * math.cos(lon), cosphi * math.sin(lon), sinphi])
    rot = itrs_to_gcrs_matrix(jd_utc, jd_tdb, offset_days)
    r_gcrs = rot @ r_itrs
    omega_earth = 2.0 * math.pi * 1.00273781191135448  # rad/day
    # Sidereal spin axis ~ GCRS Z (arcsec polar tilt contributes <1e-5 of v_site)
    v_gcrs = np.array([-omega_earth * r_gcrs[1], omega_earth * r_gcrs[0], 0.0])
    return r_gcrs, v_gcrs


def _compensated_event_time(anchor_rel_days: float, offset_days: float) -> tuple[float, float]:
    """Split an event epoch into a representable query and its sub-ULP remainder."""
    sample_rel_days = anchor_rel_days + offset_days
    remainder_days = math.fsum((anchor_rel_days, -sample_rel_days, offset_days))
    return sample_rel_days, remainder_days


def _correct_state_position(state_au_au_day: np.ndarray, remainder_days: float) -> np.ndarray:
    """Advance a queried state across only the sub-ULP time remainder."""
    corrected = np.asarray(state_au_au_day, dtype=np.float64).copy()
    corrected[:3] += corrected[3:] * remainder_days
    return corrected


def _state_au_day_to_km_s(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(y, dtype=np.float64)
    return values[:3] * AU, values[3:] * AU / 86400.0


def radar_solution_record(solution: RadarSolution) -> dict:
    """Return JSON-ready endpoint and convergence evidence for one solved row."""
    def endpoint(value: tuple[np.ndarray, np.ndarray]) -> dict:
        return {"position_km": np.asarray(value[0], dtype=float).tolist(),
                "velocity_km_s": np.asarray(value[1], dtype=float).tolist()}

    return {
        "receive_s": solution.receive_s,
        "reflection_s": solution.reflection_s,
        "emission_s": solution.emission_s,
        "range_km": solution.range_km,
        "range_rate_km_s": solution.range_rate_km_s,
        "downlink_residual_s": solution.downlink_residual_s,
        "uplink_residual_s": solution.uplink_residual_s,
        "downlink_iterations": solution.downlink_iterations,
        "uplink_iterations": solution.uplink_iterations,
        "converged": solution.converged,
        "target_at_reflection": endpoint(solution.target_at_reflection),
        "station_at_emission": endpoint(solution.station_at_emission),
        "station_at_reception": endpoint(solution.station_at_reception),
    }


def _solve_observation_radar(ref: Reference, receive_jd: float,
                             target_receive_state: np.ndarray, observation: dict, *,
                             trajectory_epoch_jd: float | None = None,
                             trajectory_initial_state: np.ndarray | None = None) -> RadarSolution:
    """Solve one radar row using event states on the trial-epoch trajectory."""
    station_code = observation.get("stn")
    obscodes = load_obscodes(OBSCODES_PATH)
    if not station_code or station_code not in obscodes:
        raise ValueError(f"Unknown radar station code: {station_code!r}")
    lon_deg, cosphi, sinphi = obscodes[station_code]
    mapped_receive_utc_jd = tdb_to_utc_jd(receive_jd)
    receive_utc_jd = observation.get("jd_utc")
    if receive_utc_jd is None:
        receive_utc_jd = mapped_receive_utc_jd
    utc_tolerance_days = 2.0 * max(math.ulp(mapped_receive_utc_jd), math.ulp(float(receive_utc_jd)))
    if abs(math.fsum((float(receive_utc_jd), -mapped_receive_utc_jd))) > utc_tolerance_days:
        raise ValueError(f"Radar receive UTC label disagrees with the corrected TDB mapping for {station_code}")
    receive_rel = receive_jd - ref.ephem.jd_ref

    def validated_utc_offset(offset_s: float) -> float:
        offset_days = offset_s / 86400.0
        event_tdb_jd = math.fsum((receive_jd, offset_days))
        event_utc_jd = tdb_to_utc_jd(event_tdb_jd)
        utc_offset_s = math.fsum((event_utc_jd, -float(receive_utc_jd))) * 86400.0
        if abs(utc_offset_s - offset_s) > 1.0e-3:
            raise ValueError("Radar trial crosses an unsupported UTC leap-second mapping")
        return event_utc_jd
    if trajectory_epoch_jd is None or trajectory_initial_state is None:
        # Compatibility path for callers that supply a state already integrated
        # to reception. Production predictions pass the original trial state.
        initial_rel = receive_rel
        initial_state = np.asarray(target_receive_state, dtype=np.float64).copy()
    else:
        initial_rel = float(trajectory_epoch_jd) - ref.ephem.jd_ref
        initial_state = np.asarray(trajectory_initial_state, dtype=np.float64).copy()
    trajectories = {}

    def target_state_at(offset_s: float) -> tuple[np.ndarray, np.ndarray]:
        offset_days = offset_s / 86400.0
        sample_rel_days, remainder_days = _compensated_event_time(receive_rel, offset_days)
        if sample_rel_days == initial_rel:
            propagated = initial_state
        else:
            direction = 1 if sample_rel_days > initial_rel else -1
            if direction not in trajectories:
                trajectories[direction] = ref.setup(initial_rel, initial_state.copy())
            sim, extra = trajectories[direction]
            extra.integrate_or_interpolate(sample_rel_days)
            propagated = state(sim.particles[0])
        corrected = _correct_state_position(propagated, remainder_days)
        return _state_au_day_to_km_s(corrected)

    def site_position_at(offset_s: float) -> np.ndarray:
        offset_days = offset_s / 86400.0
        # Validate the actual UTC branch, then retain the smooth receive-relative
        # offset in the frozen station rotation to avoid Julian-date quantization.
        validated_utc_offset(offset_s)
        return station_gcrs_state(
            lon_deg, cosphi, sinphi, float(receive_utc_jd), receive_jd,
            offset_days=offset_days,
        )[0]

    def station_state_at(offset_s: float) -> tuple[np.ndarray, np.ndarray]:
        offset_days = offset_s / 86400.0
        site_position = site_position_at(offset_s)
        derivative_half_step_s = 16.0
        site_plus = site_position_at(offset_s + derivative_half_step_s)
        site_minus = site_position_at(offset_s - derivative_half_step_s)
        site_plus_2 = site_position_at(offset_s + 2.0 * derivative_half_step_s)
        site_minus_2 = site_position_at(offset_s - 2.0 * derivative_half_step_s)
        derivative_au_s = (8.0 * (site_plus - site_minus) - (site_plus_2 - site_minus_2)) / (12.0 * derivative_half_step_s)
        site_velocity_au_day = derivative_au_s * 86400.0
        earth_time, remainder_days = _compensated_event_time(receive_rel, offset_days)
        earth_state = state(ref.ephem.get_particle("Earth", earth_time))
        earth_state = _correct_state_position(earth_state, remainder_days)
        position_km = (earth_state[:3] + site_position) * AU
        velocity_km_s = (earth_state[3:] + site_velocity_au_day) * AU / 86400.0
        return position_km, velocity_km_s

    return solve_two_way_radar(
        0.0, target_state_at, station_state_at, ref.ephem.CLIGHT,
        tolerance_s=1.0e-10, max_iterations=20,
    )


# ---------------------------------------------------------------------------
# ASSIST DE441 models & bidirectional propagation
# ---------------------------------------------------------------------------

def build_model(profile: str, jd_origin: float, strict: bool = False) -> Reference:
    eps = 1e-10 if strict else 1e-9
    a1 = A1_220 if profile in ("mission_plus_a1", "active_mission") else 0.0
    a2 = A2_220 if profile in ("mission_plus_a2", "active_mission") else 0.0
    base = "solar" if profile in ("newtonian", "solar") else ("eih" if profile == "eih11" else "full")
    ref = Reference(
        a1=a1,
        a2=a2,
        epsilon=eps,
        profile=base,
        planets=PLANETS,
        adaptive_mode="global",
        jd_origin=jd_origin,
    )
    if profile == "newtonian":
        ref.forces = ["SUN", "PLANETS"]
    elif profile == "solar":
        ref.forces = ["SUN", "PLANETS", "GR_SIMPLE"]
    elif profile == "eih11":
        ref.forces = ["SUN", "PLANETS", "GR_EIH"]
    elif profile == "eih11_ast16":
        ref.forces = ["SUN", "PLANETS", "ASTEROIDS", "GR_EIH"]
    elif profile in ("gravity_mission", "mission_plus_a1", "mission_plus_a2", "active_mission"):
        apply_gate(ref, pole_of_date=True)
        forces = ["SUN", "PLANETS", "ASTEROIDS", "EARTH_HARMONICS", "GR_EIH"]
        if a1 or a2:
            forces.append("NON_GRAVITATIONAL")
        ref.forces = forces
    else:
        raise ValueError(f"Unknown force profile {profile}")
    return ref


def integrate_bidir(ref: Reference, epoch_jd: float, y0: np.ndarray, target_jds: np.ndarray) -> np.ndarray:
    t0 = epoch_jd - ref.ephem.jd_ref
    target_jds = np.asarray(target_jds, dtype=float)
    out = np.empty((len(target_jds), 6), dtype=float)
    b_idx = np.where(target_jds < epoch_jd)[0]
    f_idx = np.where(target_jds >= epoch_jd)[0]
    if len(b_idx):
        order = b_idx[np.argsort(target_jds[b_idx])[::-1]]
        sim, extra = ref.setup(t0, y0)
        for i in order:
            extra.integrate_or_interpolate(float(target_jds[i] - ref.ephem.jd_ref))
            out[i] = state(sim.particles[0])
    if len(f_idx):
        order = f_idx[np.argsort(target_jds[f_idx])]
        sim, extra = ref.setup(t0, y0)
        for i in order:
            t = float(target_jds[i] - ref.ephem.jd_ref)
            if t != t0:
                extra.integrate_or_interpolate(t)
            out[i] = state(sim.particles[0])
    return out


def helio_a_from_bary(y_bary: np.ndarray, sun_state: np.ndarray, mu_sun: float) -> float:
    rel = y_bary - sun_state
    r = float(np.linalg.norm(rel[:3]))
    v2 = float(np.dot(rel[3:], rel[3:]))
    inv_a = 2.0 / r - v2 / mu_sun
    return 1.0 / inv_a


def grad_helio_a(y_bary: np.ndarray, sun_state: np.ndarray, mu_sun: float) -> np.ndarray:
    rel = y_bary - sun_state
    r = float(np.linalg.norm(rel[:3]))
    v2 = float(np.dot(rel[3:], rel[3:]))
    a = 1.0 / (2.0 / r - v2 / mu_sun)
    da_dr = 2.0 * (a * a) / (r * r * r) * rel[:3]
    da_dv = 2.0 * (a * a) / mu_sun * rel[3:]
    return np.concatenate([da_dr, da_dv])


# ---------------------------------------------------------------------------
# Topocentric light-time corrected optical + delay-Doppler radar observables
# ---------------------------------------------------------------------------

def predict_observations(
    ref: Reference,
    epoch_jd: float,
    y0: np.ndarray,
    obs_specs: list,
    radar_model: str = "proxy",
    radar_solutions: dict | None = None,
) -> list:
    """Predict optical and radar observations with explicit radar-model selection.

    ``radar_model`` is ``proxy`` for the historical receive-state approximation
    or ``two-way`` for a solved moving-endpoint geometric radar observable.
    Optional ``radar_solutions`` receives ``RadarSolution`` objects keyed by
    observation index for independent endpoint and convergence checks.
    """
    if radar_model not in ("proxy", "two-way"):
        raise ValueError(f"Unknown radar model: {radar_model}")
    c_au_d = ref.ephem.CLIGHT * 86400.0 / AU
    jds = [o["jd_tdb"] for o in obs_specs]
    sts = integrate_bidir(ref, epoch_jd, y0, jds)
    preds = []
    for index, (st, o) in enumerate(zip(sts, obs_specs, strict=True)):
        ea = state(ref.ephem.get_particle("Earth", o["jd_tdb"] - ref.ephem.jd_ref))
        r_obs = ea[:3] + np.asarray(o["r_site"], dtype=float)
        v_obs = ea[3:] + np.asarray(o["v_site"], dtype=float)
        r0, v0 = st[:3], st[3:]
        if o["kind"] == "radar" and radar_model == "two-way":
            solution = _solve_observation_radar(
                ref, o["jd_tdb"], st, o,
                trajectory_epoch_jd=epoch_jd,
                trajectory_initial_state=y0,
            )
            if radar_solutions is not None:
                radar_solutions[index] = solution
            preds.append((solution.range_km, solution.range_rate_km_s))
            continue
        tau = float(np.linalg.norm(r0 - r_obs)) / c_au_d
        for _ in range(3):
            tau = float(np.linalg.norm(r0 - tau * v0 - r_obs)) / c_au_d
        rho_vec = r0 - tau * v0 - r_obs
        rho = float(np.linalg.norm(rho_vec))
        if o["kind"] == "optical":
            ra = math.atan2(rho_vec[1], rho_vec[0]) % (2.0 * math.pi)
            dec = math.asin(max(-1.0, min(1.0, rho_vec[2] / rho)))
            preds.append((ra, dec))
        else:
            # Preserve the historical one-way receive-state proxy exactly.
            v_rel = v0 - v_obs
            rr_kms = float(np.dot(rho_vec, v_rel) / rho) * AU / 86400.0
            preds.append((rho * AU, rr_kms))
    return preds


def compute_residuals(pred: list, obs_specs: list) -> np.ndarray:
    res = []
    for p, o in zip(pred, obs_specs):
        if o["kind"] == "optical":
            dra = ((o["val1"] - p[0] + math.pi) % (2.0 * math.pi) - math.pi) * math.cos(o["val2"])
            ddec = o["val2"] - p[1]
            res.append(dra / o["sig1"])
            res.append(ddec / o["sig2"])
        else:
            res.append((o["val1"] - p[0]) / o["sig1"])
            res.append((o["val2"] - p[1]) / o["sig2"])
    return np.asarray(res, dtype=float)


def compute_jacobian(ref: Reference, epoch_jd: float, y: np.ndarray, obs_specs: list,
                     radar_model: str = "proxy") -> np.ndarray:
    h = np.array([1e-8, 1e-8, 1e-8, 1e-10, 1e-10, 1e-10], dtype=float)
    n_res = 2 * len(obs_specs)
    jac = np.empty((n_res, 6), dtype=float)
    for j in range(6):
        yp = y.copy()
        ym = y.copy()
        yp[j] += h[j]
        ym[j] -= h[j]
        pp = predict_observations(ref, epoch_jd, yp, obs_specs, radar_model=radar_model)
        pm = predict_observations(ref, epoch_jd, ym, obs_specs, radar_model=radar_model)
        col = []
        for ap, am, o in zip(pp, pm, obs_specs):
            if o["kind"] == "optical":
                # Residual is (obs - pred) / sig, so d(res)/dy = -(pred+ - pred-) / (2 h sig)
                dra = ((ap[0] - am[0] + math.pi) % (2.0 * math.pi) - math.pi) * math.cos(o["val2"])
                ddec = ap[1] - am[1]
                col.append(-dra / o["sig1"])
                col.append(-ddec / o["sig2"])
            else:
                col.append(-(ap[0] - am[0]) / o["sig1"])
                col.append(-(ap[1] - am[1]) / o["sig2"])
        jac[:, j] = np.asarray(col, dtype=float) / (2.0 * h[j])
    return jac


def align_factor_along_a0(cov: np.ndarray, grad_a: np.ndarray, ref_factor: np.ndarray = None) -> np.ndarray:
    """Factorize cov = L @ L.T via correlation Cholesky with column 0 aligned to Cov * grad_a."""
    scales = np.sqrt(np.diag(cov))
    corr = cov / np.outer(scales, scales)
    corr = 0.5 * (corr + corr.T)
    chol = scales[:, None] * np.linalg.cholesky(corr)
    w0 = chol.T @ grad_a
    w0 = w0 / np.linalg.norm(w0)
    if ref_factor is None:
        basis = [w0]
        for k in range(6):
            e = np.zeros(6)
            e[k] = 1.0
            v = e.copy()
            for b in basis:
                v -= np.dot(v, b) * b
            if np.linalg.norm(v) > 1e-6:
                basis.append(v / np.linalg.norm(v))
                if len(basis) == 6:
                    break
        q_mat = np.column_stack(basis)
    else:
        chol_inv_cols = np.linalg.solve(chol, ref_factor[:, 1:])
        basis = [w0]
        for k in range(5):
            v = chol_inv_cols[:, k].copy()
            for b in basis:
                v -= np.dot(v, b) * b
            nrm = np.linalg.norm(v)
            if nrm < 1e-8:
                raise RuntimeError("Degenerate Gram-Schmidt alignment in factor construction")
            basis.append(v / nrm)
        q_mat = np.column_stack(basis)
    factor = chol @ q_mat
    np.testing.assert_allclose((factor @ factor.T) / np.outer(scales, scales), corr, rtol=1e-8, atol=1e-12)
    return factor


def _as_fixed_step_if_short(ref: Reference, obs_specs: list) -> Reference:
    """For short arcs (<= 30 d), use deterministic fixed-step IAS15 (epsilon=0, dt=0.025 d)
    to eliminate adaptive step-switching noise across tiny model perturbations."""
    jds = [o["jd_tdb"] for o in obs_specs]
    if max(jds) - min(jds) <= 30.0 and not getattr(ref, "_fixed_od", False):
        orig_setup = ref.setup

        def fixed_setup(t, y):
            sim, extra = orig_setup(t, y)
            sim.ri_ias15.epsilon = 0.0
            sim.dt = 0.025
            return sim, extra

        ref.setup = fixed_setup
        ref._fixed_od = True
    return ref


def _fit_stationarity_diagnostics(ref: Reference, epoch_jd: float, y: np.ndarray,
                                  obs_specs: list, residual: np.ndarray,
                                  jacobian: np.ndarray, factor: np.ndarray,
                                  radar_model: str, short_arc: bool) -> dict:
    """Measure final residual-space stationarity at Cartesian and covariance scales."""
    finite_inputs = (np.isfinite(y).all() and np.isfinite(residual).all()
                     and np.isfinite(jacobian).all() and np.isfinite(factor).all())
    if not finite_inputs:
        return {"finite": False, "rank": 0, "cartesian_projection": None,
                "scaled_gradient_norm": None, "singular_values": [], "probes": [],
                "passed": False}

    column_norms = np.linalg.norm(jacobian, axis=0)
    if not np.isfinite(column_norms).all() or np.any(column_norms <= 0.0):
        return {"finite": False, "rank": 0, "cartesian_projection": None,
                "scaled_gradient_norm": None, "singular_values": [], "probes": [],
                "passed": False}
    scaled = jacobian / column_norms
    u_cart, s_cart, _ = np.linalg.svd(scaled, full_matrices=False)
    rank_cutoff = s_cart[0] * max(scaled.shape) * np.finfo(float).eps
    cart_rank = int(np.count_nonzero(s_cart > rank_cutoff))
    cart_projection = float(np.linalg.norm(u_cart[:, :cart_rank].T @ residual))
    scaled_gradient = float(np.linalg.norm(scaled.T @ residual))

    probes = []
    probe_jacobians = []
    probe_pass = True
    for h_q in (0.02, 0.01):
        columns = []
        finite_probe = True
        for direction in factor.T:
            trial_residuals = []
            for sign in (-1.0, 1.0):
                trial_y = y + sign * h_q * direction
                prediction = predict_observations(ref, epoch_jd, trial_y, obs_specs,
                                                  radar_model=radar_model)
                trial_residual = compute_residuals(prediction, obs_specs)
                trial_residuals.append(trial_residual)
            if not all(np.isfinite(value).all() for value in trial_residuals):
                finite_probe = False
                break
            columns.append((trial_residuals[1] - trial_residuals[0]) / (2.0 * h_q))
        if not finite_probe:
            probes.append({"h_q": h_q, "finite": False, "rank": 0,
                           "singular_values": [], "undamped_step_norm": None,
                           "projected_residual_norm": None})
            probe_pass = False
            continue

        jac_q = np.asarray(columns, dtype=float).T
        probe_jacobians.append(jac_q.tolist())
        u_q, s_q, _ = np.linalg.svd(jac_q, full_matrices=False)
        cutoff_q = s_q[0] * max(jac_q.shape) * np.finfo(float).eps
        rank_q = int(np.count_nonzero(s_q > cutoff_q))
        update, _, least_squares_rank, _ = np.linalg.lstsq(jac_q, -residual, rcond=None)
        step_norm = float(np.linalg.norm(update))
        projected_norm = float(np.linalg.norm(jac_q @ update))
        probe_pass &= (rank_q == 6 and least_squares_rank == 6
                       and projected_norm <= 1e-4
                       and (not short_arc or step_norm <= 1e-7))
        probes.append({"h_q": h_q, "finite": True, "rank": rank_q,
                       "singular_values": s_q.tolist(),
                       "undamped_step_norm": step_norm,
                       "projected_residual_norm": projected_norm})

    finite = (np.isfinite(cart_projection) and np.isfinite(scaled_gradient)
              and all(item["finite"] for item in probes))
    passed = bool(finite and cart_rank == 6 and cart_projection <= 1e-4 and probe_pass)
    return {"finite": bool(finite), "rank": cart_rank,
            "cartesian_projection": cart_projection,
            "scaled_gradient_norm": scaled_gradient,
            "singular_values": s_cart.tolist(), "cartesian_jacobian": jacobian.tolist(),
            "normalized_residual": residual.tolist(), "probe_jacobians": probe_jacobians,
            "probes": probes,
            "passed": passed}


def _guarded_objective_accept(start_chi2: float, trial_chi2: float,
                              start_state: np.ndarray, trial_state: np.ndarray) -> tuple[bool, str | None]:
    """Accept only a moved state with a finite, strict decrease in actual chi-square."""
    if not math.isfinite(trial_chi2):
        return False, "nonfinite_objective"
    if np.array_equal(start_state, trial_state):
        return False, "unchanged_state"
    if not trial_chi2 < start_chi2:
        return False, "no_strict_objective_decrease"
    return True, None


def fit_wls(
    ref: Reference,
    epoch_jd: float,
    y_init: np.ndarray,
    obs_specs: list,
    sun_state: np.ndarray,
    mu_sun: float,
    ref_factor: np.ndarray = None,
    max_iter: int = 8,
    base_fit: dict = None,
    base_ref: Reference = None,
    radar_model: str = "proxy",
    optimizer_mode: str = "legacy",
) -> dict:
    """Weighted nonlinear least squares via SVD Gauss-Newton + whitened principal-axis polish."""
    if optimizer_mode not in ("legacy", "guarded"):
        raise ValueError("optimizer_mode must be 'legacy' or 'guarded'")
    ref_od = _as_fixed_step_if_short(ref, obs_specs)

    # Check if we can warm-start from base_fit and take a whitened differential step first (short arcs only)
    jds = [o["jd_tdb"] for o in obs_specs]
    is_short = (max(jds) - min(jds)) <= 30.0
    if (optimizer_mode == "legacy" and is_short
            and base_fit is not None and base_ref is not None):
        base_od = _as_fixed_step_if_short(base_ref, obs_specs)
        y_start = base_fit["y_hat"].copy()
        L_pol = base_fit["factor"]
        pred_a = predict_observations(base_od, epoch_jd, y_start, obs_specs, radar_model=radar_model)
        pred_b = predict_observations(ref_od, epoch_jd, y_start, obs_specs, radar_model=radar_model)
        # Model difference d_mod = (pred_a - pred_b) / sigma avoids obs subtraction cancellation
        d_mod = []
        for pa, pb, o in zip(pred_a, pred_b, obs_specs):
            if o["kind"] == "optical":
                dra = ((pa[0] - pb[0] + math.pi) % (2.0 * math.pi) - math.pi) * math.cos(o["val2"])
                d_mod.extend([dra / o["sig1"], (pa[1] - pb[1]) / o["sig2"]])
            else:
                d_mod.extend([(pa[0] - pb[0]) / o["sig1"], (pa[1] - pb[1]) / o["sig2"]])
        d_mod = np.asarray(d_mod, dtype=float)
        # Whitened Jacobian around y_start under ref_od
        h_q = 0.02
        jac_q = np.empty((len(d_mod), 6), dtype=float)
        for k in range(6):
            qp = np.zeros(6); qp[k] = h_q
            qm = np.zeros(6); qm[k] = -h_q
            pp = predict_observations(ref_od, epoch_jd, y_start + L_pol @ qp, obs_specs, radar_model=radar_model)
            pm = predict_observations(ref_od, epoch_jd, y_start + L_pol @ qm, obs_specs, radar_model=radar_model)
            col = []
            for ap, am, o in zip(pp, pm, obs_specs):
                if o["kind"] == "optical":
                    dra = ((ap[0] - am[0] + math.pi) % (2.0 * math.pi) - math.pi) * math.cos(o["val2"])
                    col.extend([-dra / o["sig1"], -(ap[1] - am[1]) / o["sig2"]])
                else:
                    col.extend([-(ap[0] - am[0]) / o["sig1"], -(ap[1] - am[1]) / o["sig2"]])
            jac_q[:, k] = np.asarray(col, dtype=float) / (2.0 * h_q)
        u_q, s_q, vt_q = np.linalg.svd(jac_q, full_matrices=False)
        dq0 = -(vt_q.T @ ((u_q.T @ d_mod) / s_q))
        y = y_start + L_pol @ dq0
        if float(np.linalg.norm(dq0)) < 1e-3:
            # Linearized step is exact to < 1e-6 sigma; compute final covariance & diagnostics directly
            r0 = compute_residuals(predict_observations(ref_od, epoch_jd, y, obs_specs, radar_model=radar_model), obs_specs)
            chi2 = float(np.dot(r0, r0))
            cov_q = vt_q.T @ np.diag(1.0 / (s_q * s_q)) @ vt_q
            cov = L_pol @ cov_q @ L_pol.T
            cov = 0.5 * (cov + cov.T)
            jac_cart = compute_jacobian(ref_od, epoch_jd, y, obs_specs, radar_model=radar_model)
            col_scales = np.maximum(np.linalg.norm(jac_cart, axis=0), 1e-12)
            _, s_vals, _ = np.linalg.svd(jac_cart / col_scales, full_matrices=False)
            eigs = np.linalg.eigvalsh(cov)
            ga = grad_helio_a(y, sun_state, mu_sun)
            factor = align_factor_along_a0(cov, ga, ref_factor=ref_factor)
            sig_a_m = float(math.sqrt(max(0.0, float(ga @ cov @ ga))) * AU * 1000.0)
            dof = max(1, len(r0) - 6)
            opt_res, rad_km_res, rad_kms_res = [], [], []
            idx = 0
            for o in obs_specs:
                if o["kind"] == "optical":
                    opt_res.extend([r0[idx] * math.degrees(o["sig1"]) * 3600.0, r0[idx + 1] * math.degrees(o["sig2"]) * 3600.0])
                else:
                    rad_km_res.append(r0[idx] * o["sig1"])
                    rad_kms_res.append(r0[idx + 1] * o["sig2"])
                idx += 2
            return {
                "y_hat": y,
                "cov": cov,
                "factor": factor,
                "a_hat_au": float(helio_a_from_bary(y, sun_state, mu_sun)),
                "sigma_a_m": sig_a_m,
                "chi2": chi2,
                "dof": int(dof),
                "chi2_red": float(chi2 / dof),
                "rms_optical_arcsec": float(np.sqrt(np.mean(np.square(opt_res)))) if opt_res else None,
                "rms_radar_km": float(np.sqrt(np.mean(np.square(rad_km_res)))) if rad_km_res else None,
                "rms_radar_kms": float(np.sqrt(np.mean(np.square(rad_kms_res)))) if rad_kms_res else None,
                "cond_fisher_scaled": float((s_vals[0] / s_vals[-1]) ** 2),
                "cond_cov_raw": float(eigs[-1] / eigs[0]),
                "min_eig_cov": float(eigs[0]),
                "max_asym_cov": float(np.max(np.abs(cov - cov.T))),
                "iterations": 1,
                "accepted_steps": 1,
                "rejected_iterations": 0,
                "accepted_step_scales": [1.0],
                "termination_reason": "short_arc_linearized_step",
                "converged": True,
                "final_gradient_norm": float(np.linalg.norm(jac_cart.T @ r0)),
            }
        y_init = y

    y = np.asarray(y_init, dtype=float).copy()
    lam = 0.0
    r0 = compute_residuals(predict_observations(ref_od, epoch_jd, y, obs_specs, radar_model=radar_model), obs_specs)
    chi2 = float(np.dot(r0, r0))

    iters = 0
    accepted_step_scales = []
    rejected_iterations = 0
    termination_reason = "iteration_cap"
    objective_trace = []
    if optimizer_mode == "guarded":
        objective_trace.append({"phase": "initial", "chi2": chi2, "state": y.tolist()})
    for it in range(max_iter):
        iters = it + 1
        jac = compute_jacobian(ref_od, epoch_jd, y, obs_specs, radar_model=radar_model)
        col_scales = np.maximum(np.linalg.norm(jac, axis=0), 1e-12)
        jac_sc = jac / col_scales
        u_mat, s_vals, vt_mat = np.linalg.svd(jac_sc, full_matrices=False)
        s_eff = (s_vals / (s_vals * s_vals + lam)) if lam > 0.0 else (1.0 / s_vals)
        dy = -(vt_mat.T @ ((u_mat.T @ r0) * s_eff)) / col_scales

        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.1):
            y_try = y + alpha * dy
            trial_finite = np.isfinite(y_try).all()
            if trial_finite:
                r_try = compute_residuals(predict_observations(ref_od, epoch_jd, y_try, obs_specs,
                                                               radar_model=radar_model), obs_specs)
                chi2_try = float(np.dot(r_try, r_try))
            else:
                r_try = None
                chi2_try = math.nan
            improves_objective = (chi2_try <= chi2 + 1e-10 if optimizer_mode == "legacy"
                                  else chi2_try < chi2)
            guarded_accept, guarded_reason = _guarded_objective_accept(chi2, chi2_try, y, y_try)
            if ((optimizer_mode == "legacy" and improves_objective)
                    or (optimizer_mode == "guarded" and guarded_accept)):
                if optimizer_mode == "guarded":
                    objective_trace.append({"phase": "cartesian", "iteration": int(it + 1),
                                            "alpha": float(alpha), "start_chi2": chi2,
                                            "trial_chi2": chi2_try, "start_state": y.tolist(),
                                            "trial_state": y_try.tolist(), "accepted": True})
                y, r0, chi2 = y_try, r_try, chi2_try
                lam = max(0.0, lam * 0.3)
                accepted = True
                break
            elif optimizer_mode == "guarded":
                objective_trace.append({"phase": "cartesian", "iteration": int(it + 1),
                                        "alpha": float(alpha), "start_chi2": chi2,
                                        "trial_chi2": chi2_try if np.isfinite(chi2_try) else None,
                                        "start_state": y.tolist(),
                                        "trial_state": y_try.tolist() if trial_finite else None,
                                        "accepted": False,
                                        "reason": ("nonfinite_state" if not trial_finite else guarded_reason)})
        if not accepted:
            rejected_iterations += 1
            lam = 1e-4 if lam == 0.0 else lam * 10.0
            continue
        accepted_step_scales.append(float(alpha))
        if (optimizer_mode == "legacy"
                and float(np.linalg.norm(jac @ (alpha * dy))) < 1e-4 and it >= 1):
            termination_reason = "step_tolerance"
            break

    # Whitened principal-axis polish (short arcs only; on long arcs Cartesian FD is well-conditioned)
    jac = compute_jacobian(ref_od, epoch_jd, y, obs_specs, radar_model=radar_model)
    col_scales = np.maximum(np.linalg.norm(jac, axis=0), 1e-12)
    _, s_vals, vt_mat = np.linalg.svd(jac / col_scales, full_matrices=False)
    cov = (vt_mat.T @ np.diag(1.0 / (s_vals * s_vals)) @ vt_mat) / np.outer(col_scales, col_scales)
    cov = 0.5 * (cov + cov.T)
    if is_short and optimizer_mode == "guarded":
        L_pol = align_factor_along_a0(cov, grad_helio_a(y, sun_state, mu_sun), ref_factor=ref_factor)
        h_q = 0.02
        for polish_index in range(12):
            r0 = compute_residuals(predict_observations(ref_od, epoch_jd, y, obs_specs,
                                                       radar_model=radar_model), obs_specs)
            jac_q = np.empty((len(r0), 6), dtype=float)
            for k in range(6):
                qp = np.zeros(6); qp[k] = h_q
                qm = np.zeros(6); qm[k] = -h_q
                pp = predict_observations(ref_od, epoch_jd, y + L_pol @ qp, obs_specs,
                                          radar_model=radar_model)
                pm = predict_observations(ref_od, epoch_jd, y + L_pol @ qm, obs_specs,
                                          radar_model=radar_model)
                col = []
                for ap, am, o in zip(pp, pm, obs_specs):
                    if o["kind"] == "optical":
                        dra = ((ap[0] - am[0] + math.pi) % (2.0 * math.pi) - math.pi) * math.cos(o["val2"])
                        col.extend([-dra / o["sig1"], -(ap[1] - am[1]) / o["sig2"]])
                    else:
                        col.extend([-(ap[0] - am[0]) / o["sig1"], -(ap[1] - am[1]) / o["sig2"]])
                jac_q[:, k] = np.asarray(col, dtype=float) / (2.0 * h_q)
            update, _, probe_rank, _ = np.linalg.lstsq(jac_q, -r0, rcond=None)
            if probe_rank != 6 or not np.isfinite(update).all():
                break
            if float(np.linalg.norm(update)) <= 1e-7:
                break

            chi2_start = float(np.dot(r0, r0))
            accepted = False
            for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
                y_try = y + alpha * (L_pol @ update)
                trial_finite = np.isfinite(y_try).all()
                if trial_finite:
                    trial_prediction = predict_observations(ref_od, epoch_jd, y_try, obs_specs,
                                                            radar_model=radar_model)
                    trial_residual = compute_residuals(trial_prediction, obs_specs)
                    chi2_try = float(np.dot(trial_residual, trial_residual))
                else:
                    chi2_try = math.nan
                guarded_accept, guarded_reason = _guarded_objective_accept(
                    chi2_start, chi2_try, y, y_try)
                if guarded_accept:
                    objective_trace.append({"phase": "covariance_polish", "iteration": int(polish_index + 1),
                                            "alpha": float(alpha), "start_chi2": chi2_start,
                                            "trial_chi2": chi2_try, "start_state": y.tolist(),
                                            "trial_state": y_try.tolist(), "accepted": True})
                    y = y_try
                    accepted_step_scales.append(float(alpha))
                    accepted = True
                    break
                objective_trace.append({"phase": "covariance_polish", "iteration": int(polish_index + 1),
                                        "alpha": float(alpha), "start_chi2": chi2_start,
                                        "trial_chi2": chi2_try if np.isfinite(chi2_try) else None,
                                        "start_state": y.tolist(),
                                        "trial_state": y_try.tolist() if trial_finite else None,
                                        "accepted": False,
                                        "reason": ("nonfinite_state" if not trial_finite else guarded_reason)})
            if not accepted:
                break
            r0 = compute_residuals(predict_observations(ref_od, epoch_jd, y, obs_specs,
                                                       radar_model=radar_model), obs_specs)
            if float(np.dot(r0, r0)) >= chi2_start:
                break
            L_pol = align_factor_along_a0(cov, grad_helio_a(y, sun_state, mu_sun), ref_factor=ref_factor)
    elif is_short:
        L_pol = align_factor_along_a0(cov, grad_helio_a(y, sun_state, mu_sun), ref_factor=ref_factor)
        h_q = 0.02
        for _ in range(3):
            r0 = compute_residuals(predict_observations(ref_od, epoch_jd, y, obs_specs, radar_model=radar_model), obs_specs)
            jac_q = np.empty((len(r0), 6), dtype=float)
            for k in range(6):
                qp = np.zeros(6); qp[k] = h_q
                qm = np.zeros(6); qm[k] = -h_q
                pp = predict_observations(ref_od, epoch_jd, y + L_pol @ qp, obs_specs, radar_model=radar_model)
                pm = predict_observations(ref_od, epoch_jd, y + L_pol @ qm, obs_specs, radar_model=radar_model)
                col = []
                for ap, am, o in zip(pp, pm, obs_specs):
                    if o["kind"] == "optical":
                        dra = ((ap[0] - am[0] + math.pi) % (2.0 * math.pi) - math.pi) * math.cos(o["val2"])
                        col.extend([-dra / o["sig1"], -(ap[1] - am[1]) / o["sig2"]])
                    else:
                        col.extend([-(ap[0] - am[0]) / o["sig1"], -(ap[1] - am[1]) / o["sig2"]])
                jac_q[:, k] = np.asarray(col, dtype=float) / (2.0 * h_q)
            u_q, s_q, vt_q = np.linalg.svd(jac_q, full_matrices=False)
            dq = -(vt_q.T @ ((u_q.T @ r0) / s_q))
            y = y + L_pol @ dq
            if float(np.linalg.norm(dq)) < 1e-7:
                break
        if optimizer_mode == "legacy":
            cov_q = vt_q.T @ np.diag(1.0 / (s_q * s_q)) @ vt_q
            cov = L_pol @ cov_q @ L_pol.T
            cov = 0.5 * (cov + cov.T)

    r0 = compute_residuals(predict_observations(ref_od, epoch_jd, y, obs_specs, radar_model=radar_model), obs_specs)
    chi2 = float(np.dot(r0, r0))

    jac_cart = compute_jacobian(ref_od, epoch_jd, y, obs_specs, radar_model=radar_model)
    col_scales = np.maximum(np.linalg.norm(jac_cart, axis=0), 1e-12)
    u_cart, s_vals, vt_cart = np.linalg.svd(jac_cart / col_scales, full_matrices=False)
    if optimizer_mode == "guarded":
        cov = (vt_cart.T @ np.diag(1.0 / (s_vals * s_vals)) @ vt_cart) / np.outer(col_scales, col_scales)
        cov = 0.5 * (cov + cov.T)

    eigs = np.linalg.eigvalsh(cov)
    if not np.all(eigs > 0.0) or not np.isfinite(cov).all():
        raise ArithmeticError(f"Non-positive-definite covariance matrix: min eig={eigs.min()}")
    cond_scaled = float((s_vals[0] / s_vals[-1]) ** 2)
    cond_raw = float(eigs[-1] / eigs[0])

    ga = grad_helio_a(y, sun_state, mu_sun)
    factor = align_factor_along_a0(cov, ga, ref_factor=ref_factor)
    sig_a_m = float(math.sqrt(max(0.0, float(ga @ cov @ ga))) * AU * 1000.0)

    stationarity = None
    if optimizer_mode == "guarded":
        stationarity = _fit_stationarity_diagnostics(ref_od, epoch_jd, y, obs_specs,
                                                     r0, jac_cart, factor, radar_model, is_short)
        if stationarity["passed"]:
            termination_reason = "stationary"
        else:
            termination_reason = "stationarity_unresolved"

    dof = max(1, len(r0) - 6)
    opt_res, rad_km_res, rad_kms_res = [], [], []
    idx = 0
    for o in obs_specs:
        if o["kind"] == "optical":
            opt_res.append(r0[idx] * math.degrees(o["sig1"]) * 3600.0)
            opt_res.append(r0[idx + 1] * math.degrees(o["sig2"]) * 3600.0)
        else:
            rad_km_res.append(r0[idx] * o["sig1"])
            rad_kms_res.append(r0[idx + 1] * o["sig2"])
        idx += 2

    result = {
        "y_hat": y,
        "cov": cov,
        "factor": factor,
        "a_hat_au": float(helio_a_from_bary(y, sun_state, mu_sun)),
        "sigma_a_m": sig_a_m,
        "chi2": chi2,
        "dof": int(dof),
        "chi2_red": float(chi2 / dof),
        "rms_optical_arcsec": float(np.sqrt(np.mean(np.square(opt_res)))) if opt_res else None,
        "rms_radar_km": float(np.sqrt(np.mean(np.square(rad_km_res)))) if rad_km_res else None,
        "rms_radar_kms": float(np.sqrt(np.mean(np.square(rad_kms_res)))) if rad_kms_res else None,
        "cond_fisher_scaled": cond_scaled,
        "cond_cov_raw": cond_raw,
        "min_eig_cov": float(eigs[0]),
        "max_asym_cov": float(np.max(np.abs(cov - cov.T))),
        "iterations": iters,
        "accepted_steps": len(accepted_step_scales),
        "rejected_iterations": int(rejected_iterations),
        "accepted_step_scales": accepted_step_scales,
        "termination_reason": termination_reason,
        "converged": termination_reason != "iteration_cap",
        "final_gradient_norm": float(np.linalg.norm(jac_cart.T @ r0)),
    }
    if optimizer_mode == "guarded":
        result["stationarity"] = stationarity
        result["objective_trace"] = objective_trace
        result["optimizer_mode"] = "guarded"
        result["iteration_budget"] = int(max_iter)
        result["iteration_budget_exhausted"] = bool(iters >= max_iter)
        result["converged"] = bool(stationarity["passed"])
    return result


# ---------------------------------------------------------------------------
# Keyhole bracketing, b-plane tangent hyperplane, and N=256 paired turnover
# ---------------------------------------------------------------------------

def _worker_bplane_points(args):
    profile, epoch_jd, y_list, t_aim, jd_origin = args
    key = (profile, float(jd_origin))
    if key not in _WORKER_CACHE:
        _WORKER_CACHE[key] = build_model(profile, jd_origin=jd_origin, strict=False)
    ref = _WORKER_CACHE[key]
    ea = state(ref.ephem.get_particle("Earth", t_aim - ref.ephem.jd_ref))
    out = []
    for y in y_list:
        st = integrate_bidir(ref, epoch_jd, np.asarray(y, dtype=float), [t_aim])[0]
        rel = st - ea
        r, v = rel[:3], rel[3:]
        out.append(((r - v * ((r @ v) / (v @ v))) * AU).tolist())
    return out


def bracket_keyhole_z0(
    ref: Reference,
    profile_name: str,
    epoch_jd: float,
    y_hat: np.ndarray,
    factor: np.ndarray,
    sun_state: np.ndarray,
    mu_sun: float,
    window: tuple,
    t_aim: float,
    z0_guess: float,
    pool: ProcessPoolExecutor = None,
    workers: int = 1,
    compute_sheet: bool = True,
) -> dict:
    """Locate and bracket [l, r] keyhole interval along z0 (with z_perp = 0)."""
    cache = {}
    l0 = factor[:, 0]

    def eval_s(s: float):
        s = float(s)
        if s not in cache:
            cache[s] = classify_state(ref, epoch_jd, y_hat + s * l0, *window, scan_days=0.5)
        return cache[s]

    center = None
    if eval_s(z0_guess)["hit"]:
        center = float(z0_guess)
    else:
        ea = state(ref.ephem.get_particle("Earth", t_aim - ref.ephem.jd_ref))
        sc = float(z0_guess)

        def bvec(s_val):
            st = integrate_bidir(ref, epoch_jd, y_hat + s_val * l0, [t_aim])[0]
            rel = st - ea
            r, v = rel[:3], rel[3:]
            return (r - v * ((r @ v) / (v @ v))) * AU

        sig_a_m = float(np.linalg.norm(grad_helio_a(y_hat, sun_state, mu_sun) @ l0) * AU * 1000.0)
        h_base = max(1e-6, min(0.05, 200.0 / max(sig_a_m, 1.0)))
        max_step = max(0.05, min(2.0, 50000.0 / max(sig_a_m, 1.0)))
        for h in (h_base * 4.0, h_base, h_base * 0.25, h_base * 0.05):
            bp = bvec(sc + h)
            b0 = bvec(sc)
            bm = bvec(sc - h)
            deriv = (bp - bm) / (2.0 * h)
            denom = float(deriv @ deriv)
            if denom > 1e-12:
                step = float((b0 @ deriv) / denom)
                sc -= max(-max_step, min(max_step, step))

        for micro_m in (0.0, 2.0, -2.0, 5.0, -5.0, 15.0, -15.0, 50.0, -50.0):
            cand = sc + micro_m / max(sig_a_m, 1.0)
            if eval_s(cand)["hit"]:
                center = float(cand)
                break

        if center is None:
            def dist_km(x):
                r = eval_s(x)
                return float(r["score_km"]) if r["score_km"] is not None else 1e9

            span = max(0.005, min(0.25, 1e5 / max(sig_a_m, 1.0)))
            res = minimize_scalar(dist_km, bounds=(sc - span, sc + span), method="bounded", options={"xatol": 1e-8, "maxiter": 28})
            if eval_s(float(res.x))["hit"]:
                center = float(res.x)
            else:
                raise RuntimeError(f"Could not locate keyhole hit near z0_guess={z0_guess}, sc={sc}, min_dist={res.fun}")

    sig_a_m = float(np.linalg.norm(grad_helio_a(y_hat, sun_state, mu_sun) @ l0) * AU * 1000.0)
    init_step = max(1e-7, min(0.02, 2.0 / max(sig_a_m, 1.0)))
    tol_z0 = max(1e-11, min(1e-6, 0.02 / max(sig_a_m, 1.0)))
    brackets = []
    for sign in (-1, 1):
        expected = sign == 1
        far = center + sign * init_step
        for _ in range(24):
            if not eval_s(far)["hit"]:
                break
            far = center + 2.0 * (far - center)
        else:
            raise RuntimeError("Could not exit keyhole interval during bracketing")
        low, high = (far, center) if sign == -1 else (center, far)
        while high - low > tol_z0:
            mid = 0.5 * (low + high)
            if eval_s(mid)["hit"] == expected:
                low = mid
            else:
                high = mid
        brackets.append([float(low), float(high)])

    c_z0 = 0.25 * (brackets[0][0] + brackets[0][1] + brackets[1][0] + brackets[1][1])
    w_z0 = 0.5 * (brackets[1][0] + brackets[1][1]) - 0.5 * (brackets[0][0] + brackets[0][1])
    a_c = helio_a_from_bary(y_hat + c_z0 * l0, sun_state, mu_sun)
    a_lo = helio_a_from_bary(y_hat + (c_z0 - 0.5 * w_z0) * l0, sun_state, mu_sun)
    a_hi = helio_a_from_bary(y_hat + (c_z0 + 0.5 * w_z0) * l0, sun_state, mu_sun)

    g_perp = np.zeros(5, dtype=float)
    c_quad = np.zeros(5, dtype=float)
    if compute_sheet:
        y_c = y_hat + c_z0 * l0
        pts_jb = []
        hks = []
        for k in range(6):
            hk = max(1e-7, min(0.01, (0.5 * w_z0 if k == 0 else 0.005)))
            hks.append(hk)
            pts_jb.append((y_c + hk * factor[:, k]).tolist())
            pts_jb.append((y_c - hk * factor[:, k]).tolist())
        if pool is not None and workers > 1:
            chunks = np.array_split(pts_jb, workers)
            b_jb = []
            for part in pool.map(_worker_bplane_points, [(profile_name, epoch_jd, c.tolist(), t_aim, ref.ephem.jd_ref) for c in chunks if len(c)]):
                b_jb.extend(part)
        else:
            b_jb = _worker_bplane_points((profile_name, epoch_jd, pts_jb, t_aim, ref.ephem.jd_ref))
        jb = np.empty((3, 6), dtype=float)
        for k in range(6):
            jb[:, k] = (np.asarray(b_jb[2 * k]) - np.asarray(b_jb[2 * k + 1])) / (2.0 * hks[k])
        n_hat = jb[:, 0] / np.linalg.norm(jb[:, 0])
        denom_j0 = float(jb[:, 0] @ n_hat)
        g_perp = -((jb[:, 1:].T @ n_hat) / denom_j0)

        delta_q = 0.4
        pts_q = []
        for j in range(5):
            dp = delta_q * (factor[:, j + 1] + g_perp[j] * l0)
            pts_q.append((y_c + dp).tolist())
            pts_q.append((y_c - dp).tolist())
        if pool is not None and workers > 1:
            chunks = np.array_split(pts_q, workers)
            b_q = []
            for part in pool.map(_worker_bplane_points, [(profile_name, epoch_jd, c.tolist(), t_aim, ref.ephem.jd_ref) for c in chunks if len(c)]):
                b_q.extend(part)
        else:
            b_q = _worker_bplane_points((profile_name, epoch_jd, pts_q, t_aim, ref.ephem.jd_ref))
        for j in range(5):
            bp_n = float(n_hat @ np.asarray(b_q[2 * j]))
            bm_n = float(n_hat @ np.asarray(b_q[2 * j + 1]))
            c_quad[j] = -(bp_n + bm_n) / (delta_q * delta_q * denom_j0)

    return {
        "brackets_z0": brackets,
        "center_z0": float(c_z0),
        "width_z0": float(w_z0),
        "center_a0_au": float(a_c),
        "width_a0_m": float(abs(a_hi - a_lo) * AU * 1000.0),
        "tangent_g_perp": g_perp.tolist(),
        "quad_c_perp": c_quad.tolist(),
        "calls": len(cache),
    }


def _worker_eval_draws(args):
    profile, epoch_jd, y_hat, factor, window, jd_origin, z_draws = args
    key = (profile, float(jd_origin))
    if key not in _WORKER_CACHE:
        _WORKER_CACHE[key] = build_model(profile, jd_origin=jd_origin, strict=False)
    ref = _WORKER_CACHE[key]
    out = []
    for z in z_draws:
        y = y_hat + factor @ z
        res = classify_state(ref, epoch_jd, y, *window, scan_days=0.5)
        out.append((bool(res["hit"]), bool(res["preimpact"]), res["score_km"],
                    res.get("first_entry_jd"), res.get("minimum_jd")))
    return out


def evaluate_draws_parallel(pool, profile, epoch_jd, y_hat, factor, window, jd_origin, z_draws, workers):
    chunks = np.array_split(z_draws, max(1, workers))
    tasks = [(profile, epoch_jd, y_hat, factor, window, jd_origin, c) for c in chunks if len(c)]
    rows = []
    for part in pool.map(_worker_eval_draws, tasks):
        rows.extend(part)
    hits = np.array([r[0] for r in rows], dtype=bool)
    preimpact_flags = np.array([r[1] for r in rows], dtype=bool)
    preimpacts = int(np.count_nonzero(preimpact_flags))
    scores = [r[2] for r in rows]
    first_entries = [r[3] for r in rows]
    minimum_epochs = [r[4] for r in rows]
    return hits, preimpacts, scores, preimpact_flags, first_entries, minimum_epochs


def build_defensive_mixture_draws(strips: list, n_draws: int, seed: int):
    """Build 4-component quadratic-sheet defensive mixture q(z) with exact bounded weights."""
    n_comp = 1 + len(strips)
    comp_weights = [0.10] + [0.90 / len(strips)] * len(strips)
    sig_perp = 0.40

    rng = np.random.default_rng(seed)
    comp_ids = rng.choice(n_comp, size=n_draws, p=comp_weights)
    z_draws = np.empty((n_draws, 6), dtype=float)
    for i, cid in enumerate(comp_ids):
        if cid == 0:
            z_draws[i] = rng.standard_normal(6)
        else:
            st = strips[cid - 1]
            z_perp = rng.normal(0.0, sig_perp, size=5)
            sig_0 = max(1e-6, 0.85 * st["width_z0"])
            g_perp = np.asarray(st["tangent_g_perp"], dtype=float)
            c_quad = np.asarray(st["quad_c_perp"], dtype=float)
            mean_z0 = st["center_z0"] + float(np.dot(g_perp, z_perp)) + 0.5 * float(np.dot(c_quad, z_perp * z_perp))
            z0 = float(mean_z0 + rng.normal(0.0, sig_0))
            z_draws[i] = np.r_[z0, z_perp]

    weights = defensive_mixture_weights(strips, z_draws, sig_perp, comp_weights)
    return z_draws, weights, {"sig_perp": sig_perp, "comp_weights": comp_weights}


def defensive_mixture_weights(strips: list, z_draws: np.ndarray, sig_perp: float = 0.40,
                              comp_weights: list = None) -> np.ndarray:
    """Evaluate the standard-normal target over the configured defensive mixture."""
    if comp_weights is None:
        comp_weights = [0.10] + [0.90 / len(strips)] * len(strips)
    if len(comp_weights) != 1 + len(strips) or not np.isclose(sum(comp_weights), 1.0):
        raise ValueError("Defensive mixture component weights do not match its sheets")
    log_p = -0.5 * np.sum(z_draws * z_draws, axis=1) - 3.0 * math.log(2.0 * math.pi)
    log_comps = [math.log(comp_weights[0]) + log_p]
    for k, st in enumerate(strips):
        sig_0 = max(1e-6, 0.85 * st["width_z0"])
        g_perp = np.asarray(st["tangent_g_perp"], dtype=float)
        c_quad = np.asarray(st["quad_c_perp"], dtype=float)
        z_perp = z_draws[:, 1:]
        mean_z0 = st["center_z0"] + z_perp @ g_perp + 0.5 * ((z_perp * z_perp) @ c_quad)
        lp_perp = -0.5 * np.sum(z_perp * z_perp, axis=1) / (sig_perp * sig_perp) - 5.0 * math.log(
            math.sqrt(2.0 * math.pi) * sig_perp
        )
        lp_0 = -0.5 * ((z_draws[:, 0] - mean_z0) / sig_0) ** 2 - math.log(math.sqrt(2.0 * math.pi) * sig_0)
        log_comps.append(math.log(comp_weights[k + 1]) + lp_perp + lp_0)

    log_q = logsumexp(np.vstack(log_comps), axis=0)
    weights = np.exp(log_p - log_q)
    return weights


# ---------------------------------------------------------------------------
# Observation builders (real ADES + 4 synthetic regimes)
# ---------------------------------------------------------------------------

def build_real_ades_obs(ades_path: Path, obscodes: dict, default_sig_arcsec: float) -> list:
    records = json.loads(ades_path.read_text(encoding="utf-8"))[0]["ADES_DF"]
    obs = []
    for rec in records:
        if rec.get("Obstype") != "optical":
            continue
        stn = rec.get("stn")
        if stn not in obscodes:
            continue
        lon_deg, cphi, sphi = obscodes[stn]
        if cphi == 0.0 and sphi == 0.0:
            continue
        jd_utc = parse_iso_utc_to_jd_utc(rec["obstime"])
        jd_tdb = utc_to_tdb_jd(jd_utc)
        r_site, v_site = station_gcrs_state(lon_deg, cphi, sphi, jd_utc, jd_tdb)
        s_ra = float(rec["rmsra"]) if rec.get("rmsra") else default_sig_arcsec
        s_dec = float(rec["rmsdec"]) if rec.get("rmsdec") else default_sig_arcsec
        obs.append({
            "kind": "optical",
            "stn": stn,
            "jd_utc": float(jd_utc),
            "jd_tdb": float(jd_tdb),
            "r_site": r_site,
            "v_site": v_site,
            "val1": math.radians(float(rec["ra"])),
            "val2": math.radians(float(rec["dec"])),
            "sig1": math.radians(s_ra / 3600.0),
            "sig2": math.radians(s_dec / 3600.0),
        })
    return obs


def inject_synthetic_noise(ref_true: Reference, epoch_jd: float, y_true: np.ndarray, obs_specs: list,
                           seed: int, noise_values: np.ndarray = None, capture: dict = None,
                           radar_model: str = "proxy", radar_solutions: dict | None = None) -> list:
    clean = predict_observations(ref_true, epoch_jd, y_true, obs_specs,
                                   radar_model=radar_model, radar_solutions=radar_solutions)
    if noise_values is not None:
        noise_values = np.asarray(noise_values, dtype=np.float64)
        if noise_values.shape != (len(obs_specs), 2) or not np.isfinite(noise_values).all():
            raise ValueError("Replay noise array must be finite with shape [observations, 2]")
    rng = np.random.default_rng(seed) if noise_values is None else None
    noisy_specs = []
    used_noise = []
    for index, (o, (v1, v2)) in enumerate(zip(obs_specs, clean, strict=True)):
        item = dict(o)
        if noise_values is None:
            first_noise = float(rng.normal(0.0, o["sig2"] if o["kind"] == "optical" else o["sig1"]))
            second_noise = float(rng.normal(0.0, o["sig1"] if o["kind"] == "optical" else o["sig2"]))
        else:
            first_noise, second_noise = map(float, noise_values[index])
        used_noise.append([first_noise, second_noise])
        if o["kind"] == "optical":
            # dRA = noise_ra / cos(dec)
            dec_noisy = v2 + first_noise
            ra_noisy = (v1 + second_noise / max(0.05, math.cos(v2))) % (2.0 * math.pi)
            item["val1"] = float(ra_noisy)
            item["val2"] = float(dec_noisy)
        else:
            item["val1"] = float(v1 + first_noise)
            item["val2"] = float(v2 + second_noise)
        noisy_specs.append(item)
    if capture is not None:
        capture["radar_model"] = radar_model
        if radar_solutions is not None:
            capture["radar_solutions"] = {str(i): radar_solution_record(s) for i, s in radar_solutions.items()}
        capture["noise_innovations"] = np.asarray(used_noise, dtype=np.float64).tolist()
        capture["noiseless_predictions"] = np.asarray(clean, dtype=np.float64).tolist()
        capture["noisy_values"] = [[o["val1"], o["val2"]] for o in noisy_specs]
    return noisy_specs


def make_synthetic_apophis_obs(
    epoch_jd: float,
    arc_days: float,
    n_nights: int,
    obs_per_night: int,
    sig_arcsec: float,
    obscodes: dict,
    radar_offsets_days: list,
    radar_sig_km: float = 0.05,
    radar_sig_kms: float = 1e-6,
) -> list:
    ground_stns = ["568", "691", "703", "G96", "F51", "E12"]
    night_offsets = np.linspace(-arc_days, 0.0, n_nights)
    obs = []
    for k, dt_day in enumerate(night_offsets):
        stn = ground_stns[k % len(ground_stns)]
        lon_deg, cphi, sphi = obscodes[stn]
        for m in range(obs_per_night):
            # Space exposures 15 minutes apart on the fixed TDB schedule.
            jd_tdb = float(epoch_jd + dt_day + (m - 1) * (15.0 / 1440.0))
            jd_utc = tdb_to_utc_jd(jd_tdb)
            r_site, v_site = station_gcrs_state(lon_deg, cphi, sphi, jd_utc, jd_tdb)
            sig_rad = math.radians(sig_arcsec / 3600.0)
            obs.append({
                "kind": "optical",
                "stn": stn,
                "jd_utc": jd_utc,
                "jd_tdb": jd_tdb,
                "r_site": r_site,
                "v_site": v_site,
                "sig1": sig_rad,
                "sig2": sig_rad,
            })
    radar_stns = ["251", "253"]
    for j, dt_rad in enumerate(radar_offsets_days):
        stn = radar_stns[j % len(radar_stns)]
        if stn not in obscodes:
            raise ValueError(f"Missing required radar station {stn} in ObsCodes.txt")
        lon_deg, cphi, sphi = obscodes[stn]
        jd_tdb = float(epoch_jd + dt_rad)
        jd_utc = tdb_to_utc_jd(jd_tdb)
        r_site, v_site = station_gcrs_state(lon_deg, cphi, sphi, jd_utc, jd_tdb)
        obs.append({
            "kind": "radar",
            "stn": stn,
            "jd_utc": jd_utc,
            "jd_tdb": jd_tdb,
            "r_site": r_site,
            "v_site": v_site,
            "sig1": radar_sig_km,
            "sig2": radar_sig_kms,
        })
    return obs


# ---------------------------------------------------------------------------
# Regime runner
# ---------------------------------------------------------------------------

def run_regime(
    pool: ProcessPoolExecutor,
    regime_id: str,
    title: str,
    truth_profile: str,
    epoch_jd: float,
    y_true: np.ndarray,
    obs_specs_clean: list,
    noise_seed: int,
    window: tuple,
    jd_origin: float,
    t_aim: float,
    profiles_needed: tuple,
    transitions: list,
    n_draws: int,
    draw_seed: int,
    workers: int,
    capture_record: dict = None,
    replay_regime: dict = None,
    radar_generation_model: str = "proxy",
    radar_model: str = "proxy",
) -> dict:
    print(f"\n=== {regime_id}: {title} ===", flush=True)
    m_true = build_model(truth_profile, jd_origin=jd_origin, strict=False)
    sun = state(m_true.ephem.get_particle("Sun", epoch_jd - m_true.ephem.jd_ref))
    mu_sun = m_true.ephem.get_particle("Sun", epoch_jd - m_true.ephem.jd_ref).m
    a_true_au = helio_a_from_bary(y_true, sun, mu_sun)

    replay_input = replay_regime.get("replay_inputs") if replay_regime is not None else None
    if replay_regime is not None and not isinstance(replay_input, dict):
        raise ValueError(f"Replay regime is missing replay_inputs for {regime_id}")
    replay_noise = None
    replay_transitions = None
    if replay_input is not None:
        replay_noise, replay_transitions = _validate_replay_regime(
            replay_input, regime_id, epoch_jd, y_true, obs_specs_clean, noise_seed,
            draw_seed, n_draws, transitions)
    observation_capture = {}
    generation_radar_solutions = {} if capture_record is not None else None
    obs_specs = inject_synthetic_noise(
        m_true, epoch_jd, y_true, obs_specs_clean, noise_seed,
        noise_values=replay_noise, capture=observation_capture if capture_record is not None else None,
        radar_model=radar_generation_model, radar_solutions=generation_radar_solutions)

    replay_prefix = f"regime.{regime_id}"
    current_schedule = _schedule_records(obs_specs_clean, replay_prefix)
    if replay_input is None and capture_record is not None:
        replay_input = _regime_replay_input(
            regime_id, epoch_jd, y_true, obs_specs_clean, noise_seed, draw_seed,
            n_draws, observation_capture["noise_innovations"],
            radar_generation_model=radar_generation_model)
    if capture_record is not None:
        capture_record["model_identity"] = {
            "radar_generation_model":radar_generation_model,
            "radar_prediction_model":radar_model,
            "proxy_version":RADAR_PROXY_VERSION,
            "two_way_version":RADAR_TWO_WAY_VERSION if radar_model == "two-way" or radar_generation_model == "two-way" else None,
        }
        capture_record["replay_inputs"] = replay_input
        capture_record["outcomes"] = {
            "target_window_jd_tdb":[float(window[0]), float(window[1])],
            "target_aim_jd_tdb":float(t_aim),
            "radar_generation_solutions":observation_capture.get("radar_solutions", {}),
            "truth_state":_array_record(f"{replay_prefix}.outcomes.truth_state", y_true, "<f8"),
            "truth_state_sha256":_array_record(f"{replay_prefix}.outcomes.truth_state", y_true, "<f8")["sha256"],
            "schedule_sha256":_record_set_digest(current_schedule),
            "station_jd_utc":_array_record(f"{replay_prefix}.outcomes.station_jd_utc",
                                            [o.get("jd_utc", math.nan) for o in obs_specs_clean], "<f8"),
            "station_r_site_au":_array_record(f"{replay_prefix}.outcomes.station_r_site_au",
                                               [o["r_site"] for o in obs_specs_clean], "<f8"),
            "station_v_site_au_day":_array_record(f"{replay_prefix}.outcomes.station_v_site_au_day",
                                                   [o["v_site"] for o in obs_specs_clean], "<f8"),
            "noiseless_predictions":_array_record(f"{replay_prefix}.outcomes.noiseless_predictions",
                                                  observation_capture["noiseless_predictions"], "<f8"),
            "noisy_observations":_array_record(f"{replay_prefix}.outcomes.noisy_observations",
                                                observation_capture["noisy_values"], "<f8"),
            "observation_units":[["rad", "rad"] if o["kind"] == "optical" else ["km", "km/s"]
                                 for o in obs_specs],
            "kind_order":current_schedule["kind"],
            "fits":{},"transitions":{},
        }

    # Fit truth profile first to obtain reference transverse basis for consistent alignment
    fits = {}
    fit_models = {truth_profile:m_true}
    t_fit0 = perf_counter()
    fits[truth_profile] = fit_wls(m_true, epoch_jd, y_true, obs_specs, sun, mu_sun,
                                      ref_factor=None, radar_model=radar_model)
    ref_factor = fits[truth_profile]["factor"]
    for prof in profiles_needed:
        if prof == truth_profile:
            continue
        mod = build_model(prof, jd_origin=jd_origin, strict=False)
        fit_models[prof] = mod
        fits[prof] = fit_wls(
            mod, epoch_jd, y_true, obs_specs, sun, mu_sun,
            ref_factor=ref_factor, base_fit=fits[truth_profile], base_ref=m_true,
            radar_model=radar_model,
        )
    fit_elapsed = perf_counter() - t_fit0

    fit_summaries = {}
    for prof in profiles_needed:
        f = fits[prof]
        da_true_m = (f["a_hat_au"] - a_true_au) * AU * 1000.0
        print(
            f"  fit {prof:<16} chi2_red={f['chi2_red']:.3f} sig_a={f['sigma_a_m']:11.2f} m "
            f"da_hat={da_true_m:+10.2f} m cond={f['cond_fisher_scaled']:.2e}",
            flush=True,
        )
        fit_summaries[prof] = {
            "a_hat_au": f["a_hat_au"],
            "a_hat_minus_a_true_m": float(da_true_m),
            "sigma_a_m": f["sigma_a_m"],
            "chi2": f["chi2"],
            "dof": f["dof"],
            "chi2_red": f["chi2_red"],
            "rms_optical_arcsec": f["rms_optical_arcsec"],
            "rms_radar_km": f["rms_radar_km"],
            "rms_radar_kms": f["rms_radar_kms"],
            "cond_fisher_scaled": f["cond_fisher_scaled"],
            "cond_cov_raw": f["cond_cov_raw"],
            "min_eig_cov": f["min_eig_cov"],
            "max_asym_cov": f["max_asym_cov"],
            "iterations": f["iterations"],
            "force_model": {"profile":prof, "forces":list(fit_models[prof].forces),
                            "epsilon":float(fit_models[prof].epsilon)},
            "accepted_steps": f["accepted_steps"],
            "rejected_iterations": f["rejected_iterations"],
            "accepted_step_scales": f["accepted_step_scales"],
            "termination_reason": f["termination_reason"],
            "converged": f["converged"],
            "final_gradient_norm": f["final_gradient_norm"],
        }

    # Evaluate transitions with keyhole bracket caching
    kh_cache = {}
    transition_results = {}
    for idx_t, (prof_a, prof_b) in enumerate(transitions):
        tkey = f"{prof_a}_to_{prof_b}"
        effective_draw_seed = draw_seed + 100 * idx_t
        fa = fits[prof_a]
        fb = fits[prof_b]
        mod_a = build_model(prof_a, jd_origin=jd_origin, strict=False)
        mod_b = build_model(prof_b, jd_origin=jd_origin, strict=False)

        z0_guess_a = float(np.linalg.solve(fa["factor"], y_true - fa["y_hat"])[0])
        z0_guess_b = float(np.linalg.solve(fb["factor"], y_true - fb["y_hat"])[0])

        key_a = (prof_a, prof_a)
        if key_a not in kh_cache:
            kh_cache[key_a] = bracket_keyhole_z0(
                mod_a, prof_a, epoch_jd, fa["y_hat"], fa["factor"], sun, mu_sun,
                window, t_aim, z0_guess_a, pool=pool, workers=workers, compute_sheet=True,
            )
        kh_a = kh_cache[key_a]

        key_bf = (prof_b, prof_a)
        if key_bf not in kh_cache:
            kh_cache[key_bf] = bracket_keyhole_z0(
                mod_b, prof_b, epoch_jd, fa["y_hat"], fa["factor"], sun, mu_sun,
                window, t_aim, kh_a["center_z0"], pool=pool, workers=workers, compute_sheet=True,
            )
        kh_b_frozen = kh_cache[key_bf]

        key_br = (prof_b, prof_b)
        if key_br not in kh_cache:
            kh_cache[key_br] = bracket_keyhole_z0(
                mod_b, prof_b, epoch_jd, fb["y_hat"], fb["factor"], sun, mu_sun,
                window, t_aim, z0_guess_b, pool=pool, workers=workers, compute_sheet=True,
            )
        kh_b_refit = kh_cache[key_br]

        da_frozen_m = (kh_b_frozen["center_a0_au"] - kh_a["center_a0_au"]) * AU * 1000.0
        off_a_m = (kh_a["center_a0_au"] - fa["a_hat_au"]) * AU * 1000.0
        off_b_refit_m = (kh_b_refit["center_a0_au"] - fb["a_hat_au"]) * AU * 1000.0
        da_refit_net_m = off_b_refit_m - off_a_m
        da_od_shift_m = (fb["a_hat_au"] - fa["a_hat_au"]) * AU * 1000.0

        dz_frozen = kh_b_frozen["center_z0"] - kh_a["center_z0"]
        dz_refit = kh_b_refit["center_z0"] - kh_a["center_z0"]

        kappa_od, kappa_od_reason = _absorption_ratio(
            da_refit_net_m, da_frozen_m, "semimajor-axis")
        kappa_od_z0, kappa_od_z0_reason = _absorption_ratio(
            dz_refit, dz_frozen, "keyhole-center")

        # Latent-coupled N=256 draws z ~ q(z) comparing frozen vs refitted posteriors
        if replay_transitions is None:
            keyholes = [kh_a, kh_b_frozen, kh_b_refit]
            z_draws, weights, mix_meta = build_defensive_mixture_draws(
                keyholes, n_draws=n_draws, seed=effective_draw_seed)
            if capture_record is not None:
                replay_input["transition_order"].append(tkey)
                replay_input["transitions"][tkey] = _transition_replay_record(
                    regime_id, idx_t, tkey, [prof_a, prof_b], effective_draw_seed,
                    keyholes, z_draws, weights, mix_meta)
        else:
            replay_transition = replay_transitions[tkey]
            z_draws = replay_transition["z_draws"]
            weights = replay_transition["weights"]
            mix_meta = {"sig_perp":replay_transition["sig_perp"],
                        "comp_weights":replay_transition["component_weights"]}
        hits_a, pre_a, scores_a, pre_flags_a, first_a, min_a = evaluate_draws_parallel(
            pool, prof_a, epoch_jd, fa["y_hat"], fa["factor"], window, jd_origin, z_draws, workers)
        hits_b_frozen, pre_bf, scores_bf, pre_flags_bf, first_bf, min_bf = evaluate_draws_parallel(
            pool, prof_b, epoch_jd, fa["y_hat"], fa["factor"], window, jd_origin, z_draws, workers)
        hits_b_refit, pre_br, scores_br, pre_flags_br, first_br, min_br = evaluate_draws_parallel(
            pool, prof_b, epoch_jd, fb["y_hat"], fb["factor"], window, jd_origin, z_draws, workers)

        rep_frozen = transition_report(hits_a, hits_b_frozen, weights, max_weight=10.5)
        rep_refit = transition_report(hits_a, hits_b_refit, weights, max_weight=10.5)

        kappa_od_text = _format_absorption_ratio(kappa_od)
        kappa_od_z0_text = _format_absorption_ratio(kappa_od_z0)
        print(
            f"  [{tkey}] dA_frozen={da_frozen_m:+9.2f} m, dA_OD={da_od_shift_m:+9.2f} m, "
            f"dA_net={da_refit_net_m:+9.2f} m -> kappa_OD={kappa_od_text} (z0: {kappa_od_z0_text}) | "
            f"F_frozen={rep_frozen['turnover']['value']:.3e} vs F_refit={rep_refit['turnover']['value']:.3e}",
            flush=True,
        )
        transition_results[tkey] = {
            "before_profile": prof_a,
            "after_profile": prof_b,
            "keyhole_a": kh_a,
            "keyhole_b_frozen": kh_b_frozen,
            "keyhole_b_refit": kh_b_refit,
            "delta_a0_frozen_m": float(da_frozen_m),
            "delta_a0_od_center_shift_m": float(da_od_shift_m),
            "delta_a0_refit_residual_m": float(da_refit_net_m),
            "offset_a_m": float(off_a_m),
            "offset_b_refit_m": float(off_b_refit_m),
            "delta_z0_frozen": float(dz_frozen),
            "delta_z0_refit": float(dz_refit),
            "mixture_meta": mix_meta,
            "preimpacts": {"a": pre_a, "b_frozen": pre_bf, "b_refitted": pre_br},
            "paired_frozen": rep_frozen,
            "paired_refitted": rep_refit,
        }
        transition_results[tkey].update(
            _absorption_ratio_json_fields("kappa_od", kappa_od, kappa_od_reason))
        transition_results[tkey].update(
            _absorption_ratio_json_fields("kappa_od_z0", kappa_od_z0, kappa_od_z0_reason))
        if capture_record is not None:
            transition_prefix = f"{replay_prefix}.outcomes.transition.{tkey}"

            def draw_diagnostic(name, hits, pre_flags, scores, first_entries, minimum_epochs):
                score_mask = [score is not None for score in scores]
                score_values = [0.0 if score is None else float(score) for score in scores]
                first_available = [value is not None for value in first_entries]
                first_values = [0.0 if value is None else float(value) for value in first_entries]
                minimum_available = [value is not None for value in minimum_epochs]
                minimum_values = [0.0 if value is None else float(value) for value in minimum_epochs]
                return {
                    "hit":_array_record(f"{transition_prefix}.{name}.hit", hits, "|b1"),
                    "preimpact":_array_record(f"{transition_prefix}.{name}.preimpact", pre_flags, "|b1"),
                    "minimum_distance_score_km":_array_record(
                        f"{transition_prefix}.{name}.minimum_distance_score_km", score_values, "<f8"),
                    "score_available":_array_record(f"{transition_prefix}.{name}.score_available", score_mask, "|b1"),
                    "first_entry_jd_tdb":_array_record(f"{transition_prefix}.{name}.first_entry_jd_tdb", first_values, "<f8"),
                    "first_entry_available":_array_record(f"{transition_prefix}.{name}.first_entry_available", first_available, "|b1"),
                    "minimum_jd_tdb":_array_record(f"{transition_prefix}.{name}.minimum_jd_tdb", minimum_values, "<f8"),
                    "minimum_available":_array_record(f"{transition_prefix}.{name}.minimum_available", minimum_available, "|b1"),
                }

            candidate_sheets = _proposal_sheets_from_keyholes(
                [kh_a, kh_b_frozen, kh_b_refit], f"{transition_prefix}.candidate_keyholes")
            capture_record["outcomes"]["transitions"][tkey] = {
                "draw_seed":effective_draw_seed,
                "input_draws_sha256":_array_digest(f"regime.{regime_id}.transition.{tkey}.z_draws",
                                                    z_draws, "<f8"),
                "input_weights_sha256":_array_digest(f"regime.{regime_id}.transition.{tkey}.weights",
                                                      weights, "<f8"),
                "candidate_keyholes":candidate_sheets,
                "target_window_jd_tdb":[float(window[0]), float(window[1])],
                "target_aim_jd_tdb":float(t_aim),
                "alternatives":{
                    "before":draw_diagnostic("before", hits_a, pre_flags_a, scores_a, first_a, min_a),
                    "after_frozen":draw_diagnostic("after_frozen", hits_b_frozen, pre_flags_bf, scores_bf, first_bf, min_bf),
                    "after_refit":draw_diagnostic("after_refit", hits_b_refit, pre_flags_br, scores_br, first_br, min_br),
                },
            }

    if capture_record is not None:
        capture_record["outcomes"]["state_coordinate_order"] = ["x", "y", "z", "vx", "vy", "vz"]
        capture_record["outcomes"]["covariance_block_units"] = {
            "position_position":"au^2","position_velocity":"au^2/day",
            "velocity_velocity":"au^2/day^2"}
        for prof in profiles_needed:
            f = fits[prof]
            fit_radar_solutions = {}
            fit_predictions = predict_observations(fit_models[prof], epoch_jd, f["y_hat"], obs_specs,
                                                  radar_model=radar_model,
                                                  radar_solutions=fit_radar_solutions)
            normalized_residuals = compute_residuals(fit_predictions, obs_specs)
            native_residuals, residual_units = _native_observable_residuals(fit_predictions, obs_specs)
            fit_prefix = f"{replay_prefix}.outcomes.fit.{prof}"
            capture_record["outcomes"]["fits"][prof] = {
                "fit_mean_au_au_day":_array_record(f"{fit_prefix}.mean", f["y_hat"], "<f8"),
                "covariance_au_blocks":_array_record(f"{fit_prefix}.covariance", f["cov"], "<f8"),
                "aligned_factor":_array_record(f"{fit_prefix}.factor", f["factor"], "<f8"),
                "predictions":_array_record(f"{fit_prefix}.predictions", fit_predictions, "<f8"),
                "normalized_residuals":_array_record(f"{fit_prefix}.normalized_residuals", normalized_residuals, "<f8"),
                "native_residuals":_array_record(f"{fit_prefix}.native_residuals", native_residuals, "<f8"),
                "residual_units":residual_units,
                "fit_diagnostics":fit_summaries[prof],
                "radar_solutions":{str(i):radar_solution_record(s) for i, s in fit_radar_solutions.items()},
            }

    return {
        "regime_id": regime_id,
        "title": title,
        "truth_profile": truth_profile,
        "epoch_jd_tdb": float(epoch_jd),
        "window_jd_tdb": [float(window[0]), float(window[1])],
        "n_obs": len(obs_specs),
        "n_optical": sum(1 for o in obs_specs if o["kind"] == "optical"),
        "n_radar": sum(1 for o in obs_specs if o["kind"] == "radar"),
        "a_true_au": float(a_true_au),
        "fit_elapsed_seconds": float(fit_elapsed),
        "fits": fit_summaries,
        "transitions": transition_results,
    }


def validate_real_ades(obscodes: dict, *, guarded: bool = False) -> dict:
    """Fit real MPC ADES optical astrometry for 2026 OS and 2013 GM3 against JPL SBDB."""
    out = {}
    cases = [
        ("2026_OS", DATA / "2026_OS_sbdb.json", DATA / "2026_OS_ades.json", 0.289),
        ("2013_GM3", DATA / "2013_GM3_sbdb.json", DATA / "2013_GM3_ades.json", 0.832),
    ]
    for name, sbdb_p, ades_p, default_sig in cases:
        sol = Solution.from_file(sbdb_p)
        mod = build_model("gravity_mission", jd_origin=sol.epoch, strict=False)
        sun = state(mod.ephem.get_particle("Sun", sol.epoch - mod.ephem.jd_ref))
        mu_sun = mod.ephem.get_particle("Sun", sol.epoch - mod.ephem.jd_ref).m
        y_sbdb = sol.heliocentric(sol.mean, mu_sun) + sun
        obs_specs = build_real_ades_obs(ades_p, obscodes, default_sig)
        options = {"optimizer_mode": "guarded", "max_iter": 24} if guarded else {}
        fit = fit_wls(mod, sol.epoch, y_sbdb, obs_specs, sun, mu_sun, **options)
        a_sbdb = helio_a_from_bary(y_sbdb, sun, mu_sun)
        da_m = (fit["a_hat_au"] - a_sbdb) * AU * 1000.0
        out[name] = {
            "ades_sha256": hashlib.sha256(ades_p.read_bytes()).hexdigest(),
            "n_optical_used": len(obs_specs),
            "epoch_jd_tdb": float(sol.epoch),
            "chi2_red": fit["chi2_red"],
            "rms_optical_arcsec": fit["rms_optical_arcsec"],
            "a_fit_minus_sbdb_m": float(da_m),
            "sigma_a_m": fit["sigma_a_m"],
            "z_diff_a0_sigma": float(abs(da_m) / fit["sigma_a_m"]),
            "cond_fisher_scaled": fit["cond_fisher_scaled"],
            "min_eig_cov": fit["min_eig_cov"],
        }
        if guarded:
            out[name]["optimizer"] = {key: fit[key] for key in (
                "optimizer_mode", "converged", "termination_reason", "iterations", "iteration_budget",
                "iteration_budget_exhausted", "stationarity", "objective_trace", "chi2")}
            out[name]["optimizer"].update(
                state_au_au_day=fit["y_hat"].tolist(), covariance_au_blocks=fit["cov"].tolist(),
                aligned_factor=fit["factor"].tolist())
        print(
            f"[REAL ADES] {name}: n={len(obs_specs)}, chi2_red={fit['chi2_red']:.3f}, "
            f"rms={fit['rms_optical_arcsec']:.3f}\", |a_fit-a_sbdb|={out[name]['z_diff_a0_sigma']:.3f} sigma",
            flush=True,
        )
    return out


def verify_finite(obj, path="root"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            verify_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            verify_finite(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")


def save_json(path: Path, payload: dict):
    verify_finite(payload)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tf:
        json.dump(payload, tf, indent=2)
        tmp = Path(tf.name)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--validation-only", action="store_true", help="Run only the two MPC astrometry fits")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture", type=Path, help="Write a replay sidecar and arm diagnostics")
    parser.add_argument("--replay", type=Path, help="Load an authenticated replay sidecar")
    parser.add_argument("--replay-sha256", help="Expected SHA-256 digest of the complete replay file")
    parser.add_argument("--source-revision", help="40-character source revision recorded in a replay sidecar")
    parser.add_argument("--apophis-only", action="store_true", help="Run only the Apophis C and D regimes")
    parser.add_argument("--radar-model", choices=("proxy", "two-way"), default="two-way",
                        help="Radar prediction model for fit and replay outcomes")
    parser.add_argument("--radar-generation-model", choices=("proxy", "two-way"), default=None,
                        help="Model used to generate synthetic radar observations; defaults to --radar-model for fresh runs and to the replay metadata for replays")
    parser.add_argument("--guarded-fit", action="store_true",
                        help="Check final stationarity for the two optical fits with --validation-only")
    args = parser.parse_args()
    if args.guarded_fit and not args.validation_only:
        parser.error("--guarded-fit requires --validation-only")

    if not args.validation_only and (args.n < 2 or args.workers < 1):
        parser.error("Numerical runs require --n at least 2 and --workers at least 1")
    instrumented = args.capture is not None or args.replay is not None
    if args.replay is not None and args.capture is None:
        parser.error("--replay requires --capture to preserve the paired arm outputs")
    if args.replay is None and args.replay_sha256 is not None:
        parser.error("--replay-sha256 requires --replay")
    if args.replay is not None and args.replay_sha256 is None:
        parser.error("--replay requires --replay-sha256")
    if instrumented:
        revision = (args.source_revision or "").lower()
        if len(revision) != 40 or any(char not in "0123456789abcdef" for char in revision):
            parser.error("Instrumented runs require --source-revision with 40 hexadecimal characters")
        args.source_revision = revision
    if args.apophis_only and args.validation_only:
        parser.error("--apophis-only cannot be combined with --validation-only")
    if instrumented and args.validation_only:
        parser.error("Replay instrumentation requires the full regime runner")
    if args.capture is not None and args.capture.resolve() == args.output.resolve():
        parser.error("--capture and --output must use different paths")
    if args.replay is not None and args.replay.resolve() in {
            args.output.resolve(), args.capture.resolve() if args.capture is not None else None}:
        parser.error("--replay must be an immutable input distinct from --output and --capture")
    if args.replay is not None:
        digest_text = args.replay_sha256.lower()
        if len(digest_text) != 64 or any(char not in "0123456789abcdef" for char in digest_text):
            parser.error("--replay-sha256 must contain 64 hexadecimal characters")
        try:
            replay_data, replay_sha256 = load_replay(args.replay, digest_text)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.error(f"Could not authenticate replay input: {exc}")
    else:
        replay_data, replay_sha256 = None, None
    try:
        radar_generation_model, replay_source_generation_model = resolve_radar_generation_model(
            args.radar_model, args.radar_generation_model, replay_data)
    except ValueError as exc:
        parser.error(str(exc))
    regime_order = (["C_180d_Apophis", "D_1500d_radar_Apophis"] if args.apophis_only else
                    ["A_1d_2026_OS", "B_12d_2013_GM3", "C_180d_Apophis", "D_1500d_radar_Apophis"])
    if replay_data is not None:
        try:
            _validate_replay_root(replay_data, args.source_revision, regime_order)
            if replay_data.get("n_draws") != args.n:
                raise ValueError("Replay draw count does not match --n")
        except ValueError as exc:
            parser.error(str(exc))
    capture_records = {regime_id:{} for regime_id in regime_order} if args.capture is not None else {}
    source_file_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest() if instrumented else None

    t_start = perf_counter()
    verify_fixtures()
    require_assets()
    obscodes = load_obscodes(OBSCODES_PATH)

    # 1. Real MPC ADES astrometry validation
    real_ades_check = {} if args.apophis_only else validate_real_ades(obscodes, guarded=args.guarded_fit)
    if args.validation_only:
        save_json(args.output, {"real_ades_validation": real_ades_check})
        return
    calibration = read_calibration()

    # 2. Construct exact ground-truth keyhole orbits for all 4 regimes
    if not args.apophis_only:
        # Regime A: 2026 OS (1 d, 12 obs, 0.15")
        os_sol = Solution.from_file(DATA / "2026_OS_sbdb.json")
        os_u1 = np.asarray(calibration["os_principal_lov_u1"], dtype=float)
        os_s = float(calibration["os_gravity_center_s"])
        m_os = build_model("gravity_mission", jd_origin=jd(2026, 8, 2))
        sun_os = state(m_os.ephem.get_particle("Sun", os_sol.epoch - m_os.ephem.jd_ref))
        mu_os = m_os.ephem.get_particle("Sun", os_sol.epoch - m_os.ephem.jd_ref).m
        os_target = jd(2036, 8, 3) + 0.5
        os_win = (os_target - 35.0, os_target + 35.0)
        off_os = os_sol.factor @ (os_s * os_u1)
        y_os_guess = os_sol.heliocentric(os_sol.mean + off_os, mu_os, tp_offset_days=float(off_os[os_sol.index["tp"]])) + sun_os
        f_os_init = align_factor_along_a0(os_sol.cov_cart if hasattr(os_sol, "cov_cart") else np.eye(6) * 1e-10, grad_helio_a(y_os_guess, sun_os, mu_os))
        kh_os_init = bracket_keyhole_z0(
            m_os, "gravity_mission", os_sol.epoch, y_os_guess, f_os_init,
            sun_os, mu_os, os_win, os_target - 2.0, 0.0, compute_sheet=False
        )
        y_os_true = y_os_guess + kh_os_init["center_z0"] * f_os_init[:, 0]

        os_ades_raw = build_real_ades_obs(DATA / "2026_OS_ades.json", obscodes, 0.15)
        os_obs_clean = [
            {**o, "sig1": math.radians(0.15 / 3600.0), "sig2": math.radians(0.15 / 3600.0)}
            for o in os_ades_raw
        ]

        # Regime B: 2013 GM3 (12 d, 63 obs, 0.20")
        gm3_sol = Solution.from_file(DATA / "2013_GM3_sbdb.json")
        z_gm3_true = np.asarray(calibration["gm3_anchor_z"], dtype=float)
        m_gm3 = build_model("gravity_mission", jd_origin=jd(2026, 4, 14))
        sun_gm3 = state(m_gm3.ephem.get_particle("Sun", gm3_sol.epoch - m_gm3.ephem.jd_ref))
        mu_gm3 = m_gm3.ephem.get_particle("Sun", gm3_sol.epoch - m_gm3.ephem.jd_ref).m
        off_gm3 = gm3_sol.factor @ z_gm3_true
        y_gm3_true = gm3_sol.heliocentric(gm3_sol.mean + off_gm3, mu_gm3, tp_offset_days=float(off_gm3[gm3_sol.index["tp"]])) + sun_gm3
        gm3_target = jd(2034, 4, 14) + 0.69
        gm3_win = (gm3_target - 35.0, gm3_target + 35.0)
        gm3_ades_raw = build_real_ades_obs(DATA / "2013_GM3_ades.json", obscodes, 0.20)
        gm3_obs_clean = [
            {**o, "sig1": math.radians(0.20 / 3600.0), "sig2": math.radians(0.20 / 3600.0)}
            for o in gm3_ades_raw
        ]

    # Regimes C & D: Apophis pre-2029 keyhole orbit (CASE2009 slice0 active_mission center)
    z_ap_true = np.r_[calibration["apophis_slice0_center_z0"], calibration["apophis_slice0_y"]]
    m_ap = build_model("active_mission", jd_origin=jd(2029, 4, 14))
    ep_ap, y_ap_true = archival_initial(m_ap, 2009, z_ap_true)
    ap_win = (jd(2036, 4, 14) - 100.0, jd(2036, 4, 14) + 100.0)
    ap_aim = jd(2036, 4, 12)

    obs_c_clean = make_synthetic_apophis_obs(
        epoch_jd=ep_ap, arc_days=180.0, n_nights=30, obs_per_night=3,
        sig_arcsec=0.20, obscodes=obscodes, radar_offsets_days=[],
    )
    obs_d_clean = make_synthetic_apophis_obs(
        epoch_jd=ep_ap, arc_days=1500.0, n_nights=60, obs_per_night=3,
        sig_arcsec=0.20, obscodes=obscodes, radar_offsets_days=[-1400.0, -200.0],
        radar_sig_km=0.05, radar_sig_kms=1e-6,
    )

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        reg_a = None
        reg_b = None
        if not args.apophis_only:
            reg_a = run_regime(
                pool,
                regime_id="A_1d_2026_OS",
                title="1 d optical arc (12 obs, 0.15\" noise, 2026 OS cadence -> 2026->2036 keyhole)",
                truth_profile="gravity_mission",
                epoch_jd=os_sol.epoch,
                y_true=y_os_true,
                obs_specs_clean=os_obs_clean,
                noise_seed=20261201,
                window=os_win,
                jd_origin=jd(2026, 8, 2),
                t_aim=os_target - 2.0,
                profiles_needed=("newtonian", "solar", "gravity_mission"),
                transitions=[("newtonian", "solar"), ("solar", "gravity_mission")],
                n_draws=args.n,
                draw_seed=30261201,
                workers=args.workers,
                capture_record=capture_records.get("A_1d_2026_OS"),
                replay_regime=replay_data["regimes"].get("A_1d_2026_OS") if replay_data is not None else None,
                radar_generation_model=radar_generation_model, radar_model=args.radar_model,
            )
            reg_b = run_regime(
                pool,
                regime_id="B_12d_2013_GM3",
                title="12 d optical arc (63 obs, 0.20\" noise, 2013 GM3 cadence -> 2013->2026->2034 keyhole)",
                truth_profile="gravity_mission",
                epoch_jd=gm3_sol.epoch,
                y_true=y_gm3_true,
                obs_specs_clean=gm3_obs_clean,
                noise_seed=20261202,
                window=gm3_win,
                jd_origin=jd(2026, 4, 14),
                t_aim=gm3_target - 0.5,
                profiles_needed=("newtonian", "solar", "gravity_mission"),
                transitions=[("newtonian", "solar"), ("solar", "gravity_mission")],
                n_draws=args.n,
                draw_seed=30261202,
                workers=args.workers,
                capture_record=capture_records.get("B_12d_2013_GM3"),
                replay_regime=replay_data["regimes"].get("B_12d_2013_GM3") if replay_data is not None else None,
                radar_generation_model=radar_generation_model, radar_model=args.radar_model,
            )
        reg_c = run_regime(
            pool,
            regime_id="C_180d_Apophis",
            title="180 d optical arc (90 obs, 0.20\" noise, Apophis pre-2029 -> 2029->2036 keyhole)",
            truth_profile="active_mission",
            epoch_jd=ep_ap,
            y_true=y_ap_true,
            obs_specs_clean=obs_c_clean,
            noise_seed=20261203,
            window=ap_win,
            jd_origin=jd(2029, 4, 14),
            t_aim=ap_aim,
            profiles_needed=("newtonian", "solar", "gravity_mission", "active_mission"),
            transitions=[
                ("newtonian", "solar"),
                ("solar", "gravity_mission"),
                ("gravity_mission", "active_mission"),
            ],
            n_draws=args.n,
            draw_seed=30261203,
            workers=args.workers,
            capture_record=capture_records.get("C_180d_Apophis"),
            replay_regime=replay_data["regimes"].get("C_180d_Apophis") if replay_data is not None else None,
            radar_generation_model=radar_generation_model, radar_model=args.radar_model,
        )
        reg_d = run_regime(
            pool,
            regime_id="D_1500d_radar_Apophis",
            title="1,500 d optical (180 obs) + 2 delay-Doppler radar epochs (Apophis pre-2029 -> 2029->2036 keyhole)",
            truth_profile="active_mission",
            epoch_jd=ep_ap,
            y_true=y_ap_true,
            obs_specs_clean=obs_d_clean,
            noise_seed=20261204,
            window=ap_win,
            jd_origin=jd(2029, 4, 14),
            t_aim=ap_aim,
            profiles_needed=("newtonian", "solar", "gravity_mission", "active_mission"),
            transitions=[
                ("newtonian", "solar"),
                ("solar", "gravity_mission"),
                ("gravity_mission", "active_mission"),
            ],
            n_draws=args.n,
            draw_seed=30261204,
            workers=args.workers,
            capture_record=capture_records.get("D_1500d_radar_Apophis"),
            replay_regime=replay_data["regimes"].get("D_1500d_radar_Apophis") if replay_data is not None else None,
            radar_generation_model=radar_generation_model, radar_model=args.radar_model,
        )

    total_elapsed = perf_counter() - t_start
    result_regimes = {"C_180d_Apophis":reg_c,"D_1500d_radar_Apophis":reg_d}
    if not args.apophis_only:
        result_regimes = {"A_1d_2026_OS":reg_a,"B_12d_2013_GM3":reg_b,**result_regimes}
    result = {
        "experiment": "Track W2-D1: Joint Orbit Determination & Propagation Turnover (kappa_OD)",
        "radar_models": {
            "generation":radar_generation_model,
            "prediction":args.radar_model,
            "replay_source_generation":replay_source_generation_model,
            "proxy_version":RADAR_PROXY_VERSION,
            "two_way_version":RADAR_TWO_WAY_VERSION if args.radar_model == "two-way" or radar_generation_model == "two-way" else None,
            "two_way_solver_sha256":hashlib.sha256(Path(solve_two_way_radar.__code__.co_filename).read_bytes()).hexdigest(),
            "two_way_tolerance_s":1.0e-10,
            "two_way_max_iterations":20,
        },
        "n_draws_per_transition": args.n,
        "workers": args.workers,
        "total_elapsed_seconds": float(total_elapsed),
        "ephemeris": {
            "planets": PLANETS.name,
            "planets_sha256": digest(PLANETS),
            "asteroids": ASTEROIDS.name,
            "asteroids_sha256": digest(ASTEROIDS),
        },
        "real_ades_validation": real_ades_check,
        "regimes": result_regimes,
    }
    if instrumented:
        result["replay_control"] = {
            "schema":REPLAY_SCHEMA,"source_revision":args.source_revision,
            "source_file_sha256":source_file_sha256,"input_replay_sha256":replay_sha256,
            "regime_order":regime_order,
            "replay_input_hashes":{
                regime_id:{
                    "truth_state_sha256":capture_records.get(regime_id, {}).get("replay_inputs", {}).get("truth_state_sha256")
                    if args.capture is not None else replay_data["regimes"][regime_id]["replay_inputs"].get("truth_state_sha256"),
                    "schedule_sha256":capture_records.get(regime_id, {}).get("replay_inputs", {}).get("schedule_sha256")
                    if args.capture is not None else replay_data["regimes"][regime_id]["replay_inputs"].get("schedule_sha256"),
                    "noise_sha256":capture_records.get(regime_id, {}).get("replay_inputs", {}).get("noise_sha256")
                    if args.capture is not None else replay_data["regimes"][regime_id]["replay_inputs"].get("noise_sha256"),
                    "transition_hashes":{
                        key:{"proposal_sha256":item.get("proposal_sha256"),
                             "z_draws_sha256":item.get("z_draws_sha256"),
                             "weights_sha256":item.get("weights_sha256")}
                        for key,item in (capture_records.get(regime_id, {}).get("replay_inputs", {}).get("transitions", {})
                                         if args.capture is not None else
                                         replay_data["regimes"][regime_id]["replay_inputs"]["transitions"]).items()
                    },
                }
                for regime_id in regime_order
            },
        }
    save_json(args.output, result)
    if args.capture is not None:
        sidecar = {
            "schema":REPLAY_SCHEMA,
            "array_encoding":"named-fields-little-endian-c-order-v1",
            "source_revision":args.source_revision,
            "source_file_sha256":source_file_sha256,
            "n_draws":args.n,
            "regime_order":regime_order,
            "input_replay_sha256":replay_sha256,
            "regimes":capture_records,
        }
        save_json(args.capture, sidecar)
        print(f"Replay sidecar SHA-256: {hashlib.sha256(args.capture.read_bytes()).hexdigest()}", flush=True)
    print(f"\nSaved {args.output} cleanly in {total_elapsed:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
