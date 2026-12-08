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
import hashlib
import json
import math
from pathlib import Path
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

OBSCODES_PATH = DATA / "ObsCodes.txt"
RE = 6378.1363

A1_220 = 5.0e-13
A2_220 = -2.901766637153165e-14

_WORKER_CACHE = {}


# ---------------------------------------------------------------------------
# Time scales, MPC observatory parallax, and IAU 2006 Earth orientation
# ---------------------------------------------------------------------------

def parse_iso_utc_to_jd_utc(iso_str: str) -> float:
    dt = datetime.fromisoformat(iso_str.rstrip("Z")).replace(tzinfo=timezone.utc)
    return 2440587.5 + dt.timestamp() / 86400.0


def leap_seconds_tai_minus_utc(jd_utc: float) -> float:
    if jd_utc >= 2457754.5:  # 2017-01-01
        return 37.0
    if jd_utc >= 2457204.5:  # 2015-07-01
        return 36.0
    if jd_utc >= 2456109.5:  # 2012-07-01
        return 35.0
    if jd_utc >= 2454832.5:  # 2009-01-01
        return 34.0
    if jd_utc >= 2453736.5:  # 2006-01-01
        return 33.0
    return 32.0


def utc_to_tdb_jd(jd_utc: float) -> float:
    tt_jd = jd_utc + (leap_seconds_tai_minus_utc(jd_utc) + 32.184) / 86400.0
    g = math.radians(357.5277233 + 0.9856002831 * (tt_jd - 2451545.0))
    tdb_minus_tt = 0.001657 * math.sin(g) + 0.000014 * math.sin(2.0 * g)
    return tt_jd + tdb_minus_tt / 86400.0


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


def itrs_to_gcrs_matrix(jd_ut1: float, jd_tt: float) -> np.ndarray:
    """IAU 2006/2000A CIO-based ITRS -> GCRS rotation matrix."""
    du = jd_ut1 - 2451545.0
    era = 2.0 * math.pi * ((0.7790572732640 + 1.00273781191135448 * du) % 1.0)
    t = (jd_tt - 2451545.0) / 36525.0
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


def station_gcrs_state(lon_deg: float, cosphi: float, sinphi: float, jd_utc: float, jd_tdb: float):
    re_au = RE / AU
    lon = math.radians(lon_deg)
    r_itrs = re_au * np.array([cosphi * math.cos(lon), cosphi * math.sin(lon), sinphi])
    rot = itrs_to_gcrs_matrix(jd_utc, jd_tdb)
    r_gcrs = rot @ r_itrs
    omega_earth = 2.0 * math.pi * 1.00273781191135448  # rad/day
    # Sidereal spin axis ~ GCRS Z (arcsec polar tilt contributes <1e-5 of v_site)
    v_gcrs = np.array([-omega_earth * r_gcrs[1], omega_earth * r_gcrs[0], 0.0])
    return r_gcrs, v_gcrs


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

def predict_observations(ref: Reference, epoch_jd: float, y0: np.ndarray, obs_specs: list) -> list:
    c_au_d = ref.ephem.CLIGHT * 86400.0 / AU
    jds = [o["jd_tdb"] for o in obs_specs]
    sts = integrate_bidir(ref, epoch_jd, y0, jds)
    preds = []
    for st, o in zip(sts, obs_specs):
        ea = state(ref.ephem.get_particle("Earth", o["jd_tdb"] - ref.ephem.jd_ref))
        r_obs = ea[:3] + np.asarray(o["r_site"], dtype=float)
        v_obs = ea[3:] + np.asarray(o["v_site"], dtype=float)
        r0, v0 = st[:3], st[3:]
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
            # Delay-Doppler: round-trip light-time converted to one-way km, and range-rate km/s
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


def compute_jacobian(ref: Reference, epoch_jd: float, y: np.ndarray, obs_specs: list) -> np.ndarray:
    h = np.array([1e-8, 1e-8, 1e-8, 1e-10, 1e-10, 1e-10], dtype=float)
    n_res = 2 * len(obs_specs)
    jac = np.empty((n_res, 6), dtype=float)
    for j in range(6):
        yp = y.copy()
        ym = y.copy()
        yp[j] += h[j]
        ym[j] -= h[j]
        pp = predict_observations(ref, epoch_jd, yp, obs_specs)
        pm = predict_observations(ref, epoch_jd, ym, obs_specs)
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
) -> dict:
    """Weighted nonlinear least squares via SVD Gauss-Newton + whitened principal-axis polish."""
    ref_od = _as_fixed_step_if_short(ref, obs_specs)

    # Check if we can warm-start from base_fit and take a whitened differential step first (short arcs only)
    jds = [o["jd_tdb"] for o in obs_specs]
    is_short = (max(jds) - min(jds)) <= 30.0
    if is_short and base_fit is not None and base_ref is not None:
        base_od = _as_fixed_step_if_short(base_ref, obs_specs)
        y_start = base_fit["y_hat"].copy()
        L_pol = base_fit["factor"]
        pred_a = predict_observations(base_od, epoch_jd, y_start, obs_specs)
        pred_b = predict_observations(ref_od, epoch_jd, y_start, obs_specs)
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
            pp = predict_observations(ref_od, epoch_jd, y_start + L_pol @ qp, obs_specs)
            pm = predict_observations(ref_od, epoch_jd, y_start + L_pol @ qm, obs_specs)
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
            r0 = compute_residuals(predict_observations(ref_od, epoch_jd, y, obs_specs), obs_specs)
            chi2 = float(np.dot(r0, r0))
            cov_q = vt_q.T @ np.diag(1.0 / (s_q * s_q)) @ vt_q
            cov = L_pol @ cov_q @ L_pol.T
            cov = 0.5 * (cov + cov.T)
            jac_cart = compute_jacobian(ref_od, epoch_jd, y, obs_specs)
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
            }
        y_init = y

    y = np.asarray(y_init, dtype=float).copy()
    lam = 0.0
    r0 = compute_residuals(predict_observations(ref_od, epoch_jd, y, obs_specs), obs_specs)
    chi2 = float(np.dot(r0, r0))

    iters = 0
    for it in range(max_iter):
        iters = it + 1
        jac = compute_jacobian(ref_od, epoch_jd, y, obs_specs)
        col_scales = np.maximum(np.linalg.norm(jac, axis=0), 1e-12)
        jac_sc = jac / col_scales
        u_mat, s_vals, vt_mat = np.linalg.svd(jac_sc, full_matrices=False)
        s_eff = (s_vals / (s_vals * s_vals + lam)) if lam > 0.0 else (1.0 / s_vals)
        dy = -(vt_mat.T @ ((u_mat.T @ r0) * s_eff)) / col_scales

        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.1):
            y_try = y + alpha * dy
            r_try = compute_residuals(predict_observations(ref_od, epoch_jd, y_try, obs_specs), obs_specs)
            chi2_try = float(np.dot(r_try, r_try))
            if chi2_try <= chi2 + 1e-10:
                y, r0, chi2 = y_try, r_try, chi2_try
                lam = max(0.0, lam * 0.3)
                accepted = True
                break
        if not accepted:
            lam = 1e-4 if lam == 0.0 else lam * 10.0
            continue
        if float(np.linalg.norm(jac @ (alpha * dy))) < 1e-4 and it >= 1:
            break

    # Whitened principal-axis polish (short arcs only; on long arcs Cartesian FD is well-conditioned)
    jac = compute_jacobian(ref_od, epoch_jd, y, obs_specs)
    col_scales = np.maximum(np.linalg.norm(jac, axis=0), 1e-12)
    _, s_vals, vt_mat = np.linalg.svd(jac / col_scales, full_matrices=False)
    cov = (vt_mat.T @ np.diag(1.0 / (s_vals * s_vals)) @ vt_mat) / np.outer(col_scales, col_scales)
    cov = 0.5 * (cov + cov.T)
    if is_short:
        L_pol = align_factor_along_a0(cov, grad_helio_a(y, sun_state, mu_sun), ref_factor=ref_factor)
        h_q = 0.02
        for _ in range(3):
            r0 = compute_residuals(predict_observations(ref_od, epoch_jd, y, obs_specs), obs_specs)
            jac_q = np.empty((len(r0), 6), dtype=float)
            for k in range(6):
                qp = np.zeros(6); qp[k] = h_q
                qm = np.zeros(6); qm[k] = -h_q
                pp = predict_observations(ref_od, epoch_jd, y + L_pol @ qp, obs_specs)
                pm = predict_observations(ref_od, epoch_jd, y + L_pol @ qm, obs_specs)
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
        cov_q = vt_q.T @ np.diag(1.0 / (s_q * s_q)) @ vt_q
        cov = L_pol @ cov_q @ L_pol.T
        cov = 0.5 * (cov + cov.T)

    r0 = compute_residuals(predict_observations(ref_od, epoch_jd, y, obs_specs), obs_specs)
    chi2 = float(np.dot(r0, r0))

    jac_cart = compute_jacobian(ref_od, epoch_jd, y, obs_specs)
    col_scales = np.maximum(np.linalg.norm(jac_cart, axis=0), 1e-12)
    _, s_vals, _ = np.linalg.svd(jac_cart / col_scales, full_matrices=False)

    eigs = np.linalg.eigvalsh(cov)
    if not np.all(eigs > 0.0) or not np.isfinite(cov).all():
        raise ArithmeticError(f"Non-positive-definite covariance matrix: min eig={eigs.min()}")
    cond_scaled = float((s_vals[0] / s_vals[-1]) ** 2)
    cond_raw = float(eigs[-1] / eigs[0])

    ga = grad_helio_a(y, sun_state, mu_sun)
    factor = align_factor_along_a0(cov, ga, ref_factor=ref_factor)
    sig_a_m = float(math.sqrt(max(0.0, float(ga @ cov @ ga))) * AU * 1000.0)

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
        "cond_fisher_scaled": cond_scaled,
        "cond_cov_raw": cond_raw,
        "min_eig_cov": float(eigs[0]),
        "max_asym_cov": float(np.max(np.abs(cov - cov.T))),
        "iterations": iters,
    }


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
        out.append((bool(res["hit"]), bool(res["preimpact"]), res["score_km"]))
    return out


def evaluate_draws_parallel(pool, profile, epoch_jd, y_hat, factor, window, jd_origin, z_draws, workers):
    chunks = np.array_split(z_draws, max(1, workers))
    tasks = [(profile, epoch_jd, y_hat, factor, window, jd_origin, c) for c in chunks if len(c)]
    rows = []
    for part in pool.map(_worker_eval_draws, tasks):
        rows.extend(part)
    hits = np.array([r[0] for r in rows], dtype=bool)
    preimpacts = int(sum(1 for r in rows if r[1]))
    scores = [r[2] for r in rows]
    return hits, preimpacts, scores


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
    return z_draws, weights, {"sig_perp": sig_perp, "comp_weights": comp_weights}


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


def inject_synthetic_noise(ref_true: Reference, epoch_jd: float, y_true: np.ndarray, obs_specs: list, seed: int) -> list:
    clean = predict_observations(ref_true, epoch_jd, y_true, obs_specs)
    rng = np.random.default_rng(seed)
    noisy_specs = []
    for o, (v1, v2) in zip(obs_specs, clean):
        item = dict(o)
        if o["kind"] == "optical":
            # dRA = noise_ra / cos(dec)
            dec_noisy = v2 + rng.normal(0.0, o["sig2"])
            ra_noisy = (v1 + rng.normal(0.0, o["sig1"]) / max(0.05, math.cos(v2))) % (2.0 * math.pi)
            item["val1"] = float(ra_noisy)
            item["val2"] = float(dec_noisy)
        else:
            item["val1"] = float(v1 + rng.normal(0.0, o["sig1"]))
            item["val2"] = float(v2 + rng.normal(0.0, o["sig2"]))
        noisy_specs.append(item)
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
            # Space exposures 15 minutes apart; UTC ~ TDB - 65.184 s
            jd_tdb = float(epoch_jd + dt_day + (m - 1) * (15.0 / 1440.0))
            jd_utc = jd_tdb - (33.0 + 32.184) / 86400.0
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
        lon_deg, cphi, sphi = obscodes.get(stn, (293.247, 0.9495, 0.3132))
        jd_tdb = float(epoch_jd + dt_rad)
        jd_utc = jd_tdb - (33.0 + 32.184) / 86400.0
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
) -> dict:
    print(f"\n=== {regime_id}: {title} ===", flush=True)
    m_true = build_model(truth_profile, jd_origin=jd_origin, strict=False)
    sun = state(m_true.ephem.get_particle("Sun", epoch_jd - m_true.ephem.jd_ref))
    mu_sun = m_true.ephem.get_particle("Sun", epoch_jd - m_true.ephem.jd_ref).m
    a_true_au = helio_a_from_bary(y_true, sun, mu_sun)

    obs_specs = inject_synthetic_noise(m_true, epoch_jd, y_true, obs_specs_clean, noise_seed)

    # Fit truth profile first to obtain reference transverse basis for consistent alignment
    fits = {}
    t_fit0 = perf_counter()
    fits[truth_profile] = fit_wls(m_true, epoch_jd, y_true, obs_specs, sun, mu_sun, ref_factor=None)
    ref_factor = fits[truth_profile]["factor"]
    for prof in profiles_needed:
        if prof == truth_profile:
            continue
        mod = build_model(prof, jd_origin=jd_origin, strict=False)
        fits[prof] = fit_wls(
            mod, epoch_jd, y_true, obs_specs, sun, mu_sun,
            ref_factor=ref_factor, base_fit=fits[truth_profile], base_ref=m_true,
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
        }

    # Evaluate transitions with keyhole bracket caching
    kh_cache = {}
    transition_results = {}
    for idx_t, (prof_a, prof_b) in enumerate(transitions):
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
        kappa_od = 1.0 - abs(da_refit_net_m) / abs(da_frozen_m)

        dz_frozen = kh_b_frozen["center_z0"] - kh_a["center_z0"]
        dz_refit = kh_b_refit["center_z0"] - kh_a["center_z0"]
        kappa_od_z0 = 1.0 - abs(dz_refit) / abs(dz_frozen)

        # Latent-coupled N=256 draws z ~ q(z) comparing frozen vs refitted posteriors
        z_draws, weights, mix_meta = build_defensive_mixture_draws(
            [kh_a, kh_b_frozen, kh_b_refit], n_draws=n_draws, seed=draw_seed + 100 * idx_t
        )
        hits_a, pre_a, _ = evaluate_draws_parallel(pool, prof_a, epoch_jd, fa["y_hat"], fa["factor"], window, jd_origin, z_draws, workers)
        hits_b_frozen, pre_bf, _ = evaluate_draws_parallel(pool, prof_b, epoch_jd, fa["y_hat"], fa["factor"], window, jd_origin, z_draws, workers)
        hits_b_refit, pre_br, _ = evaluate_draws_parallel(pool, prof_b, epoch_jd, fb["y_hat"], fb["factor"], window, jd_origin, z_draws, workers)

        rep_frozen = transition_report(hits_a, hits_b_frozen, weights, max_weight=10.5)
        rep_refit = transition_report(hits_a, hits_b_refit, weights, max_weight=10.5)

        tkey = f"{prof_a}_to_{prof_b}"
        print(
            f"  [{tkey}] dA_frozen={da_frozen_m:+9.2f} m, dA_OD={da_od_shift_m:+9.2f} m, "
            f"dA_net={da_refit_net_m:+9.2f} m -> kappa_OD={kappa_od:+.4f} (z0: {kappa_od_z0:+.4f}) | "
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
            "kappa_od": float(kappa_od),
            "delta_z0_frozen": float(dz_frozen),
            "delta_z0_refit": float(dz_refit),
            "kappa_od_z0": float(kappa_od_z0),
            "mixture_meta": mix_meta,
            "preimpacts": {"a": pre_a, "b_frozen": pre_bf, "b_refitted": pre_br},
            "paired_frozen": rep_frozen,
            "paired_refitted": rep_refit,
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


def validate_real_ades(obscodes: dict) -> dict:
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
        fit = fit_wls(mod, sol.epoch, y_sbdb, obs_specs, sun, mu_sun)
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
    args = parser.parse_args()

    t_start = perf_counter()
    verify_fixtures()
    require_assets()
    obscodes = load_obscodes(OBSCODES_PATH)

    # 1. Real MPC ADES astrometry validation
    real_ades_check = validate_real_ades(obscodes)
    if args.validation_only:
        save_json(args.output, {"real_ades_validation": real_ades_check})
        return
    calibration = read_calibration()

    # 2. Construct exact ground-truth keyhole orbits for all 4 regimes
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
        )

    total_elapsed = perf_counter() - t_start
    result = {
        "experiment": "Track W2-D1: Joint Orbit Determination & Propagation Turnover (kappa_OD)",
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
        "regimes": {
            "A_1d_2026_OS": reg_a,
            "B_12d_2013_GM3": reg_b,
            "C_180d_Apophis": reg_c,
            "D_1500d_radar_Apophis": reg_d,
        },
    }
    save_json(args.output, result)
    print(f"\nSaved {args.output} cleanly in {total_elapsed:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
