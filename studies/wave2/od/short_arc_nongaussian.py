"""Track W2-D2: Non-Gaussian Short-Arc Posteriors (Rubin / LSST Regime).

Implements:
  1. Exact attributable coordinate mapping (alpha, delta, alphadot, deltadot, rho, rdot) <-> (r_SSB, v_SSB)
     at midpoint epoch t_mid using ASSIST DE441, exact analytical Jacobian determinant
     |det d(A, rho, rdot) / dx0| = 1 / (rho^4 cos^2(delta)) verified against central finite differences
     (< 1e-8), and closed-form Admissible Region bounds (rho > 0, E_helio < 0).
  2. Case 1 (Controlled synthetic Rubin X05 1-day direct impactor with known ground truth):
     - Part 1A: 64 independent observation-noise trials comparing linear Gaussian epoch covariance
       p_Gauss vs exact astrometric likelihood p_exact(x0 | y_obs) sampled in (A, rho, rdot) via
       self-normalized defensive IS (parameter bias, RMSE, empirical 95% CI coverage, impact shift).
     - Part 1B: 64 independent defensive-IS Monte Carlo replicates against a high-precision N_ref=4096
       reference evaluation P_exact,ref to verify IS unbiasedness and empirical 95% CI coverage.
  3. Case 2 (2026 OS 1-day arc, 2026 -> 2036):
     - Fits 12 topocentric exposures over 1.0 d at stations F52, T12, T14 (comparing real MPC ADES in
       2026_OS_ades.json with ObsCodes.txt AND exact Horizon-consistent synthetic astrometry on the same
       cadence matching 2026_OS_sbdb.json nominal elements & covariance to < 5%).
     - Samples N = 512 clones via self-normalized defensive IS in (A, rho, rdot) under ASSIST DE441
       (solar vs gravity_mission, plus 64-clone strict epsilon=1e-10 audit).
     - Computes exact two-factor paired decomposition:
         Delta P_total = Delta P_posterior(non-Gaussian) + Delta P_dynamics(solar -> mission)
       verified to < 1e-15, with directional turnover masses (a, b, F, Delta) for each factor.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.special import gammaln, logsumexp

from orbit_encounter_lab.apophis_forces_native import apply_gate
from orbit_encounter_lab.assist_reference import state
from orbit_encounter_lab.assets import digest, require_assets
from orbit_encounter_lab.model_paths import AU, PLANETS, jd
from orbit_encounter_lab.modern_sbdb import Solution

from ..cpu.encounter import classify_state
from ..cpu.reference import Reference
from .inputs import DATA, read_calibration, verify_fixtures

RE = 6378.1363

ARCSEC_PER_RAD = 206264.80624709636
OS_FLYBY_ORIGIN = jd(2026, 8, 2)
OS_TARGET_CENTER = jd(2036, 8, 3) + 0.5
OS_WINDOW = (OS_TARGET_CENTER - 35.0, OS_TARGET_CENTER + 35.0)

_WORKER_MODELS = {}


def get_model(profile, strict=False, jd_origin=OS_FLYBY_ORIGIN):
    key = (profile, bool(strict), float(jd_origin))
    if key in _WORKER_MODELS:
        return _WORKER_MODELS[key]
    eps = 1e-10 if strict else 1e-9
    base = "solar" if profile == "solar" else "full"
    ref = Reference(
        epsilon=eps,
        profile=base,
        planets=PLANETS,
        adaptive_mode="global",
        jd_origin=jd_origin,
    )
    if profile == "solar":
        ref.forces = ["SUN", "PLANETS", "GR_SIMPLE"]
    elif profile == "gravity_mission":
        apply_gate(ref, pole_of_date=True)
        ref.forces = ["SUN", "PLANETS", "ASTEROIDS", "EARTH_HARMONICS", "GR_EIH"]
    else:
        raise ValueError(f"Unknown profile {profile}")
    _WORKER_MODELS[key] = ref
    return ref


def parse_obscodes(path, codes):
    want = set(codes)
    out = {}
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        if len(line) >= 30 and line[:3] in want:
            out[line[:3]] = (
                float(line[4:13]),
                float(line[13:21]),
                float(line[21:30]),
            )
    missing = want - set(out)
    if missing:
        raise KeyError(f"Missing observatory codes in {path}: {sorted(missing)}")
    return out


def iso_to_jd_utc(iso_str):
    dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
    sec = (dt - datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)).total_seconds()
    return 2451545.0 + sec / 86400.0


def utc_to_tdb_jd(jd_utc):
    # TAI - UTC = 37 s (since 2017-01-01), TT - TAI = 32.184 s
    jd_tt = jd_utc + 69.184 / 86400.0
    t_cent = (jd_tt - 2451545.0) / 36525.0
    g = math.radians(357.5277233 + 35999.05034 * t_cent)
    tdb_minus_tt = 0.001657 * math.sin(g) + 0.000014 * math.sin(2.0 * g)
    return jd_tt + tdb_minus_tt / 86400.0, jd_tt


def itrs_to_gcrf_pos(xyz_earth_radii, jd_ut1, jd_tt, au_km):
    du = jd_ut1 - 2451545.0
    era = 2.0 * math.pi * (0.7790572732640 + 1.00273781191135448 * du)
    c, s = math.cos(era), math.sin(era)
    x_cirs = c * xyz_earth_radii[0] - s * xyz_earth_radii[1]
    y_cirs = s * xyz_earth_radii[0] + c * xyz_earth_radii[1]
    z_cirs = xyz_earth_radii[2]

    t_cent = (jd_tt - 2451545.0) / 36525.0
    arcsec = math.pi / (180.0 * 3600.0)
    x_cip = (-0.016617 + 2004.191898 * t_cent - 0.4297829 * t_cent * t_cent) * arcsec
    y_cip = (-0.006951 - 0.025896 * t_cent - 22.4072747 * t_cent * t_cent) * arcsec
    om = math.radians(125.04452 - 1934.136261 * t_cent)
    x_cip += (-17.20 * math.sin(om) * arcsec) * math.sin(math.radians(23.4392911))
    y_cip += 9.20 * math.cos(om) * arcsec

    xg = (1.0 - 0.5 * x_cip * x_cip) * x_cirs - 0.5 * x_cip * y_cip * y_cirs + x_cip * z_cirs
    yg = -0.5 * x_cip * y_cip * x_cirs + (1.0 - 0.5 * y_cip * y_cip) * y_cirs + y_cip * z_cirs
    zg = -x_cip * x_cirs - y_cip * y_cirs + (1.0 - 0.5 * (x_cip * x_cip + y_cip * y_cip)) * z_cirs
    return np.array([xg, yg, zg]) * (6378.1366 / au_km)


def attr_to_cart(xi, obs_ref_state):
    ra, dec, radot, decdot, rho, rdot = xi
    cd, sd = math.cos(dec), math.sin(dec)
    ca, sa = math.cos(ra), math.sin(ra)
    u = np.array([cd * ca, cd * sa, sd])
    u_a = np.array([-cd * sa, cd * ca, 0.0])
    u_d = np.array([-sd * ca, -sd * sa, cd])
    r = obs_ref_state[:3] + rho * u
    v = obs_ref_state[3:] + rdot * u + rho * (radot * u_a + decdot * u_d)
    return np.concatenate([r, v])


def cart_to_attr(x, obs_ref_state):
    rel = x - obs_ref_state
    r, v = rel[:3], rel[3:]
    rho = float(np.linalg.norm(r))
    u = r / rho
    dec = math.asin(max(-1.0, min(1.0, float(u[2]))))
    ra = math.atan2(u[1], u[0]) % (2.0 * math.pi)
    cd, sd = math.cos(dec), math.sin(dec)
    ca, sa = math.cos(ra), math.sin(ra)
    u_a = np.array([-cd * sa, cd * ca, 0.0])
    u_d = np.array([-sd * ca, -sd * sa, cd])
    rdot = float(v @ u)
    radot = float(v @ u_a) / (rho * cd * cd)
    decdot = float(v @ u_d) / rho
    return np.array([ra, dec, radot, decdot, rho, rdot])


def inv_jacobian_det_analytic(xi):
    """Exact |det d(A, rho, rdot) / dx0| = 1 / (rho^4 cos^2(dec))."""
    return 1.0 / (float(xi[4]) ** 4 * math.cos(float(xi[1])) ** 2)


def admissible_rdot_bounds(xi_4, rho, obs_ref_state, sun_state, mu_sun):
    """Closed-form Admissible Region rdot bounds for rho > 0 and E_helio < 0."""
    if rho <= 0.0:
        return None
    ra, dec, radot, decdot = xi_4
    cd, sd = math.cos(dec), math.sin(dec)
    ca, sa = math.cos(ra), math.sin(ra)
    u = np.array([cd * ca, cd * sa, sd])
    u_a = np.array([-cd * sa, cd * ca, 0.0])
    u_d = np.array([-sd * ca, -sd * sa, cd])

    r_helio = (obs_ref_state[:3] - sun_state[:3]) + rho * u
    r_h = float(np.linalg.norm(r_helio))
    v_trans = (obs_ref_state[3:] - sun_state[3:]) + rho * (radot * u_a + decdot * u_d)
    b1 = float(v_trans @ u)
    c1 = float(v_trans @ v_trans)
    disc = b1 * b1 - c1 + 2.0 * mu_sun / r_h
    if disc <= 0.0:
        return None
    sd_val = math.sqrt(disc)
    return (-b1 - sd_val, -b1 + sd_val)


def helio_energy_ae(x_bary, sun_state, mu_sun):
    r = x_bary[:3] - sun_state[:3]
    v = x_bary[3:] - sun_state[3:]
    rmag = float(np.linalg.norm(r))
    v2 = float(v @ v)
    energy = 0.5 * v2 - mu_sun / rmag
    a = -0.5 * mu_sun / energy if energy != 0.0 else float("inf")
    h = np.cross(r, v)
    e = float(np.linalg.norm(np.cross(v, h) / mu_sun - r / rmag))
    return energy, a, e


def predict_astrometry(model, t_mid, x_mid, t_obs_tdb, obs_ssbs, c_auday, obs_ref_mid, fast=True):
    t_lo = float(np.min(t_obs_tdb)) - 0.02
    sim_b, _ = model.setup(t_mid - model.ephem.jd_ref, x_mid)
    sim_b.integrate(t_lo - model.ephem.jd_ref)
    x_lo = state(sim_b.particles[0])
    n_obs = len(t_obs_tdb)
    if fast:
        rho0 = max(1e-5, float(np.linalg.norm(x_mid[:3] - obs_ref_mid[:3])))
        tau0 = rho0 / c_auday
        t_em0 = t_obs_tdb - tau0
        order = np.argsort(t_em0)
        sts = np.zeros((n_obs, 6))
        sts[order] = model.states(t_lo, x_lo, t_em0[order])
        ras, decs = np.empty(n_obs), np.empty(n_obs)
        for i in range(n_obs):
            pos, vel = sts[i, :3], sts[i, 3:]
            tau = tau0
            for _ in range(2):
                rv = pos - vel * (tau - tau0) - obs_ssbs[i]
                rho = float(np.linalg.norm(rv))
                tau = rho / c_auday
            u = rv / rho
            ras[i] = math.atan2(u[1], u[0]) % (2.0 * math.pi)
            decs[i] = math.asin(max(-1.0, min(1.0, float(u[2]))))
        return ras, decs

    taus = np.full(n_obs, float(np.linalg.norm(x_mid[:3] - obs_ref_mid[:3])) / c_auday)
    for _ in range(3):
        t_em = t_obs_tdb - taus
        order = np.argsort(t_em)
        sts = np.zeros((n_obs, 6))
        sts[order] = model.states(t_lo, x_lo, t_em[order])
        ras, decs = np.empty(n_obs), np.empty(n_obs)
        for i in range(n_obs):
            rv = sts[i, :3] - obs_ssbs[i]
            rho = float(np.linalg.norm(rv))
            taus[i] = rho / c_auday
            u = rv / rho
            ras[i] = math.atan2(u[1], u[0]) % (2.0 * math.pi)
            decs[i] = math.asin(max(-1.0, min(1.0, float(u[2]))))
    return ras, decs


def residuals_vec(ras, decs, ra_obs, dec_obs, sig_ra, sig_dec):
    n = len(ra_obs)
    out = np.empty(2 * n)
    for i in range(n):
        dra = ((ras[i] - ra_obs[i] + math.pi) % (2.0 * math.pi) - math.pi) * math.cos(dec_obs[i]) * ARCSEC_PER_RAD
        ddec = (decs[i] - dec_obs[i]) * ARCSEC_PER_RAD
        out[2 * i] = dra / sig_ra[i]
        out[2 * i + 1] = ddec / sig_dec[i]
    return out


def cov_from_jac(J):
    _, s, vt = np.linalg.svd(J, full_matrices=False)
    cov = (vt.T / (s * s)) @ vt
    return 0.5 * (cov + cov.T)


def mvt_logpdf(z, df=8.0, scale=1.0):
    d = z.shape[-1]
    r2 = np.sum((z / scale) ** 2, axis=-1)
    c = gammaln(0.5 * (df + d)) - gammaln(0.5 * df) - 0.5 * d * math.log(df * math.pi) - d * math.log(scale)
    return c - 0.5 * (df + d) * np.log1p(r2 / df)


def mvn_logpdf_chol(x, mean, chol):
    diff = x - mean
    if diff.ndim == 1:
        y = np.linalg.solve(chol, diff)
        quad = float(y @ y)
    else:
        y = np.linalg.solve(chol, diff.T).T
        quad = np.einsum("ij,ij->i", y, y)
    d = mean.shape[0]
    log_det = float(np.sum(np.log(np.diag(chol))))
    return -0.5 * (d * math.log(2.0 * math.pi) + 2.0 * log_det + quad)


def weighted_quantile_ci(vals, weights):
    order = np.argsort(vals)
    v_s = vals[order]
    w_s = weights[order]
    cdf = np.cumsum(w_s)
    cdf = cdf / cdf[-1]
    # Midpoint CDF interpolation for unbiased discrete quantiles
    mid_cdf = cdf - 0.5 * w_s
    q025 = float(np.interp(0.025, mid_cdf, v_s))
    q500 = float(np.interp(0.500, mid_cdf, v_s))
    q975 = float(np.interp(0.975, mid_cdf, v_s))
    mean = float(np.sum(weights * vals))
    var = float(np.sum(weights * (vals - mean) ** 2))
    return mean, math.sqrt(max(0.0, var)), (q025, q500, q975)


def stratified_is_estimate(raw_w, values, n_bulk):
    """Self-normalized IS mean and stratified delta-method SE."""
    w_sum = float(np.sum(raw_w))
    w = raw_w / w_sum
    est = float(np.sum(w * values))
    r = w * (values - est)
    n_tot = len(w)
    n_kh = n_tot - n_bulk
    var_bulk = n_bulk * float(np.var(r[:n_bulk], ddof=1)) if n_bulk > 1 else 0.0
    var_kh = n_kh * float(np.var(r[n_bulk:], ddof=1)) if n_kh > 1 else 0.0
    se = math.sqrt(max(0.0, var_bulk + var_kh))
    ess = 1.0 / float(np.sum(w * w))
    return est, se, ess, w


def directional_mass_report(m_before, m_after, w_norm_before, w_norm_after, n_bulk):
    """Exact directional decomposition (a, b, c, F, Delta) for arbitrary paired mass vectors."""
    loss_i = np.maximum(0.0, m_before - m_after)
    gain_i = np.maximum(0.0, m_after - m_before)
    shared_i = np.minimum(m_before, m_after)
    turn_i = loss_i + gain_i
    net_i = gain_i - loss_i

    p_before = float(np.sum(m_before))
    p_after = float(np.sum(m_after))
    a_val = float(np.sum(loss_i))
    b_val = float(np.sum(gain_i))
    c_val = float(np.sum(shared_i))
    f_val = float(np.sum(turn_i))
    d_val = float(np.sum(net_i))

    # Stratified SE for self-normalized difference / mass components
    n_tot = len(m_before)
    n_kh = n_tot - n_bulk

    def strat_se(vec):
        vb = n_bulk * float(np.var(vec[:n_bulk], ddof=1)) if n_bulk > 1 else 0.0
        vk = n_kh * float(np.var(vec[n_bulk:], ddof=1)) if n_kh > 1 else 0.0
        return math.sqrt(max(0.0, vb + vk))

    # Linearized SE accounting for self-normalization when applicable
    r_before = m_before - p_before * w_norm_before
    r_after = m_after - p_after * w_norm_after
    r_net = r_after - r_before

    return {
        "before": {"value": p_before, "se": strat_se(r_before)},
        "after": {"value": p_after, "se": strat_se(r_after)},
        "loss_a": {"value": a_val, "se": strat_se(loss_i)},
        "gain_b": {"value": b_val, "se": strat_se(gain_i)},
        "shared_c": {"value": c_val, "se": strat_se(shared_i)},
        "turnover_F": {"value": f_val, "se": strat_se(turn_i)},
        "net_Delta": {"value": d_val, "se": strat_se(r_net)},
        "identity_err_F_minus_a_plus_b": abs(f_val - (a_val + b_val)),
        "identity_err_Delta_minus_b_minus_a": abs(d_val - (b_val - a_val)),
        "identity_err_Delta_minus_after_minus_before": abs(d_val - (p_after - p_before)),
    }


def cart_to_kepler(x_bary, sun_st, mu_sun, epoch_jd):
    r = x_bary[:3] - sun_st[:3]
    v = x_bary[3:] - sun_st[3:]
    eps = math.radians(84381.448 / 3600.0)
    ce, se = math.cos(eps), math.sin(eps)
    re = np.array([r[0], ce * r[1] + se * r[2], -se * r[1] + ce * r[2]])
    ve = np.array([v[0], ce * v[1] + se * v[2], -se * v[1] + ce * v[2]])
    rmag = float(np.linalg.norm(re))
    v2 = float(ve @ ve)
    h = np.cross(re, ve)
    hmag = float(np.linalg.norm(h))
    inc = math.degrees(math.acos(max(-1.0, min(1.0, float(h[2] / hmag)))))
    n_vec = np.array([-h[1], h[0], 0.0])
    nmag = float(np.linalg.norm(n_vec))
    node = math.degrees(math.atan2(n_vec[1], n_vec[0])) % 360.0
    e_vec = np.cross(ve, h) / mu_sun - re / rmag
    e = float(np.linalg.norm(e_vec))
    peri = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(n_vec, e_vec) / (nmag * e))))))
    if e_vec[2] < 0.0:
        peri = 360.0 - peri
    a = 1.0 / (2.0 / rmag - v2 / mu_sun)
    q = a * (1.0 - e)
    nu = math.acos(max(-1.0, min(1.0, float(np.dot(e_vec, re) / (e * rmag)))))
    if np.dot(re, ve) < 0.0:
        nu = -nu
    ecc_anom = 2.0 * math.atan(math.sqrt((1.0 - e) / (1.0 + e)) * math.tan(0.5 * nu))
    mean_anom = ecc_anom - e * math.sin(ecc_anom)
    n_rad = math.sqrt(mu_sun / (a ** 3))
    tp = epoch_jd - mean_anom / n_rad
    return np.array([e, q, tp, node, peri, inc])


# ---------------------------------------------------------------------------
# Step 1: Verification of Attributable Map, Analytical Jacobian & AR Bounds
# ---------------------------------------------------------------------------

def verify_step1():
    m = get_model("gravity_mission", strict=False)
    sol = Solution.from_file(DATA / "2026_OS_sbdb.json")
    sun_ep = state(m.ephem.get_particle("Sun", sol.epoch - m.ephem.jd_ref))
    mu_sun = m.ephem.get_particle("Sun", sol.epoch - m.ephem.jd_ref).m
    x_ep = sol.heliocentric(sol.mean, mu_sun) + sun_ep

    t_mid = 2461241.400953317
    sim, _ = m.setup(sol.epoch - m.ephem.jd_ref, x_ep)
    sim.integrate(t_mid - m.ephem.jd_ref)
    x_mid = state(sim.particles[0])
    ea_mid = state(m.ephem.get_particle("Earth", t_mid - m.ephem.jd_ref))
    sun_mid = state(m.ephem.get_particle("Sun", t_mid - m.ephem.jd_ref))
    mu_mid = m.ephem.get_particle("Sun", t_mid - m.ephem.jd_ref).m

    xi = cart_to_attr(x_mid, ea_mid)
    x_rt = attr_to_cart(xi, ea_mid)
    roundtrip_err = float(np.linalg.norm(x_rt - x_mid))

    # Central finite difference Jacobian d(A, rho, rdot) / dx0
    J_inv = np.zeros((6, 6))
    eps_x = 1e-7
    for j in range(6):
        dx = np.zeros(6)
        dx[j] = eps_x
        J_inv[:, j] = (cart_to_attr(x_mid + dx, ea_mid) - cart_to_attr(x_mid - dx, ea_mid)) / (2.0 * eps_x)
    det_fd_inv = abs(float(np.linalg.det(J_inv)))
    det_ana_inv = inv_jacobian_det_analytic(xi)
    rel_err_inv = abs(det_fd_inv - det_ana_inv) / det_ana_inv

    # Also check forward Jacobian det d(x0) / d(A, rho, rdot) = rho^4 cos^2(dec)
    J_fwd = np.zeros((6, 6))
    steps_xi = np.array([1e-7, 1e-7, 1e-7, 1e-7, 1e-6, 1e-6])
    for j in range(6):
        dxi = np.zeros(6)
        dxi[j] = steps_xi[j]
        J_fwd[:, j] = (attr_to_cart(xi + dxi, ea_mid) - attr_to_cart(xi - dxi, ea_mid)) / (2.0 * steps_xi[j])
    det_fd_fwd = abs(float(np.linalg.det(J_fwd)))
    det_ana_fwd = 1.0 / det_ana_inv
    rel_err_fwd = abs(det_fd_fwd - det_ana_fwd) / det_ana_fwd

    # Admissible Region boundary check
    rdot_bounds = admissible_rdot_bounds(xi[:4], xi[4], ea_mid, sun_mid, mu_mid)
    assert rdot_bounds is not None
    en_lo, _, _ = helio_energy_ae(attr_to_cart(np.r_[xi[:5], rdot_bounds[0]], ea_mid), sun_mid, mu_mid)
    en_hi, _, _ = helio_energy_ae(attr_to_cart(np.r_[xi[:5], rdot_bounds[1]], ea_mid), sun_mid, mu_mid)
    en_nom, a_nom, e_nom = helio_energy_ae(x_mid, sun_mid, mu_mid)

    return {
        "roundtrip_cartesian_err": roundtrip_err,
        "inv_jacobian_det_analytic": det_ana_inv,
        "inv_jacobian_det_central_fd": det_fd_inv,
        "inv_jacobian_rel_err": rel_err_inv,
        "fwd_jacobian_det_analytic": det_ana_fwd,
        "fwd_jacobian_det_central_fd": det_fd_fwd,
        "fwd_jacobian_rel_err": rel_err_fwd,
        "admissible_region_check": {
            "rho_au": float(xi[4]),
            "rdot_au_d": float(xi[5]),
            "rdot_bounds_au_d": [float(rdot_bounds[0]), float(rdot_bounds[1])],
            "energy_at_nominal": float(en_nom),
            "energy_at_lower_bound": float(en_lo),
            "energy_at_upper_bound": float(en_hi),
            "a_nominal_au": a_nom,
            "e_nominal": e_nom,
        },
    }


# ---------------------------------------------------------------------------
# Step 2: Case 1 — Controlled Synthetic 1-Day Rubin Impactor (64 Trials)
# ---------------------------------------------------------------------------

def case1_setup():
    m = get_model("solar", strict=False)
    c_auday = m.ephem.CLIGHT * 86400.0 / m.ephem.AU
    t_mid = jd(2026, 7, 1)
    t_imp = t_mid + 35.0
    ea_imp = state(m.ephem.get_particle("Earth", t_imp - m.ephem.jd_ref))
    v_rel = np.array([-13.0, 11.0, 3.5]) * 86400.0 / AU
    r_off = np.array([0.0, 0.0, 1.0])
    r_off = r_off - v_rel * ((r_off @ v_rel) / (v_rel @ v_rel))
    r_off = r_off * (0.75 * RE / AU / np.linalg.norm(r_off))
    x_imp = np.concatenate([ea_imp[:3] + r_off, ea_imp[3:] + v_rel])

    sim, _ = m.setup(t_imp - m.ephem.jd_ref, x_imp)
    sim.integrate(t_mid - m.ephem.jd_ref)
    x_true = state(sim.particles[0])
    ea_mid = state(m.ephem.get_particle("Earth", t_mid - m.ephem.jd_ref))
    sun_mid = state(m.ephem.get_particle("Sun", t_mid - m.ephem.jd_ref))
    mu_sun = m.ephem.get_particle("Sun", t_mid - m.ephem.jd_ref).m

    t_obs = t_mid + np.linspace(-0.15, 0.15, 6)
    obscodes = parse_obscodes(DATA / "ObsCodes.txt", ["X05"])
    lon_deg, rc, rs = obscodes["X05"]
    lon = math.radians(lon_deg)
    xyz_re = np.array([rc * math.cos(lon), rc * math.sin(lon), rs])
    obs_ssbs = []
    for t in t_obs:
        obs_geo = itrs_to_gcrf_pos(xyz_re, t - 69.184 / 86400.0, t, m.ephem.AU)
        ea_t = state(m.ephem.get_particle("Earth", t - m.ephem.jd_ref))
        obs_ssbs.append(ea_t[:3] + obs_geo)
    obs_ssbs = np.array(obs_ssbs)

    ra_true, dec_true = predict_astrometry(m, t_mid, x_true, t_obs, obs_ssbs, c_auday, ea_mid, fast=False)
    xi_true = cart_to_attr(x_true, ea_mid)
    _, a_true, e_true = helio_energy_ae(x_true, sun_mid, mu_sun)

    return {
        "t_mid": t_mid,
        "t_imp": t_imp,
        "x_true": x_true,
        "xi_true": xi_true,
        "a_true": a_true,
        "e_true": e_true,
        "ea_mid": ea_mid,
        "ea_imp": ea_imp,
        "sun_mid": sun_mid,
        "mu_sun": mu_sun,
        "t_obs": t_obs,
        "obs_ssbs": obs_ssbs,
        "ra_true": ra_true,
        "dec_true": dec_true,
        "sig_arcsec": 0.35,
        "c_auday": c_auday,
    }


def _fit_and_build_case1_proposal(m, cfg, ra_obs, dec_obs):
    t_mid, t_imp = cfg["t_mid"], cfg["t_imp"]
    ea_mid = cfg["ea_mid"]
    t_obs, obs_ssbs = cfg["t_obs"], cfg["obs_ssbs"]
    sig = np.full(len(t_obs), cfg["sig_arcsec"])
    c_auday = cfg["c_auday"]

    def res_xi(xi):
        ras, decs = predict_astrometry(
            m, t_mid, attr_to_cart(xi, ea_mid), t_obs, obs_ssbs, c_auday, ea_mid, fast=True
        )
        return residuals_vec(ras, decs, ra_obs, dec_obs, sig, sig)

    ls = least_squares(res_xi, cfg["xi_true"], jac="3-point", diff_step=1e-6, xtol=1e-11, ftol=1e-11)
    xi_hat = ls.x
    x_hat = attr_to_cart(xi_hat, ea_mid)
    chi2_0 = float(np.sum(ls.fun ** 2))

    steps_xi = np.array([1e-8, 1e-8, 1e-8, 1e-8, 1e-6, 1e-6])
    J_xi = np.zeros((2 * len(t_obs), 6))
    for j in range(6):
        d = np.zeros(6)
        d[j] = steps_xi[j]
        J_xi[:, j] = (res_xi(xi_hat + d) - res_xi(xi_hat - d)) / (2.0 * steps_xi[j])
    cov_xi = cov_from_jac(J_xi)
    L_xi = np.linalg.cholesky(cov_xi)
    L_xi_inv = np.linalg.inv(L_xi)

    def res_x(x):
        ras, decs = predict_astrometry(m, t_mid, x, t_obs, obs_ssbs, c_auday, ea_mid, fast=True)
        return residuals_vec(ras, decs, ra_obs, dec_obs, sig, sig)

    steps_x = np.array([1e-6, 1e-6, 1e-6, 1e-7, 1e-7, 1e-7])
    J_x = np.zeros((2 * len(t_obs), 6))
    for j in range(6):
        d = np.zeros(6)
        d[j] = steps_x[j]
        J_x[:, j] = (res_x(x_hat + d) - res_x(x_hat - d)) / (2.0 * steps_x[j])
    cov_x = cov_from_jac(J_x)
    L_x = np.linalg.cholesky(cov_x)

    # Locate minimum-norm impact point on 2D b-plane 1.0 d before closest approach
    t_scan = np.linspace(t_imp - 15.0, t_imp + 15.0, 31)
    ea_scan = np.array([state(m.ephem.get_particle("Earth", t - m.ephem.jd_ref)) for t in t_scan])
    z_kh_init = L_xi_inv @ (cfg["xi_true"] - xi_hat)
    z_min = z_kh_init.copy()
    lam = 1e2 / (RE ** 2)

    def _find_t_aim(z):
        sts = m.states(t_mid, attr_to_cart(xi_hat + L_xi @ z, ea_mid), t_scan)
        rel = sts - ea_scan
        idx = int(np.argmin(np.einsum("ij,ij->i", rel[:, :3], rel[:, :3])))
        r, v = rel[idx, :3], rel[idx, 3:]
        t_ca = t_scan[idx] + float(np.clip(-float(r @ v) / max(float(v @ v), 1e-30), -1.0, 1.0))
        return t_ca - 1.0

    for _ in range(6):
        t_aim = _find_t_aim(z_min)
        ea_aim = state(m.ephem.get_particle("Earth", t_aim - m.ephem.jd_ref))

        def bp_aim(z):
            st = m.states(t_mid, attr_to_cart(xi_hat + L_xi @ z, ea_mid), [t_aim])[0]
            rc, vc = (st - ea_aim)[:3], (st - ea_aim)[3:]
            return (rc - vc * (float(rc @ vc) / max(float(vc @ vc), 1e-30))) * AU

        b0 = bp_aim(z_min)
        J_b = np.zeros((3, 6))
        for j in range(6):
            dz = np.zeros(6)
            dz[j] = 1e-4
            J_b[:, j] = (bp_aim(z_min + dz) - bp_aim(z_min - dz)) / 2e-4
        step = -np.linalg.solve(np.eye(6) + lam * (J_b.T @ J_b), z_min + lam * (J_b.T @ b0))
        if np.linalg.norm(step) > 0.6:
            step *= 0.6 / np.linalg.norm(step)
        z_min = z_min + step

    if not classify_state(m, t_mid, attr_to_cart(xi_hat + L_xi @ z_min, ea_mid), t_mid + 5.0, t_imp + 20.0, scan_days=0.5)["hit"]:
        z_min = z_kh_init

    t_aim = _find_t_aim(z_min)
    ea_aim = state(m.ephem.get_particle("Earth", t_aim - m.ephem.jd_ref))

    def bp_aim_final(z):
        st = m.states(t_mid, attr_to_cart(xi_hat + L_xi @ z, ea_mid), [t_aim])[0]
        rc, vc = (st - ea_aim)[:3], (st - ea_aim)[3:]
        return (rc - vc * (float(rc @ vc) / max(float(vc @ vc), 1e-30))) * AU

    J_b = np.zeros((3, 6))
    for j in range(6):
        dz = np.zeros(6)
        dz[j] = 1e-4
        J_b[:, j] = (bp_aim_final(z_min + dz) - bp_aim_final(z_min - dz)) / 2e-4
    _, sb_vals, vb = np.linalg.svd(J_b, full_matrices=False)
    slopes = sb_vals[:2] / (2.5 * RE)
    axes = vb[:2]
    cov_prop_z = np.eye(6) - (axes.T * (slopes ** 2 / (1.0 + slopes ** 2))) @ axes
    chol_prop_z = np.linalg.cholesky(cov_prop_z)

    return {
        "xi_hat": xi_hat,
        "x_hat": x_hat,
        "chi2_0": chi2_0,
        "L_xi": L_xi,
        "L_x": L_x,
        "z_kh": z_min,
        "cov_prop_z": cov_prop_z,
        "chol_prop_z": chol_prop_z,
        "res_xi": res_xi,
    }


def _eval_case1_params(cfg, fit, seed, n_param=512):
    """High-ESS parameter recovery comparison: direct p_Gauss(x0) vs Student-t(8) IS for p_exact."""
    rng = np.random.default_rng(seed)
    ea_mid, sun_mid, mu_sun = cfg["ea_mid"], cfg["sun_mid"], cfg["mu_sun"]

    # 1. Direct draws from p_Gauss(x0) = N(x_hat, cov_x)
    xg = fit["x_hat"] + rng.normal(size=(n_param, 6)) @ fit["L_x"].T
    rho_g = np.empty(n_param)
    rdot_g = np.empty(n_param)
    inv_a_g = np.empty(n_param)
    e_g = np.empty(n_param)
    for i in range(n_param):
        xi_i = cart_to_attr(xg[i], ea_mid)
        rho_g[i], rdot_g[i] = xi_i[4], xi_i[5]
        en, _, e_v = helio_energy_ae(xg[i], sun_mid, mu_sun)
        inv_a_g[i] = -2.0 * en / mu_sun
        e_g[i] = e_v

    # 2. High-ESS Student-t(df=8, scale=1.1) draws in attributable space (A, rho, rdot) for p_exact
    df_t, sc_t = 8.0, 1.1
    g_chi = rng.chisquare(df_t, size=n_param)
    z_b = (rng.normal(size=(n_param, 6)) / np.sqrt(g_chi[:, None] / df_t)) * sc_t
    xis = fit["xi_hat"] + z_b @ fit["L_xi"].T
    log_det_L_xi = float(np.sum(np.log(np.diag(fit["L_xi"]))))
    lq = mvt_logpdf(z_b, df=df_t, scale=sc_t) - log_det_L_xi
    log_we = np.full(n_param, -np.inf)
    inv_a_e = np.empty(n_param)
    e_e = np.empty(n_param)
    valid = np.zeros(n_param, dtype=bool)
    for i in range(n_param):
        xi = xis[i]
        if xi[4] <= 1e-4 or abs(xi[1]) >= 0.49 * math.pi:
            continue
        x0 = attr_to_cart(xi, ea_mid)
        en, _, e_v = helio_energy_ae(x0, sun_mid, mu_sun)
        if en >= 0.0:
            continue
        valid[i] = True
        inv_a_e[i] = -2.0 * en / mu_sun
        e_e[i] = e_v
        log_jac = 4.0 * math.log(xi[4]) + 2.0 * math.log(math.cos(xi[1]))
        log_we[i] = -0.5 * (float(np.sum(fit["res_xi"](xi) ** 2)) - fit["chi2_0"]) + log_jac - lq[i]

    we = np.exp(np.where(valid, log_we - np.max(log_we[valid]), -np.inf))
    we /= float(np.sum(we))
    ess_param_e = 1.0 / float(np.sum(we * we))

    wg_uni = np.full(n_param, 1.0 / n_param)
    we_v = we[valid] / float(np.sum(we[valid]))
    params_out = {}
    for name, arr_g, arr_e, truth in [
        ("rho", rho_g, xis[valid, 4], float(cfg["xi_true"][4])),
        ("rdot", rdot_g, xis[valid, 5], float(cfg["xi_true"][5])),
        ("inv_a", inv_a_g, inv_a_e[valid], 1.0 / float(cfg["a_true"])),
        ("e", e_g, e_e[valid], float(cfg["e_true"])),
    ]:
        mg, sg, cig = weighted_quantile_ci(arr_g, wg_uni)
        me, se_p, cie = weighted_quantile_ci(arr_e, we_v)
        params_out[name] = {
            "truth": truth,
            "gauss_mean": mg,
            "gauss_std": sg,
            "gauss_ci95": [cig[0], cig[2]],
            "gauss_covered": bool(cig[0] <= truth <= cig[2]),
            "exact_mean": me,
            "exact_std": se_p,
            "exact_ci95": [cie[0], cie[2]],
            "exact_covered": bool(cie[0] <= truth <= cie[2]),
        }
    return params_out, ess_param_e


def _eval_case1_is(m, cfg, fit, n_bulk, n_kh, seed):
    rng = np.random.default_rng(seed)
    n_tot = n_bulk + n_kh
    alpha_bulk = n_bulk / n_tot
    bscale = 1.05
    z_bulk = rng.normal(0.0, bscale, size=(n_bulk, 6))
    z_tgt = fit["z_kh"] + rng.normal(size=(n_kh, 6)) @ fit["chol_prop_z"].T
    z_draws = np.vstack([z_bulk, z_tgt])
    xis = fit["xi_hat"] + z_draws @ fit["L_xi"].T

    lq1 = mvn_logpdf_chol(z_draws, np.zeros(6), bscale * np.eye(6))
    lq2 = mvn_logpdf_chol(z_draws, fit["z_kh"], fit["chol_prop_z"])
    log_det_L_xi = float(np.sum(np.log(np.diag(fit["L_xi"]))))
    log_q_xi = logsumexp([np.log(alpha_bulk) + lq1, np.log(1.0 - alpha_bulk) + lq2], axis=0) - log_det_L_xi

    ea_mid, sun_mid, mu_sun = cfg["ea_mid"], cfg["sun_mid"], cfg["mu_sun"]
    t_mid, t_imp = cfg["t_mid"], cfg["t_imp"]
    log_wg = np.full(n_tot, -np.inf)
    log_we = np.full(n_tot, -np.inf)
    hits = np.zeros(n_tot, dtype=float)
    valid = np.zeros(n_tot, dtype=bool)

    for i in range(n_tot):
        xi = xis[i]
        if xi[4] <= 1e-4 or abs(xi[1]) >= 0.49 * math.pi:
            continue
        x0 = attr_to_cart(xi, ea_mid)
        en, _, _ = helio_energy_ae(x0, sun_mid, mu_sun)
        if en >= 0.0:
            continue
        valid[i] = True
        log_jac = 4.0 * math.log(xi[4]) + 2.0 * math.log(math.cos(xi[1]))
        lp_g = mvn_logpdf_chol(x0, fit["x_hat"], fit["L_x"])
        lp_e = -0.5 * (float(np.sum(fit["res_xi"](xi) ** 2)) - fit["chi2_0"])
        log_wg[i] = lp_g + log_jac - log_q_xi[i]
        log_we[i] = lp_e + log_jac - log_q_xi[i]
        hits[i] = float(bool(classify_state(m, t_mid, x0, t_mid + 5.0, t_imp + 20.0, scan_days=0.5)["hit"]))

    raw_wg = np.where(valid, np.exp(log_wg - np.max(log_wg[valid])), 0.0)
    raw_we = np.where(valid, np.exp(log_we - np.max(log_we[valid])), 0.0)
    pg, seg, ess_g, _ = stratified_is_estimate(raw_wg, hits, n_bulk)
    pe, see, ess_e, _ = stratified_is_estimate(raw_we, hits, n_bulk)

    return {
        "hits_in_sample": int(np.sum(hits)),
        "p_gauss": pg,
        "se_gauss": seg,
        "ess_gauss": ess_g,
        "p_exact": pe,
        "se_exact": see,
        "ess_exact": ess_e,
        "unshifted_raw_wg": np.exp(np.where(valid, log_wg, -np.inf)),
        "unshifted_raw_we": np.exp(np.where(valid, log_we, -np.inf)),
        "hits_vec": hits,
        "n_bulk": n_bulk,
    }


def _case1_noise_trial_worker(task):
    trial_idx, cfg = task
    m = get_model("solar", strict=False)
    rng = np.random.default_rng(7000 + trial_idx)
    sig_rad = cfg["sig_arcsec"] / ARCSEC_PER_RAD
    ra_obs = cfg["ra_true"] + rng.normal(0.0, sig_rad, len(cfg["t_obs"])) / np.cos(cfg["dec_true"])
    dec_obs = cfg["dec_true"] + rng.normal(0.0, sig_rad, len(cfg["t_obs"]))
    fit = _fit_and_build_case1_proposal(m, cfg, ra_obs, dec_obs)
    out = _eval_case1_is(m, cfg, fit, n_bulk=128, n_kh=128, seed=17000 + trial_idx)
    params_out, ess_param_e = _eval_case1_params(cfg, fit, seed=47000 + trial_idx, n_param=512)
    out.pop("unshifted_raw_wg", None)
    out.pop("unshifted_raw_we", None)
    out.pop("hits_vec", None)
    out["params"] = params_out
    out["ess_param_exact"] = ess_param_e
    out["trial"] = int(trial_idx)
    out["chi2_map"] = fit["chi2_0"]
    return out


def _case1_is_rep_worker(task):
    rep_idx, cfg, fit_fixed, n_bulk, n_kh, keep_vecs = task
    m = get_model("solar", strict=False)
    t_obs = cfg["t_obs"]
    sig = np.full(len(t_obs), cfg["sig_arcsec"])
    c_auday = cfg["c_auday"]
    ra_obs, dec_obs = fit_fixed["ra_obs"], fit_fixed["dec_obs"]

    def res_xi(xi):
        ras, decs = predict_astrometry(
            m, cfg["t_mid"], attr_to_cart(xi, cfg["ea_mid"]), t_obs, cfg["obs_ssbs"], c_auday, cfg["ea_mid"], fast=True
        )
        return residuals_vec(ras, decs, ra_obs, dec_obs, sig, sig)

    fit = dict(fit_fixed)
    fit["res_xi"] = res_xi
    out = _eval_case1_is(m, cfg, fit, n_bulk=n_bulk, n_kh=n_kh, seed=29000 + rep_idx)
    if not keep_vecs:
        out.pop("unshifted_raw_wg", None)
        out.pop("unshifted_raw_we", None)
        out.pop("hits_vec", None)
    out["rep"] = int(rep_idx)
    return out


def run_case1(pool):
    t0 = perf_counter()
    cfg = case1_setup()

    # Part 1A: 64 independent observation-noise trials (M = 256 for impact + 512 for parameter CIs)
    noise_trials = list(pool.map(_case1_noise_trial_worker, [(k, cfg) for k in range(64)]))

    param_summary = {}
    for pname in ("rho", "rdot", "inv_a", "e"):
        truth = float(noise_trials[0]["params"][pname]["truth"])
        g_means = np.array([t["params"][pname]["gauss_mean"] for t in noise_trials])
        e_means = np.array([t["params"][pname]["exact_mean"] for t in noise_trials])
        g_cov = float(np.mean([t["params"][pname]["gauss_covered"] for t in noise_trials]))
        e_cov = float(np.mean([t["params"][pname]["exact_covered"] for t in noise_trials]))
        g_stds = np.array([t["params"][pname]["gauss_std"] for t in noise_trials])
        e_stds = np.array([t["params"][pname]["exact_std"] for t in noise_trials])
        param_summary[pname] = {
            "truth": truth,
            "gauss_mean_bias": float(np.mean(g_means - truth)),
            "gauss_mean_z_bias": float(np.mean((g_means - truth) / g_stds)),
            "gauss_rmse": float(np.sqrt(np.mean((g_means - truth) ** 2))),
            "gauss_ci95_coverage": g_cov,
            "exact_mean_bias": float(np.mean(e_means - truth)),
            "exact_mean_z_bias": float(np.mean((e_means - truth) / e_stds)),
            "exact_rmse": float(np.sqrt(np.mean((e_means - truth) ** 2))),
            "exact_ci95_coverage": e_cov,
        }

    p_g_trials = np.array([t["p_gauss"] for t in noise_trials])
    p_e_trials = np.array([t["p_exact"] for t in noise_trials])

    # Part 1B: Fixed nominal-noise realization -> pooled N_ref=4096 + 64 IS replicates (M=384: 128+256)
    m = get_model("solar", strict=False)
    rng0 = np.random.default_rng(7000)
    sig_rad = cfg["sig_arcsec"] / ARCSEC_PER_RAD
    ra_obs0 = cfg["ra_true"] + rng0.normal(0.0, sig_rad, len(cfg["t_obs"])) / np.cos(cfg["dec_true"])
    dec_obs0 = cfg["dec_true"] + rng0.normal(0.0, sig_rad, len(cfg["t_obs"]))
    fit0 = _fit_and_build_case1_proposal(m, cfg, ra_obs0, dec_obs0)
    fit0_ser = {k: v for k, v in fit0.items() if k != "res_xi"}
    fit0_ser["ra_obs"] = ra_obs0
    fit0_ser["dec_obs"] = dec_obs0

    # Compute N_ref=4096 across 16 chunks of 256 (128 bulk + 128 kh) and pool raw weights
    ref_chunks = list(pool.map(_case1_is_rep_worker, [(900 + j, cfg, fit0_ser, 128, 128, True) for j in range(16)]))
    raw_we_pool = np.concatenate([c["unshifted_raw_we"] for c in ref_chunks])
    raw_wg_pool = np.concatenate([c["unshifted_raw_wg"] for c in ref_chunks])
    hits_pool = np.concatenate([c["hits_vec"] for c in ref_chunks])
    p_exact_ref = float(np.sum(raw_we_pool * hits_pool) / np.sum(raw_we_pool))
    p_gauss_ref = float(np.sum(raw_wg_pool * hits_pool) / np.sum(raw_wg_pool))
    se_exact_ref = float(np.std([c["p_exact"] for c in ref_chunks], ddof=1) / math.sqrt(len(ref_chunks)))
    se_gauss_ref = float(np.std([c["p_gauss"] for c in ref_chunks], ddof=1) / math.sqrt(len(ref_chunks)))

    # 64 independent IS replicates (M = 384: 128 bulk + 256 kh)
    is_reps = list(pool.map(_case1_is_rep_worker, [(r, cfg, fit0_ser, 128, 256, False) for r in range(64)]))
    rep_pe = np.array([r["p_exact"] for r in is_reps])
    rep_se = np.array([r["se_exact"] for r in is_reps])
    rep_pg = np.array([r["p_gauss"] for r in is_reps])
    rep_seg = np.array([r["se_gauss"] for r in is_reps])

    cov_exact_vs_ref = float(np.mean((rep_pe - 1.96 * rep_se <= p_exact_ref) & (p_exact_ref <= rep_pe + 1.96 * rep_se)))
    cov_gauss_vs_exact_ref = float(np.mean((rep_pg - 1.96 * rep_seg <= p_exact_ref) & (p_exact_ref <= rep_pg + 1.96 * rep_seg)))
    bias_exact_vs_ref = float(np.mean(rep_pe) - p_exact_ref)
    mc_se_mean_pe = float(np.std(rep_pe, ddof=1) / math.sqrt(64))

    return {
        "scenario": {
            "station": "X05 (Rubin Observatory)",
            "arc_days": 0.30,
            "n_exposures": len(cfg["t_obs"]),
            "sigma_arcsec": cfg["sig_arcsec"],
            "lead_days_to_impact": 35.0,
            "truth": {
                "rho_au": float(cfg["xi_true"][4]),
                "rdot_au_d": float(cfg["xi_true"][5]),
                "a_au": float(cfg["a_true"]),
                "inv_a_au_inv": 1.0 / float(cfg["a_true"]),
                "e": float(cfg["e_true"]),
            },
        },
        "noise_trials_64": {
            "n_trials": 64,
            "clones_per_trial_impact": 256,
            "clones_per_trial_params": 512,
            "mean_hits_per_trial": float(np.mean([t["hits_in_sample"] for t in noise_trials])),
            "mean_ess_gauss": float(np.mean([t["ess_gauss"] for t in noise_trials])),
            "mean_ess_exact": float(np.mean([t["ess_exact"] for t in noise_trials])),
            "mean_ess_param_exact": float(np.mean([t["ess_param_exact"] for t in noise_trials])),
            "mean_p_gauss": float(np.mean(p_g_trials)),
            "mean_p_exact": float(np.mean(p_e_trials)),
            "mean_abs_log_ratio_p_exact_over_p_gauss": float(
                np.mean(np.abs(np.log(np.maximum(p_e_trials, 1e-30) / np.maximum(p_g_trials, 1e-30))))
            ),
            "parameter_recovery": param_summary,
        },
        "is_calibration_64_reps": {
            "n_replicates": 64,
            "clones_per_replicate": 384,
            "n_ref_clones": 4096,
            "p_exact_ref": p_exact_ref,
            "se_exact_ref": se_exact_ref,
            "p_gauss_ref": p_gauss_ref,
            "se_gauss_ref": se_gauss_ref,
            "mean_p_exact_64reps": float(np.mean(rep_pe)),
            "mc_se_of_mean": mc_se_mean_pe,
            "bias_p_exact_vs_ref": bias_exact_vs_ref,
            "bias_in_mc_se": abs(bias_exact_vs_ref) / max(math.hypot(mc_se_mean_pe, se_exact_ref), 1e-30),
            "empirical_95ci_coverage_exact_vs_p_exact_ref": cov_exact_vs_ref,
            "empirical_95ci_coverage_gauss_vs_p_exact_ref": cov_gauss_vs_exact_ref,
        },
        "elapsed_seconds": perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Step 3: Case 2 — 2026 OS 1-Day Arc (2026 -> 2036) Two-Factor Decomposition
# ---------------------------------------------------------------------------

def _case2_eval_worker(task):
    idx, x0, strict = task
    out = {}
    for prof in ("solar", "gravity_mission"):
        m = get_model(prof, strict=strict, jd_origin=OS_FLYBY_ORIGIN)
        res = classify_state(m, _CASE2_TMID, x0, *OS_WINDOW)
        if res["preimpact"]:
            raise ArithmeticError(f"2026 OS preimpact encountered in {prof} for clone {idx}")
        out[prof] = bool(res["hit"])
    return idx, out


# Set dynamically before Pool fork or passed explicitly
_CASE2_TMID = 2461241.400953317


def _case2_eval_worker_with_tmid(task):
    idx, t_mid, x0, strict = task
    out = {}
    for prof in ("solar", "gravity_mission"):
        m = get_model(prof, strict=strict, jd_origin=OS_FLYBY_ORIGIN)
        res = classify_state(m, t_mid, x0, *OS_WINDOW)
        if res["preimpact"]:
            raise ArithmeticError(f"2026 OS preimpact encountered in {prof} for clone {idx}")
        out[prof] = bool(res["hit"])
    return idx, out


def run_case2_os2026(pool):
    t0 = perf_counter()
    m_mis = get_model("gravity_mission", strict=False, jd_origin=OS_FLYBY_ORIGIN)
    c_auday = m_mis.ephem.CLIGHT * 86400.0 / m_mis.ephem.AU

    sol = Solution.from_file(DATA / "2026_OS_sbdb.json")
    sun0 = state(m_mis.ephem.get_particle("Sun", sol.epoch - m_mis.ephem.jd_ref))
    mu_sun0 = m_mis.ephem.get_particle("Sun", sol.epoch - m_mis.ephem.jd_ref).m
    x_sbdb_ep = sol.heliocentric(sol.mean, mu_sun0) + sun0

    ades = json.loads((DATA / "2026_OS_ades.json").read_text(encoding="utf-8"))[0]["ADES_DF"]
    obscodes = parse_obscodes(DATA / "ObsCodes.txt", ["F52", "T12", "T14"])

    obs_list = []
    for r in ades:
        jd_utc = iso_to_jd_utc(r["obstime"])
        jd_tdb, jd_tt = utc_to_tdb_jd(jd_utc)
        lon_deg, rc, rs = obscodes[r["stn"]]
        lon = math.radians(lon_deg)
        obs_geo = itrs_to_gcrf_pos(np.array([rc * math.cos(lon), rc * math.sin(lon), rs]), jd_utc, jd_tt, m_mis.ephem.AU)
        ea_obs = state(m_mis.ephem.get_particle("Earth", jd_tdb - m_mis.ephem.jd_ref))
        obs_list.append({
            "stn": r["stn"],
            "trkid": r["trkid"],
            "t_tdb": jd_tdb,
            "obs_ssb": ea_obs[:3] + obs_geo,
            "ra_rad": math.radians(float(r["ra"])),
            "dec_rad": math.radians(float(r["dec"])),
            "rms_ra": float(r["rmsra"]),
            "rms_dec": float(r["rmsdec"]),
        })

    t_obs = np.array([o["t_tdb"] for o in obs_list])
    obs_ssbs = np.array([o["obs_ssb"] for o in obs_list])
    ra_real = np.array([o["ra_rad"] for o in obs_list])
    dec_real = np.array([o["dec_rad"] for o in obs_list])
    rms_ra_real = np.array([o["rms_ra"] for o in obs_list])
    rms_dec_real = np.array([o["rms_dec"] for o in obs_list])

    t_mid = float(0.5 * (np.min(t_obs) + np.max(t_obs)))
    ea_mid = state(m_mis.ephem.get_particle("Earth", t_mid - m_mis.ephem.jd_ref))
    sun_mid = state(m_mis.ephem.get_particle("Sun", t_mid - m_mis.ephem.jd_ref))
    mu_sun_mid = m_mis.ephem.get_particle("Sun", t_mid - m_mis.ephem.jd_ref).m

    sim_s, _ = m_mis.setup(sol.epoch - m_mis.ephem.jd_ref, x_sbdb_ep)
    sim_s.integrate(t_mid - m_mis.ephem.jd_ref)
    x_sbdb_mid = state(sim_s.particles[0])
    xi_sbdb_mid = cart_to_attr(x_sbdb_mid, ea_mid)

    # Exact Horizon-consistent synthetic astrometry on the exact 12-exposure cadence
    ra_syn, dec_syn = predict_astrometry(m_mis, t_mid, x_sbdb_mid, t_obs, obs_ssbs, c_auday, ea_mid, fast=False)

    # Check real MPC ADES residuals at SBDB nominal state
    res_real_at_sbdb_ra = np.array([
        ((ra_syn[i] - ra_real[i] + math.pi) % (2.0 * math.pi) - math.pi) * math.cos(dec_real[i]) * ARCSEC_PER_RAD
        for i in range(len(obs_list))
    ])
    res_real_at_sbdb_dec = (dec_syn - dec_real) * ARCSEC_PER_RAD

    def fit_astrometry(ra_obs, dec_obs, sig_ra, sig_dec):
        def res_xi(xi):
            ras, decs = predict_astrometry(
                m_mis, t_mid, attr_to_cart(xi, ea_mid), t_obs, obs_ssbs, c_auday, ea_mid, fast=True
            )
            return residuals_vec(ras, decs, ra_obs, dec_obs, sig_ra, sig_dec)

        ls = least_squares(res_xi, xi_sbdb_mid, jac="3-point", diff_step=1e-7, xtol=1e-12, ftol=1e-12)
        xi_hat = ls.x
        x_hat = attr_to_cart(xi_hat, ea_mid)
        chi2_min = float(np.sum(ls.fun ** 2))

        steps_xi = np.array([1e-8, 1e-8, 1e-8, 1e-8, 1e-6, 1e-6])
        J_xi = np.zeros((2 * len(obs_list), 6))
        for j in range(6):
            d = np.zeros(6)
            d[j] = steps_xi[j]
            J_xi[:, j] = (res_xi(xi_hat + d) - res_xi(xi_hat - d)) / (2.0 * steps_xi[j])
        cov_xi = cov_from_jac(J_xi)
        L_xi = np.linalg.cholesky(cov_xi)

        def res_x(x):
            ras, decs = predict_astrometry(m_mis, t_mid, x, t_obs, obs_ssbs, c_auday, ea_mid, fast=True)
            return residuals_vec(ras, decs, ra_obs, dec_obs, sig_ra, sig_dec)

        steps_x = np.array([1e-6, 1e-6, 1e-6, 1e-7, 1e-7, 1e-7])
        J_x = np.zeros((2 * len(obs_list), 6))
        for j in range(6):
            d = np.zeros(6)
            d[j] = steps_x[j]
            J_x[:, j] = (res_x(x_hat + d) - res_x(x_hat - d)) / (2.0 * steps_x[j])
        cov_x = cov_from_jac(J_x)
        L_x = np.linalg.cholesky(cov_x)

        return {
            "xi_hat": xi_hat,
            "x_hat": x_hat,
            "chi2_min": chi2_min,
            "cov_xi": cov_xi,
            "L_xi": L_xi,
            "cov_x": cov_x,
            "L_x": L_x,
        }

    # 1. Fit real MPC ADES with reported rmsra/rmsdec AND with 0.21" uniform
    fit_ades_rms = fit_astrometry(ra_real, dec_real, rms_ra_real, rms_dec_real)
    sig_21 = np.full(len(obs_list), 0.21)
    fit_ades_21 = fit_astrometry(ra_real, dec_real, sig_21, sig_21)

    # 2. Fit exact Horizon-consistent synthetic astrometry with 0.21" weights
    fit_syn_21 = fit_astrometry(ra_syn, dec_syn, sig_21, sig_21)

    # Verify < 5% match between fit_syn_21 and 2026_OS_sbdb.json (elements & covariance)
    J_sbdb_mid = np.zeros((6, 6))
    eps_z = 1e-4
    for j in range(6):
        dz = np.zeros(6)
        dz[j] = eps_z
        off = sol.factor @ dz
        xp = sol.heliocentric(sol.mean + off, mu_sun0, tp_offset_days=float(off[sol.index["tp"]])) + sun0
        xm = sol.heliocentric(sol.mean - off, mu_sun0, tp_offset_days=float(-off[sol.index["tp"]])) + sun0
        sp, _ = m_mis.setup(sol.epoch - m_mis.ephem.jd_ref, xp)
        sp.integrate(t_mid - m_mis.ephem.jd_ref)
        sm, _ = m_mis.setup(sol.epoch - m_mis.ephem.jd_ref, xm)
        sm.integrate(t_mid - m_mis.ephem.jd_ref)
        J_sbdb_mid[:, j] = (state(sp.particles[0]) - state(sm.particles[0])) / (2.0 * eps_z)
    cov_sbdb_mid = J_sbdb_mid @ J_sbdb_mid.T

    # Propagate fit_syn_21 covariance back to sol.epoch and convert to Keplerian element sigmas
    J_mid2ep = np.zeros((6, 6))
    for j in range(6):
        dx = np.zeros(6)
        dx[j] = 1e-7
        xp = m_mis.states(t_mid, x_sbdb_mid + dx, [sol.epoch])[0]
        xm = m_mis.states(t_mid, x_sbdb_mid - dx, [sol.epoch])[0]
        J_mid2ep[:, j] = (xp - xm) / 2e-7
    cov_syn_ep = J_mid2ep @ fit_syn_21["cov_x"] @ J_mid2ep.T
    J_x2el = np.zeros((6, 6))
    for j in range(6):
        dx = np.zeros(6)
        dx[j] = 1e-7
        J_x2el[:, j] = (
            cart_to_kepler(x_sbdb_ep + dx, sun0, mu_sun0, sol.epoch)
            - cart_to_kepler(x_sbdb_ep - dx, sun0, mu_sun0, sol.epoch)
        ) / 2e-7
    cov_el_syn = J_x2el @ cov_syn_ep @ J_x2el.T
    sig_el_syn = np.sqrt(np.diag(cov_el_syn))
    sig_el_sbdb = np.sqrt(np.diag(sol.cov))
    el_syn_nom = cart_to_kepler(m_mis.states(t_mid, fit_syn_21["x_hat"], [sol.epoch])[0], sun0, mu_sun0, sol.epoch)

    cart_eig_ratio = np.sqrt(np.linalg.eigvalsh(fit_syn_21["cov_x"])) / np.sqrt(np.linalg.eigvalsh(cov_sbdb_mid))
    kep_sig_ratio = sig_el_syn / sig_el_sbdb

    # Also check Keplerian-Gaussian keyhole chi2_exact anomaly from paired_os2026.py
    z_kh_kep = np.asarray(read_calibration()["os_ensemble_proposal_center_z"], dtype=float)
    off_kep = sol.factor @ z_kh_kep
    x_kh_kep_ep = sol.heliocentric(sol.mean + off_kep, mu_sun0, tp_offset_days=float(off_kep[sol.index["tp"]])) + sun0
    sk_kep, _ = m_mis.setup(sol.epoch - m_mis.ephem.jd_ref, x_kh_kep_ep)
    sk_kep.integrate(t_mid - m_mis.ephem.jd_ref)
    x_kh_kep_mid = state(sk_kep.particles[0])
    ras_k, decs_k = predict_astrometry(m_mis, t_mid, x_kh_kep_mid, t_obs, obs_ssbs, c_auday, ea_mid, fast=False)
    chi2_kep_kh_syn = float(np.sum(residuals_vec(ras_k, decs_k, ra_syn, dec_syn, sig_21, sig_21) ** 2))

    # Locate 2036 resonant keyhole on the attributable LOV of fit_syn_21
    evals_xi, evecs_xi = np.linalg.eigh(fit_syn_21["cov_xi"])
    v_top = evecs_xi[:, -1]
    sig_top = math.sqrt(evals_xi[-1])
    L_xi = fit_syn_21["L_xi"]
    L_xi_inv = np.linalg.inv(L_xi)

    def dist_lov(s):
        xi = fit_syn_21["xi_hat"] + s * sig_top * v_top
        r = classify_state(m_mis, t_mid, attr_to_cart(xi, ea_mid), *OS_WINDOW, scan_days=0.5)
        return 0.0 if r["hit"] else float(r["score_km"])

    res_s = minimize_scalar(dist_lov, bounds=(-1.60, -1.20), method="bounded", options={"xatol": 1e-6})
    s_kh = float(res_s.x)
    z_kh = L_xi_inv @ (s_kh * sig_top * v_top)

    # Build 2036 b-plane SVD proposal around z_kh in attributable space
    t_aim = OS_TARGET_CENTER - 1.5
    ea_aim = state(m_mis.ephem.get_particle("Earth", t_aim - m_mis.ephem.jd_ref))
    step = 0.005
    z_fan = z_kh + np.vstack([step * np.eye(6), -step * np.eye(6)])
    b_fan = []
    for zf in z_fan:
        st = m_mis.states(t_mid, attr_to_cart(fit_syn_21["xi_hat"] + L_xi @ zf, ea_mid), [t_aim])[0]
        rel = st - ea_aim
        r, v = rel[:3], rel[3:]
        b_fan.append((r - v * (float(r @ v) / float(v @ v))) * AU)
    b_fan = np.array(b_fan)
    jac_b = ((b_fan[:6] - b_fan[6:]) / (2.0 * step)).T
    _, sb_vals, vb = np.linalg.svd(jac_b, full_matrices=False)
    slopes = sb_vals[:2] / (2.4 * RE)
    axes = vb[:2]
    cov_prop_z = np.eye(6) - (axes.T * (slopes ** 2 / (1.0 + slopes ** 2))) @ axes
    chol_prop_z = np.linalg.cholesky(cov_prop_z)

    # Sample N = 512 clones (128 Student-t(8) bulk + 384 keyhole-targeted) in (A, rho, rdot)
    rng = np.random.default_rng(20260803)
    n_bulk, n_kh = 128, 384
    n_tot = n_bulk + n_kh
    alpha_bulk = n_bulk / n_tot
    df_t = 8.0
    g_chi = rng.chisquare(df_t, size=n_bulk)
    z_bulk = rng.normal(0.0, 1.0, size=(n_bulk, 6)) / np.sqrt(g_chi[:, None] / df_t)
    z_tgt = z_kh + rng.normal(size=(n_kh, 6)) @ chol_prop_z.T
    z_draws = np.vstack([z_bulk, z_tgt])
    xis = fit_syn_21["xi_hat"] + z_draws @ L_xi.T

    lq1 = mvt_logpdf(z_draws, df=df_t, scale=1.0)
    lq2 = mvn_logpdf_chol(z_draws, z_kh, chol_prop_z)
    log_det_L_xi = float(np.sum(np.log(np.diag(L_xi))))
    log_q_xi = logsumexp([np.log(alpha_bulk) + lq1, np.log(1.0 - alpha_bulk) + lq2], axis=0) - log_det_L_xi

    x0_list = []
    valid = np.zeros(n_tot, dtype=bool)
    log_jac = np.full(n_tot, -np.inf)
    log_p_gauss_syn = np.full(n_tot, -np.inf)
    log_p_exact_syn = np.full(n_tot, -np.inf)
    log_p_gauss_ades21 = np.full(n_tot, -np.inf)
    log_p_exact_ades21 = np.full(n_tot, -np.inf)

    for i in range(n_tot):
        xi = xis[i]
        x0 = attr_to_cart(xi, ea_mid)
        x0_list.append(x0)
        en, _, _ = helio_energy_ae(x0, sun_mid, mu_sun_mid)
        if xi[4] <= 1e-4 or abs(xi[1]) >= 0.49 * math.pi or en >= 0.0:
            continue
        valid[i] = True
        log_jac[i] = 4.0 * math.log(xi[4]) + 2.0 * math.log(math.cos(xi[1]))
        ras_i, decs_i = predict_astrometry(m_mis, t_mid, x0, t_obs, obs_ssbs, c_auday, ea_mid, fast=True)
        # Horizon-consistent 0.21" likelihood & Gaussian
        log_p_gauss_syn[i] = mvn_logpdf_chol(x0, fit_syn_21["x_hat"], fit_syn_21["L_x"])
        c2_syn = float(np.sum(residuals_vec(ras_i, decs_i, ra_syn, dec_syn, sig_21, sig_21) ** 2))
        log_p_exact_syn[i] = -0.5 * (c2_syn - fit_syn_21["chi2_min"])
        # Real MPC ADES (0.21") likelihood & Gaussian
        log_p_gauss_ades21[i] = mvn_logpdf_chol(x0, fit_ades_21["x_hat"], fit_ades_21["L_x"])
        c2_ades = float(np.sum(residuals_vec(ras_i, decs_i, ra_real, dec_real, sig_21, sig_21) ** 2))
        log_p_exact_ades21[i] = -0.5 * (c2_ades - fit_ades_21["chi2_min"])

    # Parallel evaluation of 2036 impact under solar and gravity_mission (N = 512)
    t_prop0 = perf_counter()
    outcomes = list(pool.map(_case2_eval_worker_with_tmid, [(i, t_mid, x0_list[i], False) for i in range(n_tot)]))
    prop_seconds = perf_counter() - t_prop0

    # Strict epsilon=1e-10 verification audit on 64 clones
    strict_idx = np.random.default_rng(20260901).choice(n_tot, 64, replace=False)
    strict_out = list(pool.map(_case2_eval_worker_with_tmid, [(int(i), t_mid, x0_list[i], True) for i in strict_idx]))
    strict_disagree = {}
    for prof in ("solar", "gravity_mission"):
        strict_disagree[prof] = int(sum(1 for (idx, res) in strict_out if res[prof] != outcomes[idx][1][prof]))

    i_sol = np.array([float(outcomes[i][1]["solar"]) for i in range(n_tot)])
    i_mis = np.array([float(outcomes[i][1]["gravity_mission"]) for i in range(n_tot)])

    def two_factor_summary(log_pg, log_pe):
        lw_g = np.where(valid, log_pg + log_jac - log_q_xi, -np.inf)
        lw_e = np.where(valid, log_pe + log_jac - log_q_xi, -np.inf)
        raw_g = np.where(valid, np.exp(lw_g - np.max(lw_g[valid])), 0.0)
        raw_e = np.where(valid, np.exp(lw_e - np.max(lw_e[valid])), 0.0)

        p_gs, se_gs, ess_g, wg = stratified_is_estimate(raw_g, i_sol, n_bulk)
        p_es, se_es, ess_e, we = stratified_is_estimate(raw_e, i_sol, n_bulk)
        p_gm, se_gm, _, _ = stratified_is_estimate(raw_g, i_mis, n_bulk)
        p_em, se_em, _, _ = stratified_is_estimate(raw_e, i_mis, n_bulk)

        dp_total = p_em - p_gs
        dp_post_sol = p_es - p_gs
        dp_dyn_exact = p_em - p_es
        id_err_post_first = abs(dp_total - (dp_post_sol + dp_dyn_exact))

        dp_dyn_gauss = p_gm - p_gs
        dp_post_mis = p_em - p_gm
        id_err_dyn_first = abs(dp_total - (dp_dyn_gauss + dp_post_mis))

        return {
            "ess_gauss": ess_g,
            "ess_exact": ess_e,
            "tv_distance_gauss_to_exact": 0.5 * float(np.sum(np.abs(we - wg))),
            "probabilities": {
                "gauss_solar": {"value": p_gs, "se": se_gs},
                "exact_solar": {"value": p_es, "se": se_es},
                "gauss_gravity_mission": {"value": p_gm, "se": se_gm},
                "exact_gravity_mission": {"value": p_em, "se": se_em},
            },
            "two_factor_decomposition": {
                "delta_p_total": dp_total,
                "posterior_first": {
                    "delta_p_posterior_nongaussian": dp_post_sol,
                    "delta_p_dynamics_solar_to_mission": dp_dyn_exact,
                    "identity_error": id_err_post_first,
                },
                "dynamics_first": {
                    "delta_p_dynamics_at_gauss": dp_dyn_gauss,
                    "delta_p_posterior_at_mission": dp_post_mis,
                    "identity_error": id_err_dyn_first,
                },
            },
            "directional_turnover": {
                "factor1_posterior_at_solar": directional_mass_report(wg * i_sol, we * i_sol, wg, we, n_bulk),
                "factor2_dynamics_at_exact": directional_mass_report(we * i_sol, we * i_mis, we, we, n_bulk),
                "factor1_dynamics_at_gauss": directional_mass_report(wg * i_sol, wg * i_mis, wg, wg, n_bulk),
                "factor2_posterior_at_mission": directional_mass_report(wg * i_mis, we * i_mis, wg, we, n_bulk),
                "combined_gauss_solar_to_exact_mission": directional_mass_report(
                    wg * i_sol, we * i_mis, wg, we, n_bulk
                ),
            },
        }

    return {
        "cadence": {
            "n_obs": len(obs_list),
            "stations": sorted(set(o["stn"] for o in obs_list)),
            "tracklet_counts": {f"{k[0]}_{k[1]}": v for k, v in Counter((o["stn"], o["trkid"]) for o in obs_list).items()},
            "arc_span_days": float(np.max(t_obs) - np.min(t_obs)),
            "t_mid_jd_tdb": t_mid,
            "sbdb_epoch_jd_tdb": sol.epoch,
        },
        "real_ades_vs_sbdb": {
            "mean_ra_resid_at_sbdb_arcsec": float(np.mean(res_real_at_sbdb_ra)),
            "rms_ra_resid_at_sbdb_arcsec": float(np.sqrt(np.mean(res_real_at_sbdb_ra ** 2))),
            "mean_dec_resid_at_sbdb_arcsec": float(np.mean(res_real_at_sbdb_dec)),
            "rms_dec_resid_at_sbdb_arcsec": float(np.sqrt(np.mean(res_real_at_sbdb_dec ** 2))),
            "fit_ades_rms_chi2": fit_ades_rms["chi2_min"],
            "fit_ades_rms_pos_diff_vs_sbdb_km": float(np.linalg.norm(fit_ades_rms["x_hat"][:3] - x_sbdb_mid[:3]) * AU),
            "fit_ades_021_chi2": fit_ades_21["chi2_min"],
            "fit_ades_021_pos_diff_vs_sbdb_km": float(np.linalg.norm(fit_ades_21["x_hat"][:3] - x_sbdb_mid[:3]) * AU),
        },
        "synthetic_horizon_consistent_sbdb_match": {
            "sigma_arcsec": 0.21,
            "nominal_element_abs_diff": np.abs(el_syn_nom - sol.mean).tolist(),
            "keplerian_sigma_fit": sig_el_syn.tolist(),
            "keplerian_sigma_sbdb": sig_el_sbdb.tolist(),
            "keplerian_sigma_ratio": kep_sig_ratio.tolist(),
            "max_keplerian_sigma_rel_diff": float(np.max(np.abs(kep_sig_ratio - 1.0))),
            "cartesian_cov_sqrt_eigval_ratio": cart_eig_ratio.tolist(),
            "max_cartesian_eigval_rel_diff": float(np.max(np.abs(cart_eig_ratio - 1.0))),
        },
        "keplerian_gaussian_manifold_departure": {
            "paired_os2026_z_kh_norm_sigma": float(np.linalg.norm(z_kh_kep)),
            "exact_chi2_at_keplerian_z_kh": chi2_kep_kh_syn,
            "attributable_lov_kh_s": s_kh,
            "attributable_lov_kh_norm_sigma": float(np.linalg.norm(z_kh)),
        },
        "sampling_and_audit": {
            "n_total": n_tot,
            "n_bulk": n_bulk,
            "n_keyhole": n_kh,
            "bplane_singular_values_km_per_sigma": sb_vals.tolist(),
            "hits_solar": int(np.sum(i_sol)),
            "hits_gravity_mission": int(np.sum(i_mis)),
            "paired_dynamics_disagreements": int(np.sum(i_sol != i_mis)),
            "strict_1e10_disagreements_out_of_64": strict_disagree,
            "propagation_seconds": prop_seconds,
        },
        "horizon_consistent_021_decomposition": two_factor_summary(log_p_gauss_syn, log_p_exact_syn),
        "real_ades_021_decomposition": two_factor_summary(log_p_gauss_ades21, log_p_exact_ades21),
        "elapsed_seconds": perf_counter() - t0,
    }


def check_no_nan_inf(obj, path="root"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            check_no_nan_inf(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            check_no_nan_inf(v, f"{path}[{idx}]")
    elif isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite value at {path}: {obj}")


def main():
    parser = argparse.ArgumentParser(description="W2-D2 Non-Gaussian Short-Arc Posteriors")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--validation-only", action="store_true", help="Run only the attributable and Jacobian checks")
    parser.add_argument("--output", "--out", type=Path, required=True)
    args = parser.parse_args()

    t_all = perf_counter()
    fixtures = verify_fixtures()
    require_assets()
    step1 = verify_step1()
    print(
        f"[Step 1] roundtrip={step1['roundtrip_cartesian_err']:.2e}, "
        f"inv_jac_err={step1['inv_jacobian_rel_err']:.2e}, "
        f"fwd_jac_err={step1['fwd_jacobian_rel_err']:.2e}",
        flush=True,
    )

    if args.validation_only:
        out = {"step1_attributable_and_admissible_region": step1}
        check_no_nan_inf(out)
        args.output.write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
        return

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        case1 = run_case1(pool)
        print(
            f"[Case 1] 64 noise trials ({case1['elapsed_seconds']:.1f}s): "
            f"rho cov G={case1['noise_trials_64']['parameter_recovery']['rho']['gauss_ci95_coverage']:.3f} "
            f"vs E={case1['noise_trials_64']['parameter_recovery']['rho']['exact_ci95_coverage']:.3f}; "
            f"64 IS reps P_E cov={case1['is_calibration_64_reps']['empirical_95ci_coverage_exact_vs_p_exact_ref']:.3f}",
            flush=True,
        )
        case2 = run_case2_os2026(pool)
        print(
            f"[Case 2] 2026 OS N=512 ({case2['elapsed_seconds']:.1f}s): "
            f"hits={case2['sampling_and_audit']['hits_solar']}/{case2['sampling_and_audit']['n_total']}, "
            f"dP_total={case2['horizon_consistent_021_decomposition']['two_factor_decomposition']['delta_p_total']:.3e}, "
            f"id_err={case2['horizon_consistent_021_decomposition']['two_factor_decomposition']['posterior_first']['identity_error']:.2e}",
            flush=True,
        )

    out = {
        "experiment": "W2-D2 Non-Gaussian Short-Arc Posteriors (Rubin / LSST Regime)",
        "ephemeris_sha256": {
            "de441": digest(PLANETS),
            "2026_OS_ades.json": fixtures["2026_OS_ades.json"],
        },
        "step1_attributable_and_admissible_region": step1,
        "case1_synthetic_rubin_impactor": case1,
        "case2_2026_os_short_arc": case2,
        "total_elapsed_seconds": perf_counter() - t_all,
    }
    check_no_nan_inf(out)
    args.output.write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
    print(f"Saved {args.output} cleanly with 0 NaN/Inf in {out['total_elapsed_seconds']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
