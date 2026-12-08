"""Reproduce the W2-D3 Apophis attitude and orbital dispersion calculations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import DOP853
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq


RE = 6378.1363

# Published Apophis physical / rotational parameters (Pravec et al. 2014; Brozovic et al. 2018;
# Benson et al. 2023; JPL Horizons #220).
OBLIQUITY_J2000_RAD = np.deg2rad(84381.448 / 3600.0)
NOMINAL_INERTIA_RATIOS = (0.61, 0.96, 1.00)
NOMINAL_PERIOD_HOURS = 30.56
NOMINAL_POLE_ECL_DEG = (250.0, -75.0)  # (lambda_L, beta_L) in J2000 ecliptic
NOMINAL_NUTATION_DEG = 10.0            # Inside SAM separatrix (E* = 1.0193 < 1/0.96 = 1.0417)

# Thermal parameters for diurnal Yarkovsky lag factor f_th(Theta) at 1 AU (Yu et al. 2017;
# Muller et al. 2014; Vokrouhlicky et al. 2015).
THERMAL_INERTIA_SI = 250.0             # J m^-2 s^-1/2 K^-1
SOLAR_FLUX_1AU = 1361.0                # W m^-2
BOND_ALBEDO = 0.14                     # Sq-type p_V ~ 0.35, G ~ 0.24
EMISSIVITY = 0.90
STEFAN_BOLTZMANN = 5.670374419e-8

SHAPE_VARIANTS = {
    "nominal_sam": {"ratios": (0.61, 0.96, 1.00), "nutation_deg": 10.0, "pole_ecl_deg": (250.0, -75.0)},
    "nominal_pa": {"ratios": (0.61, 0.96, 1.00), "nutation_deg": 0.0, "pole_ecl_deg": (250.0, -75.0)},
    "shape_elongated": {"ratios": (0.55, 0.94, 1.00), "nutation_deg": 10.0, "pole_ecl_deg": (250.0, -75.0)},
    "shape_rounded": {"ratios": (0.67, 0.98, 1.00), "nutation_deg": 10.0, "pole_ecl_deg": (250.0, -75.0)},
    "shape_triaxial": {"ratios": (0.61, 0.88, 1.00), "nutation_deg": 10.0, "pole_ecl_deg": (250.0, -75.0)},
    "pole_1sigma_tilt": {"ratios": (0.61, 0.96, 1.00), "nutation_deg": 10.0, "pole_ecl_deg": (250.0, -61.0)},
}


def quat_to_rotmat(q):
    """Map unit quaternion q=(q0, q1, q2, q3) to SO(3) rotation matrix R (body -> ICRF)."""
    q0, q1, q2, q3 = q / np.linalg.norm(q)
    return np.array([
        [1.0 - 2.0 * (q2 * q2 + q3 * q3), 2.0 * (q1 * q2 - q0 * q3), 2.0 * (q1 * q3 + q0 * q2)],
        [2.0 * (q1 * q2 + q0 * q3), 1.0 - 2.0 * (q1 * q1 + q3 * q3), 2.0 * (q2 * q3 - q0 * q1)],
        [2.0 * (q1 * q3 - q0 * q2), 2.0 * (q2 * q3 + q0 * q1), 1.0 - 2.0 * (q1 * q1 + q2 * q2)],
    ], dtype=float)


def rotmat_to_quat(R):
    """Convert SO(3) rotation matrix R to unit quaternion (q0, q1, q2, q3) with q0 >= 0."""
    tr = np.trace(R)
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    q /= np.linalg.norm(q)
    return -q if q[0] < 0.0 else q


def ecliptic_pole_to_icrf(lam_deg, bet_deg):
    """Convert J2000 ecliptic (lambda, beta) in degrees to unit vector in ICRF equatorial."""
    lam, bet = np.deg2rad(lam_deg), np.deg2rad(bet_deg)
    ecl = np.array([np.cos(bet) * np.cos(lam), np.cos(bet) * np.sin(lam), np.sin(bet)], dtype=float)
    c, s = np.cos(OBLIQUITY_J2000_RAD), np.sin(OBLIQUITY_J2000_RAD)
    icrf = np.array([ecl[0], ecl[1] * c - ecl[2] * s, ecl[1] * s + ecl[2] * c], dtype=float)
    return icrf / np.linalg.norm(icrf)


def integrate_attitude(q0, w0, inertia, t_span, r_earth_fn=None, gm_earth=0.0):
    """Integrate rigid-body attitude (q, omega) over t_span (days) with DOP853."""
    I1, I2, I3 = inertia
    I_vec = np.array([I1, I2, I3], dtype=float)

    def rhs(t, y):
        q = y[:4]
        w = y[4:]
        q0_, q1_, q2_, q3_ = q
        w1, w2, w3 = w
        dq = 0.5 * np.array([
            -q1_ * w1 - q2_ * w2 - q3_ * w3,
            q0_ * w1 + q2_ * w3 - q3_ * w2,
            q0_ * w2 - q1_ * w3 + q3_ * w1,
            q0_ * w3 + q1_ * w2 - q2_ * w1,
        ], dtype=float)
        if gm_earth != 0.0 and r_earth_fn is not None:
            R = quat_to_rotmat(q)
            r_body = R.T @ r_earth_fn(t)
            r2 = float(np.dot(r_body, r_body))
            r5 = r2 * r2 * np.sqrt(r2)
            tau = (3.0 * gm_earth / r5) * np.cross(r_body, I_vec * r_body)
        else:
            tau = np.zeros(3, dtype=float)
        dw = (tau - np.cross(w, I_vec * w)) / I_vec
        return np.concatenate([dq, dw])

    y0 = np.concatenate([q0 / np.linalg.norm(q0), w0])
    solver = DOP853(rhs, float(t_span[0]), y0, float(t_span[1]), rtol=1e-13, atol=1e-15)
    max_q_err = abs(float(np.linalg.norm(solver.y[:4])) - 1.0)
    while solver.status == "running":
        msg = solver.step()
        if solver.status == "failed":
            raise RuntimeError(f"DOP853 attitude integration failed: {msg}")
        # Project quaternion back onto S^3 after each accepted 8th-order step and refresh FSAL
        solver.y[:4] /= np.linalg.norm(solver.y[:4])
        solver.f = solver.fun(solver.t, solver.y)
        max_q_err = max(max_q_err, abs(float(np.linalg.norm(solver.y[:4])) - 1.0))
    yf = solver.y.copy()
    return yf[:4], yf[4:], float(max_q_err), int(solver.nfev)


def run_torque_free_self_check():
    """Mandatory 4-day torque-free conservation test (GM_earth = 0)."""
    inertia = NOMINAL_INERTIA_RATIOS
    I_vec = np.array(inertia, dtype=float)
    q0 = np.array([0.5, -0.3, 0.7, 0.4], dtype=float)
    q0 /= np.linalg.norm(q0)
    # Non-principal-axis initial angular velocity (rad/d) to exercise full Euler nutation
    w0 = np.array([1.2, -0.8, 4.7], dtype=float)

    qf, wf, max_q_err, nfev = integrate_attitude(q0, w0, inertia, (0.0, 4.0), gm_earth=0.0)

    T0 = 0.5 * float(np.sum(I_vec * (w0 ** 2)))
    Tf = 0.5 * float(np.sum(I_vec * (wf ** 2)))
    L0_vec = quat_to_rotmat(q0) @ (I_vec * w0)
    Lf_vec = quat_to_rotmat(qf) @ (I_vec * wf)
    L0_norm = float(np.linalg.norm(L0_vec))
    Lf_norm = float(np.linalg.norm(Lf_vec))

    rel_err_T = abs(Tf - T0) / T0
    rel_err_L_norm = abs(Lf_norm - L0_norm) / L0_norm
    rel_err_L_vec = float(np.linalg.norm(Lf_vec - L0_vec)) / L0_norm

    passed = (max_q_err < 1e-14) and (rel_err_T < 1e-12) and (rel_err_L_norm < 1e-12) and (rel_err_L_vec < 1e-12)
    if not passed:
        raise AssertionError(
            f"Torque-free conservation check failed: max_q_err={max_q_err:.3e}, "
            f"rel_err_T={rel_err_T:.3e}, rel_err_L_norm={rel_err_L_norm:.3e}, rel_err_L_vec={rel_err_L_vec:.3e}"
        )
    return {
        "duration_days": 4.0,
        "inertia_ratios": list(inertia),
        "nfev": nfev,
        "max_quat_norm_error": max_q_err,
        "rel_err_T_rot": rel_err_T,
        "rel_err_L_norm": rel_err_L_norm,
        "rel_err_L_vec": rel_err_L_vec,
        "passed": passed,
    }


def yarkovsky_thermal_factor(period_hours):
    """Diurnal Yarkovsky thermal lag factor f(Theta) = Theta / (1 + 2*Theta + 2*Theta^2)."""
    omega_si = 2.0 * np.pi / (period_hours * 3600.0)
    t_sub = ((1.0 - BOND_ALBEDO) * SOLAR_FLUX_1AU / (EMISSIVITY * STEFAN_BOLTZMANN)) ** 0.25
    denom = EMISSIVITY * STEFAN_BOLTZMANN * (t_sub ** 3)
    theta = THERMAL_INERTIA_SI * np.sqrt(omega_si) / denom
    f_th = theta / (1.0 + 2.0 * theta + 2.0 * (theta ** 2))
    return float(theta), float(f_th)


def build_2029_flyby_trajectory(initial):
    """Extract exact ASSIST DE441 #220 trajectory over 2029-Apr-13 +/- 2 d."""
    from orbit_encounter_lab.assist_reference import state
    from orbit_encounter_lab.model_paths import jd

    from ..cpu.ladder import build_model

    m = build_model("active_mission", strict=True)
    ep0 = float(initial["epoch_jd_tdb"])
    y0_helio = np.array(initial["heliocentric_icrf_au_au_per_day"], dtype=float)
    y0_bary = y0_helio + state(m.ephem.get_particle("Sun", ep0 - m.ephem.jd_ref))

    # Refine exact 2029 Earth perigee around 2029-Apr-13.9
    enc29 = m.encounter(ep0, y0_bary, jd(2029, 4, 14), spacing=0.05)
    t_ca = enc29["jd_tdb"]
    t_start = t_ca - 2.0
    t_end = t_ca + 2.0

    # Sample at 0.0005 d = 43.2 s (8001 points) for C2 cubic spline with sub-um error
    ts_jd = np.linspace(t_start, t_end, 8001)
    sts = m.states(ep0, y0_bary, ts_jd)
    earth_pos = np.array([state(m.ephem.get_particle("Earth", t - m.ephem.jd_ref))[:3] for t in ts_jd])
    r_earth_rel = earth_pos - sts[:, :3]
    gm_earth = float(m.ephem.get_particle("Earth", t_ca - m.ephem.jd_ref).m)

    sun_pre = state(m.ephem.get_particle("Sun", t_start - m.ephem.jd_ref))
    sun_post = state(m.ephem.get_particle("Sun", t_end - m.ephem.jd_ref))
    h_pre = np.cross(sts[0, :3] - sun_pre[:3], sts[0, 3:] - sun_pre[3:])
    h_pre /= np.linalg.norm(h_pre)
    h_post = np.cross(sts[-1, :3] - sun_post[:3], sts[-1, 3:] - sun_post[3:])
    h_post /= np.linalg.norm(h_post)

    # Also compute exact split state at 2029-Apr-15 00:00 TDB for post-2029 orbit runs
    t_split_jd = jd(2029, 4, 15)
    y_split_bary = m.states(ep0, y0_bary, [t_split_jd])[0]

    return {
        "t_ca_jd": float(t_ca),
        "d_min_km": float(enc29["d_km"]),
        "d_min_re": float(enc29["d_km"] / RE),
        "t_start_jd": float(t_start),
        "t_end_jd": float(t_end),
        "t_rel_days": ts_jd - t_start,
        "r_earth_rel": r_earth_rel,
        "gm_earth": gm_earth,
        "h_orb_pre": h_pre,
        "h_orb_post": h_post,
        "t_split_jd": float(t_split_jd),
        "y_split_bary": y_split_bary,
    }


def _sweep_worker(task):
    """Integrate one (variant_name, phase_idx, phi_rad) attitude trajectory."""
    vname, idx, phi, inertia, nut_deg, pole_ecl, t_rel, r_rel, gm_earth, h_pre, h_post, a2_pre = task
    cs = CubicSpline(t_rel, r_rel)
    I_vec = np.array(inertia, dtype=float)
    L_hat_pre = ecliptic_pole_to_icrf(pole_ecl[0], pole_ecl[1])

    u = np.array([1.0, 0.0, 0.0]) if abs(L_hat_pre[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1_ref = np.cross(L_hat_pre, u)
    e1_ref /= np.linalg.norm(e1_ref)
    e2_ref = np.cross(L_hat_pre, e1_ref)
    R_ref = np.column_stack([e1_ref, e2_ref, L_hat_pre])

    L0_mag = I_vec[2] * (2.0 * np.pi / (NOMINAL_PERIOD_HOURS / 24.0))
    theta = np.deg2rad(nut_deg)
    L_body0 = L0_mag * np.array([np.sin(theta), 0.0, np.cos(theta)], dtype=float)
    w0 = L_body0 / I_vec
    E0_rot = 0.5 * float(np.sum(I_vec * (w0 ** 2)))
    E0_star = E0_rot / (L0_mag ** 2 / (2.0 * I_vec[2]))
    P_E_pre = np.pi * L0_mag / E0_rot * 24.0

    Ry = np.array([
        [np.cos(theta), 0.0, -np.sin(theta)],
        [0.0, 1.0, 0.0],
        [np.sin(theta), 0.0, np.cos(theta)],
    ], dtype=float)
    Rz = np.array([
        [np.cos(phi), -np.sin(phi), 0.0],
        [np.sin(phi), np.cos(phi), 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=float)
    R0 = R_ref @ Rz @ Ry
    q0 = rotmat_to_quat(R0)

    qf, wf, max_q_err, nfev = integrate_attitude(q0, w0, inertia, (0.0, float(t_rel[-1])), cs, gm_earth)

    Lf_vec = quat_to_rotmat(qf) @ (I_vec * wf)
    Lf_mag = float(np.linalg.norm(Lf_vec))
    Ef_rot = 0.5 * float(np.sum(I_vec * (wf ** 2)))
    Ef_star = Ef_rot / (Lf_mag ** 2 / (2.0 * I_vec[2]))
    separatrix = I_vec[2] / I_vec[1]

    gam_pre = float(np.rad2deg(np.arccos(np.clip(np.dot(L_hat_pre, h_pre), -1.0, 1.0))))
    gam_post = float(np.rad2deg(np.arccos(np.clip(np.dot(Lf_vec / Lf_mag, h_post), -1.0, 1.0))))
    P_L_post = 2.0 * np.pi * I_vec[2] / Lf_mag * 24.0
    P_E_post = np.pi * Lf_mag / Ef_rot * 24.0

    _, f_pre = yarkovsky_thermal_factor(P_E_pre)
    theta_post, f_post = yarkovsky_thermal_factor(P_E_post)
    eta_npa_rel = (f_post / f_pre) * (E0_star / Ef_star)
    cos_pre = float(np.cos(np.deg2rad(gam_pre)))
    cos_post = float(np.cos(np.deg2rad(gam_post)))

    a2_post_obliq = float(a2_pre * (cos_post / cos_pre))
    a2_post_npa = float(a2_pre * (cos_post / cos_pre) * eta_npa_rel)

    return {
        "variant": vname,
        "idx": int(idx),
        "phi_rad": float(phi),
        "phi_deg": float(np.rad2deg(phi)),
        "max_quat_norm_error": max_q_err,
        "nfev": nfev,
        "dL_rel": float(Lf_mag / L0_mag - 1.0),
        "P_L_pre_h": float(NOMINAL_PERIOD_HOURS),
        "P_E_pre_h": float(P_E_pre),
        "P_L_post_h": float(P_L_post),
        "P_E_post_h": float(P_E_post),
        "gamma_pre_deg": gam_pre,
        "gamma_post_deg": gam_post,
        "delta_gamma_deg": gam_post - gam_pre,
        "E_star_pre": float(E0_star),
        "E_star_post": float(Ef_star),
        "separatrix": float(separatrix),
        "mode_post": "LAM" if Ef_star > separatrix else "SAM",
        "theta_th_post": theta_post,
        "eta_npa_rel": float(eta_npa_rel),
        "A2_post_obliq": a2_post_obliq,
        "A2_post_npa": a2_post_npa,
        "delta_A2_obliq": float(a2_post_obliq - a2_pre),
        "delta_A2_npa": float(a2_post_npa - a2_pre),
    }


def summarize_sweep(rows):
    """Compute distribution statistics across M=128 phases for one variant."""
    def stats(key):
        arr = np.array([r[key] for r in rows], dtype=float)
        return {
            "min": float(np.min(arr)),
            "p05": float(np.percentile(arr, 5)),
            "p25": float(np.percentile(arr, 25)),
            "median": float(np.median(arr)),
            "mean": float(np.mean(arr)),
            "p75": float(np.percentile(arr, 75)),
            "p95": float(np.percentile(arr, 95)),
            "max": float(np.max(arr)),
            "std": float(np.std(arr)),
        }

    lam_count = sum(1 for r in rows if r["mode_post"] == "LAM")
    max_q_err = max(r["max_quat_norm_error"] for r in rows)
    if max_q_err >= 1e-14:
        raise AssertionError(f"Quaternion norm drift exceeded 1e-14: {max_q_err}")
    return {
        "n_phases": len(rows),
        "max_quat_norm_error": float(max_q_err),
        "lam_count": int(lam_count),
        "lam_fraction": float(lam_count / len(rows)),
        "dL_rel": stats("dL_rel"),
        "P_E_post_h": stats("P_E_post_h"),
        "P_L_post_h": stats("P_L_post_h"),
        "gamma_post_deg": stats("gamma_post_deg"),
        "delta_gamma_deg": stats("delta_gamma_deg"),
        "E_star_post": stats("E_star_post"),
        "eta_npa_rel": stats("eta_npa_rel"),
        "A2_post_obliq": stats("A2_post_obliq"),
        "A2_post_npa": stats("A2_post_npa"),
        "delta_A2_npa": stats("delta_A2_npa"),
    }


def _de441_2036_worker(task):
    """Propagate post-2029 nominal #220 trajectory (2029-Apr-15 -> 2036-Mar-27) in ASSIST DE441."""
    from orbit_encounter_lab.apophis_forces_native import apply_gate
    from orbit_encounter_lab.model_paths import jd

    from ..cpu.encounter import ORIGIN
    from ..cpu.ladder import A1_220, PLANETS
    from ..cpu.reference import Reference

    label, a2_post, t_split_jd, y_split_bary, strict = task
    eps = 1e-10 if strict else 1e-9
    ref = Reference(
        a1=A1_220,
        a2=float(a2_post),
        epsilon=eps,
        profile="full",
        planets=PLANETS,
        adaptive_mode="global",
        jd_origin=ORIGIN,
    )
    apply_gate(ref, pole_of_date=True)
    ref.forces = ["SUN", "PLANETS", "ASTEROIDS", "EARTH_HARMONICS", "GR_EIH", "NON_GRAVITATIONAL"]
    enc36 = ref.encounter(t_split_jd, np.asarray(y_split_bary, dtype=float), jd(2036, 3, 27), spacing=0.5)
    return {
        "label": label,
        "A2_post": float(a2_post),
        "strict": bool(strict),
        "d_2036_km": float(enc36["d_km"]),
        "jd_2036_tdb": float(enc36["jd_tdb"]),
    }


def _de442s_2051_worker(task):
    """Propagate post-2029 nominal #220 trajectory (2029-Apr-15 -> 2051-Apr) in ASSIST de442s.bsp."""
    import assist
    import rebound

    from orbit_encounter_lab.assist_reference import state
    from orbit_encounter_lab.model_paths import AU, jd

    from ..cpu.encounter import ORIGIN
    from ..cpu.ladder import A1_220

    label, a2_post, t_split_jd, y_split_bary, adapted = task
    ephem = assist.Ephem(str(adapted))
    ephem.jd_ref = ORIGIN

    def setup_sim(t_rel, y):
        sim = rebound.Simulation()
        sim.t = t_rel
        sim.add(x=y[0], y=y[1], z=y[2], vx=y[3], vy=y[4], vz=y[5])
        extra = assist.Extras(sim, ephem)
        extra.gr_eih_sources = 11
        extra.forces = ["SUN", "PLANETS", "EARTH_HARMONICS", "GR_EIH", "NON_GRAVITATIONAL"]
        extra.particle_params = np.array([A1_220, float(a2_post), 0.0], dtype=float)
        extra.alpha, extra.nk, extra.nm, extra.r0 = 1.0, 0.0, 2.0, 1.0
        sim.ri_ias15.epsilon = 1e-9
        sim.ri_ias15.adaptive_mode = "global"
        sim.ri_ias15.min_dt = 0.001
        return sim, extra

    def refine_close_approach(center_jd):
        t0_jd = center_jd - 5.0
        sim, extra = setup_sim(t_split_jd - ORIGIN, y_split_bary)
        extra.integrate_or_interpolate(t0_jd - ORIGIN)
        y0 = state(sim.particles[0])

        def rel(dt):
            s2, _ = setup_sim(t0_jd - ORIGIN, y0)
            if dt:
                s2.integrate(t0_jd - ORIGIN + dt)
            return state(s2.particles[0]) - state(ephem.get_particle("Earth", t0_jd - ORIGIN + dt))

        dt = brentq(lambda x: float(rel(x)[:3] @ rel(x)[3:]), 0.0, 10.0, xtol=2e-12)
        rv = rel(dt)
        return float(t0_jd + dt), float(np.linalg.norm(rv[:3]) * AU)

    jd_36, d_36 = refine_close_approach(jd(2036, 3, 27))
    jd_44, d_44 = refine_close_approach(jd(2044, 8, 25))
    jd_51, d_51 = refine_close_approach(jd(2051, 4, 20))
    return {
        "label": label,
        "A2_post": float(a2_post),
        "d_2036_km": d_36,
        "jd_2036_tdb": jd_36,
        "d_2044_km": d_44,
        "jd_2044_tdb": jd_44,
        "d_2051_km": d_51,
        "jd_2051_tdb": jd_51,
    }


def _keyhole_split_worker(task):
    """Bisect CASE2009 slice-0 2036 keyhole when A2 jumps from A2_220 to A2_post at 2029-Apr-15."""
    from orbit_encounter_lab.apophis_forces_native import apply_gate

    from ..cpu.encounter import ORIGIN, classify_state
    from ..cpu.ladder import (
        A1_220, A2_220, PLANETS, SIGMA_A0_METRES, WINDOW, Z0_TOL, build_model,
    )
    from ..cpu.reference import Reference, archival_initial

    label, a2_post, cut, c0, t_split_jd = task
    m_pre = build_model("active_mission", strict=False)
    ref_post = Reference(
        a1=A1_220,
        a2=float(a2_post),
        epsilon=1e-9,
        profile="full",
        planets=PLANETS,
        adaptive_mode="global",
        jd_origin=ORIGIN,
    )
    apply_gate(ref_post, pole_of_date=True)
    ref_post.forces = ["SUN", "PLANETS", "ASTEROIDS", "EARTH_HARMONICS", "GR_EIH", "NON_GRAVITATIONAL"]

    cache = {}

    def hit(z0):
        z0 = float(z0)
        if z0 not in cache:
            ep, y0 = archival_initial(m_pre, 2009, np.r_[z0, cut])
            y_split = m_pre.states(ep, y0, [t_split_jd])[0]
            cache[z0] = bool(classify_state(ref_post, t_split_jd, y_split, *WINDOW)["hit"])
        return cache[z0]

    # Left flank (false outside -> true inside)
    lo, hi = c0 - 0.001, c0
    if hit(lo) or not hit(hi):
        raise RuntimeError(f"Left flank bracket invalid for {label}: hit(lo)={hit(lo)}, hit(hi)={hit(hi)}")
    while hi - lo > Z0_TOL:
        mid = 0.5 * (lo + hi)
        if hit(mid):
            hi = mid
        else:
            lo = mid
    b_left = [float(lo), float(hi)]

    # Right flank (true inside -> false outside)
    lo, hi = c0, c0 + 0.001
    if not hit(lo) or hit(hi):
        raise RuntimeError(f"Right flank bracket invalid for {label}: hit(lo)={hit(lo)}, hit(hi)={hit(hi)}")
    while hi - lo > Z0_TOL:
        mid = 0.5 * (lo + hi)
        if hit(mid):
            lo = mid
        else:
            hi = mid
    b_right = [float(lo), float(hi)]

    center_z0 = 0.25 * (b_left[0] + b_left[1] + b_right[0] + b_right[1])
    width_z0 = 0.5 * (b_right[0] + b_right[1]) - 0.5 * (b_left[0] + b_left[1])
    return {
        "label": label,
        "A2_post": float(a2_post),
        "delta_A2": float(a2_post - A2_220),
        "center_z0": float(center_z0),
        "width_a0_m": float(width_z0 * SIGMA_A0_METRES),
        "shift_vs_unsplit_m": float((center_z0 - c0) * SIGMA_A0_METRES),
        "calls": len(cache),
    }


def check_no_nan_inf(obj, path="root"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            check_no_nan_inf(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            check_no_nan_inf(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        if not np.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")


def save_result(output, result):
    check_no_nan_inf(result)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--offline-only", action="store_true", help="Run the torque-free conservation check")
    modes.add_argument("--spin-only", action="store_true", help="Run the 2029 flyby and spin sweep")
    modes.add_argument("--fetch-assets", action="store_true", help="Fetch and verify the DE442 inputs")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--phases", type=int, default=128)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.fetch_assets:
        from .assets import fetch_assets

        fetch_assets()
        return
    if args.output is None:
        parser.error("--output is required for calculations")
    if args.phases < 2:
        parser.error("--phases must be at least 2")
    workers = args.workers

    t_wall0 = perf_counter()

    print("Step 1: Running mandatory 4-day torque-free conservation check...", flush=True)
    tf_check = run_torque_free_self_check()
    print(
        f"  Torque-free PASSED: max|q|-1={tf_check['max_quat_norm_error']:.2e}, "
        f"dT/T={tf_check['rel_err_T_rot']:.2e}, dL/L={tf_check['rel_err_L_norm']:.2e}, "
        f"dL_vec/L={tf_check['rel_err_L_vec']:.2e}",
        flush=True,
    )

    if args.offline_only:
        save_result(args.output, {"torque_free_self_check": tf_check})
        return

    from orbit_encounter_lab.assets import digest, require_assets
    from orbit_encounter_lab.assist_reference_kernel import prepare
    from orbit_encounter_lab.model_paths import AU, CACHE

    from ..cpu.ladder import A1_220, A2_220, PLANETS, SLICE_SEED
    from .assets import load_inputs, require_de442_assets

    require_assets()
    inputs = load_inputs()
    if not args.spin_only:
        de442s = require_de442_assets()
        adapted_de442s, _ = prepare(de442s, CACHE)

    print("Step 2: Building the ASSIST DE441 trajectory for the 2029 flyby using JPL orbit 220...", flush=True)
    flyby = build_2029_flyby_trajectory(inputs["jpl_220_initial"])
    print(
        f"  2029 perigee: JD {flyby['t_ca_jd']:.9f} TDB, d_min={flyby['d_min_km']:.4f} km "
        f"({flyby['d_min_re']:.4f} R_E), GM_earth={flyby['gm_earth']:.12e} AU^3/d^2",
        flush=True,
    )

    print(f"Step 3: Sweeping M={args.phases} initial spin phases across {len(SHAPE_VARIANTS)} variants...", flush=True)
    phis = np.linspace(0.0, 2.0 * np.pi, args.phases, endpoint=False)
    sweep_tasks = []
    for vname, cfg in SHAPE_VARIANTS.items():
        for i, phi in enumerate(phis):
            sweep_tasks.append((
                vname,
                i,
                float(phi),
                cfg["ratios"],
                cfg["nutation_deg"],
                cfg["pole_ecl_deg"],
                flyby["t_rel_days"],
                flyby["r_earth_rel"],
                flyby["gm_earth"],
                flyby["h_orb_pre"],
                flyby["h_orb_post"],
                A2_220,
            ))

    with ProcessPoolExecutor(workers) as pool:
        all_rows = list(pool.map(_sweep_worker, sweep_tasks, chunksize=16))

    variants_out = {}
    for vname, cfg in SHAPE_VARIANTS.items():
        rows = sorted([r for r in all_rows if r["variant"] == vname], key=lambda x: x["idx"])
        summary = summarize_sweep(rows)
        variants_out[vname] = {
            "config": cfg,
            "summary": summary,
            "phases": rows if vname == "nominal_sam" else None,
        }
        if variants_out[vname]["phases"] is None:
            del variants_out[vname]["phases"]
        print(
            f"  {vname:<17} P_E=[{summary['P_E_post_h']['min']:.2f}, {summary['P_E_post_h']['max']:.2f}]h "
            f"gam=[{summary['gamma_post_deg']['min']:.2f}, {summary['gamma_post_deg']['max']:.2f}]deg "
            f"E*_max={summary['E_star_post']['max']:.4f} "
            f"A2_npa=[{summary['A2_post_npa']['min']:.4e}, {summary['A2_post_npa']['max']:.4e}]",
            flush=True,
        )

    flyby_summary = {
        "t_ca_jd_tdb": flyby["t_ca_jd"],
        "d_min_km": flyby["d_min_km"],
        "d_min_re": flyby["d_min_re"],
        "window_jd_tdb": [flyby["t_start_jd"], flyby["t_end_jd"]],
        "t_split_jd_tdb": flyby["t_split_jd"],
        "h_orb_pre": flyby["h_orb_pre"].tolist(),
        "h_orb_post": flyby["h_orb_post"].tolist(),
        "orbital_plane_tilt_deg": float(np.rad2deg(np.arccos(np.clip(flyby["h_orb_pre"] @ flyby["h_orb_post"], -1.0, 1.0)))),
    }
    if args.spin_only:
        save_result(args.output, {
            "torque_free_self_check": tf_check,
            "flyby_2029": flyby_summary,
            "spin_sweep_variants": variants_out,
        })
        return

    # Calibration check for nominal_sam pre-flyby
    nom_rows = variants_out["nominal_sam"]["phases"]
    a2_npa_arr = np.array([r["A2_post_npa"] for r in nom_rows], dtype=float)
    gam_pre_nom = nom_rows[0]["gamma_pre_deg"]
    _, f_pre_nom = yarkovsky_thermal_factor(nom_rows[0]["P_E_pre_h"])
    a2_max_calibrated = float(A2_220 / np.cos(np.deg2rad(gam_pre_nom)))

    # Select 13 quantile points of A2_post_npa from nominal_sam + baselines + shape-envelope extremes
    q_probs = [0.0, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 1.0]
    a2_quantiles = [(f"q_{int(round(p*100)):03d}", float(np.quantile(a2_npa_arr, p))) for p in q_probs]
    a2_all_min = min(v["summary"]["A2_post_npa"]["min"] for v in variants_out.values())
    a2_all_max = max(v["summary"]["A2_post_npa"]["max"] for v in variants_out.values())
    de441_points = (
        [("envelope_min", float(a2_all_min))]
        + a2_quantiles
        + [("baseline_pre220", float(A2_220)), ("envelope_max", float(a2_all_max)), ("zero_yarkovsky", 0.0)]
    )

    print(f"Step 4a: Propagating {len(de441_points)} post-2029 DE441 trajectories (2029-Apr-15 -> 2036-Mar-27)...", flush=True)
    de441_tasks = [
        (lbl, a2v, flyby["t_split_jd"], flyby["y_split_bary"], False) for lbl, a2v in de441_points
    ]
    # Add 3 strict epsilon=1e-10 verification runs
    de441_strict_tasks = [
        (lbl, a2v, flyby["t_split_jd"], flyby["y_split_bary"], True)
        for lbl, a2v in [a2_quantiles[0], ("baseline_pre220", float(A2_220)), a2_quantiles[-1]]
    ]
    with ProcessPoolExecutor(workers) as pool:
        de441_runs = list(pool.map(_de441_2036_worker, de441_tasks))
        de441_strict_runs = list(pool.map(_de441_2036_worker, de441_strict_tasks))

    # Check strict monotonicity of d_2036_km with respect to A2_post
    sorted_de441 = sorted(de441_runs, key=lambda r: r["A2_post"])
    dists_sorted = np.array([r["d_2036_km"] for r in sorted_de441], dtype=float)
    a2_sorted = np.array([r["A2_post"] for r in sorted_de441], dtype=float)
    monotonic_2036 = bool(np.all(np.diff(dists_sorted) > 0) or np.all(np.diff(dists_sorted) < 0))
    if not monotonic_2036:
        raise AssertionError("2036 close-approach distance is NOT strictly monotonic in A2_post!")

    q_runs_only = [r for r in de441_runs if r["label"].startswith("q_")]
    q_dists = np.array([r["d_2036_km"] for r in q_runs_only], dtype=float)
    base_2036_km = next(r["d_2036_km"] for r in de441_runs if r["label"] == "baseline_pre220")
    slope_km_per_a2, _ = np.polyfit(a2_sorted, dists_sorted, 1)

    print(
        f"  DE441 2036 monotonic={monotonic_2036}, nominal_dispersion={np.max(q_dists)-np.min(q_dists):.3f} km "
        f"(|p95-p05|={abs(q_runs_only[-2]['d_2036_km'] - q_runs_only[1]['d_2036_km']):.3f} km)",
        flush=True,
    )

    print("Step 4b: Propagating 7 post-2029 de442s.bsp trajectories (2029-Apr-15 -> 2051-Apr)...", flush=True)
    de442_points = [
        ("envelope_min", float(a2_all_min)),
        a2_quantiles[0],
        a2_quantiles[4],
        ("baseline_pre220", float(A2_220)),
        a2_quantiles[-1],
        ("envelope_max", float(a2_all_max)),
        ("zero_yarkovsky", 0.0),
    ]
    with ProcessPoolExecutor(workers) as pool:
        de442_runs = list(pool.map(
            _de442s_2051_worker,
            [(lbl, a2v, flyby["t_split_jd"], flyby["y_split_bary"], adapted_de442s) for lbl, a2v in de442_points],
        ))

    nom_442 = [r for r in de442_runs if r["label"].startswith("q_")]
    disp_2044_nom = max(r["d_2044_km"] for r in nom_442) - min(r["d_2044_km"] for r in nom_442)
    disp_2051_nom = max(r["d_2051_km"] for r in nom_442) - min(r["d_2051_km"] for r in nom_442)
    disp_2051_env = (
        next(r["d_2051_km"] for r in de442_runs if r["label"] == "envelope_max")
        - next(r["d_2051_km"] for r in de442_runs if r["label"] == "envelope_min")
    )
    print(f"  de442s 2044 disp={disp_2044_nom:.3f} km, 2051 disp={disp_2051_nom:.3f} km (env={disp_2051_env:.3f} km)", flush=True)

    print("Step 4c: Exact CASE2009 slice-0 2036 keyhole shift measurement...", flush=True)
    archive_reference = inputs["case2009_reference"]
    w_keyhole_m = float(archive_reference["mean_width_a0_m"])
    shift_full_a2_m = float(archive_reference["mean_full_a2_shift_a0_m"])
    lever_m_per_a2 = shift_full_a2_m / A2_220

    cut0 = np.random.default_rng(SLICE_SEED).normal(size=(1, 5))[0]
    c0_unsplit = float(archive_reference["slice_0_center_z0"])
    kh_points = [
        ("baseline_pre220", float(A2_220)),
        ("q_000", float(a2_quantiles[0][1])),
        ("q_050", float(a2_quantiles[4][1])),
        ("q_100", float(a2_quantiles[-1][1])),
        ("envelope_max", float(a2_all_max)),
        ("zero_yarkovsky", 0.0),
    ]
    with ProcessPoolExecutor(workers) as pool:
        kh_runs = list(pool.map(
            _keyhole_split_worker,
            [(lbl, a2v, cut0, c0_unsplit, flyby["t_split_jd"]) for lbl, a2v in kh_points],
        ))

    kh_base_shift = next(r["shift_vs_unsplit_m"] for r in kh_runs if r["label"] == "baseline_pre220")
    for r in kh_runs:
        r["post_jump_shift_m"] = float(r["shift_vs_unsplit_m"] - kh_base_shift)
        r["post_jump_shift_over_w"] = float(r["post_jump_shift_m"] / w_keyhole_m)
        r["pre_flyby_equiv_shift_m"] = float(r["delta_A2"] * lever_m_per_a2)
        r["pre_flyby_equiv_shift_over_w"] = float(r["pre_flyby_equiv_shift_m"] / w_keyhole_m)

    result = {
        "experiment": "W2-D3: 2029 Apophis spin-orbit tidal torque and post-flyby Yarkovsky jump Delta-A2",
        "ephemeris": {
            "de441": PLANETS.name,
            "de441_sha256": digest(PLANETS),
            "de442s": de442s.name,
            "de442s_sha256": digest(de442s),
            "mission_orbit_id": "JPL#220",
            "gm_earth_au3_d2": flyby["gm_earth"],
            "AU_km": AU,
            "RE_km": RE,
        },
        "torque_free_self_check": tf_check,
        "flyby_2029": flyby_summary,
        "calibration": {
            "A1_220_au_d2": A1_220,
            "A2_pre_220_au_d2": A2_220,
            "gamma_pre_nominal_deg": float(gam_pre_nom),
            "cos_gamma_pre_nominal": float(np.cos(np.deg2rad(gam_pre_nom))),
            "A2_max_calibrated_au_d2": a2_max_calibrated,
            "thermal_inertia_SI": THERMAL_INERTIA_SI,
            "theta_pre": yarkovsky_thermal_factor(nom_rows[0]["P_E_pre_h"])[0],
            "f_th_pre": f_pre_nom,
            "keyhole_width_4_12m_ref": w_keyhole_m,
            "force_ladder_full_A2_shift_m": shift_full_a2_m,
            "force_ladder_A2_lever_m_per_au_d2": float(lever_m_per_a2),
        },
        "spin_sweep_variants": variants_out,
        "post_2029_de441_2036": {
            "runs": de441_runs,
            "strict_1e10_runs": de441_strict_runs,
            "strict_monotonic_in_A2": monotonic_2036,
            "linear_slope_km_per_au_d2": float(slope_km_per_a2),
            "nominal_sam_dispersion_km": {
                "full_range_km": float(np.max(q_dists) - np.min(q_dists)),
                "p95_minus_p05_abs_km": float(abs(q_runs_only[-2]["d_2036_km"] - q_runs_only[1]["d_2036_km"])),
                "iqr_abs_km": float(abs(q_runs_only[5]["d_2036_km"] - q_runs_only[3]["d_2036_km"])),
                "baseline_d_2036_km": float(base_2036_km),
                "envelope_full_range_km": float(
                    abs(
                        next(r["d_2036_km"] for r in de441_runs if r["label"] == "envelope_max")
                        - next(r["d_2036_km"] for r in de441_runs if r["label"] == "envelope_min")
                    )
                ),
            },
        },
        "post_2029_de442s_2051": {
            "runs": de442_runs,
            "nominal_sam_dispersion_2044_km": float(disp_2044_nom),
            "nominal_sam_dispersion_2051_km": float(disp_2051_nom),
            "envelope_dispersion_2051_km": float(disp_2051_env),
        },
        "keyhole_shift_2036": {
            "slice_index": 0,
            "width_a0_m": w_keyhole_m,
            "runs": kh_runs,
            "nominal_sam_post_jump_span_m": float(
                abs(
                    next(r["post_jump_shift_m"] for r in kh_runs if r["label"] == "q_100")
                    - next(r["post_jump_shift_m"] for r in kh_runs if r["label"] == "q_000")
                )
            ),
            "nominal_sam_post_jump_span_over_w": float(
                abs(
                    next(r["post_jump_shift_over_w"] for r in kh_runs if r["label"] == "q_100")
                    - next(r["post_jump_shift_over_w"] for r in kh_runs if r["label"] == "q_000")
                )
            ),
            "nominal_sam_pre_equiv_span_m": float(
                abs(
                    next(r["pre_flyby_equiv_shift_m"] for r in kh_runs if r["label"] == "q_100")
                    - next(r["pre_flyby_equiv_shift_m"] for r in kh_runs if r["label"] == "q_000")
                )
            ),
            "nominal_sam_pre_equiv_span_over_w": float(
                abs(
                    next(r["pre_flyby_equiv_shift_over_w"] for r in kh_runs if r["label"] == "q_100")
                    - next(r["pre_flyby_equiv_shift_over_w"] for r in kh_runs if r["label"] == "q_000")
                )
            ),
        },
        "elapsed_seconds": float(perf_counter() - t_wall0),
    }

    save_result(args.output, result)
    print(f"Saved {args.output} cleanly in {result['elapsed_seconds']:.1f} s (0 NaN/Inf verified).", flush=True)


if __name__ == "__main__":
    main()
