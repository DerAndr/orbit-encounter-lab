"""Multivariate Bernstein range bounds and the seeded curved-keyhole coverage calculation."""

from functools import lru_cache
import math

import numpy as np
from numpy.polynomial.chebyshev import chebvander
from scipy.stats import beta, t

from .cpu.statistics import draw_proposal, features

OFFLINE_TRUTH_SEED = 20261224
OFFLINE_REPEAT_SEED = 20261234
GRAVITY_CENTER_SHIFT = 0.0009323608398436045


@lru_cache(maxsize=32)
def cheb_to_bernstein_1d(deg):
    """Exact 1D matrix M mapping Chebyshev T_k(2t-1) coefficients to degree-deg Bernstein on [0, 1]."""
    M = np.zeros((deg + 1, deg + 1), dtype=float)
    for k in range(deg + 1):
        for j in range(deg + 1):
            total = 0.0
            for m in range(max(0, j - deg + k), min(k, j) + 1):
                sign = -1.0 if ((k - m) & 1) else 1.0
                total += sign * math.comb(2 * k, 2 * m) * math.comb(deg - k, j - m)
            M[j, k] = total / math.comb(deg, j)
    return M


def cheb_to_bernstein_nd(cheb_tensor):
    """Convert an ND Chebyshev coefficient tensor on [-1, 1]^m to a Bernstein tensor on [0, 1]^m."""
    B = np.asarray(cheb_tensor, dtype=float)
    for axis, size in enumerate(B.shape):
        deg = size - 1
        M = cheb_to_bernstein_1d(deg)
        B = np.moveaxis(np.tensordot(M, B, axes=([1], [axis])), 0, axis)
    return B


def split_bernstein_nd(B, axis, fraction=0.5):
    """Exact de Casteljau subdivision of an ND Bernstein tensor along `axis` at `fraction` in (0, 1)."""
    B0 = np.moveaxis(B, axis, 0)
    work = B0.copy()
    left = B0.copy()
    right = B0.copy()
    one_minus = 1.0 - fraction
    for i in range(1, B0.shape[0]):
        work = one_minus * work[:-1] + fraction * work[1:]
        left[i] = work[0]
        right[-i - 1] = work[-1]
    return np.moveaxis(left, 0, axis), np.moveaxis(right, 0, axis)


def restrict_bernstein_nd(B, bounds):
    """Restrict an ND Bernstein tensor on [0, 1]^m to sub-box `bounds = [(lo_0, hi_0), ...]`."""
    sub = np.asarray(B, dtype=float)
    for axis, (lo, hi) in enumerate(bounds):
        if lo > 0.0:
            _, sub = split_bernstein_nd(sub, axis, float(lo))
        if hi < 1.0:
            frac = (float(hi) - float(lo)) / (1.0 - float(lo))
            sub, _ = split_bernstein_nd(sub, axis, frac)
    return sub


def eval_cheb_nd(C, u):
    """Evaluate an ND Chebyshev tensor C on points u in [-1, 1]^m (shape (n, m))."""
    u = np.atleast_2d(u)
    ndim = C.ndim
    Ts = [chebvander(u[:, ax], C.shape[ax] - 1) for ax in range(ndim)]
    if ndim == 2:
        return np.einsum("ij,pi,pj->p", C, Ts[0], Ts[1])
    if ndim == 6:
        return np.einsum(
            "ijklmn,pi,pj,pk,pl,pm,pn->p", C, Ts[0], Ts[1], Ts[2], Ts[3], Ts[4], Ts[5]
        )
    out = np.broadcast_to(C, (len(u),) + C.shape).copy()
    for ax in range(ndim):
        out = np.einsum("p...k,pk->p...", np.moveaxis(out, 1, -1), Ts[ax])
    return out


def eval_bernstein_nd(B, t_pts):
    """Evaluate an ND Bernstein tensor B on points t_pts in [0, 1]^m (shape (n, m))."""
    t_pts = np.atleast_2d(t_pts)
    ndim = B.ndim
    Bs = []
    for ax in range(ndim):
        deg = B.shape[ax] - 1
        t_ax = t_pts[:, ax]
        col = np.empty((len(t_ax), deg + 1), dtype=float)
        for j in range(deg + 1):
            col[:, j] = math.comb(deg, j) * (t_ax**j) * ((1.0 - t_ax) ** (deg - j))
        Bs.append(col)
    if ndim == 2:
        return np.einsum("ij,pi,pj->p", B, Bs[0], Bs[1])
    if ndim == 6:
        return np.einsum(
            "ijklmn,pi,pj,pk,pl,pm,pn->p", B, Bs[0], Bs[1], Bs[2], Bs[3], Bs[4], Bs[5]
        )
    raise ValueError(f"Unsupported ndim={ndim}")


def unit_test_bernstein_enclosure():
    """Verify 2D & 6D Chebyshev-to-Bernstein equivalence, enclosure on sub-boxes, and tightening."""
    rng = np.random.default_rng(20260414)

    # 1) Non-trivial 2D coupled Chebyshev polynomial (deg 6 x deg 3)
    C2 = rng.normal(size=(7, 4))
    B2 = cheb_to_bernstein_nd(C2)
    t_rand = rng.uniform(0.0, 1.0, size=(200, 2))
    val_cheb2 = eval_cheb_nd(C2, 2.0 * t_rand - 1.0)
    val_bern2 = eval_bernstein_nd(B2, t_rand)
    max_basis_err_2d = float(np.max(np.abs(val_cheb2 - val_bern2)))
    assert max_basis_err_2d < 1e-12, f"2D basis mismatch: {max_basis_err_2d}"

    # Subdivide into 4x4 = 16 sub-boxes and verify enclosure & tightening
    root_span_2d = float(B2.max() - B2.min())
    max_viol_2d = 0.0
    sub_spans_2d = []
    for i in range(4):
        for j in range(4):
            b0 = (i * 0.25, (i + 1) * 0.25)
            b1 = (j * 0.25, (j + 1) * 0.25)
            B_sub = restrict_bernstein_nd(B2, [b0, b1])
            pts = np.column_stack(
                (
                    rng.uniform(b0[0], b0[1], size=1000),
                    rng.uniform(b1[0], b1[1], size=1000),
                )
            )
            vals = eval_cheb_nd(C2, 2.0 * pts - 1.0)
            bmin, bmax = float(B_sub.min()), float(B_sub.max())
            viol = max(bmin - float(vals.min()), float(vals.max()) - bmax, 0.0)
            max_viol_2d = max(max_viol_2d, viol)
            sub_spans_2d.append(bmax - bmin)
    assert max_viol_2d < 1e-12, f"2D enclosure violated: {max_viol_2d}"
    assert max(sub_spans_2d) < root_span_2d

    # 2) Non-trivial 6D anisotropic Chebyshev polynomial (deg 6 along z0, deg 2 along y1..y5)
    C6 = np.zeros((7, 3, 3, 3, 3, 3), dtype=float)
    C6[:, 0, 0, 0, 0, 0] = rng.normal(size=7)
    for ax in range(1, 6):
        sl1 = [0] * 6
        sl1[ax] = 1
        C6[tuple(sl1)] = rng.normal()
        sl2 = [0] * 6
        sl2[ax] = 2
        C6[tuple(sl2)] = rng.normal()
        # Cross terms between z0 and y_ax
        slc = [0] * 6
        slc[0] = 2
        slc[ax] = 1
        C6[tuple(slc)] = 0.3 * rng.normal()
    C6[1, 1, 1, 0, 0, 0] = 0.4
    C6[0, 0, 1, 1, 0, 0] = -0.5

    B6 = cheb_to_bernstein_nd(C6)
    t6_rand = rng.uniform(0.0, 1.0, size=(250, 6))
    val_cheb6 = eval_cheb_nd(C6, 2.0 * t6_rand - 1.0)
    val_bern6 = eval_bernstein_nd(B6, t6_rand)
    max_basis_err_6d = float(np.max(np.abs(val_cheb6 - val_bern6)))
    assert max_basis_err_6d < 1e-12, f"6D basis mismatch: {max_basis_err_6d}"

    # Subdivide 4 levels (3 along axis 0, 1 along axis 1 -> 16 sub-boxes)
    boxes = [(np.zeros(6), np.ones(6), B6)]
    for split_ax in (0, 0, 0, 1):
        nxt = []
        for lo, hi, bx in boxes:
            mid = 0.5 * (lo[split_ax] + hi[split_ax])
            bl, br = split_bernstein_nd(bx, split_ax, 0.5)
            hi_l = hi.copy()
            hi_l[split_ax] = mid
            lo_r = lo.copy()
            lo_r[split_ax] = mid
            nxt.append((lo, hi_l, bl))
            nxt.append((lo_r, hi, br))
        boxes = nxt

    root_span_6d = float(B6.max() - B6.min())
    max_viol_6d = 0.0
    sub_spans_6d = []
    for lo, hi, bx in boxes:
        pts = lo + (hi - lo) * rng.uniform(0.0, 1.0, size=(1000, 6))
        vals = eval_cheb_nd(C6, 2.0 * pts - 1.0)
        bmin, bmax = float(bx.min()), float(bx.max())
        viol = max(bmin - float(vals.min()), float(vals.max()) - bmax, 0.0)
        max_viol_6d = max(max_viol_6d, viol)
        sub_spans_6d.append(bmax - bmin)
    assert max_viol_6d < 1e-12, f"6D enclosure violated: {max_viol_6d}"
    assert max(sub_spans_6d) < root_span_6d

    return {
        "passed": True,
        "test_2d_shape": [7, 4],
        "test_2d_subboxes": 16,
        "test_2d_basis_max_error": max_basis_err_2d,
        "test_2d_enclosure_max_violation": max_viol_2d,
        "test_2d_root_span": root_span_2d,
        "test_2d_max_subbox_span": float(max(sub_spans_2d)),
        "test_6d_shape": [7, 3, 3, 3, 3, 3],
        "test_6d_subboxes": 16,
        "test_6d_basis_max_error": max_basis_err_6d,
        "test_6d_enclosure_max_violation": max_viol_6d,
        "test_6d_root_span": root_span_6d,
        "test_6d_max_subbox_span": float(max(sub_spans_6d)),
    }


def build_design_matrix(u0, uy, d_par):
    """Build anisotropic Chebyshev design matrix: deg d_par in u0 + full quadratic in uy in [-1, 1]^5."""
    cols = [chebvander(u0, d_par)]
    cols.extend(uy[:, i] for i in range(5))
    cols.extend(2.0 * uy[:, i] ** 2 - 1.0 for i in range(5))
    cols.extend(uy[:, i] * uy[:, j] for i in range(5) for j in range(i + 1, 5))
    return np.column_stack(cols)


def coeff_vec_to_cheb_tensor(coef, d_par):
    """Pack 1D regression coefficients from build_design_matrix into 6D Chebyshev tensor."""
    C = np.zeros((d_par + 1, 3, 3, 3, 3, 3), dtype=float)
    C[:, 0, 0, 0, 0, 0] = coef[: d_par + 1]
    idx = d_par + 1
    for i in range(5):
        sl = [0] * 6
        sl[i + 1] = 1
        C[tuple(sl)] = coef[idx]
        idx += 1
    for i in range(5):
        sl = [0] * 6
        sl[i + 1] = 2
        C[tuple(sl)] = coef[idx]
        idx += 1
    for i in range(5):
        for j in range(i + 1, 5):
            sl = [0] * 6
            sl[i + 1] = 1
            sl[j + 1] = 1
            C[tuple(sl)] = coef[idx]
            idx += 1
    assert idx == len(coef)
    return C


class LazyBernsteinCertifier:
    """Memoized adaptive 6D Bernstein subdivision tree for certifying signed keyhole distance g = (s/hw)^2 - 1."""

    def __init__(self, B_s, hw, tau_g=0.05, max_depth=22):
        self.hw = float(hw)
        self.tau_g = float(tau_g)
        self.max_depth = int(max_depth)
        self.root = {
            "B": np.asarray(B_s, dtype=float),
            "lo": np.zeros(6, dtype=float),
            "hi": np.ones(6, dtype=float),
            "leaf_status": None,
            "split_ax": None,
            "mid": None,
            "left": None,
            "right": None,
        }
        self._init_node_status(self.root, depth=0)
        self.nodes_created = 1

    def _init_node_status(self, node, depth):
        B = node["B"]
        smin = float(B.min())
        smax = float(B.max())
        hw2 = self.hw * self.hw
        gmax = max(smin * smin, smax * smax) / hw2 - 1.0
        gmin = (
            -1.0
            if (smin <= 0.0 <= smax)
            else (min(smin * smin, smax * smax) / hw2 - 1.0)
        )
        if gmax < -self.tau_g:
            node["leaf_status"] = 1  # CERTIFIED HIT
        elif gmin > self.tau_g:
            node["leaf_status"] = 0  # CERTIFIED MISS
        elif depth >= self.max_depth:
            node["leaf_status"] = -1  # UNCERTAIN BOUNDARY

    def _expand(self, node, depth):
        B = node["B"]
        ranges = [
            float(np.ptp(np.moveaxis(B, ax, 0).reshape(B.shape[ax], -1), axis=0).max())
            for ax in range(6)
        ]
        ax = int(np.argmax(ranges))
        lo = node["lo"]
        hi = node["hi"]
        mid = 0.5 * (lo[ax] + hi[ax])
        bl, br = split_bernstein_nd(B, ax, 0.5)
        hi_l = hi.copy()
        hi_l[ax] = mid
        lo_r = lo.copy()
        lo_r[ax] = mid
        node["split_ax"] = ax
        node["mid"] = mid
        node["left"] = {
            "B": bl,
            "lo": lo,
            "hi": hi_l,
            "leaf_status": None,
            "split_ax": None,
            "mid": None,
            "left": None,
            "right": None,
        }
        node["right"] = {
            "B": br,
            "lo": lo_r,
            "hi": hi,
            "leaf_status": None,
            "split_ax": None,
            "mid": None,
            "left": None,
            "right": None,
        }
        self._init_node_status(node["left"], depth + 1)
        self._init_node_status(node["right"], depth + 1)
        self.nodes_created += 2

    def classify_points(self, t_pts, s_pointwise):
        """Classify points t_pts in [0, 1]^6 using the memoized Bernstein subdivision tree."""
        n = len(t_pts)
        cert_hit = np.zeros(n, dtype=bool)
        cert_miss = np.zeros(n, dtype=bool)
        boundary = np.zeros(n, dtype=bool)

        def walk(node, idx, depth):
            if len(idx) == 0:
                return
            st = node["leaf_status"]
            if st == 1:
                cert_hit[idx] = True
                return
            if st == 0:
                cert_miss[idx] = True
                return
            if st == -1:
                boundary[idx] = True
                return
            if node["left"] is None:
                self._expand(node, depth)
            ax = node["split_ax"]
            mid = node["mid"]
            mask_l = t_pts[idx, ax] <= mid
            walk(node["left"], idx[mask_l], depth + 1)
            walk(node["right"], idx[~mask_l], depth + 1)

        in_box = np.all((t_pts >= 0.0) & (t_pts <= 1.0), axis=1)
        out_z0 = (t_pts[:, 0] < 0.0) | (t_pts[:, 0] > 1.0)
        cert_miss[out_z0] = True
        boundary[(~in_box) & (~out_z0)] = True
        walk(self.root, np.flatnonzero(in_box), 0)

        i_tilde = np.where(
            cert_hit,
            1.0,
            np.where(cert_miss, 0.0, (np.abs(s_pointwise) <= self.hw).astype(float)),
        )
        return cert_hit, cert_miss, boundary, i_tilde


def evaluate_s_surrogate(C_s, z, coeff_sol, dx_c, l0, ly):
    """Pointwise evaluation of the 6D Chebyshev surrogate s_tilde(z0, y)."""
    d = z[:, 0] - (features(z[:, 1:]) @ coeff_sol + dx_c)
    u0 = d / l0
    uy = z[:, 1:] / ly
    d_par = C_s.shape[0] - 1
    in_z0 = np.abs(u0) <= 1.0
    s_vals = np.empty(len(z), dtype=float)
    s_vals[~in_z0] = d[
        ~in_z0
    ]  # Outside polynomial z0-box, fallback to linear offset (|d| > l0 >> hw)
    if np.any(in_z0):
        X = build_design_matrix(u0[in_z0], uy[in_z0], d_par)
        # Flatten coefficients matching build_design_matrix order
        coef = [C_s[:, 0, 0, 0, 0, 0]]
        c_lin = [C_s[tuple([0] * (i + 1) + [1] + [0] * (5 - i - 1))] for i in range(5)]
        c_sq = [C_s[tuple([0] * (i + 1) + [2] + [0] * (5 - i - 1))] for i in range(5)]
        c_cr = []
        for i in range(5):
            for j in range(i + 1, 5):
                sl = [0] * 6
                sl[i + 1] = 1
                sl[j + 1] = 1
                c_cr.append(C_s[tuple(sl)])
        vec = np.concatenate([coef[0], c_lin, c_sq, c_cr])
        s_vals[in_z0] = X @ vec
    t_pts = np.column_stack(((u0 + 1.0) * 0.5, (uy + 1.0) * 0.5))
    return t_pts, s_vals


def run_offline_curved_keyhole_verification(
    branch_solar, pi_cert=0.05, tau_g=0.05, n_repeats=1024
):
    """Estimate bias and interval coverage across accurate and under-resolved surrogates."""
    coeff_sol = np.array(branch_solar["coeff"], dtype=float)
    sd_sol = float(branch_solar["sd"])
    dx_grav = GRAVITY_CENTER_SHIFT
    hw_grav = 0.0011978393554686884 / 2.0
    proxy_off = -0.0000285
    l0, ly = 0.0025, 4.0
    amp = 0.00058  # Strong nonlinear quartic-Gaussian B-plane curvature

    def s_true_fn(z0, y):
        d0 = z0 - (features(y) @ coeff_sol + proxy_off + dx_grav)
        u = d0 / l0
        return d0 + amp * (8.0 * u**4 - 8.0 * u**2 + 1.0) * np.exp(-0.9 * u**2)

    b_prop = [
        dict(
            branch_solar,
            coeff=[coeff_sol[0] + dx_grav, *coeff_sol[1:]],
            sd=1.15 * sd_sol,
        )
    ]

    # High-precision reference P_true via 4,000,000 proposal draws
    rng_t = np.random.default_rng(OFFLINE_TRUTH_SEED)
    zt, wt = draw_proposal(rng_t, 4_000_000, b_prop)
    it = np.abs(s_true_fn(zt[:, 0], zt[:, 1:])) <= hw_grav
    p_true = float(np.mean(wt * it))
    p_true_se = float(np.std(wt * it, ddof=1) / np.sqrt(len(wt)))

    regimes = []
    for d_par in (6, 2, 1):
        rng_g = np.random.default_rng(OFFLINE_REPEAT_SEED + d_par)
        d_unif = np.linspace(-l0, l0, 17)
        s_1d = s_true_fn(
            features(np.zeros((17, 5))) @ coeff_sol + proxy_off + dx_grav + d_unif,
            np.zeros((17, 5)),
        )
        c_1d = np.linalg.lstsq(chebvander(d_unif / l0, d_par), s_1d, rcond=None)[0]
        ys_35 = rng_g.normal(size=(35, 5))
        s_5d = (
            s_true_fn(features(ys_35) @ coeff_sol + proxy_off + dx_grav, ys_35)
            - s_true_fn(
                features(np.zeros((1, 5))) @ coeff_sol + proxy_off + dx_grav,
                np.zeros((1, 5)),
            )[0]
        )
        X5 = build_design_matrix(np.zeros(35), ys_35 / ly, 0)[:, 1:]
        c_5d = np.linalg.lstsq(X5, s_5d, rcond=None)[0]
        C_s = coeff_vec_to_cheb_tensor(np.concatenate([c_1d, c_5d]), d_par)
        B_s = cheb_to_bernstein_nd(C_s)
        certifier = LazyBernsteinCertifier(B_s, hw_grav, tau_g=tau_g, max_depth=16)

        rng_rep = np.random.default_rng(OFFLINE_REPEAT_SEED + 100 * d_par)
        n_rep = 512
        total_draws = n_repeats * n_rep
        z_all, w_all = draw_proposal(rng_rep, total_draws, b_prop)
        t_pts, s_pt = evaluate_s_surrogate(
            C_s, z_all, coeff_sol, proxy_off + dx_grav, l0, ly
        )
        cert_hit, cert_miss, boundary, i_tilde = certifier.classify_points(t_pts, s_pt)
        i_true_all = (np.abs(s_true_fn(z_all[:, 0], z_all[:, 1:])) <= hw_grav).astype(
            float
        )

        cert_mask = cert_hit | cert_miss
        pi = np.where(cert_mask, pi_cert, 1.0)
        xi = boundary | (rng_rep.random(total_draws) < pi_cert)
        delta_pb = np.where(xi, i_true_all - i_tilde, 0.0)
        y_pb = w_all * (i_tilde + (xi / pi) * delta_pb)

        y_mat = y_pb.reshape(n_repeats, n_rep)
        w_mat = w_all.reshape(n_repeats, n_rep)
        xi_mat = xi.reshape(n_repeats, n_rep)
        pi_mat = pi.reshape(n_repeats, n_rep)
        del_mat = delta_pb.reshape(n_repeats, n_rep)
        miscls_mat = (cert_mask & (np.abs(i_true_all - i_tilde) > 0.5)).reshape(
            n_repeats, n_rep
        )

        ests = y_mat.mean(axis=1)
        var_totals = y_mat.var(axis=1, ddof=1) / n_rep
        rep_ses = np.sqrt(var_totals)
        var_audits = np.sum(
            (w_mat**2) * xi_mat * ((1.0 - pi_mat) / (pi_mat**2)) * (del_mat**2), axis=1
        ) / (n_rep**2)
        eval_fracs = xi_mat.mean(axis=1)
        cert_miscls = miscls_mat.sum(axis=1)

        cov_norm = int(
            np.sum(
                (ests - 1.959963984540054 * rep_ses <= p_true)
                & (p_true <= ests + 1.959963984540054 * rep_ses)
            )
        )
        batches = y_mat.reshape(n_repeats, 16, n_rep // 16).mean(axis=2)
        half_t = float(t.ppf(0.975, 15)) * batches.std(axis=1, ddof=1) / 4.0
        cov_t15 = int(np.sum((ests - half_t <= p_true) & (p_true <= ests + half_t)))

        emp_var = float(ests.var(ddof=1))
        bias = float(ests.mean() - p_true)
        bias_se = float(np.sqrt(emp_var / n_repeats))
        cp95 = [
            float(beta.ppf(0.025, cov_norm, n_repeats - cov_norm + 1))
            if cov_norm
            else 0.0,
            float(beta.ppf(0.975, cov_norm + 1, n_repeats - cov_norm))
            if cov_norm < n_repeats
            else 1.0,
        ]
        regimes.append(
            {
                "d_par": int(d_par),
                "label": "high_accuracy" if d_par == 6 else f"under_resolved_d{d_par}",
                "mean_eval_fraction": float(eval_fracs.mean()),
                "mean_certified_misclassifications_per_512": float(cert_miscls.mean()),
                "tree_nodes_cached": int(certifier.nodes_created),
                "mean_estimate": float(ests.mean()),
                "bias": bias,
                "bias_se": bias_se,
                "bias_z_score": float(bias / bias_se),
                "empirical_sd_across_repeats": float(np.sqrt(emp_var)),
                "rms_reported_se": float(np.sqrt(np.mean(var_totals))),
                "mean_estimated_var_audit": float(var_audits.mean()),
                "mean_estimated_var_total": float(var_totals.mean()),
                "coverage_95_normal": {
                    "covered": int(cov_norm),
                    "repeats": int(n_repeats),
                    "rate": float(cov_norm / n_repeats),
                    "clopper_pearson_95": cp95,
                },
                "coverage_95_block_t15": {
                    "covered": int(cov_t15),
                    "repeats": int(n_repeats),
                    "rate": float(cov_t15 / n_repeats),
                },
            }
        )

    return {
        "p_true_curved_keyhole": p_true,
        "p_true_mc_se": p_true_se,
        "curvature_amplitude_sigma": amp,
        "n_per_repeat": 512,
        "n_repeats": int(n_repeats),
        "pi_cert": float(pi_cert),
        "tau_g": float(tau_g),
        "regimes": regimes,
    }
