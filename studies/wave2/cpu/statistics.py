"""Paired transition statistics and the defensive Gaussian proposal."""

import numpy as np
from scipy.special import logsumexp


def transition_report(before, after, weights, max_weight=10.0):
    a, b, w = (
        np.asarray(before, bool),
        np.asarray(after, bool),
        np.asarray(weights, float),
    )
    if not (
        a.ndim == 1
        and a.shape == b.shape == w.shape
        and len(w) > 1
        and np.isfinite(w).all()
        and np.all((w > 0) & (w <= max_weight + 1e-12))
    ):
        raise ValueError("Invalid paired outcomes or importance weights")
    n = len(w)
    loss = w * (a & ~b)
    gain = w * (~a & b)
    shared = w * (a & b)

    def estimate(v):
        return dict(value=float(v.mean()), se=float(v.std(ddof=1) / np.sqrt(n)))

    def event(v):
        r = estimate(v)
        if not v.any():
            r.update(
                se=None,
                upper95=float(min(1.0, max_weight * (-np.expm1(np.log(0.05) / n)))),
            )
        return r

    def fraction(num, den, boundary):
        mean_d = den.mean()
        if mean_d <= 0:
            return dict(value=None, se=None)
        ratio = num.mean() / mean_d
        err = np.std(num - ratio * den, ddof=1) / (mean_d * np.sqrt(n))
        return dict(value=float(ratio), se=None if boundary else float(err))

    turnover = event(loss + gain)
    net = estimate(gain - loss)
    if "upper95" in turnover:
        # Neither sign was seen. The population difference is bounded by the changed mass.
        net.update(se=None, interval95=[-turnover["upper95"], turnover["upper95"]])
    return dict(
        n=n,
        counts=dict(
            loss=int((loss > 0).sum()),
            gain=int((gain > 0).sum()),
            shared=int((shared > 0).sum()),
            neither=int((~a & ~b).sum()),
        ),
        before=event(loss + shared),
        after=event(gain + shared),
        loss=event(loss),
        gain=event(gain),
        shared=event(shared),
        turnover=turnover,
        net_change=net,
        loss_given_before_hit=fraction(loss, w * a, not loss.any() or not shared.any()),
        gain_given_before_miss=fraction(gain, 1 - w * a, not gain.any()),
        new_given_after_hit=fraction(gain, w * b, not gain.any() or not shared.any()),
    )


def features(y):
    cols = [np.ones(len(y)), *y.T]
    cols.extend(y[:, i] * y[:, j] for i in range(5) for j in range(i + 1))
    return np.column_stack(cols)


def draw_proposal(rng, n, branches):
    z = rng.normal(size=(n, 6))
    labels = rng.random(n)
    shifted = rng.normal(size=n)
    centers = [features(z[:, 1:]) @ np.array(b["coeff"]) for b in branches]
    for j, (b, m) in enumerate(zip(branches, centers)):
        active = (labels >= 0.1 + 0.9 * j / len(branches)) & (
            labels < 0.1 + 0.9 * (j + 1) / len(branches)
        )
        z[active, 0] = m[active] + b["sd"] * shifted[active]
    ratio = np.full(n, 0.1)
    for b, m in zip(branches, centers):
        ratio += (
            0.9
            / len(branches)
            / b["sd"]
            * np.exp(0.5 * (z[:, 0] ** 2 - ((z[:, 0] - m) / b["sd"]) ** 2))
        )
    return z, 1 / ratio


def verify_weights(z, w, branches):
    # Independent log-density computation, including ALL mixture branches and prior support.
    logs = [np.full(len(z), np.log(0.1))]
    for b in branches:
        m = features(z[:, 1:]) @ b["coeff"]
        logs.append(
            np.log(0.9 / len(branches) / b["sd"])
            + 0.5 * (z[:, 0] ** 2 - ((z[:, 0] - m) / b["sd"]) ** 2)
        )
    np.testing.assert_allclose(
        w, np.exp(-logsumexp(np.stack(logs), axis=0)), rtol=2e-13
    )
    if not np.all((w > 0) & (w <= 10.0 + 1e-12)):
        raise ArithmeticError("Invalid defensive importance weights")
