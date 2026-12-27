"""Rolling recalibration: correct the logit slope and intercept using only resolved past forecasts."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def rolling(p, y, time, h, prior_sd=0.3, min_origins=5):
    """Forecasts at T are adjusted by a fit on forecasts with t + h <= T, shrunk toward no change."""
    p, y, time = np.clip(np.asarray(p, float), 1e-5, 1 - 1e-5), np.asarray(y, float), np.asarray(time)
    x, out = logit(p), p.copy()
    for T in np.unique(time):
        past = (time + h <= T) & ~np.isnan(y)
        if len(np.unique(time[past])) < min_origins:
            continue
        px, py = x[past], y[past]
        c = px.mean()  # centre so slope and level are separate corrections

        def loss(b, px=px, py=py, c=c):
            z = b[0] + c + b[1] * (px - c)
            return np.sum(np.logaddexp(0, z) - py * z) + ((b[0] ** 2 + (b[1] - 1) ** 2) / (2 * prior_sd**2))

        b = minimize(loss, [0.0, 1.0], method="BFGS").x
        now = time == T
        out[now] = expit(b[0] + c + b[1] * (x[now] - c))
    return out
