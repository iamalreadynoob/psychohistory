"""The unified equation. P(event e affects >= n within h years) = 1 - exp(-L); see experiments/004-one-equation.md.

    ln L = a_e + w_e.s(x) + k_e.m_e + g_e(x) ln h + p_e ln Pop - alpha_e N - beta_e softplus(N - c_e),   N = ln(n / n_min)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.flatten_util
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from .events import EVENTS, FEATURES, HORIZONS, OWN, SIZES, hit

jax.config.update("jax_enable_x64", True)
LNH = np.log(np.array(HORIZONS, float))


def logsize(event, n):
    return 0.0 if n is None else float(np.log(n / SIZES[event][0]))


GRID = {e: np.array([logsize(e, n) for n in SIZES[e]]) for e in EVENTS}
BEND = {e: float(np.median(GRID[e])) for e in EVENTS}


@dataclass
class Scaler:
    mid: np.ndarray = field(default=None)
    mean: np.ndarray = field(default=None)
    sd: np.ndarray = field(default=None)

    def fit(self, X):
        self.mid = np.nanmedian(X, 0)
        X = np.where(np.isnan(X), self.mid, X)
        self.mean, self.sd = X.mean(0), np.maximum(X.std(0), 1e-9)
        return self

    def __call__(self, X):
        return np.clip((np.where(np.isnan(X), self.mid, X) - self.mean) / self.sd, -4, 4)


def cell_weights(y, w):
    """Weight rows so that every cell counts equally, relative to how uncertain it is."""
    ok = ~np.isnan(y)
    if not ok.any():
        return np.zeros_like(y)
    p = np.clip((w[ok] @ y[ok] + 0.5) / (w[ok].sum() + 1), 1e-4, 1 - 1e-4)
    entropy = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    return np.where(ok, w / (w[ok].sum() * entropy), 0.0)


def log_hazard(q, e, Z, O, pop, lnh, size):
    """ln L with shape (rows, horizons, sizes)."""
    s = Z @ q["V"]
    if "A" in q:
        s = s + jnp.tanh(Z @ q["A"] + q["b"]) @ q["C"]
    base = q["a"][e] + s @ q["w"][e] + O @ q["k"][e] + q["pi"][e] * pop
    g = jax.nn.softplus(q["g"][e] + O @ q["gk"][e])
    al, be = jax.nn.softplus(q["al"][e]), jax.nn.softplus(q["be"][e])
    tail = al * size + be * (jax.nn.softplus(size - q["bend"][e]) - jax.nn.softplus(-q["bend"][e]))
    return base[:, None, None] + g[:, None, None] * lnh[None, :, None] - tail[None, None, :]


class Equation:
    """Penalised maximum likelihood. hidden=0 gives the plain equation, hidden>0 the neural one."""

    def __init__(self, factors=3, ridge=0.003, hidden=0, half_life=15, seed=0, maxiter=300):
        self.K, self.ridge, self.hidden, self.hl, self.seed, self.maxiter = factors, ridge, hidden, half_life, seed, maxiter

    def _inputs(self, rows):
        Z = self.sz(rows[FEATURES].to_numpy(float))
        O = np.stack([self.so[e](rows[OWN[e]].to_numpy(float)) for e in EVENTS])
        pop = rows["log_pop"].to_numpy(float)
        return Z, O, np.where(np.isnan(pop), self.pop0, pop) - self.pop0

    def fit(self, rows, mags, weight=None):
        self.sz = Scaler().fit(rows[FEATURES].to_numpy(float))
        self.so = {e: Scaler().fit(rows[OWN[e]].to_numpy(float)) for e in EVENTS}
        self.pop0 = float(np.nanmedian(rows["log_pop"]))
        Z, O, pop = self._inputs(rows)
        t = rows["time"].to_numpy(float)
        w = 0.5 ** ((t.max() - t) / self.hl) * (1 if weight is None else weight)
        Y, W = [], []
        for e in EVENTS:
            y = np.stack([np.stack([hit(mags[e, h], n) for n in SIZES[e]], 1) for h in HORIZONS], 1)
            v = np.stack([np.stack([cell_weights(y[:, i, j], w) for j in range(y.shape[2])], 1) for i in range(y.shape[1])], 1)
            Y.append(jnp.asarray(np.nan_to_num(y)))
            W.append(jnp.asarray(v / (v.shape[1] * v.shape[2])))
        r, E, F = np.random.default_rng(self.seed), len(EVENTS), Z.shape[1]
        q = {"a": np.full(E, -3.0), "V": 0.01 * r.normal(size=(F, self.K)), "w": r.normal(size=(E, self.K)), "k": np.zeros((E, 3)), "g": np.full(E, 0.3),
             "gk": np.zeros((E, 3)), "pi": np.zeros(E), "al": np.full(E, -0.5), "be": np.full(E, -2.0)}
        if self.hidden:
            q |= {"A": 0.3 * r.normal(size=(F, self.hidden)) / np.sqrt(F) * 3, "b": 0.3 * r.normal(size=self.hidden), "C": 0.01 * r.normal(size=(self.hidden, self.K))}
        bend = jnp.array([BEND[e] for e in EVENTS])
        flat, unravel = jax.flatten_util.ravel_pytree(q)
        Zj, Oj, pj, lh = map(jnp.asarray, (Z, O, pop, LNH))
        sizes = [jnp.asarray(GRID[e]) for e in EVENTS]
        lam = {"V": 1.0, "w": 0.05, "k": 0.2, "gk": 1.0, "A": 0.5, "C": 1.0}

        def loss(x):
            p = unravel(x) | {"bend": bend}
            total = 0.0
            for i in range(E):
                L = jnp.exp(jnp.clip(log_hazard(p, i, Zj, Oj[i], pj, lh, sizes[i]), -15, 4))
                total += jnp.sum(W[i] * (Y[i] * -jnp.log(-jnp.expm1(-L)) + (1 - Y[i]) * L))
            return total / E + self.ridge * sum(c * jnp.sum(p[k] ** 2) for k, c in lam.items() if k in p)

        f = jax.jit(jax.value_and_grad(loss))
        res = minimize(lambda x: tuple(np.asarray(v, float) for v in f(x)), np.asarray(flat), jac=True, method="L-BFGS-B", options={"maxiter": self.maxiter})
        self.q = {k: np.asarray(v) for k, v in unravel(res.x).items()} | {"bend": np.asarray(bend)}
        self.loss, self.iterations = float(res.fun), res.nit
        return self

    def hazard(self, rows, event, horizons, sizes):
        """ln L for any horizon and size, not only the ones used in fitting."""
        Z, O, pop = self._inputs(rows)
        i = EVENTS.index(event)
        size = np.array([logsize(event, n) for n in sizes])
        return np.asarray(log_hazard(self.q, i, Z, O[i], pop, np.log(np.asarray(horizons, float)), size))

    def predict(self, rows, event, horizons=HORIZONS, sizes=None):
        return -np.expm1(-np.exp(np.clip(self.hazard(rows, event, horizons, sizes or SIZES[event]), -15, 4)))


def stack(rows, mags=None, cells=None, weight=None, half_life=15):
    """One long table: features, momentum, event identity, ln h and ln size, with cell weights if outcomes are given."""
    X = rows[[*FEATURES, "log_pop"]].to_numpy(np.float32)
    t = rows["time"].to_numpy(float)
    w = 0.5 ** ((t.max() - t) / half_life) * (1 if weight is None else weight)
    parts, ys, ws = [], [], []
    for e, h, n in cells or [(ev, yr, sz) for ev in EVENTS for yr in HORIZONS for sz in SIZES[ev]]:
        ok = np.ones(len(rows), bool)
        if mags is not None:
            y = hit(mags[e, h], n)
            ok = ~np.isnan(y)
            ys.append(y[ok])
            ws.append(cell_weights(y, w)[ok])
        parts.append(np.column_stack([X[ok], rows[OWN[e]].to_numpy(np.float32)[ok], np.full((ok.sum(), 3), [EVENTS.index(e), np.log(h), logsize(e, n)], np.float32)]))
    X = np.concatenate(parts)
    return (X, np.concatenate(ys), np.concatenate(ws)) if mags is not None else X


class Trees:
    """One boosted-tree model for all events: risk can only rise with the window and fall with the size.

    LightGBM warns that `categorical_feature` in the parameters is ignored. It is not: removing it changes the forecasts.
    tests/test_frozen.py holds this code to the forecasts that were tested.
    """

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, rows, mags, weight=None):
        import lightgbm as lgb

        X, y, w = stack(rows, mags, weight=weight)
        F = X.shape[1]
        par = {"objective": "binary", "learning_rate": 0.06, "num_leaves": 24, "min_data_in_leaf": 400, "lambda_l2": 5, "feature_fraction": 0.5, "bagging_fraction": 0.4, "bagging_freq": 1,
               "monotone_constraints": [0] * (F - 2) + [1, -1], "categorical_feature": [F - 3], "num_threads": 1, "verbose": -1, "max_bin": 63, "seed": self.seed}
        self.m = lgb.train(par, lgb.Dataset(X, y, weight=w * len(y) / w.sum()), 250)
        return self

    def predict(self, rows, event, h, n):
        return self.m.predict(stack(rows, cells=[(event, h, n)]), num_threads=1)
