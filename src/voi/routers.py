from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def cheap(logits):
    z = np.atleast_2d(logits).astype(np.float64)
    p = np.exp(z - z.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    top = np.sort(p, axis=1)[:, -2:]
    return np.column_stack((1 - top[:, 1], top[:, 1] - top[:, 0],
                            -(p * np.log(np.maximum(p, 1e-30))).sum(axis=1)))


def examples(table, cache, conditions):
    blocks = []
    for condition, (m0, m15) in conditions.items():
        l0, q = cache[0, m0]
        l15, _ = cache[15, m15]
        b = table.copy()
        b["condition"] = condition
        b["p0"], b["pf"] = l0.argmax(1), (l0 + l15).argmax(1)
        b[["u", "margin", "entropy"]] = cheap(l0)
        b[["contrast", "dx", "dy"]] = q
        b["gain"] = (b.pf == b.class_id).astype(int) - (b.p0 == b.class_id).astype(int)
        blocks.append(b)
    import pandas as pd
    return pd.concat(blocks, ignore_index=True)


CHEAP = ["u", "margin", "entropy"]
PAID = ["contrast", "dx", "dy"]


def ridge(alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


@dataclass
class Routers:
    g0: object
    g1: object
    gate: object
    mlp: object
    defer_cost: float

    def offline(self, table):
        x = table[CHEAP].to_numpy()
        g0 = self.g0.predict(x)
        g1 = self.g1.predict(table[CHEAP + PAID].to_numpy())
        d0, d1 = g0 > self.defer_cost, g1 > self.defer_cost
        out = table.assign(g0=g0, g1=g1, d0=d0, d1=d1, gate=self.gate.predict(x),
                           mlp=self.mlp.predict(x))
        out["v"] = (d1.astype(int) - d0.astype(int)) * (out.gain - self.defer_cost)
        return out


def fit(train, cfg, seed, defer_cost):
    x = train[CHEAP].to_numpy()
    xq = train[CHEAP + PAID].to_numpy()
    y = train.gain.to_numpy()
    groups = train.track_id
    folds = min(cfg["folds"], groups.nunique())
    if folds < 2:
        raise ValueError("Cross-fitting needs at least two distinct training tracks")
    v = np.empty(len(y))
    for learn, held in GroupKFold(folds).split(x, y, groups):
        a = ridge(cfg["ridge_alpha"]).fit(x[learn], y[learn]).predict(x[held]) > defer_cost
        b = ridge(cfg["ridge_alpha"]).fit(xq[learn], y[learn]).predict(xq[held]) > defer_cost
        v[held] = (b.astype(int) - a.astype(int)) * (y[held] - defer_cost)
    gate = ridge(cfg["ridge_alpha"]).fit(x, v)
    mlp = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(16,),
                        solver="lbfgs", max_iter=500, random_state=seed)).fit(x, v)
    return Routers(ridge(cfg["ridge_alpha"]).fit(x, y), ridge(cfg["ridge_alpha"]).fit(xq, y),
                   gate, mlp, defer_cost)
