"""Deep learning model: a recurrent neural network (GRU) trained on all locations at once.

The GRU reads a location's last eight weekly changes in order; its summary is joined with the
national trend, time of year, population and current level, passed through two dense layers,
and mapped to 23 quantiles for each of the next four weeks. The quantiles are built as a median
plus positive steps outward, so they can never cross. Training minimises the pinball (quantile)
loss with AdamW; the forecast is the average of several networks trained from different seeds.
Written in JAX + Optax.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import N_STEPS, QUANTILES
from .data import FluData
from .features import N_LAGS, Samples, build_samples

SCALE = 5.0      # changes on the model scale are small; scale them up for the network
N_PAD = 20000    # training arrays are padded to this size so the training loop compiles only once
N_STATIC = 16   # 6 static + 3 national changes + 6 ED inputs + 1 flag for missing ED data
MID = len(QUANTILES) // 2


def _inputs(s: Samples):
    seq = np.stack([np.nan_to_num(s.diffs) * SCALE, np.isnan(s.diffs).astype(float)], axis=-1)[:, ::-1]
    st = s.static
    ed = s.ed
    static = np.column_stack([st[:, 0] - 1.0, st[:, 1] - 1.0, st[:, 2], st[:, 3], st[:, 4],
                              np.nan_to_num(st[:, 5]), np.nan_to_num(s.us_diffs) * SCALE,
                              np.nan_to_num(ed[:, :5]) * SCALE, np.nan_to_num(ed[:, 5] - 1.0),
                              np.isnan(ed[:, 0]).astype(float)])
    return np.ascontiguousarray(seq, dtype=np.float32), static.astype(np.float32)


def _build(hidden: int, width: int, steps: int, batch: int, lr: float, weight_decay: float, dropout: float):
    import jax
    import jax.numpy as jnp
    import optax

    taus = jnp.asarray(QUANTILES, dtype=jnp.float32)

    def init(key):
        k = jax.random.split(key, 5)
        g = lambda kk, shape: jax.random.normal(kk, shape) * jnp.sqrt(2.0 / (shape[0] + shape[1]))
        b3 = jnp.full((N_STEPS, len(QUANTILES)), -2.0).at[:, MID].set(0.0).reshape(-1)
        return {"Wi": g(k[0], (2, 3 * hidden)), "Wh": g(k[1], (hidden, 3 * hidden)), "bg": jnp.zeros(3 * hidden),
                "W1": g(k[2], (hidden + N_STATIC, width)), "b1": jnp.zeros(width),
                "W2": g(k[3], (width, width)), "b2": jnp.zeros(width),
                "W3": g(k[4], (width, N_STEPS * len(QUANTILES))) * 0.1, "b3": b3}

    def forward(p, seq, static, key=None):
        def drop(x, k):
            if key is None or dropout <= 0:
                return x
            keep = jax.random.bernoulli(jax.random.fold_in(key, k), 1 - dropout, x.shape)
            return jnp.where(keep, x / (1 - dropout), 0.0)

        def cell(h, x):
            gi = x @ p["Wi"]
            gh = h @ p["Wh"] + p["bg"]
            ir, iz, i_n = jnp.split(gi, 3, axis=-1)
            hr, hz, hn = jnp.split(gh, 3, axis=-1)
            r, z = jax.nn.sigmoid(ir + hr), jax.nn.sigmoid(iz + hz)
            n = jnp.tanh(i_n + r * hn)
            return (1 - z) * n + z * h, None

        h, _ = jax.lax.scan(cell, jnp.zeros((seq.shape[0], hidden)), jnp.swapaxes(seq, 0, 1))
        x = jnp.concatenate([h, static], axis=-1)
        x = drop(jax.nn.gelu(x @ p["W1"] + p["b1"]), 1)
        x = drop(jax.nn.gelu(x @ p["W2"] + p["b2"]), 2)
        o = (x @ p["W3"] + p["b3"]).reshape(-1, N_STEPS, len(QUANTILES))
        med = o[..., MID:MID + 1]
        up = jnp.cumsum(jax.nn.softplus(o[..., MID + 1:]), axis=-1)
        lo = jnp.cumsum(jax.nn.softplus(o[..., :MID][..., ::-1]), axis=-1)[..., ::-1]
        return jnp.concatenate([med - lo, med, med + up], axis=-1)

    def loss_fn(p, seq, static, target, mask, key):
        err = target[..., None] - forward(p, seq, static, key)
        pin = jnp.maximum(taus * err, (taus - 1) * err).mean(-1)
        return (pin * mask).sum() / jnp.maximum(mask.sum(), 1.0)

    opt = optax.adamw(optax.cosine_decay_schedule(lr, steps), weight_decay=weight_decay)

    @jax.jit
    def train(key, seq, static, target, mask, n):
        k_init, k_idx = jax.random.split(key)
        p = init(k_init)
        idx = jax.random.randint(k_idx, (steps, batch), 0, n)
        keys = jax.random.split(jax.random.fold_in(key, 7), steps)

        def step(carry, inp):
            p, state = carry
            ix, k = inp
            loss, grads = jax.value_and_grad(loss_fn)(p, seq[ix], static[ix], target[ix], mask[ix], k)
            updates, state = opt.update(grads, state, p)
            return (optax.apply_updates(p, updates), state), loss

        (p, _), losses = jax.lax.scan(step, (p, opt.init(p)), (idx, keys))
        return p, losses[-200:].mean()

    return train, jax.jit(lambda p, seq, static: forward(p, seq, static))


class NNModel:
    # Defaults were chosen on the 2023-24 season only (small network, heavy regularisation, short
    # training beat a larger network trained for longer). Later seasons were not used for tuning.
    def __init__(self, data: FluData, hidden: int = 16, width: int = 32, steps: int = 600, batch: int = 256,
                 lr: float = 3e-3, weight_decay: float = 1e-2, dropout: float = 0.2, n_seeds: int = 5, seed: int = 0):
        self.data = data
        self.n_seeds, self.seed = n_seeds, seed
        self._train, self._forward = _build(hidden, width, steps, batch, lr, weight_decay, dropout)
        self.params = []
        self.diagnostics = {}

    def fit(self, y: pd.DataFrame, ed: pd.DataFrame | None = None) -> None:
        import jax
        s = build_samples(y, self.data.pop, self.data.us_index, ed)
        s = s.subset(np.isfinite(s.target).any(axis=1))
        n = len(s)
        assert n <= N_PAD, "increase N_PAD"
        seq, static = _inputs(s)
        pad = lambda a: np.concatenate([a, np.zeros((N_PAD - n,) + a.shape[1:], a.dtype)])
        target = np.nan_to_num(s.target * SCALE).astype(np.float32)
        mask = np.isfinite(s.target).astype(np.float32)
        args = [jax.numpy.asarray(pad(a)) for a in (seq, static, target, mask)]
        self.params, losses = [], []
        for i in range(self.n_seeds):
            p, loss = self._train(jax.random.PRNGKey(self.seed + i), *args, n)
            self.params.append(p)
            losses.append(float(loss))
        self.seed += self.n_seeds
        self.diagnostics = {"train_rows": int(n), "train_loss": round(float(np.mean(losses)), 4)}

    def forecast(self, y: pd.DataFrame, ed: pd.DataFrame | None = None) -> np.ndarray:
        """Quantile forecasts [location, step, quantile] on the count scale."""
        s = build_samples(y, self.data.pop, self.data.us_index, ed)
        s = s.subset(s.t_index == len(y) - 1)
        seq, static = _inputs(s)
        pred = np.mean([np.asarray(self._forward(p, seq, static)) for p in self.params], axis=0) / SCALE
        S = y.shape[1]
        out = np.full((S, N_STEPS, len(QUANTILES)), np.nan)
        level = s.static[:, 0]
        for k in range(N_STEPS):
            paths = np.full((len(QUANTILES), S), np.nan)
            paths[:, s.loc_index] = (level[:, None] + pred[:, k, :]).T
            out[:, k, :] = self.data.to_counts(paths).T
        return out
