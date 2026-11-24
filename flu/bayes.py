"""Bayesian hierarchical model, fitted with NUTS (Hamiltonian Monte Carlo) in NumPyro.

Each location's weekly change d[t] = y[t] - y[t-1] (model scale) follows

    d[s,t] ~ StudentT(nu,  a[week(t)] + e[t] + phi1[s] d[s,t-1] + phi2[s] d[s,t-2] + beta[s] dUS[t-1],
                      sigma[s] * exp(gamma * (y[s,t-1] - 1)))

  a[week]   seasonal drift shared by all locations and all years (smooth random walk)
  e[t]      a shock shared by all locations in week t. Without it the model would treat 53
            locations in one winter as 53 independent pieces of evidence about seasonality
            and copy last year's timing with false confidence.
  phi1/phi2 each location's own momentum
  beta      how much a location follows last week's national change
  sigma     each location's noise level; gamma lets noise depend on the current level

phi1, phi2, beta and log sigma are drawn from common distributions whose mean and spread are
learned (partial pooling), so small noisy states borrow strength from the rest. Forecasts are
simulated forward from every posterior draw, so they carry both parameter and future noise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import N_STEPS, QUANTILES
from .data import FluData, season_week

T_PAD = 270  # arrays are padded to this many weeks so the sampler compiles only once


def _numpyro():
    import jax
    import numpyro
    import numpyro.distributions as dist
    return jax, numpyro, dist


def _model(D, D1, D2, DUS1, YL, W, M, is_us):
    jax, numpyro, dist = _numpyro()
    jnp = jax.numpy
    S = D.shape[1]
    mu1 = numpyro.sample("mu_phi1", dist.Normal(0.3, 0.5))
    tau1 = numpyro.sample("tau_phi1", dist.HalfNormal(0.3))
    mu2 = numpyro.sample("mu_phi2", dist.Normal(0.0, 0.5))
    tau2 = numpyro.sample("tau_phi2", dist.HalfNormal(0.3))
    mub = numpyro.sample("mu_beta", dist.Normal(0.0, 0.5))
    taub = numpyro.sample("tau_beta", dist.HalfNormal(0.3))
    mul = numpyro.sample("mu_logsig", dist.Normal(-2.5, 1.0))
    taul = numpyro.sample("tau_logsig", dist.HalfNormal(0.5))
    gamma = numpyro.sample("gamma", dist.Normal(0.0, 1.0))
    nu = 2.0 + numpyro.sample("nu_minus2", dist.Gamma(2.0, 0.2))
    # Log-normal priors keep these two scales away from zero, where the sampler can get stuck.
    tau_a = numpyro.sample("tau_season", dist.LogNormal(np.log(0.02), 0.5))
    # Centred parameterisations here: 53 locations inform every week, so the data pin these down.
    a = numpyro.sample("season_raw", dist.GaussianRandomWalk(scale=tau_a, num_steps=53))
    a = numpyro.deterministic("season", a - a.mean())
    tau_e = numpyro.sample("tau_shock", dist.LogNormal(np.log(0.03), 0.5))
    e = numpyro.sample("shock", dist.Normal(0, tau_e).expand([D.shape[0]]).to_event(1))
    with numpyro.plate("loc", S):
        z1 = numpyro.sample("z_phi1", dist.Normal(0, 1))
        z2 = numpyro.sample("z_phi2", dist.Normal(0, 1))
        zb = numpyro.sample("z_beta", dist.Normal(0, 1))
        zl = numpyro.sample("z_logsig", dist.Normal(0, 1))
    phi1 = numpyro.deterministic("phi1", mu1 + tau1 * z1)
    phi2 = numpyro.deterministic("phi2", mu2 + tau2 * z2)
    beta = numpyro.deterministic("beta", (mub + taub * zb) * (1.0 - is_us))
    logsig = numpyro.deterministic("logsig", mul + taul * zl)
    mean = (a[W] + e)[:, None] + phi1 * D1 + phi2 * D2 + beta * DUS1
    scale = jnp.exp(logsig + gamma * (YL - 1.0))
    with numpyro.handlers.mask(mask=M):
        numpyro.sample("obs", dist.StudentT(nu, mean, scale), obs=D)


class BayesModel:
    def __init__(self, data: FluData, warmup: int = 400, samples: int = 300, chains: int = 2, seed: int = 0):
        self.data = data
        self.warmup, self.samples, self.chains, self.seed = warmup, samples, chains, seed
        self.post = None
        self.diagnostics = {}
        self._mcmc = None

    def _arrays(self, y: pd.DataFrame):
        Y = y.to_numpy(float)
        T, S = Y.shape
        assert T <= T_PAD, "increase T_PAD"
        D = np.full((T, S), np.nan)
        D[1:] = Y[1:] - Y[:-1]
        D1 = np.vstack([np.full((1, S), np.nan), D[:-1]])
        D2 = np.vstack([np.full((2, S), np.nan), D[:-2]])
        DUS1 = np.broadcast_to(D1[:, [self.data.us_index]], (T, S))
        YL = np.vstack([np.full((1, S), np.nan), Y[:-1]])
        M = np.isfinite(D) & np.isfinite(D1) & np.isfinite(D2) & np.isfinite(DUS1)
        W = season_week(y.index)

        def pad(a, fill=0.0):
            out = np.full((T_PAD,) + a.shape[1:], fill, dtype=a.dtype)
            out[:T] = np.where(np.isfinite(a), a, fill) if a.dtype.kind == "f" else a
            return out

        is_us = np.zeros(S)
        is_us[self.data.us_index] = 1.0
        return dict(D=pad(D), D1=pad(D1), D2=pad(D2), DUS1=pad(np.array(DUS1)), YL=pad(YL, 1.0),
                    W=pad(W.astype(np.int32), 0), M=pad(M, False), is_us=is_us)

    def fit(self, y: pd.DataFrame) -> None:
        jax, numpyro, _ = _numpyro()
        from numpyro.infer import MCMC, NUTS
        if self._mcmc is None:
            self._mcmc = MCMC(NUTS(_model, target_accept_prob=0.85, max_tree_depth=8),
                              num_warmup=self.warmup, num_samples=self.samples, num_chains=self.chains,
                              chain_method="sequential", progress_bar=False, jit_model_args=True)
        arr = {k: jax.numpy.asarray(v) for k, v in self._arrays(y).items()}
        keep = ["season", "tau_shock", "phi1", "phi2", "beta", "logsig", "gamma", "nu_minus2",
                "mu_phi1", "mu_phi2", "mu_beta", "mu_logsig", "tau_phi1", "tau_logsig", "tau_season"]
        hyper = ["mu_phi1", "mu_phi2", "mu_beta", "mu_logsig", "tau_phi1", "tau_logsig", "gamma", "nu_minus2", "tau_season", "tau_shock"]
        from numpyro.diagnostics import gelman_rubin
        # A chain occasionally gets stuck; if the chains disagree badly, run again from a new seed.
        for attempt in range(3):
            self._mcmc.run(jax.random.PRNGKey(self.seed), extra_fields=("diverging",), **arr)
            self.seed += 1
            s = self._mcmc.get_samples(group_by_chain=True)
            rhat = {k: float(np.max(np.asarray(gelman_rubin(s[k])))) for k in hyper} if self.chains > 1 else {"none": 1.0}
            worst = max(rhat, key=rhat.get)
            if rhat[worst] < 1.2:
                break
        extra = self._mcmc.get_extra_fields()
        self.diagnostics = {"max_rhat": round(rhat[worst], 3), "worst": worst, "attempts": attempt + 1,
                            "divergences": int(np.sum(np.asarray(extra["diverging"])))}
        Y = y.to_numpy(float)
        self._level_range = (float(np.nanmin(Y)), float(np.nanmax(Y)))
        self.post = {k: np.asarray(s[k]).reshape((-1,) + s[k].shape[2:]) for k in keep}

    def forecast(self, y: pd.DataFrame, reps: int = 5, seed: int = 0) -> np.ndarray:
        """Quantile forecasts [location, step, quantile] on the count scale."""
        p = self.post
        rng = np.random.default_rng(seed)
        Y = y.to_numpy(float)
        us = self.data.us_index
        idx = np.repeat(np.arange(len(p["gamma"])), reps)
        n, S = len(idx), Y.shape[1]
        level = np.tile(Y[-1], (n, 1))
        d1 = np.tile(np.nan_to_num(Y[-1] - Y[-2]), (n, 1))
        d2 = np.tile(np.nan_to_num(Y[-2] - Y[-3]), (n, 1))
        ok = np.isfinite(Y[-1])
        level = np.nan_to_num(level, nan=1.0)
        nu = 2.0 + p["nu_minus2"][idx][:, None]
        future = pd.date_range(y.index[-1] + pd.Timedelta(days=7), periods=N_STEPS, freq="7D")
        weeks = season_week(future)
        paths = np.zeros((n, N_STEPS, S))
        lo, hi = self._level_range
        for k in range(N_STEPS):
            shock = p["tau_shock"][idx][:, None] * rng.standard_normal((n, 1))
            mean = (p["season"][idx][:, [weeks[k]]] + shock + p["phi1"][idx] * d1 + p["phi2"][idx] * d2
                    + p["beta"][idx] * d1[:, [us]])
            # Guards: noise depends on the level only within the range seen in the data, and a
            # path cannot run past 1.5x the highest level ever seen (about 5x the highest rate).
            scale = np.exp(p["logsig"][idx] + p["gamma"][idx][:, None] * (np.clip(level, lo, hi) - 1.0))
            step = mean + scale * rng.standard_t(nu, size=(n, S))
            level = np.clip(level + step, 0.0, 1.5 * hi)
            d2, d1 = d1, step
            paths[:, k] = level
        counts = self.data.to_counts(paths)
        q = np.quantile(counts, QUANTILES, axis=0)           # [quantile, step, location]
        out = np.transpose(q, (2, 1, 0))
        out[~ok] = np.nan
        return out
