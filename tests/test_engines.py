"""The modelling engines run on this machine and recover known parameters."""
import numpy as np


def test_hierarchical_bayes_recovers_parameters():
    import jax
    import numpyro
    import numpyro.distributions as dist
    from numpyro.diagnostics import summary
    from numpyro.infer import MCMC, NUTS

    r = np.random.default_rng(0)
    unit = np.repeat(np.arange(50), 40)
    x = r.normal(size=2000)
    logit = -1.5 + r.normal(0, 0.7, 50)[unit] + 0.8 * x
    y = (r.random(2000) < 1 / (1 + np.exp(-logit))).astype(int)

    def model():
        mu = numpyro.sample("mu", dist.Normal(0, 2))
        sd = numpyro.sample("sd", dist.HalfNormal(1))
        b = numpyro.sample("b", dist.Normal(0, 1))
        with numpyro.plate("units", 50):
            z = numpyro.sample("z", dist.Normal(0, 1))
        numpyro.sample("y", dist.Bernoulli(logits=mu + sd * z[unit] + b * x), obs=y)

    m = MCMC(NUTS(model), num_warmup=500, num_samples=500, num_chains=2, chain_method="sequential", progress_bar=False)
    m.run(jax.random.PRNGKey(0))
    s = summary(m.get_samples(group_by_chain=True))
    assert int(m.get_extra_fields()["diverging"].sum()) == 0
    assert all(np.max(v["r_hat"]) < 1.02 for v in s.values())
    assert abs(s["b"]["mean"] - 0.8) < 3 * s["b"]["std"]
    assert abs(s["sd"]["mean"] - 0.7) < 3 * s["sd"]["std"]


def test_lightgbm_learns_interaction():
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score

    r = np.random.default_rng(0)
    X = r.normal(size=(4000, 2))
    y = (X[:, 0] * X[:, 1] > 0).astype(int)
    m = lgb.LGBMClassifier(n_estimators=100, n_jobs=4, verbose=-1).fit(X[:3000], y[:3000])
    assert roc_auc_score(y[3000:], m.predict_proba(X[3000:])[:, 1]) > 0.95
