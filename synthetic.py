"""
Controlled synthetic benchmark: when can a copula on VAE residuals help?

Normal data follow
    x = f(z) + eps,   z ~ N(0, I_k),   f = smooth non-linear map R^k -> R^d,
where eps is structured noise: Gaussian marginals N(0, sigma^2) and an
AR(1)/Toeplitz correlation R_ij = rho^|i-j|. R has a spread-out spectrum,
so a low-dimensional latent cannot absorb it; it stays in the residuals.

Anomaly scenarios (marginals of every coordinate kept close to normal data
wherever the scenario says so):

  shift     marginal shift: 3 random coordinates moved by `shift` sd.
            -> reconstruction error should catch it.
  manifold  signal dependence broken: half of the coordinates come from f(z),
            the other half from f(z') with an independent z'. Each coordinate
            looks normal, but the point is off the learned manifold.
            -> reconstruction error should catch it.
  corr      noise correlation reversed: eps' has correlation (-rho)^|i-j|,
            same marginals. This changes second moments, so any low-rank
            reconstruction sees part of it; the question is whether the
            copula adds to the reconstruction error.
  tail      tail-only dependence: normal eps has uncorrelated coordinates
            joined by a t copula (R = I, nu = 2), anomalous eps has
            independent coordinates. Marginals and correlations are identical
            (all zero), so reconstruction error and Gaussian-type dependence
            are blind by construction; only a heavy-tailed copula can see it.

Everything is generated from a fixed seed, so every run sees identical data.
"""
import numpy as np
from scipy import stats

SCENARIOS = ("shift", "manifold", "corr", "tail")

DEFAULTS = dict(n=6000, d=20, k=3, rate=0.05, rho=0.7, sigma=0.5,
                shift=2.5, nu_tail=2.0, gen_seed=7)


def _toeplitz(d, rho):
    idx = np.arange(d)
    return rho ** np.abs(idx[:, None] - idx[None, :])


def _signal_map(k, d, rng):
    """Fixed random 2-layer tanh map, each output scaled to unit sd."""
    h = 4 * d
    W1 = rng.normal(size=(k, h)) / np.sqrt(k)
    b1 = rng.normal(scale=0.5, size=h)
    W2 = rng.normal(size=(h, d)) / np.sqrt(h)
    z_ref = rng.normal(size=(20000, k))
    out = np.tanh(z_ref @ W1 + b1) @ W2
    mu, sd = out.mean(0), out.std(0)

    def f(z):
        return (np.tanh(z @ W1 + b1) @ W2 - mu) / sd
    return f


def _gauss_noise(n, R, sigma, rng):
    L = np.linalg.cholesky(R)
    return sigma * rng.normal(size=(n, R.shape[0])) @ L.T


def _t_copula_noise(n, R, sigma, nu, rng):
    """t-copula dependence, N(0, sigma^2) marginals."""
    L = np.linalg.cholesky(R)
    g = rng.normal(size=(n, R.shape[0])) @ L.T
    w = rng.chisquare(nu, size=(n, 1)) / nu
    t = g / np.sqrt(w)
    u = stats.t.cdf(t, df=nu)
    u = np.clip(u, 1e-12, 1 - 1e-12)
    return sigma * stats.norm.ppf(u)


def make_synthetic(scenario, n=None, d=None, k=None, rate=None, rho=None,
                   sigma=None, shift=None, nu_tail=None, gen_seed=None):
    """Return (X, y) for one scenario; y = 1 marks anomalies."""
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    p = dict(DEFAULTS)
    for key, val in dict(n=n, d=d, k=k, rate=rate, rho=rho, sigma=sigma,
                         shift=shift, nu_tail=nu_tail,
                         gen_seed=gen_seed).items():
        if val is not None:
            p[key] = val

    # the signal map depends only on gen_seed, so it is shared by all
    # scenarios; the samples use a scenario-specific stream
    f = _signal_map(p["k"], p["d"], np.random.default_rng(p["gen_seed"]))
    rng = np.random.default_rng([p["gen_seed"], SCENARIOS.index(scenario)])

    n_anom = int(round(p["n"] * p["rate"]))
    n_norm = p["n"] - n_anom
    d, k, sigma = p["d"], p["k"], p["sigma"]
    R = _toeplitz(d, p["rho"])

    # normal points
    z = rng.normal(size=(n_norm, k))
    if scenario == "tail":
        eps = _t_copula_noise(n_norm, np.eye(d), sigma, p["nu_tail"], rng)
    else:
        eps = _gauss_noise(n_norm, R, sigma, rng)
    X_norm = f(z) + eps

    # anomalies
    za = rng.normal(size=(n_anom, k))
    if scenario == "shift":
        Xa = f(za) + _gauss_noise(n_anom, R, sigma, rng)
        sd = X_norm.std(0)
        for i in range(n_anom):
            cols = rng.choice(d, size=3, replace=False)
            sign = rng.choice([-1.0, 1.0], size=3)
            Xa[i, cols] += sign * p["shift"] * sd[cols]
    elif scenario == "manifold":
        zb = rng.normal(size=(n_anom, k))
        cols = rng.permutation(d)[: d // 2]
        S = f(za)
        S[:, cols] = f(zb)[:, cols]
        Xa = S + _gauss_noise(n_anom, R, sigma, rng)
    elif scenario == "corr":
        Xa = f(za) + _gauss_noise(n_anom, _toeplitz(d, -p["rho"]), sigma, rng)
    else:  # tail
        Xa = f(za) + _gauss_noise(n_anom, np.eye(d), sigma, rng)

    X = np.vstack([X_norm, Xa]).astype(np.float32)
    y = np.r_[np.zeros(n_norm, int), np.ones(n_anom, int)]
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def oracle_check(scenario, **kw):
    """
    Quick sanity check with known structure (no VAE): residual = x - f(z)
    is not observable, so use PCA with k components on normal training data
    as a stand-in for the reconstruction. Reports AUC of
      - squared reconstruction error (what a VAE score sees), and
      - Mahalanobis distance of the residual under the normal-data residual
        covariance (second-moment dependence, Gaussian-copula-like), and
      - minus the log density of an independence t copula (R = I, nu = 3)
        on ECDF-transformed residuals (tail dependence only).
    """
    from sklearn.decomposition import PCA
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    X, y = make_synthetic(scenario, **kw)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y,
                                          random_state=0)
    Xtr = Xtr[ytr == 0]
    k = kw.get("k", DEFAULTS["k"])
    # more components than k so the non-linear signal is mostly absorbed
    pca = PCA(n_components=3 * k).fit(Xtr)
    rtr = Xtr - pca.inverse_transform(pca.transform(Xtr))
    rte = Xte - pca.inverse_transform(pca.transform(Xte))
    recon = (rte ** 2).sum(1)
    C = np.cov(rtr, rowvar=False) + 1e-6 * np.eye(rtr.shape[1])
    Ci = np.linalg.pinv(C)
    maha = np.einsum("ij,jk,ik->i", rte, Ci, rte)
    # independence t copula (R = I, nu = 3) on ECDF-transformed residuals
    nu = 3.0
    ranks = np.array([np.searchsorted(np.sort(rtr[:, j]), rte[:, j])
                      for j in range(rte.shape[1])]).T
    u = np.clip((ranks + 0.5) / (len(rtr) + 1), 1e-4, 1 - 1e-4)
    q = stats.t.ppf(u, df=nu)
    dd = q.shape[1]
    log_joint = (stats.multivariate_t(loc=np.zeros(dd), shape=np.eye(dd),
                                      df=nu).logpdf(q))
    log_marg = stats.t.logpdf(q, df=nu).sum(1)
    tcop = -(log_joint - log_marg)
    return dict(scenario=scenario,
                auc_recon=roc_auc_score(yte, recon),
                auc_gauss_dep=roc_auc_score(yte, maha),
                auc_t_copula=roc_auc_score(yte, tcop))


if __name__ == "__main__":
    for s in SCENARIOS:
        r = oracle_check(s)
        print(f"{s:9s} recon={r['auc_recon']:.3f} | "
              f"gaussian dependence={r['auc_gauss_dep']:.3f} | "
              f"t copula (R=I)={r['auc_t_copula']:.3f}")
