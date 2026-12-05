"""
detector.py — VAE-based anomaly detector with parametric copula scoring.

Core components
---------------
VAE : torch.nn.Module
    Variational Autoencoder for tabular data.
GaussianCopulaSklar, StudentTCopulaSklar : SklarCopulaBase
    Elliptical copulas fitted on reconstruction residuals.
SkewNormalCopulaSklar, SkewTCopulaSklar : SklarCopulaBase
    Asymmetric copulas built from the Azzalini skew-normal / skew-t
    (marginal quantiles with shape α*, so the density is a valid copula).
PCAReducedCopula
    Residual pipeline: PCA → clipping (bounds frozen at fit) → ECDF → copula.
TabularVAEDetector
    End-to-end detector: trains VAE on inliers, fits copula on residuals,
    and produces a hybrid anomaly score via an adaptive sigmoid gate.
"""

import warnings
from typing import Optional, Union

import numpy as np
import pandas as pd

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from tqdm.auto import tqdm

from scipy.stats import norm, t as student_t, kendalltau
from scipy.special import gammaln, expit, logit
from scipy.optimize import minimize_scalar, minimize
from scipy.linalg import cho_factor, cho_solve


# ══════════════════════════════════════════════════════════════
#  Numerical constants
# ══════════════════════════════════════════════════════════════

_EPS_MARG  = 1e-6    
_EPS_CORR  = 1e-6    
_EPS_SCALE = 1e-12  


# ══════════════════════════════════════════════════════════════
#  Dataset
# ══════════════════════════════════════════════════════════════

class TensorDatasetX(Dataset):
    def __init__(self, X_tensor: torch.Tensor):
        self.X = X_tensor
    def __len__(self) -> int:
        return self.X.shape[0]
    def __getitem__(self, idx):
        return self.X[idx]


# ══════════════════════════════════════════════════════════════
#  Reusable linear block
# ══════════════════════════════════════════════════════════════

class LinearBlock(nn.Module):
    """Linear → (BatchNorm) → Activation → (Dropout)."""

    _ACTIVATIONS = {
        "relu": nn.ReLU,
        "leakyrelu": lambda: nn.LeakyReLU(0.2),
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
    }

    def __init__(self, in_features: int, out_features: int,
                 activation: str = "relu",
                 batch_norm: bool = False, dropout: float = 0.0):
        super().__init__()
        layers = [nn.Linear(in_features, out_features)]
        if batch_norm:
            layers.append(nn.BatchNorm1d(out_features))

        act_key = (activation or "").lower()
        if act_key in self._ACTIVATIONS:
            layers.append(self._ACTIVATIONS[act_key]())
        elif act_key not in ("identity", "linear", "none", ""):
            raise ValueError(f"Unknown activation: {activation!r}")

        if dropout and dropout > 0:
            layers.append(nn.Dropout(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ══════════════════════════════════════════════════════════════
#  VAE
# ══════════════════════════════════════════════════════════════

class VAE(nn.Module):

    def __init__(self, feature_size: int,
                 encoder_layers=(128, 64, 32),
                 decoder_layers=(32, 64, 128),
                 latent_dim: int = 2,
                 hidden_activation: str = "relu",
                 output_activation: str = "identity",
                 batch_norm: bool = True, dropout: float = 0.1):
        super().__init__()
        self.feature_size      = int(feature_size)
        self.encoder_layers    = list(encoder_layers)
        self.decoder_layers    = list(decoder_layers)
        self.latent_dim        = int(latent_dim)
        self.hidden_activation = hidden_activation
        self.output_activation = output_activation
        self.batch_norm        = bool(batch_norm)
        self.dropout           = float(dropout)

        self.encoder        = self._build_encoder()
        self.encoder_mu     = nn.Linear(self.encoder_layers[-1], self.latent_dim)
        self.encoder_logvar = nn.Linear(self.encoder_layers[-1], self.latent_dim)
        self.decoder        = self._build_decoder()

    def _build_encoder(self) -> nn.Sequential:
        layers, last = [], self.feature_size
        for h in self.encoder_layers:
            layers.append(LinearBlock(last, h, self.hidden_activation,
                                      self.batch_norm, self.dropout))
            last = h
        return nn.Sequential(*layers)

    def _build_decoder(self) -> nn.Sequential:
        layers, last = [], self.latent_dim
        for h in self.decoder_layers:
            layers.append(LinearBlock(last, h, self.hidden_activation,
                                      self.batch_norm, self.dropout))
            last = h
        layers.append(LinearBlock(last, self.feature_size,
                                  self.output_activation, False, 0.0))
        return nn.Sequential(*layers)

    def encode(self, x: torch.Tensor):
        h      = self.encoder(x)
        mu     = self.encoder_mu(h)
        logvar = torch.clamp(self.encoder_logvar(h), -10, 10) # prevent overflow in exp(0.5 * logvar)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar, z

    def reconstruct_deterministic(self, x: torch.Tensor):
        """
        Deterministic reconstruction: x̂ = f_θ(μ_z).

        Uses the encoder mean μ instead of a sampled z, eliminating sampling
        noise from residuals e = x − x̂. This guarantees that copula fitting
        and anomaly scoring see identical residuals for the same input.

        Use this method for:
        - Computing copula residuals (fit and scoring)
        - Reconstruction score at inference

        The stochastic forward() is used only during training (ELBO).
        """
        mu, logvar = self.encode(x)
        x_recon = self.decode(mu)
        return x_recon, mu, logvar


# ══════════════════════════════════════════════════════════════
#  VAE loss
# ══════════════════════════════════════════════════════════════

def vae_loss(x: torch.Tensor, x_recon: torch.Tensor,
             mu: torch.Tensor, logvar: torch.Tensor,
             loss_type: str = "mse", beta: float = 1.0,
             epoch: int = 0, warmup_epochs: int = 20,
             capacity: float = 0.0, capacity_max: Optional[float] = None):
    """
    ELBO loss = Reconstruction + β · KL(q ‖ p).
    """
    if loss_type == "mse":
        recon = F.mse_loss(x_recon, x, reduction="none") \
                  .view(x.size(0), -1).sum(dim=1).mean()
    elif loss_type == "bce":
        xt    = torch.clamp(x, 0.0, 1.0)
        xr    = torch.clamp(x_recon, 1e-6, 1.0 - 1e-6)
        recon = F.binary_cross_entropy(xr, xt, reduction="none") \
                  .view(x.size(0), -1).sum(dim=1).mean()
    else:
        raise ValueError("loss_type must be 'mse' or 'bce'")

    kl   = torch.mean(-0.5 * torch.sum(
        1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
    kl_w = min(1.0, epoch / warmup_epochs) if warmup_epochs > 0 else 1.0

    if capacity and capacity > 0:
        C = (capacity if capacity_max is None
             else capacity + (capacity_max - capacity) * kl_w)
        total = recon + (beta * kl_w) * torch.abs(kl - C)
    else:
        total = recon + (beta * kl_w) * kl
    return total, recon, kl


# ══════════════════════════════════════════════════════════════
#  Copula numerical utilities
# ══════════════════════════════════════════════════════════════

class _TailClipper:
    """
    Clip each column of Z to median_j ± sigma · 1.4826 · MAD_j.

    The bounds are estimated once, on the training residuals passed to
    fit(), and frozen. transform() reuses them, so the score of a test
    point never depends on the other points scored with it.

    Retains ~99.9999 % of a normal distribution while removing outliers
    that would cause infinite NLL via norm.ppf(u) → ±∞. The factor 1.4826
    converts MAD to a consistent estimate of σ under normality.

    Parameters
    ----------
    sigma : float
        Clip threshold in MAD units. Set to 0 or negative to disable.
    """

    def __init__(self, sigma: float = 6.0):
        self.sigma = float(sigma)
        self.lo_: Optional[np.ndarray] = None
        self.hi_: Optional[np.ndarray] = None

    def fit(self, Z: np.ndarray) -> "_TailClipper":
        Z = np.asarray(Z, dtype=np.float64)
        if self.sigma <= 0:
            return self
        med = np.median(Z, axis=0)
        mad = np.median(np.abs(Z - med), axis=0)
        mad = np.where(mad < 1e-10, 1e-10, mad)
        scale = 1.4826 * mad                    # consistent estimator of σ under normality
        self.lo_ = med - self.sigma * scale
        self.hi_ = med + self.sigma * scale
        return self

    def transform(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        if self.sigma <= 0:
            return Z
        if self.lo_ is None:
            raise RuntimeError("_TailClipper has not been fitted yet.")
        return np.clip(Z, self.lo_, self.hi_)


def _kendall_tau_matrix(Y: np.ndarray) -> np.ndarray:
    """
    Compute the pairwise Kendall τ matrix directly from data.

    Uses scipy.stats.kendalltau pair-wise; complexity O(k² n log n).
    This is the correct estimator for elliptical copulas (t, skew-t):
    Pearson ρ is biased under heavy tails, whereas Kendall τ is robust
    to the marginal distributions.

    Parameters
    ----------
    Y : ndarray, shape (n, k)
        Transformed data (typically t.ppf(U, df)).

    Returns
    -------
    tau_mat : ndarray, shape (k, k)
        Symmetric Kendall τ matrix with ones on the diagonal.
    """
    n, k = Y.shape
    tau_mat = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            tau, _ = kendalltau(Y[:, i], Y[:, j])
            tau_mat[i, j] = tau_mat[j, i] = tau
    return tau_mat


def _kendall_to_pearson(tau_mat: np.ndarray) -> np.ndarray:
    """
    Convert Kendall τ to linear correlation ρ for elliptical copulas.

    For elliptical copulas (Gaussian, t, skew-t):
        ρ = sin(π τ / 2)
    """
    R = np.sin((np.pi / 2.0) * tau_mat)
    np.fill_diagonal(R, 1.0)
    return R


class ECDFMarginals:
    """
    Empirical marginal CDFs via the Hazen plotting position.

    With ranks r = 1, …, n of the training values (mid-ranks for ties), the
    Hazen estimator is u = (r − 0.5) / n, so the training pseudo-observations
    lie in [0.5/n, 1 − 0.5/n].

    A new value is mapped to the same scale by its (mid-)rank among the
    training values, and the result is bounded to [0.5/n, 1 − 0.5/n]: a value
    beyond the training range receives the plotting position of the most
    extreme training value. The ECDF therefore never extrapolates; without
    this bound such a value would jump to u = 1 − eps (eps ≈ 1e-6), a point
    where the copula was never fitted and whose density is set by the
    parametric tail alone. How far a residual lies beyond the training range
    is already measured by the reconstruction score r_z; the copula score is
    meant to measure the dependence pattern. eps is kept as an outer guard.
    """

    def __init__(self, Z_sorted_T: np.ndarray, n: int, eps: float = _EPS_MARG):
        self.Z_sorted_T = Z_sorted_T   # (k, n)
        self.n   = int(n)
        self.eps = float(eps)

    @classmethod
    def fit(cls, Z: np.ndarray, eps: float = _EPS_MARG) -> "ECDFMarginals":
        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim != 2:
            raise ValueError("Z must be a 2-D array of shape (n, k).")
        return cls(np.sort(Z, axis=0).T, n=Z.shape[0], eps=eps)

    def cdf(self, Z: np.ndarray) -> np.ndarray:
        """
        Transform Z → U ∈ (eps, 1 - eps) using the fitted ECDF.

        Parameters
        ----------
        Z : ndarray, shape (n, k)

        Returns
        -------
        U : ndarray, shape (n, k)
        """
        Z = np.asarray(Z, dtype=np.float64)
        n, k = Z.shape
        if self.Z_sorted_T.shape[0] != k:
            raise ValueError("Z column count does not match fitted marginals.")
        U  = np.empty_like(Z)
        lo = max(self.eps, 0.5 / self.n)          # Hazen position of the minimum
        hi = 1.0 - lo                             # … and of the maximum
        for j in range(k):
            xs = self.Z_sorted_T[j]
            # mid-rank: r = (left_rank + right_rank) / 2 = rank_0based + 0.5
            r  = 0.5 * (np.searchsorted(xs, Z[:, j], "left") +
                         np.searchsorted(xs, Z[:, j], "right"))
            # Hazen: u = r / n = (rank_1based − 0.5) / n, bounded to the
            # training range (no extrapolation beyond the sample).
            U[:, j] = np.clip(r / self.n, lo, hi)
        return U


def _cov_to_corr(S: np.ndarray, eps: float = _EPS_SCALE) -> np.ndarray:
    d = np.sqrt(np.clip(np.diag(S), eps, None))
    R = S / np.outer(d, d)
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)
    return R


def _safe_cholesky(R: np.ndarray, jitter: float = 1e-8) -> np.ndarray:
    """
    Robust Cholesky decomposition with three-level SPD fallback.

    Level 1: direct Cholesky.
    Level 2: adaptive jitter (1e-8 → 1e-2 scaled) added to the diagonal.
    Level 3: eigenvalue projection to the nearest SPD matrix, followed
            by re-normalisation to a correlation matrix.

    Level 3 is triggered when R has negative eigenvalues, which can occur
    with Kendall τ estimators under heavy ties or very small samples.
    A RuntimeWarning is emitted in that case.

    Parameters
    ----------
    R : ndarray, shape (k, k)
        Symmetric correlation matrix.
    jitter : float
        Base jitter for level 2.

    Returns
    -------
    L : ndarray, shape (k, k)
        Lower Cholesky factor such that L @ L.T ≈ R.

    Raises
    ------
    RuntimeError
        If all three levels fail.
    """
    k = R.shape[0]

    for scale in [0, 1, 10, 100, 1_000, 10_000, 100_000, 1_000_000]:
        try:
            A = R + (jitter * scale) * np.eye(k) if scale > 0 else R
            return np.linalg.cholesky(A)
        except np.linalg.LinAlgError:
            continue

    #project to nearest SPD matrix via eigendecomposition.
    try:
        eigvals, eigvecs = np.linalg.eigh(0.5 * (R + R.T))
        eigvals_clipped = np.clip(eigvals, 1e-6, None)
        R_spd = eigvecs @ np.diag(eigvals_clipped) @ eigvecs.T

        d = np.sqrt(np.clip(np.diag(R_spd), 1e-12, None))
        R_spd = R_spd / np.outer(d, d)
        R_spd = 0.5 * (R_spd + R_spd.T)
        np.fill_diagonal(R_spd, 1.0)

        R_spd = R_spd + 1e-6 * np.eye(k)
        warnings.warn(
            f"Direct Cholesky failed — falling back to SPD projection "
            f"(min eigenvalue = {eigvals.min():.2e}, "
            f"max eigenvalue = {eigvals.max():.2e}).",
            RuntimeWarning, stacklevel=2,
        )
        return np.linalg.cholesky(R_spd)
    except np.linalg.LinAlgError as e:
        raise RuntimeError(
            "Cholesky failed even after SPD projection. "
            "R is likely degenerate. "
            f"min/max eigenvalue = {eigvals.min():.2e} / {eigvals.max():.2e}"
        ) from e


def _logdet_from_chol(L: np.ndarray) -> float:
    """
    log|R| = 2 Σ_i log(L_ii), numerically stable alternative to
    log(det(R)) which can overflow for large matrices.
    """
    return 2.0 * np.sum(np.log(np.diag(L)))


def _solve_via_chol(L: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    Solve R⁻¹ Y via the Cholesky factor L (L L^T = R).

    Avoids explicit matrix inversion, which is numerically unstable
    for ill-conditioned correlation matrices.

    Parameters
    ----------
    L : ndarray, shape (k, k)
        Lower Cholesky factor.
    Y : ndarray, shape (n, k) or (k,)

    Returns
    -------
    ndarray
        R⁻¹ Y.
    """
    cho = (L, True)   # lower triangular
    if Y.ndim == 1:
        return cho_solve(cho, Y)
    return cho_solve(cho, Y.T).T


# ══════════════════════════════════════════════════════════════
#  Univariate skew-normal distribution
# ══════════════════════════════════════════════════════════════

def _dsn_logpdf(x: np.ndarray, alpha: float) -> np.ndarray:
    """
    Log-PDF of the standard skew-normal distribution.

        log f(x; α) = log 2 + log φ(x) + log Φ(αx)

    """
    return np.log(2.0) + norm.logpdf(x) + norm.logcdf(alpha * x)


# ══════════════════════════════════════════════════════════════
#  Univariate skew-t distribution
# ══════════════════════════════════════════════════════════════

def _dst_logpdf(x: np.ndarray, alpha: float, nu: float) -> np.ndarray:
    """
    Log-PDF of the standard skew-t distribution (Azzalini & Capitanio, 2003).

        f(x; α, ν) = 2 t_ν(x) T_{ν+1}(α x √((ν+1)/(ν+x²)))

    where t_ν is the Student-t PDF and T_{ν+1} its CDF.
    """
    x = np.asarray(x, dtype=np.float64)
    log_t = student_t.logpdf(x, df=nu)
    arg   = alpha * x * np.sqrt((nu + 1.0) / (nu + x * x))
    log_T = student_t.logcdf(arg, df=nu + 1.0)
    return np.log(2.0) + log_t + log_T


# ══════════════════════════════════════════════════════════════
#  Univariate skew marginals: CDF and quantile
# ══════════════════════════════════════════════════════════════
#
# A skew-normal or skew-t copula needs the quantile function of the
# univariate marginals of SN_k(0, R, α) / ST_k(0, R, α, ν). Those
# marginals are SN(0, 1, α*_j) / ST(0, 1, α*_j, ν) with
#
#     δ = R α / √(1 + αᵀ R α),    α*_j = δ_j / √(1 − δ_j²)
#
# (Azzalini & Capitanio, 1999, 2003). Neither quantile has a closed form.
# Writing x = G⁻¹(q), where G is the base CDF (Φ or t_ν), the skew CDF is
#
#     F(x) = ∫_0^{G(x)} h(G⁻¹(q)) dq,   h(s) = f_skew(s) / f_base(s) ∈ [0, 2],
#
# with h(s) = 2 Φ(a s) (skew-normal) or 2 T_{ν+1}(a s √((ν+1)/(ν+s²)))
# (skew-t). The integrand is bounded and smooth, so F is integrated
# accurately on a grid uniform in logit(q), in log space, from both tails
# (left mass L and right mass R = 1 − F), and the quantile is obtained by
# interpolating x against logit F = log L − log R.

_ELL_GRID   = np.linspace(-30.0, 30.0, 4001)          # logit(q) grid
_Q_GRID     = expit(_ELL_GRID)
_LOG_Q      = -np.logaddexp(0.0, -_ELL_GRID)          # log q
_LOG_1MQ    = -np.logaddexp(0.0, _ELL_GRID)           # log(1 − q)
_ALPHA_STAR_MAX = 20.0                                 # |α*_j| cap (δ_j ≈ ±0.9988)
_THETA_MAX  = float(np.arcsinh(_ALPHA_STAR_MAX))
_THETA_GRID = np.linspace(-_THETA_MAX, _THETA_MAX, 241)  # grid in asinh(α*)


def _base_x_grid(family: str, nu: float) -> np.ndarray:
    """x = G⁻¹(q) on the logit grid, for G = Φ ('normal') or t_ν ('t')."""
    if family == "normal":
        return norm.ppf(_Q_GRID)
    return student_t.ppf(_Q_GRID, df=nu)


def _skew_log_h(s: np.ndarray, a: float, family: str, nu: float) -> np.ndarray:
    """log h(s) = log f_skew(s; a) − log f_base(s)."""
    if family == "normal":
        return np.log(2.0) + norm.logcdf(a * s)
    arg = a * s * np.sqrt((nu + 1.0) / (nu + s * s))
    return np.log(2.0) + student_t.logcdf(arg, df=nu + 1.0)


def _skew_logit_cdf_grid(a: float, family: str, nu: float,
                         x_grid: np.ndarray) -> np.ndarray:
    """
    logit F(x_grid) for the univariate skew marginal with shape a.

    The integral over q is taken in the logit variable ℓ (dq = q(1−q) dℓ)
    with the trapezoidal rule in log space. The mass beyond each end of the
    grid (q < 9e-14 or q > 1 − 9e-14) is approximated by h · q at that end.
    """
    d     = _ELL_GRID[1] - _ELL_GRID[0]
    log_g = _skew_log_h(x_grid, a, family, nu) + _LOG_Q + _LOG_1MQ
    seg   = np.log(0.5 * d) + np.logaddexp(log_g[:-1], log_g[1:])

    left0  = log_g[0]  - _LOG_1MQ[0]                   # ≈ log(h(x_0) q_0)
    rightN = log_g[-1] - _LOG_Q[-1]                    # ≈ log(h(x_N) (1 − q_N))

    log_L = np.logaddexp.accumulate(np.concatenate([[left0], seg]))
    log_R = np.logaddexp.accumulate(np.concatenate([[rightN], seg[::-1]]))[::-1]

    lf = log_L - log_R
    # Guard against flat stretches from floating-point saturation.
    return np.maximum.accumulate(lf + 1e-12 * np.arange(lf.size))


def _skew_quantile(U: np.ndarray, a: float, family: str, nu: float,
                   x_grid: np.ndarray,
                   lf_grid: Optional[np.ndarray] = None) -> np.ndarray:
    """Quantile of SN(0, 1, a) or ST(0, 1, a, ν) at probabilities U."""
    if lf_grid is None:
        lf_grid = _skew_logit_cdf_grid(a, family, nu, x_grid)
    return np.interp(logit(U), lf_grid, x_grid)


def _alpha_star(R: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """
    Shape parameters of the univariate marginals of SN_k(0, R, α)
    (also of ST_k(0, R, α, ν)), capped at ±_ALPHA_STAR_MAX.
    """
    Ra    = R @ alpha
    delta = Ra / np.sqrt(1.0 + float(alpha @ Ra))
    delta = np.clip(delta, -0.999999, 0.999999)
    a_st  = delta / np.sqrt(1.0 - delta ** 2)
    return np.clip(a_st, -_ALPHA_STAR_MAX, _ALPHA_STAR_MAX)


def _skew_log_marginal(Y: np.ndarray, a_star: np.ndarray,
                       family: str, nu: float) -> np.ndarray:
    """Σ_j log f_1(y_j; α*_j) — the copula denominator."""
    out = np.zeros(Y.shape[0])
    for j in range(Y.shape[1]):
        if family == "normal":
            out += _dsn_logpdf(Y[:, j], a_star[j])
        else:
            out += _dst_logpdf(Y[:, j], a_star[j], nu)
    return out


def _skew_quantile_table(u_unique: np.ndarray, family: str, nu: float,
                         x_grid: np.ndarray) -> np.ndarray:
    """
    Quantiles of the skew marginal at the fixed probabilities u_unique,
    for every shape a = sinh(θ) on _THETA_GRID. Shape (len(_THETA_GRID), m).

    During MLE the training probabilities U do not change, so this table
    replaces one numerical inversion per likelihood evaluation by a linear
    interpolation in θ = asinh(α*).
    """
    lu  = logit(u_unique)
    tab = np.empty((_THETA_GRID.size, u_unique.size), dtype=np.float32)
    for i, th in enumerate(_THETA_GRID):
        lf     = _skew_logit_cdf_grid(float(np.sinh(th)), family, nu, x_grid)
        tab[i] = np.interp(lu, lf, x_grid)
    return tab


def _skew_quantile_lookup(tab: np.ndarray, idx: np.ndarray,
                          a_star: np.ndarray) -> np.ndarray:
    """Y[:, j] = quantile at U[:, j] for shape a_star[j], read from tab."""
    step = _THETA_GRID[1] - _THETA_GRID[0]
    th   = np.clip(np.arcsinh(a_star), -_THETA_MAX, _THETA_MAX)
    pos  = (th + _THETA_MAX) / step
    i0   = np.clip(np.floor(pos).astype(int), 0, _THETA_GRID.size - 2)
    w    = pos - i0
    Y    = np.empty(idx.shape, dtype=np.float64)
    for j in range(idx.shape[1]):
        Y[:, j] = ((1.0 - w[j]) * tab[i0[j], idx[:, j]]
                   + w[j] * tab[i0[j] + 1, idx[:, j]])
    return Y


# ══════════════════════════════════════════════════════════════
#  Multivariate skew densities (copula kernels)
# ══════════════════════════════════════════════════════════════

def _msn_logpdf(Y: np.ndarray, L: np.ndarray, logdet_R: float,
                alpha: np.ndarray) -> np.ndarray:
    """
    Log-PDF of the centred multivariate skew-normal distribution.

        log f(y; R, α) = log 2 + log φ_k(y; 0, R) + log Φ(α^T y)

    Parameters
    ----------
    Y : ndarray, shape (n, k)
    L : ndarray, shape (k, k)
        Lower Cholesky factor of R.
    logdet_R : float
        log|R|, precomputed from L.
    alpha : ndarray, shape (k,)
        Skewness vector.
    """
    n, k = Y.shape
    ## log φ_k(y; 0, R) = -k/2 log(2π) - 1/2 log|R| - 1/2 y^T R⁻¹ y
    V = _solve_via_chol(L, Y)                 # shape (n, k): R⁻¹ Y
    quad = np.sum(Y * V, axis=1)              # shape (n,):   y^T R⁻¹ y
    log_phi_k = -0.5 * k * np.log(2 * np.pi) - 0.5 * logdet_R - 0.5 * quad

    aty = Y @ alpha                            # shape (n,)
    log_Phi = norm.logcdf(aty)

    return np.log(2.0) + log_phi_k + log_Phi


def _mst_logpdf(Y: np.ndarray, L: np.ndarray, logdet_R: float,
                alpha: np.ndarray, nu: float) -> np.ndarray:
    """
    Log-PDF of the multivariate skew-t distribution (Azzalini & Capitanio, 2003).

        f(y; R, α, ν) = 2 t_k(y; 0, R, ν) T_{ν+k}(α^T y √((ν+k)/(ν+Q)))

    where Q = y^T R⁻¹ y.
    """
    n, k = Y.shape
    V    = _solve_via_chol(L, Y)
    Q    = np.sum(Y * V, axis=1)              # shape (n,): y^T R⁻¹ y

    log_tk = (gammaln((nu + k) / 2.0)
              - gammaln(nu / 2.0)
              - 0.5 * logdet_R
              - (k / 2.0) * np.log(nu * np.pi)
              - ((nu + k) / 2.0) * np.log1p(Q / nu))


    aty = Y @ alpha
    arg = aty * np.sqrt((nu + k) / (nu + Q))
    log_T1 = student_t.logcdf(arg, df=nu + k)

    return np.log(2.0) + log_tk + log_T1


# ══════════════════════════════════════════════════════════════
#  Skewness vector estimation
# ══════════════════════════════════════════════════════════════

def _estimate_alpha_marginal(Y: np.ndarray) -> np.ndarray:
    """
    Estimate α by method of moments for MLE initialisation.

    After ECDF + Φ⁻¹(U), the marginals are approximately N(0, 1), so
    marginal skewness is near zero. The copula skewness vector α captures
    asymmetric tail dependence, not marginal asymmetry.

    For each dimension j, we measure the conditional mean difference
    E[Y_j | sum(Y_{-j}) > median] − E[Y_j | sum(Y_{-j}) ≤ median].
    This detects whether dimension j co-moves more with the others in the
    upper tail than in the lower tail. If no clear signal is found, α_j
    is set to zero (symmetric copula).

    Parameters
    ----------
    Y : ndarray, shape (n, k)
        Probability-integral-transformed training data.

    Returns
    -------
    alpha : ndarray, shape (k,)
        Initial skewness vector estimate.
    """
    n, k = Y.shape
    alpha = np.zeros(k)

    Y_sum = np.sum(Y, axis=1)  # proxy for the joint tail direction

    for j in range(k):
        
        Y_other = Y_sum - Y[:, j]  # sum of all dimensions except j

        mask_pos = Y_other > np.median(Y_other)
        mask_neg = ~mask_pos
        mean_pos = np.mean(Y[mask_pos, j])
        mean_neg = np.mean(Y[mask_neg, j])
        diff = mean_pos - mean_neg

        # diff ≈ 2δ√(2/π) for skew-normal, where δ = α/√(1 + α²)
        delta = np.clip(diff * 0.5, -0.8, 0.8)
        if abs(delta) > 0.02:
            alpha[j] = delta / np.sqrt(1.0 - delta ** 2 + 1e-12)

    return alpha


def _skew_mle_table(U: np.ndarray, family: str, nu: float) -> tuple:
    """Quantile table and index map used by the MLE (built once per fit)."""
    x_grid = _base_x_grid(family, nu)
    u_unique, inv = np.unique(U, return_inverse=True)
    idx = np.asarray(inv).reshape(U.shape)
    return _skew_quantile_table(u_unique, family, nu, x_grid), idx


def _skew_mean_factor(family: str, nu: float) -> float:
    """b such that E[Z_j] = b δ_j for SN(0,1,α*_j) / ST(0,1,α*_j,ν)."""
    if family == "normal":
        return float(np.sqrt(2.0 / np.pi))
    return float(np.sqrt(nu / np.pi)
                 * np.exp(gammaln((nu - 1.0) / 2.0) - gammaln(nu / 2.0)))


def _skew_params_from_delta(delta: np.ndarray, Y: np.ndarray, family: str,
                            nu: float, eps_corr: float):
    """
    Scale matrix and slant vector implied by δ and the marginal-scale scores Y.

    For Z ~ SN_k(0, Ω̄, α):     Cov(Z) = Ω̄ − b² δ δᵀ,             b² = 2/π
    For Z ~ ST_k(0, Ω̄, α, ν):  Cov(Z) = ν/(ν−2) Ω̄ − b_ν² δ δᵀ
    and α = Ω̄⁻¹ δ / √(1 − δᵀ Ω̄⁻¹ δ)  (Azzalini & Capitanio, 1999, 2003).

    Returns (R, L, logdet_R, alpha), or None when δ is not admissible
    (δᵀ Ω̄⁻¹ δ ≥ 1).
    """
    k     = Y.shape[1]
    C     = np.cov(Y, rowvar=False, bias=False)
    b     = _skew_mean_factor(family, nu)
    Omega = C + b * b * np.outer(delta, delta)
    if family != "normal":
        Omega = Omega * (nu - 2.0) / nu
    R = _cov_to_corr(Omega)
    R = _cov_to_corr((1.0 - eps_corr) * R + eps_corr * np.eye(k))
    try:
        L = np.linalg.cholesky(R)
    except np.linalg.LinAlgError:
        return None
    Rinv_d = _solve_via_chol(L, delta)
    q = float(delta @ Rinv_d)
    if not np.isfinite(q) or q >= 1.0 - 1e-6:
        return None
    alpha = Rinv_d / np.sqrt(1.0 - q)
    return R, L, _logdet_from_chol(L), alpha


class _StudentTLogCDF(torch.autograd.Function):
    """log T_df(x) with its exact derivative t_df(x) / T_df(x) (scipy inside)."""

    @staticmethod
    def forward(ctx, x, df):
        xn  = x.detach().cpu().numpy()
        val = student_t.logcdf(xn, df=df)
        der = np.exp(student_t.logpdf(xn, df=df) - val)
        ctx.save_for_backward(torch.from_numpy(der))
        return torch.from_numpy(val)

    @staticmethod
    def backward(ctx, g):
        (der,) = ctx.saved_tensors
        return g * der, None


def _estimate_skew_mle(U: np.ndarray, delta_init: np.ndarray,
                       family: str = "normal",
                       nu: float = 8.0,
                       eps_corr: float = _EPS_CORR,
                       delta_bound: float = 0.98,
                       l2_penalty: float = 0.05):
    """
    Estimate (R, α) of the skew copula by maximum pseudo-likelihood in δ.

    The copula is parameterised by δ ∈ (−1, 1)^k. Given δ:
      * the marginal shapes are α*_j = δ_j / √(1 − δ_j²), so the
        marginal-scale scores y_j = F_1⁻¹(u_j; α*_j) depend on δ_j only;
      * the scale matrix R is obtained by moments from Cov(y) and δ, and
        α = R⁻¹δ / √(1 − δᵀR⁻¹δ) (see _skew_params_from_delta).
    The objective is

        ( −Σ log c(uᵢ; R(δ), α(δ))  +  λ ‖α(δ)‖² ) / n,

    minimised with L-BFGS-B, |δ_j| ≤ delta_bound, using the exact gradient
    (torch autograd, float64). The ridge term acts on the total
    log-likelihood, so its weight vanishes as n grows; a per-observation
    penalty of the same size would dominate the likelihood gain and shrink
    α to 0.

    Profiling R this way avoids the bias of fixing R at the correlation of
    Φ⁻¹(U) or t_ν⁻¹(U), which absorbs the dependence induced by α and also
    drives the α estimate to 0. Since δ = 0 is a stationary point (zero
    gradient), the optimiser starts from three non-zero points (moments
    initialisation and two fixed patterns); δ = 0 stays as a candidate.

    Returns
    -------
    R, L, logdet_R, alpha
    """
    n, k = U.shape
    tab, idx = _skew_mle_table(U, family, nu)
    tab_t  = torch.from_numpy(tab.astype(np.float64))
    idx_t  = torch.from_numpy(idx.astype(np.int64))
    step   = float(_THETA_GRID[1] - _THETA_GRID[0])
    b2     = _skew_mean_factor(family, nu) ** 2
    eye    = torch.eye(k, dtype=torch.float64)
    LOG2, LOG2PI = float(np.log(2.0)), float(np.log(2.0 * np.pi))
    BAD    = 1e6

    if family != "normal":
        c_k = float(gammaln((nu + k) / 2.0) - gammaln(nu / 2.0)
                    - (k / 2.0) * np.log(nu * np.pi))
        c_1 = float(gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0)
                    - 0.5 * np.log(nu * np.pi))

    def objective(delta_np):
        d  = torch.tensor(delta_np, dtype=torch.float64, requires_grad=True)
        # Quantiles from the table: θ = asinh(α*_j) = atanh(δ_j).
        pos = (torch.atanh(d) + _THETA_MAX) / step
        i0  = torch.clamp(torch.floor(pos.detach()), 0, _THETA_GRID.size - 2).long()
        w   = pos - i0
        Y   = ((1.0 - w) * tab_t[i0.unsqueeze(0), idx_t]
               + w * tab_t[(i0 + 1).unsqueeze(0), idx_t])
        a_star = d / torch.sqrt(1.0 - d * d)

        # R and α implied by δ (moments).
        Omega = torch.cov(Y.T) + b2 * torch.outer(d, d)
        if family != "normal":
            Omega = Omega * (nu - 2.0) / nu
        sd = torch.sqrt(torch.diagonal(Omega))
        R  = (1.0 - eps_corr) * Omega / torch.outer(sd, sd) + eps_corr * eye
        L, info = torch.linalg.cholesky_ex(R)
        if int(info) != 0:
            return BAD, np.zeros(k)
        Rinv_d = torch.cholesky_solve(d.unsqueeze(1), L).squeeze(1)
        q = torch.dot(d, Rinv_d)
        if not bool(q < 1.0 - 1e-6):
            return BAD, np.zeros(k)
        alpha  = Rinv_d / torch.sqrt(1.0 - q)
        logdet = 2.0 * torch.sum(torch.log(torch.diagonal(L)))
        V = torch.cholesky_solve(Y.T, L).T
        Q = torch.sum(Y * V, dim=1)

        if family == "normal":
            log_joint = (LOG2 - 0.5 * k * LOG2PI - 0.5 * logdet - 0.5 * Q
                         + torch.special.log_ndtr(Y @ alpha))
            log_marg  = (LOG2 - 0.5 * LOG2PI - 0.5 * Y * Y
                         + torch.special.log_ndtr(a_star * Y))
        else:
            arg_j = (Y @ alpha) * torch.sqrt((nu + k) / (nu + Q))
            log_joint = (LOG2 + c_k - 0.5 * logdet
                         - ((nu + k) / 2.0) * torch.log1p(Q / nu)
                         + _StudentTLogCDF.apply(arg_j, nu + k))
            arg_m = a_star * Y * torch.sqrt((nu + 1.0) / (nu + Y * Y))
            log_marg  = (LOG2 + c_1 - ((nu + 1.0) / 2.0) * torch.log1p(Y * Y / nu)
                         + _StudentTLogCDF.apply(arg_m, nu + 1.0))

        ll  = log_joint - torch.sum(log_marg, dim=1)
        val = (-torch.sum(ll) + l2_penalty * torch.sum(alpha * alpha)) / n
        if not torch.isfinite(val):
            return BAD, np.zeros(k)
        val.backward()
        return float(val.detach()), d.grad.numpy().copy()

    bounds = [(-delta_bound, delta_bound)] * k
    d0 = np.clip(delta_init, -0.9 * delta_bound, 0.9 * delta_bound)
    if np.max(np.abs(d0)) < 1e-2:
        d0 = d0 + 0.05
    alt_sign = np.where(np.arange(k) % 2 == 0, 1.0, -1.0)
    starts = [d0, np.full(k, 0.1), 0.1 * alt_sign]
    best_delta = np.zeros(k)
    best_val   = objective(best_delta)[0]
    for init in starts:
        result = minimize(objective, init, jac=True, method="L-BFGS-B",
                          bounds=bounds, options={"maxiter": 200, "ftol": 1e-9})
        if result.fun < best_val:
            best_val, best_delta = result.fun, result.x.copy()

    a_star = best_delta / np.sqrt(1.0 - best_delta ** 2)
    Y      = _skew_quantile_lookup(tab, idx, a_star)
    params = _skew_params_from_delta(best_delta, Y, family, nu, eps_corr)
    if params is None:                       # fall back to the symmetric copula
        Y0 = _skew_quantile_lookup(tab, idx, np.zeros(k))
        params = _skew_params_from_delta(np.zeros(k), Y0, family, nu, eps_corr)
    return params



# ══════════════════════════════════════════════════════════════
#  Copula classes — base
# ══════════════════════════════════════════════════════════════

class SklarCopulaBase:
    """Base interface for copulas with empirical marginals (Sklar's theorem)."""

    def fit(self, Z: np.ndarray) -> "SklarCopulaBase":
        raise NotImplementedError

    def logpdf(self, Z: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def nll(self, Z: np.ndarray) -> np.ndarray:
        return (-self.logpdf(Z)).astype(np.float32)

    @property
    def name(self) -> str:
        return self.__class__.__name__


# ══════════════════════════════════════════════════════════════
#  Gaussian copula
# ══════════════════════════════════════════════════════════════

class GaussianCopulaSklar(SklarCopulaBase):
    """
    Gaussian copula via Sklar's theorem.

        log c(u) = -1/2 [ log|R| + y^T (R⁻¹ - I) y ]

    where y = Φ⁻¹(u) and R is estimated by Pearson correlation,
    which is the consistent estimator for the Gaussian copula. Cholesky decomposition is used
    throughout in place of direct matrix inversion.
    """

    def __init__(self, eps_marg: float = _EPS_MARG,
                 eps_corr: float = _EPS_CORR,
                 tail_clip_sigma: float = 6.0):
        self.eps_marg        = float(eps_marg)
        self.eps_corr        = float(eps_corr)
        self.tail_clip_sigma = float(tail_clip_sigma)
        # Estado pós-fit
        self.clip_: Optional[_TailClipper]  = None
        self.marg_: Optional[ECDFMarginals] = None
        self.k_:    Optional[int]   = None
        self.R_:    Optional[np.ndarray] = None
        self.L_:    Optional[np.ndarray] = None   # V5-2: Cholesky
        self.logdet_R_: Optional[float]  = None
        self.cond_: Optional[float]      = None

    def fit(self, Z: np.ndarray) -> "GaussianCopulaSklar":
        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim != 2:
            raise ValueError("Z must be a 2-D array of shape (n, k).")
        n, k = Z.shape
        if n < 5:
            raise ValueError("Too few samples to fit the copula (n < 5).")
        self.k_ = k

        self.clip_ = _TailClipper(self.tail_clip_sigma).fit(Z)
        Z_clipped  = self.clip_.transform(Z)
        self.marg_ = ECDFMarginals.fit(Z_clipped, self.eps_marg)
        U = self.marg_.cdf(Z_clipped)
        Y = norm.ppf(U)

        S = np.cov(Y, rowvar=False, bias=False)
        R = _cov_to_corr(S)
        R = _cov_to_corr((1.0 - self.eps_corr) * R + self.eps_corr * np.eye(k))

        self.R_        = R
        self.L_        = _safe_cholesky(R)            
        self.logdet_R_ = _logdet_from_chol(self.L_)   
        eig = np.linalg.eigvalsh(R)
        self.cond_ = float(eig.max() / max(eig.min(), 1e-12))
        return self

    def logpdf(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        if self.marg_ is None:
            raise RuntimeError("Copula has not been fitted yet.")
        Z_clipped = self.clip_.transform(Z)   # bounds frozen at fit()
        U = self.marg_.cdf(Z_clipped)
        Y = norm.ppf(U)

        V    = _solve_via_chol(self.L_, Y) 
        quad = np.sum(Y * V, axis=1) - np.sum(Y * Y, axis=1)  # y^T (R⁻¹ - I) y
        return (-0.5 * (self.logdet_R_ + quad)).astype(np.float32)


# ══════════════════════════════════════════════════════════════
#  Student-t copula
# ══════════════════════════════════════════════════════════════

class StudentTCopulaSklar(SklarCopulaBase):
    """
    Student-t copula via Sklar's theorem.

        log c(u) = log t_{ν,R}(y) − Σ_j log t_ν(y_j)

    where y_j = t_ν⁻¹(u_j). R is estimated via Kendall τ converted to
    Pearson ρ = sin(πτ/2), which is consistent for elliptical copulas
    under heavy tails (Lindskog et al., 2003).
    """

    def __init__(self, df: float = 8.0,
                 eps_marg: float = _EPS_MARG,
                 eps_corr: float = _EPS_CORR,
                 tail_clip_sigma: float = 6.0):
        self.df = float(df)
        if self.df <= 2:
            raise ValueError("df must be > 2.")
        self.eps_marg        = float(eps_marg)
        self.eps_corr        = float(eps_corr)
        self.tail_clip_sigma = float(tail_clip_sigma)
        self.clip_: Optional[_TailClipper]  = None
        self.marg_: Optional[ECDFMarginals] = None
        self.k_:    Optional[int]   = None
        self.R_:    Optional[np.ndarray] = None
        self.L_:    Optional[np.ndarray] = None
        self.logdet_R_: Optional[float]  = None
        self.cond_: Optional[float]      = None

    def fit(self, Z: np.ndarray) -> "StudentTCopulaSklar":
        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim != 2:
            raise ValueError("Z must be a 2-D array of shape (n, k).")
        n, k = Z.shape
        if n < 5:
            raise ValueError("Too few samples to fit the copula (n < 5).")
        self.k_ = k

        self.clip_ = _TailClipper(self.tail_clip_sigma).fit(Z)
        Z_clipped  = self.clip_.transform(Z)
        self.marg_ = ECDFMarginals.fit(Z_clipped, self.eps_marg)
        U = self.marg_.cdf(Z_clipped)
        Y = student_t.ppf(U, df=self.df)

        tau_mat = _kendall_tau_matrix(Y)
        R       = _kendall_to_pearson(tau_mat)
        R       = _cov_to_corr((1.0 - self.eps_corr) * R + self.eps_corr * np.eye(k))

        self.R_        = R
        self.L_        = _safe_cholesky(R)
        self.logdet_R_ = _logdet_from_chol(self.L_)
        eig = np.linalg.eigvalsh(R)
        self.cond_ = float(eig.max() / max(eig.min(), 1e-12))
        return self

    def logpdf(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        if self.marg_ is None:
            raise RuntimeError("Copula has not been fitted yet.")
        nu = self.df
        k  = self.k_

        Z_clipped = self.clip_.transform(Z)   # bounds frozen at fit()
        U = self.marg_.cdf(Z_clipped)
        Y = student_t.ppf(U, df=nu)

        V = _solve_via_chol(self.L_, Y)
        q = np.sum(Y * V, axis=1)

        log_fk = (gammaln((nu + k) / 2.0)
                  - gammaln(nu / 2.0)
                  - 0.5 * self.logdet_R_
                  - (k / 2.0) * np.log(nu * np.pi)
                  - ((nu + k) / 2.0) * np.log1p(q / nu))

        c1 = (gammaln((nu + 1.0) / 2.0)
              - gammaln(nu / 2.0)
              - 0.5 * np.log(nu * np.pi))
        log_fi = c1 - ((nu + 1.0) / 2.0) * np.log1p((Y * Y) / nu)

        return (log_fk - np.sum(log_fi, axis=1)).astype(np.float32)


# ══════════════════════════════════════════════════════════════
#  Skew copulas — shared base
# ══════════════════════════════════════════════════════════════

class _SkewCopulaBase(SklarCopulaBase):
    """
    Shared machinery of the skew-normal and skew-t copulas.

    Copula density (Sklar's theorem applied to SN_k / ST_k):

        c(u) = f_k(y; R, α) / ∏_j f_1(y_j; α*_j),   y_j = F_1⁻¹(u_j; α*_j)

    where f_k is the k-variate skew density, f_1(·; α*_j) its j-th univariate
    marginal and α* = _alpha_star(R, α). Using the marginal quantile F_1⁻¹
    (not Φ⁻¹ or t_ν⁻¹) and the marginal shape α*_j (not α_j) is what makes c
    a valid copula: it integrates to 1 and has uniform marginals.

    Estimation: (1) initial R from the base scores G⁻¹(U) — Pearson on Φ⁻¹(U)
    for the skew-normal, Kendall τ on t_ν⁻¹(U) for the skew-t — used only to
    build a moments starting point for α; (2) (R, α) by penalised maximum
    pseudo-likelihood in δ, with R profiled by moments (_estimate_skew_mle).
    With estimate_alpha='moments', R from (1) and the moments α are kept.
    """

    _family = "normal"

    def _init_common(self, eps_marg, eps_corr, tail_clip_sigma, estimate_alpha):
        self.eps_marg        = float(eps_marg)
        self.eps_corr        = float(eps_corr)
        self.tail_clip_sigma = float(tail_clip_sigma)
        self.estimate_alpha  = str(estimate_alpha).lower()
        # Post-fit state
        self.clip_: Optional[_TailClipper]  = None
        self.marg_: Optional[ECDFMarginals] = None
        self.k_:    Optional[int]   = None
        self.R_:    Optional[np.ndarray] = None
        self.L_:    Optional[np.ndarray] = None
        self.logdet_R_: Optional[float]  = None
        self.alpha_: Optional[np.ndarray] = None
        self.alpha_star_: Optional[np.ndarray] = None
        self.cond_: Optional[float]      = None
        self._x_grid:   Optional[np.ndarray] = None
        self._lf_grids: Optional[list] = None

    @property
    def _nu(self) -> float:
        return getattr(self, "df", 8.0)

    def _base_ppf(self, U: np.ndarray) -> np.ndarray:
        if self._family == "normal":
            return norm.ppf(U)
        return student_t.ppf(U, df=self._nu)

    def _estimate_R(self, Y: np.ndarray, k: int) -> np.ndarray:
        raise NotImplementedError

    def fit(self, Z: np.ndarray):
        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim != 2:
            raise ValueError("Z must be a 2-D array of shape (n, k).")
        n, k = Z.shape
        if n < 5:
            raise ValueError("Too few samples to fit the copula (n < 5).")
        self.k_ = k

        self.clip_ = _TailClipper(self.tail_clip_sigma).fit(Z)
        Z_clipped  = self.clip_.transform(Z)
        self.marg_ = ECDFMarginals.fit(Z_clipped, self.eps_marg)
        U = self.marg_.cdf(Z_clipped)

        # Stage 1: R from the base scores.
        Y_base = self._base_ppf(U)
        R = self._estimate_R(Y_base, k)
        self.R_        = R
        self.L_        = _safe_cholesky(R)
        self.logdet_R_ = _logdet_from_chol(self.L_)

        # Stage 2: (R, α) by maximum pseudo-likelihood in δ, with R profiled
        # by moments (_estimate_skew_mle); the moments estimate of α
        # (with R from stage 1) is used as a starting point.
        alpha_mm = _estimate_alpha_marginal(Y_base)
        if self.estimate_alpha == "mle" and n >= 30:
            Ra = self.R_ @ alpha_mm
            delta_mm = Ra / np.sqrt(1.0 + float(alpha_mm @ Ra))
            (self.R_, self.L_, self.logdet_R_,
             self.alpha_) = _estimate_skew_mle(U, delta_mm, family=self._family,
                                               nu=self._nu, eps_corr=self.eps_corr)
        else:
            self.alpha_ = alpha_mm
        R = self.R_

        # Marginal quantile functions for scoring, one per dimension.
        self.alpha_star_ = _alpha_star(self.R_, self.alpha_)
        self._x_grid   = _base_x_grid(self._family, self._nu)
        self._lf_grids = [_skew_logit_cdf_grid(float(a), self._family, self._nu,
                                               self._x_grid)
                          for a in self.alpha_star_]

        eig = np.linalg.eigvalsh(R)
        self.cond_ = float(eig.max() / max(eig.min(), 1e-12))
        return self

    def _marginal_quantiles(self, U: np.ndarray) -> np.ndarray:
        Y = np.empty_like(U, dtype=np.float64)
        for j in range(U.shape[1]):
            Y[:, j] = _skew_quantile(U[:, j], float(self.alpha_star_[j]),
                                     self._family, self._nu,
                                     self._x_grid, self._lf_grids[j])
        return Y

    def log_density_u(self, U: np.ndarray) -> np.ndarray:
        """log c(u) for pseudo-observations U ∈ (0, 1)^k (no clipping/ECDF)."""
        if self.alpha_ is None:
            raise RuntimeError("Copula has not been fitted yet.")
        U = np.asarray(U, dtype=np.float64)
        Y = self._marginal_quantiles(U)
        if self._family == "normal":
            log_joint = _msn_logpdf(Y, self.L_, self.logdet_R_, self.alpha_)
        else:
            log_joint = _mst_logpdf(Y, self.L_, self.logdet_R_, self.alpha_, self._nu)
        return log_joint - _skew_log_marginal(Y, self.alpha_star_, self._family, self._nu)

    def logpdf(self, Z: np.ndarray) -> np.ndarray:
        """Evaluate log c(u) at residuals Z (frozen clipping → ECDF → copula)."""
        Z = np.asarray(Z, dtype=np.float64)
        if self.marg_ is None:
            raise RuntimeError("Copula has not been fitted yet.")
        Z_clipped = self.clip_.transform(Z)   # bounds frozen at fit()
        U = self.marg_.cdf(Z_clipped)
        return self.log_density_u(U).astype(np.float32)


# ══════════════════════════════════════════════════════════════
#  Skew-normal copula
# ══════════════════════════════════════════════════════════════

class SkewNormalCopulaSklar(_SkewCopulaBase):
    """
    Skew-normal copula (Azzalini & Dalla Valle, 1996; Azzalini & Capitanio, 1999).

        c(u) = f_{SN,k}(y; R, α) / ∏_j f_{SN,1}(y_j; α*_j)

    where:
        f_{SN,k}(y; R, α) = 2 φ_k(y; 0, R) Φ(αᵀ y)
        f_{SN,1}(x; a)    = 2 φ(x) Φ(a x)
        α*_j              = δ_j / √(1 − δ_j²),  δ = R α / √(1 + αᵀ R α)
        y_j               = F_{SN}⁻¹(u_j; α*_j)

    With α = 0 it reduces to the Gaussian copula. Estimation of (R, α):
    see _SkewCopulaBase.

    Parameters
    ----------
    eps_marg : float
        ECDF clip boundary.
    eps_corr : float
        Correlation matrix shrinkage for SPD guarantee.
    tail_clip_sigma : float
        Residual clipping threshold in MAD units.
    estimate_alpha : {'moments', 'mle'}
        'moments' for fast initialisation only; 'mle' to refine via
        penalised conditional MLE (recommended).
    """

    _family = "normal"

    def __init__(self, eps_marg: float = _EPS_MARG,
                 eps_corr: float = _EPS_CORR,
                 tail_clip_sigma: float = 6.0,
                 estimate_alpha: str = "mle"):
        self._init_common(eps_marg, eps_corr, tail_clip_sigma, estimate_alpha)

    def _estimate_R(self, Y: np.ndarray, k: int) -> np.ndarray:
        S = np.cov(Y, rowvar=False, bias=False)
        R = _cov_to_corr(S)
        return _cov_to_corr((1.0 - self.eps_corr) * R + self.eps_corr * np.eye(k))


# ══════════════════════════════════════════════════════════════
#  Skew-t copula
# ══════════════════════════════════════════════════════════════

class SkewTCopulaSklar(_SkewCopulaBase):
    """
    Skew-t copula built from the Azzalini & Capitanio (2003) skew-t.

        c(u) = f_{ST,k}(y; R, α, ν) / ∏_j f_{ST,1}(y_j; α*_j, ν)

    where:
        f_{ST,k} = 2 t_k(y; 0, R, ν) T_{ν+k}(αᵀ y √((ν+k)/(ν+Q))),  Q = yᵀ R⁻¹ y
        f_{ST,1} = 2 t_ν(x) T_{ν+1}(a x √((ν+1)/(ν+x²)))
        α*_j     = δ_j / √(1 − δ_j²),  δ = R α / √(1 + αᵀ R α)
        y_j      = F_{ST}⁻¹(u_j; α*_j, ν)

    With α = 0 it reduces to the Student-t copula. This is the
    Azzalini–Capitanio skew-t copula, not the generalised-hyperbolic
    skew-t copula of Demarta & McNeil (2005). Estimation of (R, α):
    see _SkewCopulaBase.

    Parameters
    ----------
    df : float
        Degrees of freedom ν > 2.
    eps_marg : float
        ECDF clip boundary.
    eps_corr : float
        Correlation matrix shrinkage for SPD guarantee.
    tail_clip_sigma : float
        Residual clipping threshold in MAD units.
    estimate_alpha : {'moments', 'mle'}
        'moments' for fast initialisation only; 'mle' to refine via
        penalised conditional MLE (recommended).
    """

    _family = "t"

    def __init__(self, df: float = 8.0,
                 eps_marg: float = _EPS_MARG,
                 eps_corr: float = _EPS_CORR,
                 tail_clip_sigma: float = 6.0,
                 estimate_alpha: str = "mle"):
        self.df = float(df)
        if self.df <= 2:
            raise ValueError("df must be > 2.")
        self._init_common(eps_marg, eps_corr, tail_clip_sigma, estimate_alpha)

    def _estimate_R(self, Y: np.ndarray, k: int) -> np.ndarray:
        tau_mat = _kendall_tau_matrix(Y)
        R       = _kendall_to_pearson(tau_mat)
        return _cov_to_corr((1.0 - self.eps_corr) * R + self.eps_corr * np.eye(k))


# ══════════════════════════════════════════════════════════════
#  PCA wrapper for high-dimensional copulas
# ══════════════════════════════════════════════════════════════

class PCAReducedCopula(SklarCopulaBase):
    """
    PCA wrapper that projects residuals before fitting the copula.

    Addresses ill-conditioning when feature_size > n_inliers or when k is
    large enough for R to become near-singular. PCA reduces the input to
    n_components << min(n, k), guaranteeing a well-conditioned correlation
    matrix for the base copula.

    Parameters
    ----------
    base_copula : SklarCopulaBase
        Copula to fit in the reduced space.
    n_components : int, float, or None
        - int:   fixed number of components
        - float: explained variance ratio (e.g. 0.95 for 95%)
        - None:  no PCA (original behaviour)
    """

    def __init__(self, base_copula: SklarCopulaBase,
                 n_components: Optional[Union[int, float]] = None):
        self.base_copula  = base_copula
        self.n_components = n_components
        self._pca:  Optional[PCA] = None
        self.k_:    Optional[int] = None
        self.marg_  = None   
        self.cond_: Optional[float] = None

    def fit(self, Z: np.ndarray) -> "PCAReducedCopula":
        Z = np.asarray(Z, dtype=np.float64)
        n, k = Z.shape

        if self.n_components is not None:
            nc = self.n_components
            if isinstance(nc, float) and 0 < nc < 1:
                self._pca = PCA(n_components=nc, svd_solver="full")
            else:
                nc = int(min(nc, n - 1, k))
                self._pca = PCA(n_components=nc, svd_solver="full")
            Z = self._pca.fit_transform(Z)
        else:
            self._pca = None

        self.base_copula.fit(Z)
        self.k_   = self.base_copula.k_
        self.marg_ = getattr(self.base_copula, "marg_", None)
        self.cond_ = getattr(self.base_copula, "cond_", None)
        return self

    def logpdf(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        if self._pca is not None:
            Z = self._pca.transform(Z)
        return self.base_copula.logpdf(Z)

    @property
    def name(self) -> str:
        return f"PCA({self.base_copula.name})"


# ══════════════════════════════════════════════════════════════
# Copula registry
# ══════════════════════════════════════════════════════════════

COPULA_REGISTRY = {
    "gaussian":    GaussianCopulaSklar,
    "student_t":   StudentTCopulaSklar,
    "skew_normal": SkewNormalCopulaSklar,
    "skew_t":      SkewTCopulaSklar,
}

def build_copula(name: str, **kwargs) -> SklarCopulaBase:
    """
    Instantiate a copula by name.

    Parameters
    ----------
    name : str
        One of 'gaussian', 'student_t', 'skew_normal', 'skew_t'.
    **kwargs
        Passed to the copula constructor (e.g. df=8.0 for Student-t).

    Returns
    -------
    SklarCopulaBase

    Examples
    --------
        >> cop = build_copula("student_t", df=5.0)
    """
    if name not in COPULA_REGISTRY:
        raise ValueError(f"Unknown copula '{name}'. "
                         f"Options: {list(COPULA_REGISTRY.keys())}")
    return COPULA_REGISTRY[name](**kwargs)


# ══════════════════════════════════════════════════════════════
#  Main detector
# ══════════════════════════════════════════════════════════════

class TabularVAEDetector:
    """
    Tabular anomaly detector: VAE with copula scoring on reconstruction residuals.

    Scoring pipeline:
    1) Train VAE on inliers (MSE + β·KL with optional warm-up).
    2) Compute residuals Z = x − x̂ on the training set (deterministic).
    3) Fit a parametric copula on Z.
    4) Hybrid score: (r_z + gate · α · c_z) / (1 + gate · α)
        where gate = σ(κ · (r_z − q_p(r_z))).

    Parameters
    ----------
    score_mode : {'recon', 'copula', 'hybrid'}
        'recon'  — reconstruction MSE only.
        'copula' — copula NLL only.
        'hybrid' — adaptive sigmoid gate combination.
    copula_model : SklarCopulaBase or None
        Copula instance to fit on residuals. If None, defaults to
        GaussianCopulaSklar() when fit_copula=True.
    """

    def __init__(
        self,
        contamination: float = 0.1,
        preprocessing: bool = True,
        scaler_type: str = "standard",
        use_dummies: bool = True,
        lr: float = 1e-3,
        epoch_num: int = 30,
        batch_size: int = 32,
        optimizer_name: str = "adam",
        beta: float = 1.0,
        capacity: float = 0.0,
        warmup_epochs: int = 20,
        grad_clip: float = 5.0,
        weight_decay: float = 1e-5,
        encoder_layers=(128, 64, 32),
        decoder_layers=(32, 64, 128),
        latent_dim: int = 2,
        hidden_activation: str = "relu",
        output_activation: Optional[str] = None,
        batch_norm: bool = True,
        dropout: float = 0.1,
        device: Optional[str] = None,
        random_state: int = 42,
        verbose: int = 1,
        # Copula / scoring
        copula_model: Optional[SklarCopulaBase] = None,
        fit_copula: bool = True,
        score_mode: str = "recon",
        score_alpha: float = 0.5,
        score_gate_q: float = 0.70,
        score_gate_steep: float = 5.0,
        score_use_robust: bool = True,
    ):
        self.contamination = float(contamination)
        if not (0.0 < self.contamination < 0.5):
            raise ValueError("contamination must be in (0, 0.5).")

        self.preprocessing = bool(preprocessing)

        if str(scaler_type).lower() != "standard":
            warnings.warn(
                f"scaler_type='{scaler_type}' is ignored; StandardScaler is always used.",
                UserWarning, stacklevel=2)
        self.scaler_type = "standard"

        self.use_dummies    = bool(use_dummies)
        self.lr             = float(lr)
        self.epoch_num      = int(epoch_num)
        self.batch_size     = int(batch_size)
        self.optimizer_name = optimizer_name
        self.beta           = float(beta)
        self.capacity       = float(capacity)
        self.warmup_epochs  = int(warmup_epochs)
        self.grad_clip      = float(grad_clip)
        self.weight_decay   = float(weight_decay)
        self.encoder_layers = encoder_layers
        self.decoder_layers = decoder_layers
        self.latent_dim     = int(latent_dim)
        self.hidden_activation = hidden_activation

        if output_activation is not None and str(output_activation).lower() != "identity":
            warnings.warn(
                f"output_activation='{output_activation}' is ignored; "
                "'identity' is always used for tabular data.",
                UserWarning, stacklevel=2)

        self.batch_norm   = bool(batch_norm)
        self.dropout      = float(dropout)
        self.verbose      = int(verbose)
        self.random_state = int(random_state)   # seeding happens in fit()

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # pós-fit
        self.scaler_          = None
        self.columns_         = None
        self.feature_size_    = None
        self.model_           = None
        self.decision_scores_ = None
        self.threshold_       = None
        self.labels_          = None
        self._loss_type         = "mse"
        self._output_activation = "identity"

        # copula / scoring
        self.copula_model     = copula_model
        self.fit_copula       = bool(fit_copula)
        self.score_mode       = str(score_mode).lower()
        if self.score_mode not in ("recon", "copula", "hybrid"):
            raise ValueError("score_mode must be 'recon', 'copula', or 'hybrid'.")
        self.score_alpha      = float(score_alpha)
        # score_gate_q = None switches the gate off (g = 1 for every point):
        # s = (r_z + ω c_z) / (1 + ω)
        self.score_gate_q     = None if score_gate_q is None else float(score_gate_q)
        self.score_gate_steep = float(score_gate_steep)
        self.score_use_robust = bool(score_use_robust)

        self.copula_  = None
        self.history_ = None

        self._recon_loc_     = None
        self._recon_scale_   = None
        self._cop_loc_       = None
        self._cop_scale_     = None
        self._gate_thr_      = None
        self._train_medians_ = None

    # ── Internal utilities ─────────────────────────────────────

    @staticmethod
    def _set_seed(seed: int):
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    def _to_dataframe(self, X) -> pd.DataFrame:
        return X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

    def _preprocess_fit_transform(self, X_df: pd.DataFrame) -> np.ndarray:
        if self.use_dummies:
            X_df = pd.get_dummies(X_df, drop_first=True)
        else:
            X_df = X_df.select_dtypes(include=[np.number])
        X_df = X_df.apply(pd.to_numeric, errors="coerce")
        self._train_medians_ = X_df.median(numeric_only=True)
        X_df = X_df.fillna(self._train_medians_)
        self.columns_ = X_df.columns.tolist()

        if not self.preprocessing:
            return X_df.to_numpy(dtype=np.float32)

        self.scaler_ = StandardScaler()
        return self.scaler_.fit_transform(X_df.values).astype(np.float32)

    def _preprocess_transform(self, X_df: pd.DataFrame) -> np.ndarray:
        if self.columns_ is None:
            raise RuntimeError("Detector has not been fitted yet.")
        if self.use_dummies:
            X_df = pd.get_dummies(X_df, drop_first=True)
        else:
            X_df = X_df.select_dtypes(include=[np.number])
        X_df = X_df.apply(pd.to_numeric, errors="coerce")
        X_df = X_df.fillna(self._train_medians_ if self._train_medians_ is not None
                           else X_df.median(numeric_only=True))
        for c in self.columns_:
            if c not in X_df.columns:
                X_df[c] = 0.0
        X_np = X_df[self.columns_].to_numpy(dtype=np.float32)
        if self.preprocessing and self.scaler_ is not None:
            X_np = self.scaler_.transform(X_np).astype(np.float32)
        return X_np

    def _build_model(self):
        self.model_ = VAE(
            feature_size=self.feature_size_,
            encoder_layers=self.encoder_layers,
            decoder_layers=self.decoder_layers,
            latent_dim=self.latent_dim,
            hidden_activation=self.hidden_activation,
            output_activation=self._output_activation,
            batch_norm=self.batch_norm,
            dropout=self.dropout,
        ).to(self.device)

    @staticmethod
    def _robust_loc_scale(a, eps=_EPS_SCALE):
        a   = np.asarray(a, dtype=np.float64)
        med = float(np.median(a))
        mad = float(np.median(np.abs(a - med))) + eps
        return med, 1.4826 * mad

    @staticmethod
    def _standard_loc_scale(a, eps=_EPS_SCALE):
        a = np.asarray(a, dtype=np.float64)
        return float(a.mean()), float(a.std()) + eps

    def _fit_score_stats_from_train(self, X_train_np: np.ndarray):
        parts     = self._decision_parts_raw_from_np(X_train_np)
        recon_raw = parts["recon"].astype(np.float64)
        fn = self._robust_loc_scale if self.score_use_robust else self._standard_loc_scale
        self._recon_loc_, self._recon_scale_ = fn(recon_raw)
        rz = (recon_raw - self._recon_loc_) / (self._recon_scale_ + _EPS_SCALE)
        self._gate_thr_ = (None if self.score_gate_q is None
                           else float(np.quantile(rz, self.score_gate_q)))
        if parts["copula"] is not None:
            self._cop_loc_, self._cop_scale_ = fn(parts["copula"].astype(np.float64))
        else:
            self._cop_loc_ = self._cop_scale_ = None

    # ── fit ────────────────────────────────────────────────────

    def fit(self, X) -> "TabularVAEDetector":
        # Seed here, not in __init__: weight initialisation, dropout and the
        # reparameterisation noise then depend only on random_state, whatever
        # consumed the global RNG between construction and fit().
        self._set_seed(self.random_state)

        X_np = self._preprocess_fit_transform(self._to_dataframe(X))
        self.feature_size_ = X_np.shape[1]
        self._build_model()

        optimizer = torch.optim.Adam(
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        # Dedicated generator: mini-batch order depends only on random_state.
        loader_gen = torch.Generator().manual_seed(self.random_state)
        dl = DataLoader(
            TensorDatasetX(torch.tensor(X_np, dtype=torch.float32)),
            batch_size=self.batch_size, shuffle=True, generator=loader_gen,
            pin_memory=(self.device.type == "cuda"))

        self.history_ = {"loss": [], "recon": [], "kl": []}
        epoch_iter = (tqdm(range(self.epoch_num), desc="Training VAE", leave=True)
                      if self.verbose >= 1 else range(self.epoch_num))

        self.model_.train()
        for epoch in epoch_iter:
            total_loss = total_recon = total_kl = n = 0
            batch_iter = (tqdm(dl, desc=f"Epoch {epoch+1}/{self.epoch_num}", leave=False)
                          if self.verbose >= 1 else dl)
            for xb in batch_iter:
                xb = xb.to(self.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                x_recon, mu, logvar, _ = self.model_(xb)
                loss, recon, kl = vae_loss(
                    xb, x_recon, mu, logvar,
                    loss_type=self._loss_type,
                    beta=self.beta,
                    epoch=epoch,
                    warmup_epochs=self.warmup_epochs,
                    capacity=self.capacity)
                loss.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model_.parameters(), self.grad_clip)
                optimizer.step()
                bs = xb.size(0)
                total_loss  += float(loss.detach())  * bs
                total_recon += float(recon.detach()) * bs
                total_kl    += float(kl.detach())    * bs
                n += bs
            self.history_["loss"].append(total_loss  / max(n, 1))
            self.history_["recon"].append(total_recon / max(n, 1))
            self.history_["kl"].append(total_kl    / max(n, 1))

        # ── Copula fit and training statistics (single deterministic pass) ──
        self.model_.eval()
        recon_list = []
        Z_list     = [] if self.fit_copula else None

        # Single deterministic pass: x̂ = decode(μ).
        # Avoids: (a) sampling noise in residuals,
        #         (b) inconsistency between copula residuals and normalisation stats.
        dl_eval = DataLoader(
            TensorDatasetX(torch.tensor(X_np, dtype=torch.float32)),
            batch_size=max(256, self.batch_size), shuffle=False,
            pin_memory=(self.device.type == "cuda"))

        with torch.no_grad():
            for xb in dl_eval:
                xb = xb.to(self.device, non_blocking=True)
                x_recon, mu, logvar = self.model_.reconstruct_deterministic(xb)

                recon_mse = F.mse_loss(x_recon, xb, reduction="none") \
                              .view(xb.size(0), -1).sum(dim=1)
                recon_list.append(recon_mse.detach().cpu().numpy())

                #Residuals for copula fitting (same deterministic reconstruction).
                if Z_list is not None:
                    Z_list.append((xb - x_recon).detach().cpu())

        # Fit copula on training residuals.
        if self.fit_copula and Z_list:
            Z_all = torch.cat(Z_list, dim=0).numpy()
            self.copula_ = (self.copula_model if self.copula_model is not None
                            else GaussianCopulaSklar())
            self.copula_.fit(Z_all)
        else:
            self.copula_ = None

        # Normalisation statistics computed on the same residuals used for copula fitting.
        recon_raw = np.concatenate(recon_list).astype(np.float64)
        fn = self._robust_loc_scale if self.score_use_robust else self._standard_loc_scale
        self._recon_loc_, self._recon_scale_ = fn(recon_raw)
        rz = (recon_raw - self._recon_loc_) / (self._recon_scale_ + _EPS_SCALE)
        self._gate_thr_ = (None if self.score_gate_q is None
                           else float(np.quantile(rz, self.score_gate_q)))

        if self.copula_ is not None and Z_list:
            # Copula NLL on the same residuals used during fit.
            cop_raw = (-self.copula_.logpdf(Z_all)).astype(np.float64)
            self._cop_loc_, self._cop_scale_ = fn(cop_raw)
        else:
            self._cop_loc_ = self._cop_scale_ = None

        # PyOD-compatible interface.
        self.decision_scores_ = self.decision_function(X)
        self.threshold_ = float(np.quantile(self.decision_scores_,
                                            1.0 - self.contamination))
        self.labels_ = (self.decision_scores_ > self.threshold_).astype(int)
        return self
    
    #------------------------------------------------------------
    def refit_copula_only(self, X, new_copula_model,
                          new_score_mode="hybrid",
                          new_score_alpha=None,
                          new_score_gate_q=None,
                          new_score_gate_steep=None) -> "TabularVAEDetector":
        """
        Refit only the copula and normalisation statistics, keeping VAE weights frozen.

        Useful for comparing multiple scoring modes (recon, hybrid_gauss, hybrid_t,
        etc.) on the same trained VAE without retraining, eliminating variance from
        different random initialisations.

        Parameters
        ----------
        X : array-like
            Same training set used in fit() (inliers only). Deterministic residuals
            are recomputed from the frozen VAE.
        new_copula_model : SklarCopulaBase or None
            New copula instance. Pass None for reconstruction-only scoring.
        new_score_mode : {'recon', 'copula', 'hybrid'}
        new_score_alpha, new_score_gate_q, new_score_gate_steep : float or None
            (None keeps the current value; new_score_gate_q = "off" removes the gate)
            Updated score hyperparameters. If None, current values are kept.

        Returns
        -------
        self : TabularVAEDetector
            Same detector with updated copula and statistics. VAE weights (θ, φ)
            are unchanged.
        """
        if self.model_ is None:
            raise RuntimeError("Call fit() before refit_copula_only().")

        # Update score hyperparameters if provided.
        if new_score_mode is not None:
            if new_score_mode not in ("recon", "copula", "hybrid"):
                raise ValueError(
                    "new_score_mode must be 'recon', 'copula', or 'hybrid'.")
            self.score_mode = str(new_score_mode).lower()
        if new_score_alpha is not None:
            self.score_alpha = float(new_score_alpha)
        if isinstance(new_score_gate_q, str) and new_score_gate_q == "off":
            self.score_gate_q = None          # gate switched off
        elif new_score_gate_q is not None:
            self.score_gate_q = float(new_score_gate_q)
        if new_score_gate_steep is not None:
            self.score_gate_steep = float(new_score_gate_steep)

        # Recompute deterministic residuals from the frozen VAE.
        X_np = self._preprocess_transform(self._to_dataframe(X))
        self.model_.eval()

        dl_eval = DataLoader(
            TensorDatasetX(torch.tensor(X_np, dtype=torch.float32)),
            batch_size=max(256, self.batch_size), shuffle=False,
            pin_memory=(self.device.type == "cuda"))

        recon_list = []
        Z_list     = [] if new_copula_model is not None else None

        with torch.no_grad():
            for xb in dl_eval:
                xb = xb.to(self.device, non_blocking=True)
                x_recon, mu, logvar = self.model_.reconstruct_deterministic(xb)
                recon_mse = F.mse_loss(x_recon, xb, reduction="none") \
                              .view(xb.size(0), -1).sum(dim=1)
                recon_list.append(recon_mse.detach().cpu().numpy())
                if Z_list is not None:
                    Z_list.append((xb - x_recon).detach().cpu())

        # Fit the new copula on deterministic residuals.
        if new_copula_model is not None and Z_list:
            Z_all = torch.cat(Z_list, dim=0).numpy()
            self.copula_model = new_copula_model
            self.copula_      = new_copula_model
            self.copula_.fit(Z_all)
            self.fit_copula = True
        else:
            self.copula_model = None
            self.copula_      = None
            self.fit_copula   = False

        # Recompute normalisation statistics.
        recon_raw = np.concatenate(recon_list).astype(np.float64)
        fn = self._robust_loc_scale if self.score_use_robust else self._standard_loc_scale
        self._recon_loc_, self._recon_scale_ = fn(recon_raw)
        rz = (recon_raw - self._recon_loc_) / (self._recon_scale_ + _EPS_SCALE)
        self._gate_thr_ = (None if self.score_gate_q is None
                           else float(np.quantile(rz, self.score_gate_q)))

        if self.copula_ is not None and Z_list:
            Z_all = torch.cat(Z_list, dim=0).numpy()
            cop_raw = (-self.copula_.logpdf(Z_all)).astype(np.float64)
            self._cop_loc_, self._cop_scale_ = fn(cop_raw)
        else:
            self._cop_loc_ = self._cop_scale_ = None

        # Update decision scores and threshold (PyOD-compatible interface).
        self.decision_scores_ = self.decision_function(X)
        self.threshold_ = float(np.quantile(self.decision_scores_,
                                            1.0 - self.contamination))
        self.labels_ = (self.decision_scores_ > self.threshold_).astype(int)
        return self

    # ── Scoring ────────────────────────────────────────────────

    def _decision_parts_raw_from_np(self, X_np: np.ndarray) -> dict:
        """
        Compute raw reconstruction and copula scores via deterministic reconstruction.

        Uses reconstruct_deterministic() for consistency with fit(): the copula
        sees the same residuals during scoring as during training.
        """
        if self.model_ is None:
            raise RuntimeError("Call fit() before scoring.")
        dl = DataLoader(
            TensorDatasetX(torch.tensor(X_np, dtype=torch.float32)),
            batch_size=max(256, self.batch_size), shuffle=False,
            pin_memory=(self.device.type == "cuda"))
        self.model_.eval()
        recons = []
        cops   = [] if self.copula_ is not None else None

        with torch.no_grad():
            for xb in dl:
                xb = xb.to(self.device, non_blocking=True)
                x_recon, mu, logvar = self.model_.reconstruct_deterministic(xb)
                recon = F.mse_loss(x_recon, xb, reduction="none") \
                          .view(xb.size(0), -1).sum(dim=1)
                recons.append(recon.detach().cpu().numpy())
                if self.copula_ is not None:
                    residual = (xb - x_recon).detach().cpu().numpy()
                    nll = (-self.copula_.logpdf(residual)).astype(np.float32)
                    cops.append(nll)

        recon_raw = np.concatenate(recons).astype(np.float32)
        cop_raw   = np.concatenate(cops).astype(np.float32) if cops else None
        return {"recon": recon_raw, "copula": cop_raw}

    def _norm(self, raw, loc, scale):
        return ((raw.astype(np.float64) - loc) / (scale + _EPS_SCALE)).astype(np.float32)

    def _gate(self, rz):
        if self.score_gate_q is None:
            return np.ones(np.shape(rz), dtype=np.float32)
        return expit(
            self.score_gate_steep * (rz.astype(np.float64) - self._gate_thr_)
        ).astype(np.float32)

    def _hybrid_score(self, rz, cz):
        gate   = self._gate(rz)
        w      = gate * float(self.score_alpha)
        scores = (rz + w * cz) / (1.0 + w + _EPS_SCALE)
        return scores.astype(np.float32)

    @torch.no_grad()
    def decision_function(self, X) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Call fit() before scoring.")
        raw = self._decision_parts_raw_from_np(
            self._preprocess_transform(self._to_dataframe(X)))
        recon_raw, cop_raw = raw["recon"], raw["copula"]

        if self.score_mode == "recon" or self.copula_ is None:
            return self._norm(recon_raw, self._recon_loc_, self._recon_scale_)
        if self.score_mode == "copula":
            return self._norm(cop_raw, self._cop_loc_, self._cop_scale_)

        rz = self._norm(recon_raw, self._recon_loc_, self._recon_scale_)
        if cop_raw is None:
            return rz
        cz = self._norm(cop_raw, self._cop_loc_, self._cop_scale_)
        return self._hybrid_score(rz, cz)

    @torch.no_grad()
    def decision_parts(self, X) -> dict:
        """
        Return all score components for diagnostic analysis.

        Returns
        -------
        dict with keys:
            recon     : raw reconstruction MSE per sample
            copula    : raw copula NLL per sample (None if no copula fitted)
            rz        : normalised reconstruction score
            cz        : normalised copula score (None if no copula fitted)
            gate      : sigmoid gate values in [0, 1]
            hybrid    : hybrid score (None if no copula fitted)
            alpha_eff : effective copula weight gate · α (None if no copula fitted)
        """
        if self.model_ is None:
            raise RuntimeError("Call fit() before scoring.")
        raw = self._decision_parts_raw_from_np(
            self._preprocess_transform(self._to_dataframe(X)))
        recon_raw = raw["recon"].astype(np.float32)
        cop_raw   = raw["copula"].astype(np.float32) \
                    if raw["copula"] is not None else None

        rz   = self._norm(recon_raw, self._recon_loc_, self._recon_scale_)
        gate = self._gate(rz)

        if cop_raw is None:
            return {"recon": recon_raw, "copula": None,
                    "rz": rz, "cz": None, "gate": gate,
                    "hybrid": None, "alpha_eff": None}

        cz        = self._norm(cop_raw, self._cop_loc_, self._cop_scale_)
        hybrid    = self._hybrid_score(rz, cz)
        alpha_eff = (gate * float(self.score_alpha)).astype(np.float32)

        return {"recon": recon_raw, "copula": cop_raw,
                "rz": rz, "cz": cz, "gate": gate,
                "hybrid": hybrid, "alpha_eff": alpha_eff}

    def predict(self, X) -> np.ndarray:
        if self.threshold_ is None:
            raise RuntimeError("Detector has not been fitted yet.")
        return (self.decision_function(X) > self.threshold_).astype(int)

    def predict_proba(self, X) -> np.ndarray:
        if self.decision_scores_ is None:
            raise RuntimeError("Call fit() before scoring.")
        scores = self.decision_function(X)
        smin   = float(self.decision_scores_.min())
        smax   = float(self.decision_scores_.max())
        if smax - smin < 1e-12:
            return np.zeros_like(scores, dtype=float)
        return np.clip((scores - smin) / (smax - smin), 0.0, 1.0)
