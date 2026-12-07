"""
runner.py — Benchmark pipeline for the VAE-copula anomaly detector.

Sections
--------
1  Diagnostic utilities
2  Dataset loaders (UNSW-NB15, KDDCup99, ADBench via OpenML)
3  External baselines (Isolation Forest, LOF, plain AE)
4  Two-stage Optuna optimisation (VAE architecture, then copula)
5  Paired refit with shared VAE weights
6  Statistical tests (Wilcoxon, Holm-Bonferroni, Cohen's d_z)
7  Plots (ROC/PR, ELBO, copula diagnostics, scatter, bar comparison)
8  Per-dataset runner and entry point

Usage
-----
Run one or more datasets by name (see DATASET_LOADERS), e.g.

    python runner.py unsw_backdoor musk census fraud
    python runner.py musk --quick            # small budget, smoke test
    python runner.py --list                  # datasets and baselines
    python runner.py --help                  # all options

With no dataset name, UNSW-NB15 Backdoor is run.

Reproducibility
---------------
Every random source is seeded: data splits (loader seed, split_seed), the
Optuna samplers (OPTUNA_SAMPLER_SEED), the CV folds, the refit seeds and the
baselines. Deterministic CUDA kernels are requested below; this must happen
before torch is first imported (via detector).
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import hashlib
import sys
import time
import urllib.request
import warnings
import numpy as np
import pandas as pd
import optuna
from detector import (
    TabularVAEDetector,
    GaussianCopulaSklar, StudentTCopulaSklar,
    SkewNormalCopulaSklar, SkewTCopulaSklar,
    PCAReducedCopula,
    build_copula, COPULA_REGISTRY,
)

import torch
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from sklearn.preprocessing import StandardScaler
from scipy.stats import ttest_rel, wilcoxon as scipy_wilcoxon

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Deterministic kernels. warn_only=True: an op without a deterministic
# implementation (possible inside third-party baselines) warns instead of
# raising.
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.benchmark     = False
torch.backends.cudnn.deterministic = True

# Seed of the Optuna TPE samplers (Stage 1 and Stage 2).
OPTUNA_SAMPLER_SEED = 0


# ─────────────────────────────────────────────────────────────────────────────
# Section 1 — Diagnostic utilities
# ─────────────────────────────────────────────────────────────────────────────
"""
Run a single manual trial with default parameters and maximum verbosity.

Useful for inspecting the exact error behind TrialPruned exceptions
before launching a full benchmark.

Parameters
----------
X_train_inliers : ndarray
X_test : ndarray
y_test : ndarray
split_seed : int
mode : str
device : str
n_pca_components : int, float, or None

Examples
--------
    >> diagnose_cv(X_train_inliers, X_test, y_test, mode="hybrid_gauss")
"""

def diagnose_cv(
    X_train_inliers,
    X_test,
    y_test,
    split_seed=999,
    mode="hybrid_gauss",
    device="cuda",
    n_pca_components=None,   # None = sem PCA (comportamento original)
):
    """
    Roda UM trial manual com params default e verbose máximo.
    Mostra o erro exato que está causando os TrialPruned.

    Uso:
        diagnose_cv(X_train_inliers, X_test, y_test)
    """
    print("=" * 60)
    print(f"DIAGNOSTIC CV — mode={mode}")
    print("=" * 60)

    X_val, X_holdout, y_val, y_holdout = train_test_split(
        X_test, y_test, test_size=0.50,
        random_state=int(split_seed), stratify=y_test
    )

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=777)
    X_all, y_all = X_val, y_val

    print(f"X_val shape:         {X_all.shape}")
    print(f"Outlier rate (val):  {float(np.mean(y_all)):.4f}")
    print(f"n_features:          {X_all.shape[1]}")
    print(f"n_pca_components:    {n_pca_components or 'disabled'}")
    print()

    default_params = dict(
        preprocessing=True, scaler_type="standard",
        lr=1e-3, weight_decay=1e-5, epoch_num=5,   # epochs baixo p/ rapidez
        batch_size=256, latent_dim=8,
        encoder_layers=(64, 32, 16), decoder_layers=(16, 32, 64),
        dropout=0.0, capacity=0.0, score_use_robust=True,
        beta=0.1, warmup_epochs=1,
        score_alpha=1.0, score_gate_q=0.70,
        cop_eps_marg=1e-6, cop_eps_corr=1e-3,   # eps_corr mais alto = mais robusto
        t_df=8.0, contamination=0.1, random_state=0,
        n_pca_components=n_pca_components,
    )

    for fold_i, (tr_idx, te_idx) in enumerate(cv.split(X_all, y_all), 1):
        X_tr_in = X_all[tr_idx][y_all[tr_idx] == 0]
        X_te    = X_all[te_idx]
        y_te    = y_all[te_idx]

        print(f"── Fold {fold_i} ──")
        print(f"  X_tr_in: {X_tr_in.shape}  |  X_te: {X_te.shape}  |  n_outliers_te: {int(np.sum(y_te))}")

        if X_tr_in.shape[0] == 0:
            print("  ❌ No inliers in training fold — skipping"); continue
        if len(np.unique(y_te)) < 2:
            print("  ❌ Test fold has a single class — skipping"); continue

        try:
            p = dict(default_params)
            p["contamination"] = float(np.mean(y_te))
            det = make_detector(p, mode=mode, device=device, verbose=0)
            det.fit(X_tr_in)
            parts  = det.decision_parts(X_te)
            scores = parts["hybrid"] if parts.get("hybrid") is not None else parts["rz"]
            auc    = roc_auc_score(y_te, scores)
            print(f"  ✅ AUC = {auc:.4f}")
            if det.copula_ is not None:
                print(f"     copula.k_={det.copula_.k_}  cond_={det.copula_.cond_:.1f}")
        except Exception as e:
            print(f"  ❌ ERRO: {type(e).__name__}: {e}")

    print()
    print("If all folds show ❌, the error above is the root cause.")
    print("Most common fix: increase n_pca_components or cop_eps_corr.")


# ─────────────────────────────────────────────────────────────────────────────
# Section 2 — Dataset loaders
# ─────────────────────────────────────────────────────────────────────────────
"""
Load a CSV dataset with train/test split before any imputation.

Automatically detects the label column. Binary labels are inferred:
0 = normal, 1 = anomaly. Imputation uses training medians only.

Parameters
----------
path : str or Path
label_col : str or None
    Column name for labels. If None, detected automatically.
test_size : float
seed : int

Returns
-------
X_train_inliers : ndarray
X_test : ndarray
y_test : ndarray
"""

def load_csv_no_leakage(path, label_col=None, test_size=0.30, seed=42):
    df = pd.read_csv(path)

    if label_col is None:
        candidates = ["label","Label","LABEL","y","Y","target","Target",
                      "attack_cat","is_attack","class","Class"]
        found = [c for c in candidates if c in df.columns]
        if not found:
            raise ValueError(f"Label column not found. Available columns: {list(df.columns)[:40]}")
        label_col = found[0]
        print(f"[load_csv] label column detected: '{label_col}'")

    y_raw = df[label_col]
    if y_raw.dtype.kind in "ifu":
        y = (y_raw.astype(int) != 0).astype(int).values
    else:
        y_str = y_raw.astype(str).str.lower()
        y = (~y_str.isin(["0","normal","benign","false","no"])).astype(int).values

    X_df = df.drop(columns=[label_col]).select_dtypes(include=[np.number])
    X_df = X_df.replace([np.inf, -np.inf], np.nan)
    X    = X_df.values.astype(np.float32)

    # split ANTES de qualquer imputação
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=float(test_size), random_state=int(seed), stratify=y
    )

    # medianas apenas do treino
    train_medians = np.nanmedian(X_train, axis=0)
    for i in range(X_train.shape[1]):
        X_train[np.isnan(X_train[:, i]), i] = train_medians[i]
        X_test[np.isnan(X_test[:,  i]), i]  = train_medians[i]

    X_train_inliers = X_train[y_train == 0]

    assert float(np.mean(y_test)) > 0,   "No anomalies in test set."
    assert float(np.mean(y_test)) < 0.5, "Outlier rate > 50% — check label encoding."
    print(f"[load_csv] train inliers: {X_train_inliers.shape} | "
          f"test: {X_test.shape} | outlier rate: {float(np.mean(y_test)):.4f} | "
          f"n_features: {X_train.shape[1]}")
    return X_train_inliers, X_test, y_test


# ─────────────────────────────────────────────────────────────────────────────
# Section 3 — Metric helpers
# ─────────────────────────────────────────────────────────────────────────────

def recall_at_top_frac(y_true, scores, frac=0.05):
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    n = y_true.size
    if n == 0:
        return np.nan
    k       = max(1, min(int(np.ceil(frac * n)), n))
    idx     = np.argsort(scores)[::-1][:k]
    pos     = int(np.sum(y_true == 1))
    return float(np.sum(y_true[idx] == 1) / pos) if pos > 0 else np.nan


def metrics_pack(y_true, scores, recall_fracs=(0.01, 0.05, 0.10)):
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    out = {}
    if len(np.unique(y_true)) < 2:
        out["auc"] = out["ap"] = np.nan
        for f in recall_fracs:
            out[f"recall@{int(round(100*f))}%"] = np.nan
        return out
    out["auc"] = float(roc_auc_score(y_true, scores))
    out["ap"]  = float(average_precision_score(y_true, scores))
    for f in recall_fracs:
        out[f"recall@{int(round(100*f))}%"] = recall_at_top_frac(y_true, scores, frac=f)
    return out


def safe_cuda_reset():
    """Release CUDA memory cache without raising on CPU-only machines."""
    try:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# Section 4 — Detector factory
# ─────────────────────────────────────────────────────────────────────────────

def make_copula(params: dict, mode: str):
    """
    Copula instance (unfitted) for a mode, from a parameter dictionary.

    Returns
    -------
    copula_model : SklarCopulaBase or None
    fit_copula : bool
    score_mode : {'recon', 'hybrid'}
    """
    mode  = str(mode).strip().lower()
    n_pca = params.get("n_pca_components", None)

    if mode == "vae":
        copula_model = None
        fit_copula   = False
        score_mode   = "recon"

    elif mode == "hybrid_gauss":
        base = GaussianCopulaSklar(
            eps_marg=float(params.get("cop_eps_marg", 1e-6)),
            eps_corr=float(params.get("cop_eps_corr", 1e-3)),
        )
        copula_model = PCAReducedCopula(base, n_components=n_pca) if n_pca else base
        fit_copula   = True
        score_mode   = "hybrid"

    elif mode == "hybrid_t":
        base = StudentTCopulaSklar(
            df=float(params.get("t_df", 8.0)),
            eps_marg=float(params.get("cop_eps_marg", 1e-6)),
            eps_corr=float(params.get("cop_eps_corr", 1e-3)),
        )
        copula_model = PCAReducedCopula(base, n_components=n_pca) if n_pca else base
        fit_copula   = True
        score_mode   = "hybrid"

    elif mode == "hybrid_skew_normal":
        base = SkewNormalCopulaSklar(
            eps_marg=float(params.get("cop_eps_marg", 1e-6)),
            eps_corr=float(params.get("cop_eps_corr", 1e-3)),
            estimate_alpha=str(params.get("estimate_alpha", "mle")),
        )
        copula_model = PCAReducedCopula(base, n_components=n_pca) if n_pca else base
        fit_copula   = True
        score_mode   = "hybrid"

    elif mode == "hybrid_skew_t":
        base = SkewTCopulaSklar(
            df=float(params.get("t_df", 8.0)),
            eps_marg=float(params.get("cop_eps_marg", 1e-6)),
            eps_corr=float(params.get("cop_eps_corr", 1e-3)),
            estimate_alpha=str(params.get("estimate_alpha", "mle")),
        )
        copula_model = PCAReducedCopula(base, n_components=n_pca) if n_pca else base
        fit_copula   = True
        score_mode   = "hybrid"

    else:
        raise ValueError(f"Invalid mode: '{mode}'")
    return copula_model, fit_copula, score_mode


def make_detector(params: dict, mode: str, device=None, verbose=0):
    """
    Instantiate a TabularVAEDetector from a parameter dictionary.

    The key 'n_pca_components' in params controls PCA before the copula:
        None  — no PCA (risk of singularity when features > n_inliers)
        int   — fixed number of components
        float — explained variance ratio (e.g. 0.95)

    Parameters
    ----------
    params : dict
        Hyperparameter dictionary (as returned by Optuna best_params).
    mode : str
        One of 'vae', 'hybrid_gauss', 'hybrid_t', 'hybrid_skew_normal',
        'hybrid_skew_t'.
    device : str or None
    verbose : int

    Returns
    -------
    TabularVAEDetector
    """
    mode   = str(mode).strip().lower()
    device = device or params.get("device", None)
    copula_model, fit_copula, score_mode = make_copula(params, mode)

    width = int(params.get("width", 128))
    enc   = params.get("encoder_layers", (width, width // 2, width // 4))
    dec   = params.get("decoder_layers", (width // 4, width // 2, width))

    return TabularVAEDetector(
        contamination    = float(params.get("contamination", 0.1)),
        preprocessing    = bool(params.get("preprocessing", True)),
        scaler_type      = str(params.get("scaler_type", "standard")),
        use_dummies      = False,
        lr               = float(params.get("lr", 1e-3)),
        weight_decay     = float(params.get("weight_decay", 1e-5)),
        epoch_num        = int(params.get("epoch_num", 30)),
        batch_size       = int(params.get("batch_size", 256)),
        latent_dim       = int(params.get("latent_dim", 8)),
        encoder_layers   = tuple(enc),
        decoder_layers   = tuple(dec),
        dropout          = float(params.get("dropout", 0.0)),
        beta             = float(params.get("beta", 1.0)),
        warmup_epochs    = int(params.get("warmup_epochs", 0)),
        capacity         = float(params.get("capacity", 0.0)),
        copula_model     = copula_model,
        fit_copula       = fit_copula,
        score_mode       = score_mode,
        score_alpha      = float(params.get("score_alpha", 1.0)),
        score_gate_q     = (None if params.get("score_gate_q", 0.70) is None
                            else float(params.get("score_gate_q", 0.70))),
        score_gate_steep = float(params.get("score_gate_steep", 5.0)),  # V3-1
        score_use_robust = bool(params.get("score_use_robust", True)),
        random_state     = int(params.get("random_state", 0)),
        verbose          = int(verbose),
        device           = device,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Section 5 — Cross-validation for Optuna
# ─────────────────────────────────────────────────────────────────────────────

# Metric optimised by Optuna in both stages: "ap" (average precision, the
# primary metric of the paper) or "auc" (AUC-ROC, as in the submitted version).
OBJECTIVE_METRIC = "ap"


def _cv_metric(y_true, scores, metric):
    if metric == "ap":
        return float(average_precision_score(y_true, scores))
    if metric == "auc":
        return float(roc_auc_score(y_true, scores))
    raise ValueError(f"Unknown objective metric: {metric!r}")


def eval_cv_auc(params, mode, X_all, y_all, cv,
                seed_list=(0, 1, 2), device=None,
                catch_exceptions=True, min_folds=1,
                verbose_folds=False, metric="auc"):
    """
    Evaluate a parameter set via stratified cross-validation.

    Returns the mean AUC across folds and seeds, plus split and seed
    standard deviations used to penalise instability in the Optuna objective.

    Parameters
    ----------
    params : dict
    mode : str
    X_all : ndarray
    y_all : ndarray
    cv : sklearn cross-validator
    seed_list : sequence of int
    device : str or None
    catch_exceptions : bool
        If True, exceptions per fold/seed are silently skipped.
    min_folds : int
        Minimum number of valid folds required; raises TrialPruned otherwise.
        Default 1 accepts results from a single valid fold.

    Returns
    -------
    mean_auc : float
    std_split : float
        Standard deviation across folds.
    std_seed : float
        Mean standard deviation across seeds within folds.
    """
    fold_means, fold_seed_stds = [], []
    n_folds_total = n_folds_used = 0
    last_err = None

    for tr_idx, te_idx in cv.split(X_all, y_all):
        n_folds_total += 1
        X_tr_in = X_all[tr_idx][y_all[tr_idx] == 0]
        X_te    = X_all[te_idx]
        y_te    = y_all[te_idx]

        if X_tr_in.shape[0] == 0 or len(np.unique(y_te)) < 2:
            if verbose_folds:
                print(f"  [fold {n_folds_total}] skipped (no inliers or single class)")
            continue

        aucs = []
        for s in seed_list:
            p = dict(params)
            p["random_state"]  = int(s)
            p["contamination"] = float(np.mean(y_te))
            p["device"]        = device
            try:
                det    = make_detector(p, mode=mode, device=device, verbose=0)
                det.fit(X_tr_in)
                parts  = det.decision_parts(X_te)
                scores = parts["hybrid"] if parts.get("hybrid") is not None else parts["rz"]
                aucs.append(_cv_metric(y_te, scores, metric))
            except Exception as e:
                last_err = repr(e)
                if verbose_folds:
                    print(f"  [fold {n_folds_total} seed {s}] ❌ {type(e).__name__}: {e}")
                if not catch_exceptions:
                    raise
                safe_cuda_reset()

        if aucs:
            fold_means.append(float(np.mean(aucs)))
            fold_seed_stds.append(float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0)
            n_folds_used += 1
            if verbose_folds:
                print(f"  [fold {n_folds_total}] ✅ AUC={np.mean(aucs):.4f} ({len(aucs)}/{len(seed_list)} seeds)")

    if n_folds_used < min_folds:
        raise optuna.TrialPruned(
            f"Folds válidos: {n_folds_used}/{n_folds_total} "
            f"(mínimo={min_folds}). last_err={last_err}"
        )
    if not fold_means:
        return np.nan, np.nan, np.nan

    mean_auc  = float(np.mean(fold_means))
    std_split = float(np.std(fold_means, ddof=1)) if len(fold_means) > 1 else 0.0
    std_seed  = float(np.mean(fold_seed_stds))
    return mean_auc, std_split, std_seed


def build_frozen_vae_cache(vae_base_params, X_all, y_all, cv,
                           seed_list=(0, 1, 2), device=None):
    """
    Train the Stage-1 VAE once per (fold, seed) for the Stage-2 search.

    Stage 2 then refits only the copula and the gate on these frozen VAEs
    (refit_copula_only), so every copula trial is scored on exactly the
    same reconstruction residuals, and on the same kind of VAE (Stage-1
    hyperparameters, β = 1) that the paired refit on the holdout uses.

    Returns
    -------
    list of dict
        One entry per valid fold: {"fold", "X_tr_in", "X_te", "y_te",
        "dets": {seed: fitted TabularVAEDetector}}.
    """
    cache = []
    for f_idx, (tr_idx, te_idx) in enumerate(cv.split(X_all, y_all)):
        X_tr_in = X_all[tr_idx][y_all[tr_idx] == 0]
        X_te, y_te = X_all[te_idx], y_all[te_idx]
        if X_tr_in.shape[0] == 0 or len(np.unique(y_te)) < 2:
            continue
        dets = {}
        for s in seed_list:
            p = dict(vae_base_params)
            p.update(random_state=int(s), contamination=float(np.mean(y_te)),
                     device=device)
            det = make_detector(p, mode="vae", device=device, verbose=0)
            det.fit(X_tr_in)
            dets[int(s)] = det
        cache.append(dict(fold=f_idx, X_tr_in=X_tr_in, X_te=X_te, y_te=y_te,
                          dets=dets))
    if not cache:
        raise RuntimeError("No valid CV fold (each needs inliers and both classes).")
    return cache


def eval_cv_copula_frozen(params, mode, cache, metric="ap",
                          catch_exceptions=True):
    """
    Stage-2 CV score of a copula/gate configuration on the frozen VAEs.

    Same aggregation as eval_cv_auc: mean over folds of the mean over
    seeds, plus the across-fold and within-fold (seed) standard deviations.
    """
    fold_means, fold_seed_stds, last_err = [], [], None
    for entry in cache:
        vals = []
        for s, det in entry["dets"].items():
            try:
                cop, _, _ = make_copula(params, mode)
                det.refit_copula_only(
                    entry["X_tr_in"], new_copula_model=cop,
                    new_score_mode="hybrid",
                    new_score_alpha=params.get("score_alpha"),
                    new_score_gate_q=_gate_arg(params),
                    new_score_gate_steep=params.get("score_gate_steep"))
                parts = det.decision_parts(entry["X_te"])
                vals.append(_cv_metric(entry["y_te"], parts["hybrid"], metric))
            except Exception as e:
                last_err = repr(e)
                if not catch_exceptions:
                    raise
                safe_cuda_reset()
        if vals:
            fold_means.append(float(np.mean(vals)))
            fold_seed_stds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
    if not fold_means:
        raise optuna.TrialPruned(f"No valid fold. last_err={last_err}")
    mean_v    = float(np.mean(fold_means))
    std_split = float(np.std(fold_means, ddof=1)) if len(fold_means) > 1 else 0.0
    std_seed  = float(np.mean(fold_seed_stds))
    return mean_v, std_split, std_seed


# ─────────────────────────────────────────────────────────────────────────────
# Section 6 — Optuna objectives
# ─────────────────────────────────────────────────────────────────────────────

def make_objective(mode, X_all, y_all, cv, device=None,
                   seed_list=(0, 1, 2), n_features=None,
                   verbose_first_trial=True):
    mode_l = str(mode).strip().lower()
    trial_counter = [0]

    def objective(trial):
        is_first = (trial_counter[0] == 0)
        trial_counter[0] += 1

        latent_dim   = trial.suggest_categorical("latent_dim",  [4, 8, 16])
        width        = trial.suggest_categorical("width",       [64, 128, 256])
        scaler_type  = "standard"  # MinMaxScaler removed from search space
        lr           = trial.suggest_float("lr",           3e-4, 3e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-4, log=True)
        epoch_num    = trial.suggest_int("epoch_num",  15, 50)
        batch_size   = trial.suggest_categorical("batch_size", [128, 256, 512])
        dropout      = trial.suggest_float("dropout",  0.0, 0.20)
        capacity     = trial.suggest_float("capacity", 0.0, 10.0)

        width      = int(width)
        enc_layers = (width, width // 2, width // 4)
        dec_layers = (width // 4, width // 2, width)

        if mode_l == "vae":
            mode_params = dict(
                beta=1.0, warmup_epochs=0,
                score_alpha=0.0, score_gate_q=0.70,
                cop_eps_marg=1e-6, cop_eps_corr=1e-3,
                t_df=8.0, n_pca_components=None,
            )
        else:
            beta         = trial.suggest_float("beta",         0.001, 0.5, log=True)
            score_alpha  = trial.suggest_float("score_alpha",  0.3,   2.0)
            score_gate_q = trial.suggest_float("score_gate_q", 0.50,  0.95)
            cop_eps_corr = trial.suggest_float("cop_eps_corr", 1e-5,  1e-1, log=True)
            t_df         = trial.suggest_float("t_df", 3.0, 30.0) if "t" in mode_l else 8.0

            max_pca = min(n_features or 32, 32)
            n_pca   = trial.suggest_int("n_pca_components", int(latent_dim), max(int(latent_dim), max_pca))

            mode_params = dict(
                beta=beta,
                warmup_epochs=max(1, int(round(epoch_num * 0.10))),
                score_alpha=score_alpha,
                score_gate_q=score_gate_q,
                cop_eps_marg=1e-6,
                cop_eps_corr=cop_eps_corr,
                t_df=t_df,
                n_pca_components=n_pca,
            )

        params = dict(
            preprocessing=True, scaler_type=scaler_type,
            lr=lr, weight_decay=weight_decay, epoch_num=epoch_num,
            batch_size=batch_size, latent_dim=latent_dim,
            encoder_layers=enc_layers, decoder_layers=dec_layers,
            dropout=dropout, capacity=capacity, score_use_robust=True,
            contamination=0.1, random_state=0,
        )
        params.update(mode_params)

        mean_auc, std_split, std_seed = eval_cv_auc(
            params, mode=mode_l, X_all=X_all, y_all=y_all,
            cv=cv, seed_list=seed_list, device=device,
            min_folds=1,
            verbose_folds=(is_first and verbose_first_trial),
        )

        if not np.isfinite(mean_auc):
            raise optuna.TrialPruned("CV retornou NaN.")

        return float(mean_auc - 0.20 * std_split - 0.10 * std_seed)

    return objective


# ─────────────────────────────────────────────────────────────────────────────
# Section 7 — Holdout refit
# ─────────────────────────────────────────────────────────────────────────────

def refit_holdout(
    best_params, mode,
    X_train_inliers, X_holdout, y_holdout,
    seeds=tuple(range(20)),
    device=None,
    recall_fracs=(0.01, 0.05, 0.10),
):
    """
    Refit the detector with best_params across multiple seeds and evaluate
    on the holdout set.

    Returns a dictionary with per-seed metric lists and aggregated
    mean/std for AUC, AP, Recall@k%, gate rates, and rz-cz correlation.
    """

    y_holdout = np.asarray(y_holdout).astype(int)

    recon_auc_list, recon_ap_list   = [], []
    cop_auc_list,   cop_ap_list     = [], []
    hyb_auc_list,   hyb_ap_list     = [], []
    gain_auc_list                   = []
    recon_rec_lists = {f: [] for f in recall_fracs}
    hyb_rec_lists   = {f: [] for f in recall_fracs}
    gate_rate_norm_list    = []
    gate_rate_anom_list    = []
    corr_recon_copula_list = []

    for s in seeds:
        p = dict(best_params)
        p["random_state"]  = int(s)
        p["contamination"] = float(np.mean(y_holdout))
        p["device"]        = device

        det = make_detector(p, mode=mode, device=device, verbose=0)
        det.fit(X_train_inliers)

        parts      = det.decision_parts(X_holdout)
        scores_rz  = parts["rz"]
        scores_cop = parts.get("copula")
        scores_hyb = parts.get("hybrid")

        m_recon = metrics_pack(y_holdout, scores_rz, recall_fracs=recall_fracs)
        recon_auc_list.append(m_recon["auc"])
        recon_ap_list.append(m_recon["ap"])
        for f in recall_fracs:
            recon_rec_lists[f].append(m_recon[f"recall@{int(round(100*f))}%"])

        if scores_cop is None or scores_hyb is None:
            for lst in [cop_auc_list, cop_ap_list, hyb_auc_list, hyb_ap_list, gain_auc_list,
                        gate_rate_norm_list, gate_rate_anom_list, corr_recon_copula_list]:
                lst.append(np.nan)
            for f in recall_fracs:
                hyb_rec_lists[f].append(np.nan)
            continue

        m_cop = metrics_pack(y_holdout, scores_cop, recall_fracs=recall_fracs)
        m_hyb = metrics_pack(y_holdout, scores_hyb, recall_fracs=recall_fracs)

        cop_auc_list.append(m_cop["auc"]); cop_ap_list.append(m_cop["ap"])
        hyb_auc_list.append(m_hyb["auc"]); hyb_ap_list.append(m_hyb["ap"])

        gain = (float(m_hyb["auc"] - m_recon["auc"])
                if np.isfinite(m_hyb["auc"]) and np.isfinite(m_recon["auc"]) else np.nan)
        gain_auc_list.append(gain)

        for f in recall_fracs:
            hyb_rec_lists[f].append(m_hyb[f"recall@{int(round(100*f))}%"])

        gate = np.asarray(parts["gate"], dtype=float)
        gate_rate_norm_list.append(float(np.mean(gate[y_holdout == 0])) if np.any(y_holdout == 0) else np.nan)
        gate_rate_anom_list.append(float(np.mean(gate[y_holdout == 1])) if np.any(y_holdout == 1) else np.nan)

        r = scores_rz.astype(float)
        c = (parts["cz"].astype(float) if parts.get("cz") is not None
             else np.full_like(r, np.nan))
        corr = float(np.corrcoef(r, c)[0, 1]) if (np.std(r) > 1e-12 and np.std(c) > 1e-12) else np.nan
        corr_recon_copula_list.append(corr)

    def ms(arr):
        a = np.asarray(arr, dtype=float); a = a[np.isfinite(a)]
        if a.size == 0: return np.nan, np.nan
        return float(np.mean(a)), (float(np.std(a, ddof=1)) if a.size > 1 else 0.0)

    out = {
        "seeds": list(seeds),
        "recon_auc_list": recon_auc_list, "recon_ap_list": recon_ap_list,
        "cop_auc_list":   cop_auc_list,   "cop_ap_list":   cop_ap_list,
        "hyb_auc_list":   hyb_auc_list,   "hyb_ap_list":   hyb_ap_list,
        "gain_auc_list":  gain_auc_list,
        "gate_rate_norm_list":    gate_rate_norm_list,
        "gate_rate_anom_list":    gate_rate_anom_list,
        "corr_recon_copula_list": corr_recon_copula_list,
    }
    for f in recall_fracs:
        k = int(round(100 * f))
        out[f"recon_recall@{k}%_list"] = recon_rec_lists[f]
        out[f"hyb_recall@{k}%_list"]   = hyb_rec_lists[f]

    for key, lst in [
        ("recon_auc", recon_auc_list), ("recon_ap", recon_ap_list),
        ("cop_auc", cop_auc_list),     ("cop_ap", cop_ap_list),
        ("hyb_auc", hyb_auc_list),     ("hyb_ap", hyb_ap_list),
        ("gain_auc", gain_auc_list),
        ("gate_rate_norm", gate_rate_norm_list),
        ("gate_rate_anom", gate_rate_anom_list),
        ("corr_recon_copula", corr_recon_copula_list),
    ]:
        out[f"{key}_mean"], out[f"{key}_std"] = ms(lst)

    for f in recall_fracs:
        k = int(round(100 * f))
        out[f"recon_recall@{k}%_mean"], out[f"recon_recall@{k}%_std"] = ms(recon_rec_lists[f])
        out[f"hyb_recall@{k}%_mean"],   out[f"hyb_recall@{k}%_std"]   = ms(hyb_rec_lists[f])

    return out

#------------------------------------------------------------------------------
def _rho(parts, mask=None, min_n=10):
    """Pearson correlation between r_z and c_z (optionally on a subset)."""
    r, c = parts.get("rz"), parts.get("cz")
    if r is None or c is None:
        return np.nan
    r = np.asarray(r, dtype=float); c = np.asarray(c, dtype=float)
    if mask is not None:
        if int(np.sum(mask)) < min_n:
            return np.nan
        r, c = r[mask], c[mask]
    if np.std(r) < 1e-12 or np.std(c) < 1e-12:
        return np.nan
    return float(np.corrcoef(r, c)[0, 1])


def _base_copula(det):
    cop = det.copula_
    return getattr(cop, "base_copula", cop)


# Gate used by the "fixed gate" ablation (the defaults of make_detector).
ABLATION_FIXED_KAPPA = 5.0
ABLATION_FIXED_Q     = 0.70
# The "no PCA" ablation refits the copula on all residual dimensions; skipped
# (NaN) above this many features, where a full-dimensional copula is too slow
# or ill-conditioned.
ABLATION_NO_PCA_MAX_D = 64

# PCA before the copula. PCA scores are uncorrelated by construction, so a
# Gaussian / skew-normal copula fitted on them sees almost no dependence
# (only tail dependence partly survives the rotation). "auto": no PCA when
# d <= NO_PCA_MAX_D (the copula is fitted on all residual coordinates, with
# the cop_eps_corr shrinkage), PCA above it. "always": PCA in every dataset
# (behaviour of the submitted version).
NO_PCA_MAX_D = 64
PCA_POLICY   = "auto"

# Gate and copula weight. The ablation of the first revision run showed that
# the gate (tuned or fixed) changes AP by < 0.01 everywhere, and that the
# lower bound ω ≥ 0.3 forced the copula into the score even when validation
# wanted it switched off. "off": s = (r_z + ω c_z)/(1 + ω), ω ∈ [OMEGA_MIN, 2].
# "tuned": gate of the submitted version, ω ∈ [0.3, 2].
GATE_POLICY = "off"
OMEGA_MIN   = 0.0


def _gate_arg(params):
    """Value for refit_copula_only: "off" when the configuration has no gate."""
    if "score_gate_q" in params and params["score_gate_q"] is None:
        return "off"
    return params.get("score_gate_q")


def _use_pca(n_features):
    return PCA_POLICY == "always" or int(n_features) > NO_PCA_MAX_D


def _ablation_rows(det, mode, params, X_train_inliers, X_holdout, y_holdout,
                   parts_tr, parts_ho, recall_fracs):
    """
    Ablation of the hybrid score for one fitted mode (one seed).

    Post-hoc variants (same VAE, same copula):
        recon        r_z only
        copula_only  c_z only
        no_gate      (r_z + ω c_z) / (1 + ω)          — gate removed
        fixed_gate   gate with κ = 5, q = 0.70        — gate not tuned
        with_gate    (when the main score has no gate) the fixed gate added
        full         the tuned hybrid score
    Refit variants (copula refitted on the frozen VAE):
        no_pca       copula on all residual dimensions (d ≤ ABLATION_NO_PCA_MAX_D)
        zscore       mean/std instead of median/MAD normalisation
    """
    from scipy.special import expit
    rz, cz, gate = parts_ho["rz"], parts_ho["cz"], parts_ho["gate"]
    omega = float(det.score_alpha)
    thr_fix = float(np.quantile(parts_tr["rz"], ABLATION_FIXED_Q))
    g_fix = expit(ABLATION_FIXED_KAPPA * (rz.astype(float) - thr_fix))
    fuse = lambda w: (rz + w * cz) / (1.0 + w)
    if det.score_gate_q is None:
        # main score has no gate: ablate in the other direction
        variants = {
            "recon":       rz,
            "copula_only": cz,
            "with_gate":   fuse(g_fix * omega),
            "full":        fuse(omega),
        }
    else:
        variants = {
            "recon":       rz,
            "copula_only": cz,
            "no_gate":     fuse(omega),
            "fixed_gate":  fuse(g_fix * omega),
            "full":        fuse(gate * omega),
        }
    rows = []
    for v, sc in variants.items():
        m = metrics_pack(y_holdout, sc, recall_fracs=recall_fracs)
        rows.append({"variant": v, **m})

    def _refit_variant(name, params_v, robust=True):
        old_robust = det.score_use_robust
        try:
            det.score_use_robust = robust
            cop, _, _ = make_copula(params_v, mode)
            det.refit_copula_only(X_train_inliers, new_copula_model=cop,
                                  new_score_mode="hybrid",
                                  new_score_alpha=params_v.get("score_alpha"),
                                  new_score_gate_q=_gate_arg(params_v),
                                  new_score_gate_steep=params_v.get("score_gate_steep"))
            sc = det.decision_parts(X_holdout)["hybrid"]
            m = metrics_pack(y_holdout, sc, recall_fracs=recall_fracs)
        except Exception as e:
            warnings.warn(f"[ablation:{mode}:{name}] {e}")
            m = {k: np.nan for k in ("auc", "ap")}
            for f in recall_fracs:
                m[f"recall@{int(round(100*f))}%"] = np.nan
        finally:
            det.score_use_robust = old_robust
        rows.append({"variant": name, **m})

    n_features = X_train_inliers.shape[1]
    if params.get("n_pca_components") is None:
        # main configuration has no PCA: ablate in the other direction, with
        # the midpoint of the PCA search range of the submitted version
        lat = int(params.get("latent_dim", 8))
        nc = int(min(n_features - 1, (lat + max(lat, min(n_features, 32))) // 2))
        _refit_variant("with_pca", {**params, "n_pca_components": max(1, nc)})
    elif n_features <= ABLATION_NO_PCA_MAX_D:
        _refit_variant("no_pca", {**params, "n_pca_components": None})
    else:
        rows.append({"variant": "no_pca", "auc": np.nan, "ap": np.nan,
                     **{f"recall@{int(round(100*f))}%": np.nan for f in recall_fracs}})
    _refit_variant("zscore", params, robust=False)
    return rows


def refit_holdout_shared_vae(
    best_params_by_mode,
    X_train_inliers, X_holdout, y_holdout,
    seeds=tuple(range(20)),
    device=None,
    recall_fracs=(0.01, 0.05, 0.10),
    X_val=None,
    ablation=True,
):
    """
    Paired refit: for each seed, train the VAE once and reuse its weights
    across all hybrid modes via refit_copula_only().

    This guarantees that r_z is numerically identical across modes for the
    same seed, so any performance difference between 'recon' and 'hybrid'
    reflects the copula component alone. Required for a methodologically
    sound paired Wilcoxon test.

    Besides the holdout metrics, each (seed, mode) records:
      * ρ_P = corr(r_z, c_z) on (i) the training inliers, (ii) the validation
        set without labels, (iii) the mixed holdout, and (iv) the validation
        points where the gate is open (g > 0.5) — sets (i), (ii), (iv) use
        no labels;
      * times: VAE fit, copula fit, inference per 1,000 points;
      * the fitted copula's size (k) and, for skew copulas, max |α_j|;
      * the ablation variants (see _ablation_rows) when ablation=True.

    Returns
    -------
    payloads : dict
        {mode: {'best_params': ..., 'refit': {...}}}  (as before)
    records : list of dict
        Long format, one row per (seed, mode).
    ablation_records : list of dict
        Long format, one row per (seed, mode, variant).
    """
    y_holdout = np.asarray(y_holdout).astype(int)
    modes     = list(best_params_by_mode.keys())

    per_mode = {m: {
        "recon_auc_list": [], "recon_ap_list": [],
        "cop_auc_list":   [], "cop_ap_list":   [],
        "hyb_auc_list":   [], "hyb_ap_list":   [],
        "gain_auc_list":  [],
        "recon_rec_lists": {f: [] for f in recall_fracs},
        "hyb_rec_lists":   {f: [] for f in recall_fracs},
        "gate_rate_norm_list":    [],
        "gate_rate_anom_list":    [],
        "corr_recon_copula_list": [],
    } for m in modes}
    records, ablation_records = [], []

    for s in seeds:
        # 1) Train the VAE once with the 'vae' mode hyperparameters.
        params_vae = dict(best_params_by_mode["vae"])
        params_vae["random_state"]  = int(s)
        params_vae["contamination"] = float(np.mean(y_holdout))
        params_vae["device"]        = device

        det = make_detector(params_vae, mode="vae", device=device, verbose=0)
        t0 = time.perf_counter()
        det.fit(X_train_inliers)
        vae_fit_time = time.perf_counter() - t0

        # 2) Evaluate all modes reusing the same trained VAE.
        for mode in modes:
            params = dict(best_params_by_mode[mode])
            params["random_state"]  = int(s)
            params["contamination"] = float(np.mean(y_holdout))
            params["device"]        = device

            t0 = time.perf_counter()
            if mode == "vae":
                det.refit_copula_only(X_train_inliers, new_copula_model=None,
                                      new_score_mode="recon")
            else:
                new_cop, _, _ = make_copula(params, mode)
                det.refit_copula_only(
                    X_train_inliers,
                    new_copula_model=new_cop,
                    new_score_mode="hybrid",
                    new_score_alpha=params.get("score_alpha"),
                    new_score_gate_q=_gate_arg(params),
                    new_score_gate_steep=params.get("score_gate_steep"),
                )
            cop_fit_time = time.perf_counter() - t0

            t0 = time.perf_counter()
            parts = det.decision_parts(X_holdout)
            infer_ms_1k = 1e3 * (time.perf_counter() - t0) / max(len(X_holdout), 1) * 1000

            scores_rz  = parts["rz"]
            scores_cop = parts.get("copula")
            scores_hyb = parts.get("hybrid")

            m_recon = metrics_pack(y_holdout, scores_rz, recall_fracs=recall_fracs)
            per_mode[mode]["recon_auc_list"].append(m_recon["auc"])
            per_mode[mode]["recon_ap_list"].append(m_recon["ap"])
            for f in recall_fracs:
                per_mode[mode]["recon_rec_lists"][f].append(
                    m_recon[f"recall@{int(round(100*f))}%"])

            rec = {"seed": int(s), "method": mode,
                   "kind": "vae" if mode == "vae" else "hybrid",
                   "vae_fit_time_s": vae_fit_time,
                   "copula_fit_time_s": cop_fit_time if mode != "vae" else np.nan,
                   "infer_ms_per_1k": infer_ms_1k}

            if scores_cop is None or scores_hyb is None:
                for key in ("cop_auc_list", "cop_ap_list",
                            "hyb_auc_list", "hyb_ap_list", "gain_auc_list",
                            "gate_rate_norm_list", "gate_rate_anom_list",
                            "corr_recon_copula_list"):
                    per_mode[mode][key].append(np.nan)
                for f in recall_fracs:
                    per_mode[mode]["hyb_rec_lists"][f].append(np.nan)
                rec.update({k: v for k, v in m_recon.items()})
                records.append(rec)
                continue

            m_cop = metrics_pack(y_holdout, scores_cop, recall_fracs=recall_fracs)
            m_hyb = metrics_pack(y_holdout, scores_hyb, recall_fracs=recall_fracs)

            per_mode[mode]["cop_auc_list"].append(m_cop["auc"])
            per_mode[mode]["cop_ap_list"].append(m_cop["ap"])
            per_mode[mode]["hyb_auc_list"].append(m_hyb["auc"])
            per_mode[mode]["hyb_ap_list"].append(m_hyb["ap"])

            gain = (float(m_hyb["auc"] - m_recon["auc"])
                    if np.isfinite(m_hyb["auc"]) and np.isfinite(m_recon["auc"])
                    else np.nan)
            per_mode[mode]["gain_auc_list"].append(gain)

            for f in recall_fracs:
                per_mode[mode]["hyb_rec_lists"][f].append(
                    m_hyb[f"recall@{int(round(100*f))}%"])

            gate = np.asarray(parts["gate"], dtype=float)
            g_norm = float(np.mean(gate[y_holdout == 0])) if np.any(y_holdout == 0) else np.nan
            g_anom = float(np.mean(gate[y_holdout == 1])) if np.any(y_holdout == 1) else np.nan
            per_mode[mode]["gate_rate_norm_list"].append(g_norm)
            per_mode[mode]["gate_rate_anom_list"].append(g_anom)

            rho_hold = _rho(parts)
            per_mode[mode]["corr_recon_copula_list"].append(rho_hold)

            # ρ_P on label-free sets.
            parts_tr = det.decision_parts(X_train_inliers)
            rho_train = _rho(parts_tr)
            if X_val is not None:
                parts_va = det.decision_parts(X_val)
                rho_val = _rho(parts_va)
                rho_val_gated = _rho(parts_va, mask=np.asarray(parts_va["gate"]) > 0.5)
            else:
                rho_val = rho_val_gated = np.nan

            bc = _base_copula(det)
            alpha = getattr(bc, "alpha_", None)
            rec.update({k: v for k, v in m_hyb.items()})
            rec.update({
                "rho_train": rho_train, "rho_val": rho_val,
                "rho_val_gated": rho_val_gated, "rho_hold": rho_hold,
                "gate_norm": g_norm, "gate_anom": g_anom,
                "copula_k": getattr(bc, "k_", np.nan),
                "skew_alpha_maxabs": (float(np.max(np.abs(alpha)))
                                      if alpha is not None else np.nan),
                "n_pca_components": params.get("n_pca_components"),
                "score_alpha": params.get("score_alpha"),
                "score_gate_q": params.get("score_gate_q"),
                "score_gate_steep": params.get("score_gate_steep"),
                "t_df": params.get("t_df") if "t" in mode else np.nan,
            })
            records.append(rec)

            if ablation:
                for row in _ablation_rows(det, mode, params, X_train_inliers,
                                          X_holdout, y_holdout, parts_tr, parts,
                                          recall_fracs):
                    ablation_records.append({"seed": int(s), "method": mode, **row})

        del det
        safe_cuda_reset()

    # Final aggregation — same structure as refit_holdout output.
    def ms(arr):
        a = np.asarray(arr, dtype=float); a = a[np.isfinite(a)]
        if a.size == 0: return np.nan, np.nan
        return float(np.mean(a)), (float(np.std(a, ddof=1)) if a.size > 1 else 0.0)

    payloads = {}
    for mode in modes:
        pm  = per_mode[mode]
        out = {
            "seeds": list(seeds),
            "recon_auc_list": pm["recon_auc_list"], "recon_ap_list": pm["recon_ap_list"],
            "cop_auc_list":   pm["cop_auc_list"],   "cop_ap_list":   pm["cop_ap_list"],
            "hyb_auc_list":   pm["hyb_auc_list"],   "hyb_ap_list":   pm["hyb_ap_list"],
            "gain_auc_list":  pm["gain_auc_list"],
            "gate_rate_norm_list":    pm["gate_rate_norm_list"],
            "gate_rate_anom_list":    pm["gate_rate_anom_list"],
            "corr_recon_copula_list": pm["corr_recon_copula_list"],
        }
        for f in recall_fracs:
            k = int(round(100 * f))
            out[f"recon_recall@{k}%_list"] = pm["recon_rec_lists"][f]
            out[f"hyb_recall@{k}%_list"]   = pm["hyb_rec_lists"][f]

        for key, lst in [
            ("recon_auc", pm["recon_auc_list"]), ("recon_ap", pm["recon_ap_list"]),
            ("cop_auc",   pm["cop_auc_list"]),   ("cop_ap",   pm["cop_ap_list"]),
            ("hyb_auc",   pm["hyb_auc_list"]),   ("hyb_ap",   pm["hyb_ap_list"]),
            ("gain_auc",  pm["gain_auc_list"]),
            ("gate_rate_norm", pm["gate_rate_norm_list"]),
            ("gate_rate_anom", pm["gate_rate_anom_list"]),
            ("corr_recon_copula", pm["corr_recon_copula_list"]),
        ]:
            out[f"{key}_mean"], out[f"{key}_std"] = ms(lst)

        for f in recall_fracs:
            k = int(round(100 * f))
            out[f"recon_recall@{k}%_mean"], out[f"recon_recall@{k}%_std"] = ms(pm["recon_rec_lists"][f])
            out[f"hyb_recall@{k}%_mean"],   out[f"hyb_recall@{k}%_std"]   = ms(pm["hyb_rec_lists"][f])

        payloads[mode] = {"best_params": best_params_by_mode[mode], "refit": out}

    return payloads, records, ablation_records

# ─────────────────────────────────────────────────────────────────────────────
# Section 8 — Statistical tests
# ─────────────────────────────────────────────────────────────────────────────

def cohens_dz(diff):
    """Cohen's d_z for paired differences (std of differences as denominator)."""
    diff = np.asarray(diff, dtype=float); diff = diff[np.isfinite(diff)]
    if diff.size < 2: return np.nan
    sd = float(np.std(diff, ddof=1))
    return float(np.mean(diff) / sd) if sd > 1e-12 else np.nan


def wilcoxon_rbc(diff):
    """
    Two-sided Wilcoxon signed-rank test with rank-biserial correlation.

    Returns
    -------
    p : float
    rbc : float
        Rank-biserial correlation as effect size.
    """
    diff = np.asarray(diff, dtype=float); diff = diff[np.isfinite(diff)]
    nz   = diff[np.abs(diff) > 1e-12]
    if nz.size < 2: return np.nan, np.nan
    try:
        stat, p = scipy_wilcoxon(nz, zero_method="wilcox", correction=False, alternative="two-sided")
        n     = nz.size
        T_tot = n * (n + 1) / 2.0
        rbc   = (float(stat) - (T_tot - float(stat))) / T_tot
        return float(p), float(rbc)
    except Exception:
        return np.nan, np.nan


def bootstrap_ci(diff, n_boot=2000, alpha=0.05, seed=42):
    """
    Bootstrap percentile confidence interval for the mean of paired differences.

    Returns
    -------
    mean : float
    ci_lo : float
    ci_hi : float
    """
    diff = np.asarray(diff, dtype=float); diff = diff[np.isfinite(diff)]
    if diff.size < 2: return np.nan, np.nan, np.nan
    rng   = np.random.default_rng(int(seed))
    means = np.array([float(np.mean(rng.choice(diff, size=diff.size, replace=True)))
                      for _ in range(n_boot)])
    return float(np.mean(diff)), float(np.quantile(means, alpha/2)), float(np.quantile(means, 1-alpha/2))


def holm_bonferroni(pvals: dict):
    """
    Holm-Bonferroni step-down correction for multiple comparisons.

    Parameters
    ----------
    pvals : dict
        {comparison_key: p_value}

    Returns
    -------
    dict
        Adjusted p-values keyed as input.
    """
    items = [(k, v) for k, v in pvals.items() if np.isfinite(v)]
    out   = {k: np.nan for k in pvals}
    if not items: return out
    m, running_max = len(items), 0.0
    for i, (name, p) in enumerate(sorted(items, key=lambda x: x[1]), 1):
        padj = min(1.0, (m - i + 1) * p)
        running_max = max(running_max, padj)
        out[name] = running_max
    return out


def run_paired_tests(payloads, baseline="vae", recall_fracs=(0.01, 0.05, 0.10)):
    PRIMARY   = ["ap", "recall@1%"]
    SECONDARY = ["auc", "recall@5%", "recall@10%"]

    def _vec(mode, key):
        return np.asarray(payloads[mode]["refit"].get(key, []), dtype=float)

    rows, pvals_p = [], {} # pvals_p collects primary metrics for Holm correction

    for mode in payloads:
        if mode == baseline: continue

        metric_map = {
            "ap":  (_vec(baseline, "recon_ap_list"),  _vec(mode, "hyb_ap_list")),
            "auc": (_vec(baseline, "recon_auc_list"), _vec(mode, "hyb_auc_list")),
        }
        for f in recall_fracs:
            k = int(round(100 * f))
            metric_map[f"recall@{k}%"] = (
                _vec(baseline, f"recon_recall@{k}%_list"),
                _vec(mode,     f"hyb_recall@{k}%_list"),
            )

        for metric, (x, y) in metric_map.items():
            n = min(len(x), len(y))
            if n == 0:
                diff, x2, y2 = np.array([]), np.array([]), np.array([])
            else:
                x2, y2 = x[:n], y[:n]
                mask = np.isfinite(x2) & np.isfinite(y2)
                x2, y2, diff = x2[mask], y2[mask], y2[mask] - x2[mask]

            t_stat, t_p = (ttest_rel(y2, x2, nan_policy="omit") if diff.size >= 2
                           else (np.nan, np.nan))
            w_p, rbc    = wilcoxon_rbc(diff)
            dz          = cohens_dz(diff)
            d_mean, ci_lo, ci_hi = bootstrap_ci(diff)
            prop_pos    = float(np.mean(diff > 0)) if diff.size else np.nan

            p_for_holm = w_p if np.isfinite(w_p) else t_p
            if metric in PRIMARY:
                pvals_p[f"{mode}:{metric}"] = p_for_holm

            rows.append({
                "compare":       f"{mode} vs {baseline}",
                "metric":        metric,
                "is_primary":    metric in PRIMARY,
                "n":             int(diff.size),
                "baseline_mean": float(np.nanmean(x2)) if x2.size else np.nan,
                "baseline_std":  float(np.nanstd(x2, ddof=1)) if x2.size > 1 else np.nan,
                "hybrid_mean":   float(np.nanmean(y2)) if y2.size else np.nan,
                "hybrid_std":    float(np.nanstd(y2, ddof=1)) if y2.size > 1 else np.nan,
                "delta_mean":    d_mean, "delta_ci_lo": ci_lo, "delta_ci_hi": ci_hi,
                "prop_delta_gt0": prop_pos,
                "p_ttest":       float(t_p) if np.isfinite(t_p) else np.nan,
                "p_wilcoxon":    float(w_p) if np.isfinite(w_p) else np.nan,
                "cohens_dz":     dz, "rank_biserial": rbc,
                "p_holm_primary": np.nan,
            })

    df = pd.DataFrame(rows)
    if df.empty: return df

    adj = holm_bonferroni(pvals_p)
    df["p_holm_primary"] = df.apply(
        lambda r: adj.get(f"{r['compare'].split(' vs ')[0]}:{r['metric']}", np.nan)
        if r["is_primary"] else np.nan, axis=1
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Section 9 — Main benchmark runner
# ─────────────────────────────────────────────────────────────────────────────


import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from pathlib import Path
from scipy import stats
from scipy.stats import spearmanr
from sklearn.datasets import fetch_openml
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CONFIGURATION 
# ─────────────────────────────────────────────────────────────────────────────

BASE_RESULTS = Path("results")
CSV_BACKDOOR = Path("data/UNSW_NB15_traintest_backdoor.csv")

# Shared parameters across all datasets
BENCHMARK_BASE = dict(
    split_seed   = 999,
    optuna_seeds = (0, 1, 2),
    refit_seeds  = tuple(range(20)),
    device       = "cuda",
    recall_fracs = (0.01, 0.05, 0.10),
)

MODE_COLORS = {
    "vae":               "#4C72B0",
    "hybrid_gauss":      "#DD8452",
    "hybrid_t":          "#55A868",
    "hybrid_skew_normal":"#937860",
    "hybrid_skew_t":     "#B07AA1",
}
MODE_LABELS = {
    "vae":               "VAE (reconstruction)",
    "hybrid_gauss":      "Hybrid Gaussian",
    "hybrid_t":          "Hybrid Student-t",
    "hybrid_skew_normal":"Hybrid Skew-Normal",
    "hybrid_skew_t":     "Hybrid Skew-t",
}

# External baselines — colours distinct from VAE modes
BASELINE_COLORS = {
    "iforest":  "#8172B2",
    "lof":      "#C44E52",
    "ae":       "#64B5CD",
    "copod":    "#CCB974",
    "ecod":     "#8C8C8C",
    "deepsvdd": "#DA8BC3",
    "icl":      "#3B7A57",
    "dif":      "#E3A857",
    "neutral":  "#5F4B8B",
}
BASELINE_LABELS = {
    "iforest":  "Isolation Forest",
    "lof":      "LOF",
    "ae":       "AE simples",
    "copod":    "COPOD",
    "ecod":     "ECOD",
    "deepsvdd": "DeepSVDD",
    "icl":      "ICL",
    "dif":      "DIF",
    "neutral":  "NeuTraL",
}

_mnist_cache    = {}
_fashion_cache  = {}
_adbench_cache  = {}  # shared cache for OpenML ADBench datasets


# ─────────────────────────────────────────────────────────────────────────────
# BILINGUAL LABELS
# ─────────────────────────────────────────────────────────────────────────────
PLOT_LABELS = {
    "pt": {
        "roc_pr_title":    "{ds} — Curvas ROC e PR (holdout, seed=0)",
        "roc_title":       "ROC", "pr_title": "PR",
        "fpr": "Taxa de Falso Positivo", "tpr": "Taxa de Verdadeiro Positivo",
        "recall": "Sensibilidade", "precision": "Precisão",
        "elbo_title":  "{ds} — Treinamento VAE (ELBO)",
        "elbo_loss":   "Perda Total (−ELBO)", "elbo_recon": "Reconstrução",
        "elbo_kl":     "Divergência KL",      "elbo_epoch": "Época",
        "cop_diag_title":  "{ds} — Diagnósticos da Cópula",
        "qq_title":    "QQ-Plot cz (inliers)\nR²={r2:.3f}",
        "qq_xlabel":   "Quantis Normal", "qq_ylabel": "cz",
        "heatmap_title":  "Matriz R ({k}×{k} dims)",
        "heatmap_xlabel": "Dimensão", "heatmap_ylabel": "Dimensão",
        "eig_title":   "Autovalores de R\nmin={mn:.4f}  cond={cond:.1f}",
        "eig_xlabel":  "Índice", "eig_ylabel": "Autovalor",
        "scatter_title":   "{ds} — Dispersão r_z vs c_z por classe",
        "scatter_xlabel":  "r_z  (reconstrução)",  "scatter_ylabel": "c_z  (cópula)",
        "scatter_normal":  "Normal", "scatter_anomaly": "Anomalia",
        "hist_rz_title":   "Distribuição r_z", "hist_cz_title": "c_z",
        "hist_dens":       "dens.",
        "bar_title":  "{ds} — Comparação de Métodos (média ± std, 20 seeds)",
        "bar_auc":    "AUC-ROC", "bar_ap": "Precisão Média (AP)",
        "bar_rec1":   "Sensibilidade@1%",
    },
    "en": {
        "roc_pr_title":    "{ds} — ROC and PR Curves (holdout, seed=0)",
        "roc_title":       "ROC", "pr_title": "PR",
        "fpr": "False Positive Rate", "tpr": "True Positive Rate",
        "recall": "Recall", "precision": "Precision",
        "elbo_title":  "{ds} — VAE Training (ELBO)",
        "elbo_loss":   "Total Loss (−ELBO)", "elbo_recon": "Reconstruction",
        "elbo_kl":     "KL Divergence",      "elbo_epoch": "Epoch",
        "cop_diag_title":  "{ds} — Copula Diagnostics",
        "qq_title":    "QQ-Plot cz (inliers)\nR²={r2:.3f}",
        "qq_xlabel":   "Normal Quantiles", "qq_ylabel": "cz",
        "heatmap_title":  "Correlation Matrix R ({k}×{k} dims)",
        "heatmap_xlabel": "Dimension", "heatmap_ylabel": "Dimension",
        "eig_title":   "Eigenvalues of R\nmin={mn:.4f}  cond={cond:.1f}",
        "eig_xlabel":  "Index", "eig_ylabel": "Eigenvalue",
        "scatter_title":   "{ds} — Scatter r_z vs c_z by Class",
        "scatter_xlabel":  "r_z  (reconstruction)", "scatter_ylabel": "c_z  (copula)",
        "scatter_normal":  "Normal", "scatter_anomaly": "Anomaly",
        "hist_rz_title":   "Distribution of r_z", "hist_cz_title": "c_z",
        "hist_dens":       "dens.",
        "bar_title":  "{ds} — Method Comparison (mean ± std, 20 seeds)",
        "bar_auc":    "AUC-ROC", "bar_ap": "Average Precision (AP)",
        "bar_rec1":   "Recall@1%",
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _split_and_impute(X, y, test_size=0.30, seed=42):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=float(test_size),
        random_state=int(seed), stratify=y
    )
    medians = np.nanmedian(X_train, axis=0)
    for i in range(X_train.shape[1]):
        mtr = np.isnan(X_train[:, i]); mte = np.isnan(X_test[:, i])
        if mtr.any(): X_train[mtr, i] = medians[i]
        if mte.any(): X_test[mte,  i] = medians[i]
    X_inliers = X_train[y_train == 0]
    assert float(np.mean(y_test)) > 0,    "No anomalies in test set."
    assert float(np.mean(y_test)) < 0.50, "Outlier rate > 50% — check label encoding."
    return X_inliers, X_test, y_test


# ─────────────────────────────────────────────────────────────────────────────
# LOADERS
# ─────────────────────────────────────────────────────────────────────────────

def load_backdoor(csv_path=CSV_BACKDOOR, test_size=0.30, seed=42):
    print("[loader] UNSW-NB15 Backdoor...")
    df   = pd.read_csv(csv_path)
    y    = (df["class"].astype(int) != 0).astype(int).values
    X_df = (df.drop(columns=["class"])
              .select_dtypes(include=[np.number])
              .replace([np.inf, -np.inf], np.nan))
    X_inliers, X_test, y_test = _split_and_impute(
        X_df.values.astype(np.float32), y, test_size, seed
    )
    print(f"[loader] inliers={X_inliers.shape} | test={X_test.shape} | "
          f"outlier_rate={float(np.mean(y_test)):.4f} | n_features={X_test.shape[1]}")
    return X_inliers, X_test, y_test


def _load_openml_anomaly(name, version, cache, outlier_class,
                          outlier_rate=0.05, n_inliers_max=10_000,
                          seed=42, test_size=0.30):
    if "raw" not in cache:
        print(f"[loader] Downloading {name} from OpenML (cached after first run)...")
        ds = fetch_openml(name, version=version, as_frame=False,
                          parser="auto", cache=True)
        cache["raw"] = (ds.data.astype(np.float32), ds.target.astype(int))
        print(f"[loader] {name} full shape: {cache['raw'][0].shape}")

    X_raw, y_raw = cache["raw"]
    y_bin        = (y_raw == int(outlier_class)).astype(int)
    inlier_idx   = np.where(y_bin == 0)[0]
    outlier_idx  = np.where(y_bin == 1)[0]

    rng = np.random.default_rng(int(seed))
    if len(inlier_idx) > n_inliers_max:
        inlier_idx = rng.choice(inlier_idx, size=n_inliers_max, replace=False)
    n_out = int(np.round(outlier_rate * len(inlier_idx) / (1 - outlier_rate)))
    n_out = min(n_out, len(outlier_idx))
    outlier_idx = rng.choice(outlier_idx, size=n_out, replace=False)

    idx = np.concatenate([inlier_idx, outlier_idx])
    rng.shuffle(idx)
    X_inliers, X_test, y_test = _split_and_impute(
        X_raw[idx] / 255.0, y_bin[idx], test_size, seed
    )
    print(f"[loader] {name}: inliers={X_inliers.shape} | test={X_test.shape} | "
          f"outlier_rate={float(np.mean(y_test)):.4f}")
    return X_inliers, X_test, y_test


def load_mnist(outlier_digit=0, seed=42, test_size=0.30):
    print("[loader] MNIST (ADBench digit=0)...")
    return _load_openml_anomaly("mnist_784", 1, _mnist_cache,
                                 outlier_class=outlier_digit,
                                 seed=seed, test_size=test_size)


def load_fashion_mnist(outlier_class=0, seed=42, test_size=0.30):
    print("[loader] Fashion-MNIST (ADBench class=0 = T-shirt)...")
    return _load_openml_anomaly("Fashion-MNIST", 1, _fashion_cache,
                                 outlier_class=outlier_class,
                                 seed=seed, test_size=test_size)


def load_kddcup99(subset="SA", seed=42, test_size=0.30, subsample_frac=0.10):
    from sklearn.datasets import fetch_kddcup99
    from sklearn.preprocessing import LabelEncoder
    print(f"[loader] KDDCup99 subset='{subset}'...")
    kdd    = fetch_kddcup99(subset=subset, shuffle=True, random_state=seed,
                             as_frame=True, percent10=(subset is None))
    df     = kdd.frame.copy()
    target = np.array([t.decode() if hasattr(t, "decode") else str(t)
                       for t in np.asarray(kdd.target).flatten()])
    y      = (target != "normal.").astype(int)
    for col in df.select_dtypes(include=["object", "category"]).columns:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))
    df = df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X  = df.values.astype(np.float32)
    if subsample_frac and subsample_frac < 1.0 and len(X) > 50_000:
        rng = np.random.default_rng(int(seed))
        idx = rng.choice(len(X), size=int(len(X) * subsample_frac), replace=False)
        X, y = X[idx], y[idx]
    X_inliers, X_test, y_test = _split_and_impute(X, y, test_size, seed)
    print(f"[loader] KDDCup99: inliers={X_inliers.shape} | test={X_test.shape} | "
          f"outlier_rate={float(np.mean(y_test)):.4f}")
    return X_inliers, X_test, y_test


# ─────────────────────────────────────────────────────────────────────────────
# LOADERS ADBENCH TABULARES
# ─────────────────────────────────────────────────────────────────────────────

def _subsample_anomalies(X, y, target_rate, seed):
    """Keep every inlier and a random subset of anomalies (fixed seed) so that the
    anomaly rate equals target_rate. Used for Arrhythmia, as in the submitted version."""
    y = np.asarray(y)
    idx_in = np.flatnonzero(y == 0)
    idx_an = np.flatnonzero(y == 1)
    n_keep = int(round(target_rate * len(idx_in) / (1.0 - target_rate)))
    if n_keep >= len(idx_an):
        return X, y
    rng = np.random.default_rng(seed)
    keep = np.sort(np.concatenate([idx_in, rng.choice(idx_an, size=n_keep, replace=False)]))
    return X[keep], y[keep]


def _load_adbench_openml(name, openml_id, normal_label,
                          cache_key, test_size=0.30, seed=42,
                          drop_cols=None, anomaly_rate=None, subsample_seed=42):
    """
    Generic loader for ADBench datasets via OpenML.

    normal_label is the preferred target value for the normal (inlier) class.
    If the resulting outlier_rate falls outside [1%, 49%], automatic detection
    is used: least frequent class = anomaly (ADBench convention).
    """
    if cache_key not in _adbench_cache:
        print(f"[loader] Baixando {name} (OpenML id={openml_id})...")
        ds = fetch_openml(data_id=openml_id, as_frame=True,
                          parser="auto", cache=True)
        _adbench_cache[cache_key] = ds
        print(f"[loader] {name} shape: {ds.data.shape}")

    ds   = _adbench_cache[cache_key]
    df   = ds.frame.copy()
    tcol = ds.target.name if hasattr(ds.target, "name") else df.columns[-1]

    y_raw = df[tcol].astype(str).str.strip()
    counts = y_raw.value_counts()
    print(f"[loader] {name} classes: {dict(counts.sort_index())}")

     # Try the provided normal_label first.
    try:
        y_int = y_raw.astype(int)
        y_bin = (y_int != int(normal_label)).astype(int).values
    except ValueError:
        y_bin = (y_raw != str(normal_label)).astype(int).values

    rate = float(np.mean(y_bin))

    # Fall back to automatic detection if outlier_rate is out of range.
    if rate < 0.005 or rate > 0.49:
        print(f"[loader] {name}: normal_label={normal_label} → outlier_rate={rate:.4f} invalid. "
              f"Falling back to automatic detection (least frequent class = anomaly).")
        anomaly_class = counts.index[-1] 
        y_bin = (y_raw == anomaly_class).astype(int).values
        rate  = float(np.mean(y_bin))

        if rate > 0.49:
            anomaly_class = counts.index[-2]
            y_bin = (y_raw == anomaly_class).astype(int).values
            rate  = float(np.mean(y_bin))

        if rate > 0.49 or rate < 0.005:
            top3  = set(counts.nlargest(3).index)
            y_bin = (~y_raw.isin(top3)).astype(int).values
            rate  = float(np.mean(y_bin))

        print(f"[loader] {name}: anomaly_class='{anomaly_class}' | outlier_rate={rate:.4f}")

    X_df = df.drop(columns=[tcol])
    if drop_cols:
        X_df = X_df.drop(columns=list(drop_cols))
        print(f"[loader] {name}: dropped {len(drop_cols)} columns (label leakage)")
    X_df = X_df.apply(pd.to_numeric, errors="coerce")
    X_df = X_df.replace([np.inf, -np.inf], np.nan)
    X    = X_df.values.astype(np.float32)

    if anomaly_rate is not None:
        X, y_bin = _subsample_anomalies(X, y_bin, anomaly_rate, subsample_seed)
        rate = float(np.mean(y_bin))
        print(f"[loader] {name}: anomalies subsampled (seed={subsample_seed}) "
              f"-> n={len(y_bin)}, outlier_rate={rate:.4f}")
    print(f"[loader] {name}: shape={X.shape} | outlier_rate={rate:.4f}")
    X_inliers, X_test, y_test = _split_and_impute(X, y_bin, test_size, seed)
    print(f"[loader] {name}: inliers={X_inliers.shape} | test={X_test.shape} | "
          f"outlier_rate_test={float(np.mean(y_test)):.4f}")
    return X_inliers, X_test, y_test


def load_thyroid(seed=42, test_size=0.30):
    """Annthyroid (thyroid-ann), OpenML data_id = 40497: 3,772 x 21, class 3 = normal,
    classes 1-2 = anomalies (~7.5 %), as in the manuscript's dataset table.

    The public repository previously pointed to data_id = 40, which is the Sonar
    dataset (208 x 60, Mine/Rock); the shape check below guards against that."""
    ds = _adbench_cache.get("thyroid")
    if ds is None:
        ds = fetch_openml(data_id=40497, as_frame=True, parser="auto", cache=True)
        _adbench_cache["thyroid"] = ds
    n_feat = ds.frame.shape[1] - 1
    assert ds.frame.shape[0] == 3772 and n_feat == 21, \
        f"OpenML 40497 is not thyroid-ann as expected: shape={ds.frame.shape}"
    return _load_adbench_openml("Annthyroid", 40497, normal_label=3,
                                 cache_key="thyroid",
                                 test_size=test_size, seed=seed)


ARRHYTHMIA_ANOMALY_RATE = 0.146   # as in the submitted manuscript (n = 287); None = full binarization


def load_arrhythmia(seed=42, test_size=0.30):
    """Arrhythmia (OpenML 5): class 1 (normal, 245) = inlier, classes 2-16 = anomaly
    (207, 45.8 %). The anomalies are randomly subsampled (fixed seed) to 14.6 %
    (245 + 42 = 287 instances), as described in the submitted manuscript."""
    return _load_adbench_openml("Arrhythmia", 5, normal_label=1,
                                 cache_key="arrhythmia",
                                 test_size=test_size, seed=seed,
                                 anomaly_rate=ARRHYTHMIA_ANOMALY_RATE,
                                 subsample_seed=42)


def load_satellite(seed=42, test_size=0.30):
    cache_key = "satellite"
    if cache_key not in _adbench_cache:
        print("[loader] Downloading Satellite (OpenML id=40900)...")
        ds = fetch_openml(data_id=40900, as_frame=True, parser="auto", cache=True)
        _adbench_cache[cache_key] = ds
        print(f"[loader] Satellite shape: {ds.data.shape}")

    ds   = _adbench_cache[cache_key]
    df   = ds.frame.copy()
    tcol = ds.target.name if hasattr(ds.target, "name") else df.columns[-1]
    y_raw = df[tcol].astype(str).str.strip()

    counts = y_raw.value_counts()
    print(f"[loader] Satellite classes: {dict(counts.sort_index())}")

    # ADBench convention: rarest class = anomaly.
    anomaly_class = counts.index[-1]   # menos frequente
    y_bin = (y_raw == anomaly_class).astype(int).values
    rate = float(y_bin.mean())

    if rate > 0.49:
        # Try the second least frequent class.
        anomaly_class = counts.index[-2]
        y_bin = (y_raw == anomaly_class).astype(int).values
        rate = float(y_bin.mean())

    if rate > 0.49 or rate < 0.005:
        # Fallback: top-3 most frequent classes = normal (ADBench convention).
        top3 = set(counts.nlargest(3).index)
        y_bin = (~y_raw.isin(top3)).astype(int).values
        rate = float(y_bin.mean())

    print(f"[loader] Satellite: anomaly_class='{anomaly_class}' | outlier_rate={rate:.4f}")

    X_df = df.drop(columns=[tcol]).apply(pd.to_numeric, errors="coerce")
    X_df = X_df.replace([np.inf, -np.inf], np.nan)
    X    = X_df.values.astype(np.float32)

    X_inliers, X_test, y_test = _split_and_impute(X, y_bin, test_size, seed)
    print(f"[loader] Satellite: inliers={X_inliers.shape} | test={X_test.shape} | "
          f"outlier_rate_test={float(np.mean(y_test)):.4f}")
    return X_inliers, X_test, y_test


def load_cardiotocography(seed=42, test_size=0.30):
    """Cardiotocography from ADBench (healthcare, d = 21, ~22 % anomalies, n = 2,114).
    ADBench definition: pathologic/suspect fetal state (NSP) vs normal."""
    return load_adbench_npz("cardiotocography", seed=seed, test_size=test_size)


def load_cardiotocography_openml(seed=42, test_size=0.30):
    """Old version (OpenML 1466, class C vs rest), kept only to document the
    label leakage found during the revision. Not used in the article."""
    # OpenML 1466 keeps the 10 one-hot indicators of the target (A..SUSP)
    # as V26..V35: they encode the label exactly and must be removed.
    leak = [f"V{i}" for i in range(26, 36)]
    ds = _adbench_cache.get("cardio")
    if ds is None:
        ds = fetch_openml(data_id=1466, as_frame=True, parser="auto", cache=True)
        _adbench_cache["cardio"] = ds
    oh = ds.frame[leak].astype(float)
    assert set(np.unique(oh.values)) <= {0.0, 1.0} and (oh.sum(axis=1) == 1).all(), \
        "V26..V35 are not the one-hot class indicators; check the column order"
    return _load_adbench_openml("cardiotocography", 1466, normal_label=1,
                                 cache_key="cardio",
                                 test_size=test_size, seed=seed,
                                 drop_cols=leak)


# ─────────────────────────────────────────────────────────────────────────────
# ADBENCH .npz LOADERS (exact benchmark files, pinned commit + SHA-256)
# ─────────────────────────────────────────────────────────────────────────────
#
# Files come from the ADBench repository (Han et al., 2022), pinned to one
# commit, and are checked against their SHA-256 before use, so every run
# reads byte-identical data. Each file holds X (features) and y (1 = anomaly).

ADBENCH_COMMIT = "3dac8221081e190f157d78e93bfa8867f90d0965"
ADBENCH_URL    = ("https://github.com/Minqi824/ADBench/raw/{commit}"
                  "/adbench/datasets/Classical/{file}")
ADBENCH_DIR    = Path("data/adbench")

# name: (file, sha256, domain)
ADBENCH_FILES = {
    "musk":        ("25_musk.npz",
                    "2ed3f4392197b76a1e59116ff880c7720a4b026cf4842073a53b56fdea265017",
                    "chemistry"),
    "census":      ("9_census.npz",
                    "6739999359a3b8c285ea902943732c3d6a331d776e6333a7d991198bd2686b56",
                    "socioeconomic"),
    "fraud":       ("13_fraud.npz",
                    "353b9a156b3f20e0739fafacdff76ef5cad1eeb7323be0ae71d384bf0e2594a6",
                    "finance"),
    "speech":      ("36_speech.npz",
                    "aa647e9e3af9b021fc991bdf091e02ec8724fa8e9d3e8edf5394a8e6fe840190",
                    "audio"),
    "cardiotocography": ("7_Cardiotocography.npz",
                         "5ae84910430f05923e11b6f537243263977c9136949dabd891e3570aeec51e29",
                         "healthcare"),
    "internetads": ("17_InternetAds.npz",
                    "bdd8ad5cf5bf2cb96cba53dde30d522d0f6a279083a8e2bc7efbac5981b04385",
                    "web"),
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_adbench_file(name: str) -> Path:
    """Return the local path of an ADBench file, downloading it if needed."""
    fname, sha, _ = ADBENCH_FILES[name]
    path = ADBENCH_DIR / fname
    if not path.exists():
        _ensure_dir(ADBENCH_DIR)
        url = ADBENCH_URL.format(commit=ADBENCH_COMMIT, file=fname)
        print(f"[loader] Downloading {fname} from ADBench ({url})...")
        urllib.request.urlretrieve(url, path)
    got = _sha256(path)
    if sha is None:
        print(f"[loader] WARNING: no pinned SHA-256 for {fname}. Computed: {got}\n"
              f"[loader]          Pin it in ADBENCH_FILES['{name}'] for reproducibility.")
        return path
    if got != sha:
        raise RuntimeError(
            f"[loader] SHA-256 mismatch for {path}: expected {sha}, got {got}. "
            f"Delete the file and download it again.")
    return path


def load_adbench_npz(name, seed=42, test_size=0.30, n_max=None,
                     subsample_seed=0):
    """
    Load an ADBench .npz dataset and split it like the other loaders.

    Parameters
    ----------
    name : str
        Key of ADBENCH_FILES.
    seed : int
        Seed of the stratified train/test split (same role as in the other
        loaders).
    n_max : int or None
        If the dataset has more rows, a stratified subsample of n_max rows
        is drawn first (anomaly rate preserved). The subsample uses its own
        fixed seed, so the same rows are used whatever the split seed.
    """
    path = _fetch_adbench_file(name)
    with np.load(path, allow_pickle=False) as d:
        X = d["X"].astype(np.float32)
        y = d["y"].astype(int)
    n_full = len(y)
    if n_max is not None and n_full > n_max:
        X, _, y, _ = train_test_split(X, y, train_size=int(n_max),
                                      random_state=int(subsample_seed), stratify=y)
    X = np.where(np.isfinite(X), X, np.nan)
    X_inliers, X_test, y_test = _split_and_impute(X, y, test_size, seed)
    print(f"[loader] {name} (ADBench, {ADBENCH_FILES[name][2]}): "
          f"rows={len(y)}/{n_full} | d={X.shape[1]} | inliers={X_inliers.shape[0]} | "
          f"test={X_test.shape[0]} | anomalies test={int(y_test.sum())} "
          f"({float(np.mean(y_test)):.4f})")
    return X_inliers, X_test, y_test


def load_musk(seed=42, test_size=0.30):
    """Musk (chemistry, d = 166, 3.2 % anomalies, n = 3,062)."""
    return load_adbench_npz("musk", seed=seed, test_size=test_size)


def load_census(seed=42, test_size=0.30):
    """Census (socioeconomic, d = 500, 6.2 % anomalies); stratified 30,000-row subsample."""
    return load_adbench_npz("census", seed=seed, test_size=test_size, n_max=30_000)


def load_fraud(seed=42, test_size=0.30):
    """Credit-card fraud (finance, d = 29, 0.17 % anomalies); stratified 60,000-row subsample."""
    return load_adbench_npz("fraud", seed=seed, test_size=test_size, n_max=60_000)


def load_speech(seed=42, test_size=0.30):
    """Speech (audio, d = 400, 1.65 % anomalies, n = 3,686). Few anomalies: ~9 in the holdout."""
    return load_adbench_npz("speech", seed=seed, test_size=test_size)


def load_internetads(seed=42, test_size=0.30):
    """InternetAds (web, d = 1,555, 18.7 % anomalies, n = 1,966)."""
    return load_adbench_npz("internetads", seed=seed, test_size=test_size)


# ─────────────────────────────────────────────────────────────────────────────
# EXTERNAL BASELINES
# ─────────────────────────────────────────────────────────────────────────────

class _IForestBaseline:
    def __init__(self, seed=0):
        self.seed = seed
        self._models = []

    def fit_predict_seeds(self, X_train, X_test, seeds):
        scores_per_seed = []
        for s in seeds:
            m = IsolationForest(n_estimators=200, contamination="auto",
                                random_state=int(s), n_jobs=-1)
            m.fit(X_train)
            # decision_function: more negative = more anomalous → negate
            scores_per_seed.append(-m.decision_function(X_test).astype(np.float32))
        return scores_per_seed


class _LOFBaseline:
    def fit_predict_seeds(self, X_train, X_test, seeds):
        scores_per_seed = []
        for s in seeds:
            # LOF has no meaningful random_state when novelty=True
            n_neighbors = 20
            m = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True,
                                   n_jobs=-1)
            m.fit(X_train)
            scores_per_seed.append(-m.decision_function(X_test).astype(np.float32))
        return scores_per_seed


class _AEBaseline:
    """
    Plain MLP autoencoder baseline with Optuna hyperparameter search.

    Uses the same tuning protocol as the VAE-copula detector for a fair
    comparison. Anomaly score is per-sample reconstruction MSE.
    StandardScaler is fitted on training data only (no leakage).

    Optuna search space:
        width      ∈ {64, 128, 256}
        bottleneck ∈ {8, 16, 32}
        lr         ∈ [1e-4, 1e-2] (log)
        epochs     ∈ [20, 60]
        batch_size ∈ {128, 256}
    """
    def __init__(self, device="cuda", n_trials=15):
        self.device   = device
        self.n_trials = n_trials

    def _build_ae(self, n_in, width, bottleneck, dev):
        import torch.nn as nn
        enc = [nn.Linear(n_in, width), nn.ReLU(),
               nn.Linear(width, width // 2), nn.ReLU(),
               nn.Linear(width // 2, bottleneck)]
        dec = [nn.Linear(bottleneck, width // 2), nn.ReLU(),
               nn.Linear(width // 2, width), nn.ReLU(),
               nn.Linear(width, n_in)]
        return nn.Sequential(*enc, *dec).to(dev)

    def _train_score(self, Xtr, Xte, width, bottleneck, lr, epochs, batch_size, seed, dev):
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
        torch.manual_seed(int(seed))
        ae  = self._build_ae(Xtr.shape[1], width, bottleneck, dev)
        opt = torch.optim.Adam(ae.parameters(), lr=lr)
        loader = DataLoader(TensorDataset(torch.from_numpy(Xtr)),
                            batch_size=batch_size, shuffle=True)
        ae.train()
        for _ in range(epochs):
            for (xb,) in loader:
                xb = xb.to(dev)
                loss = ((ae(xb) - xb) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        ae.eval()
        with torch.no_grad():
            xt = torch.from_numpy(Xte).to(dev)
            recon = ae(xt).cpu().numpy()
        return ((Xte - recon) ** 2).mean(axis=1).astype(np.float32)

    def fit_predict_seeds(self, X_train, X_test, seeds):
        import torch
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import StratifiedKFold
        import warnings

        dev = self.device if torch.cuda.is_available() else "cpu"

        scaler = StandardScaler() # fitted on training data only
        Xtr = scaler.fit_transform(X_train).astype(np.float32)
        Xte = scaler.transform(X_test).astype(np.float32)
        n_in = Xtr.shape[1]

        # Proxy validation: hold out 20% of inliers to minimise reconstruction MSE.
        rng  = np.random.default_rng(42)
        idx  = rng.permutation(len(Xtr))
        n_val = max(1, int(0.20 * len(Xtr)))
        Xtr_opt, Xval_opt = Xtr[idx[n_val:]], Xtr[idx[:n_val]]

        def objective(trial):
            width      = trial.suggest_categorical("width",      [64, 128, 256])
            bottleneck = trial.suggest_categorical("bottleneck", [8, 16, 32])
            lr         = trial.suggest_float("lr",    1e-4, 1e-2, log=True)
            epochs     = trial.suggest_int("epochs",  20, 60)
            batch_size = trial.suggest_categorical("batch_size", [128, 256])

            sc = self._train_score(Xtr_opt, Xval_opt, width, bottleneck,
                                   lr, epochs, batch_size, seed=0, dev=dev)
            return -float(np.mean(sc))  # maximise = minimise inlier reconstruction MSE

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            study = optuna.create_study(direction="maximize",
                                        sampler=optuna.samplers.TPESampler(seed=42))
            study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)

        bp = study.best_params
        print(f"  [AE-Optuna] best: width={bp['width']} bot={bp['bottleneck']} "
              f"lr={bp['lr']:.4g} epochs={bp['epochs']} batch={bp['batch_size']}")

        # Refit com melhores params e 20 seeds
        scores_per_seed = []
        for s in seeds:
            sc = self._train_score(Xtr, Xte,
                                   bp["width"], bp["bottleneck"],
                                   bp["lr"], bp["epochs"], bp["batch_size"],
                                   seed=s, dev=dev)
            scores_per_seed.append(sc)

        return scores_per_seed


class _LibraryBaseline:
    """
    Wrapper for PyOD / DeepOD detectors trained on inliers only.

    A StandardScaler is fitted on the training inliers and applied to both
    sets (no leakage). Every detector follows the convention that a higher
    decision_function value means more anomalous. Hyperparameters are the
    library defaults (the protocol used by ADBench), so the baselines are
    not tuned on labelled validation data.

    Parameters
    ----------
    factory : callable (seed, n_features, device) -> detector
    seeded : bool
        False for deterministic detectors (COPOD, ECOD): fitted once, and
        the same scores are reused for every seed.
    """

    def __init__(self, factory, seeded=True):
        self.factory = factory
        self.seeded  = bool(seeded)
        self.fit_times_ = []

    def fit_predict_seeds(self, X_train, X_test, seeds):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        sc  = StandardScaler().fit(X_train)
        Xtr = sc.transform(X_train).astype(np.float32)
        Xte = sc.transform(X_test).astype(np.float32)
        scores_per_seed, self.fit_times_ = [], []
        for i, s in enumerate(seeds):
            if not self.seeded and i > 0:
                scores_per_seed.append(scores_per_seed[0])
                continue
            np.random.seed(int(s)); torch.manual_seed(int(s))
            t0 = time.perf_counter()
            m  = self.factory(int(s), Xtr.shape[1], dev)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(Xtr)
                scores = np.asarray(m.decision_function(Xte), dtype=np.float32)
            self.fit_times_.append(time.perf_counter() - t0)
            scores_per_seed.append(scores)
        return scores_per_seed


def _pyod_deepod_baselines():
    """
    PyOD and DeepOD baselines available in this environment.

    PyOD (pip install pyod):
        COPOD (Li et al., 2020), ECOD (Li et al., 2022) — copula /
        empirical-CDF detectors, deterministic.
    DeepOD (pip install deepod==0.4.1 --no-deps; its metadata pins
    torch<1.13.1, but the tabular models run on torch 2.x):
        DeepSVDD (Ruff et al., 2018), ICL (Shenkar & Wolf, 2022),
        DIF (Xu et al., 2023), NeuTraL (Qiu et al., 2021).
    A missing library only removes its detectors, with a warning.
    """
    out = {}
    try:
        from pyod.models.copod import COPOD
        from pyod.models.ecod import ECOD
        out["copod"] = _LibraryBaseline(lambda s, d, dev: COPOD(), seeded=False)
        out["ecod"]  = _LibraryBaseline(lambda s, d, dev: ECOD(),  seeded=False)
    except ImportError:
        warnings.warn("[baselines] PyOD not installed — COPOD/ECOD skipped "
                      "(pip install pyod).")
    try:
        from deepod.models.tabular import (DeepSVDD, ICL, DeepIsolationForest,
                                           NeuTraL)
        dk = lambda s, dev: dict(device=dev, random_state=s, verbose=0)
        out["deepsvdd"] = _LibraryBaseline(lambda s, d, dev: DeepSVDD(**dk(s, dev)))
        out["icl"]      = _LibraryBaseline(lambda s, d, dev: ICL(**dk(s, dev)))
        out["dif"]      = _LibraryBaseline(lambda s, d, dev: DeepIsolationForest(**dk(s, dev)))
        out["neutral"]  = _LibraryBaseline(lambda s, d, dev: NeuTraL(**dk(s, dev)))
    except ImportError:
        warnings.warn("[baselines] DeepOD not installed — DeepSVDD/ICL/DIF/NeuTraL "
                      "skipped (pip install deepod==0.4.1 --no-deps).")
    return out


# Baselines run by default. ICL and NeuTraL (DeepOD) stay available through
# include= / --baselines but are left out by default: they are the slowest
# detectors and add little to the comparison asked for by the reviewers.
DEFAULT_BASELINES = ("iforest", "lof", "ae", "copod", "ecod", "deepsvdd", "dif")


def run_baselines(X_train_inliers, X_test, y_test, seeds, device="cuda",
                  include=None):
    """
    Run the external baselines with the same seeds used for the VAE refit.

    Parameters
    ----------
    include : iterable of str or None
        Baseline keys to run (see BASELINE_LABELS). None = DEFAULT_BASELINES.

    Returns
    -------
    dict
        {baseline_name: {auc_mean, auc_std, ap_mean, ap_std, ...,
                         scores_list, fit_time_mean}}
    """
    baselines = {
        "iforest": _IForestBaseline(),
        "lof":     _LOFBaseline(),
        "ae":      _AEBaseline(device=device),
    }
    baselines.update(_pyod_deepod_baselines())
    if include is None:
        include = DEFAULT_BASELINES
    if include is not None:
        baselines = {k: v for k, v in baselines.items() if k in set(include)}
    results = {}
    for bname, bl in baselines.items():
        print(f"  [baseline] {BASELINE_LABELS[bname]}...", end=" ")
        try:
            t_bl = time.perf_counter()
            scores_list = bl.fit_predict_seeds(X_train_inliers, X_test, seeds)
            t_bl = time.perf_counter() - t_bl
            auc_list, ap_list = [], []
            rec1_list, rec5_list, rec10_list = [], [], []
            for sc in scores_list:
                if len(np.unique(y_test)) < 2:
                    continue
                auc_list.append(float(roc_auc_score(y_test, sc)))
                ap_list.append(float(average_precision_score(y_test, sc)))
                rec1_list.append(recall_at_top_frac(y_test, sc, 0.01))
                rec5_list.append(recall_at_top_frac(y_test, sc, 0.05))
                rec10_list.append(recall_at_top_frac(y_test, sc, 0.10))

            def ms(lst):
                a = np.array([x for x in lst if np.isfinite(x)])
                if a.size == 0: return np.nan, np.nan
                return float(np.mean(a)), float(np.std(a, ddof=1)) if a.size > 1 else 0.0

            auc_m, auc_s   = ms(auc_list)
            ap_m,  ap_s    = ms(ap_list)
            r1_m,  r1_s    = ms(rec1_list)
            r5_m,  r5_s    = ms(rec5_list)
            r10_m, r10_s   = ms(rec10_list)

            fit_times = getattr(bl, "fit_times_", None)
            results[bname] = dict(
                auc_mean=auc_m,  auc_std=auc_s,
                ap_mean=ap_m,    ap_std=ap_s,
                rec1_mean=r1_m,  rec1_std=r1_s,
                rec5_mean=r5_m,  rec5_std=r5_s,
                rec10_mean=r10_m,rec10_std=r10_s,
                ap_list=ap_list, auc_list=auc_list, rec1_list=rec1_list,
                rec5_list=rec5_list, rec10_list=rec10_list,
                scores_list=scores_list,
                fit_time_mean=(float(np.mean(fit_times)) if fit_times
                               else t_bl / max(len(seeds), 1)),
            )
            print(f"AUC={auc_m:.4f}  AP={ap_m:.4f}  Rec@1%={r1_m:.4f}")
        except Exception as e:
            warnings.warn(f"[baseline:{bname}] {e}")
            results[bname] = {}
    return results


# ─────────────────────────────────────────────────────────────────────────────
#  TWO STAGE OPTIMISATION 
# ─────────────────────────────────────────────────────────────────────────────

def _make_trial_callback(mode_label):
    _KEY_PARAMS = {
        'vae':               ['latent_dim', 'width', 'epoch_num', 'lr', 'dropout'],
        'hybrid_gauss':      ['score_alpha', 'score_gate_q', 'score_gate_steep',
                              'n_pca_components', 'cop_eps_corr'],
        'hybrid_t':          ['score_alpha', 'score_gate_q', 'score_gate_steep',
                              't_df', 'n_pca_components', 'cop_eps_corr'],
        'hybrid_skew_normal':['score_alpha', 'score_gate_q', 'score_gate_steep',
                              'n_pca_components', 'cop_eps_corr'],
        'hybrid_skew_t':     ['score_alpha', 'score_gate_q', 'score_gate_steep',
                              't_df', 'n_pca_components', 'cop_eps_corr'],
    }
    keys = _KEY_PARAMS.get(str(mode_label).lower(), [])
    def callback(study, trial):
        import optuna
        if trial.state != optuna.trial.TrialState.COMPLETE:
            return
        n_ok = sum(1 for t in study.trials
                   if t.state == optuna.trial.TrialState.COMPLETE)
        parts = []
        for k in keys:
            if k not in trial.params: continue
            v = trial.params[k]
            parts.append(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}')
        best_marker = ' <<< BEST' if abs(trial.value - study.best_value) < 1e-9 else ''
        print(f'  Trial {trial.number:>3} | score={trial.value:+.4f}{best_marker}')
        print(f'    ' + '  '.join(parts))
    return callback


def make_objective_vae(X_all, y_all, cv, device, seed_list, n_features,
                       metric="ap"):
    """Stage 1 Optuna objective: tune VAE hyperparameters without copula."""
    def objective(trial):
        latent_dim   = trial.suggest_categorical("latent_dim",  [4, 8, 16])
        width        = trial.suggest_categorical("width",       [64, 128, 256])
        scaler_type  = "standard"  # MinMaxScaler removed from search space
        lr           = trial.suggest_float("lr",           3e-4, 3e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-4, log=True)
        epoch_num    = trial.suggest_int("epoch_num",  15, 50)
        batch_size   = trial.suggest_categorical("batch_size", [128, 256, 512])
        dropout      = trial.suggest_float("dropout",  0.0, 0.20)
        capacity     = trial.suggest_float("capacity", 0.0, 10.0)
        width        = int(width)

        params = dict(
            preprocessing=True, scaler_type=scaler_type,
            lr=lr, weight_decay=weight_decay, epoch_num=epoch_num,
            batch_size=batch_size, latent_dim=latent_dim,
            encoder_layers=(width, width//2, width//4),
            decoder_layers=(width//4, width//2, width),
            dropout=dropout, capacity=capacity,
            beta=1.0, warmup_epochs=0,
            score_alpha=0.0, score_gate_q=0.70,
            cop_eps_marg=1e-6, cop_eps_corr=1e-3,
            t_df=8.0, n_pca_components=None,
            score_use_robust=True, contamination=0.1, random_state=0,
        )
        mean_auc, std_split, std_seed = eval_cv_auc(
            params, mode="vae", X_all=X_all, y_all=y_all,
            cv=cv, seed_list=seed_list, device=device,
            min_folds=1, verbose_folds=False, metric=metric,
        )
        if not np.isfinite(mean_auc):
            raise optuna.TrialPruned("CV returned NaN.")
        return float(mean_auc - 0.20 * std_split - 0.10 * std_seed)
    return objective


def make_objective_copula(vae_base_params, mode, cache, n_features,
                          image_dataset=False, metric="ap"):
    """
    Stage 2 Optuna objective: tune copula and gate hyperparameters with the
    VAE frozen (see build_frozen_vae_cache).

    Only copula/gate parameters are searched. The VAE is never retrained in
    Stage 2, so β and the KL warm-up keep their Stage-1 values (β = 1, no
    warm-up) — the same VAE used in the paired holdout refit.

    Parameters
    ----------
    vae_base_params : dict
        Fixed VAE hyperparameters from Stage 1.
    mode : str
    cache : list
        Output of build_frozen_vae_cache.
    image_dataset : bool
        If True, enforces n_pca >= 16 and score_alpha <= 1.0.
    metric : {"ap", "auc"}
    """
    mode_l = str(mode).strip().lower()

    def objective(trial):
        hi = 1.0 if image_dataset else 2.0
        if GATE_POLICY == "off":
            score_alpha      = trial.suggest_float("score_alpha", OMEGA_MIN, hi)
            score_gate_q     = None
            score_gate_steep = 5.0
        else:
            score_alpha  = trial.suggest_float("score_alpha",  0.3, hi)
            score_gate_q = trial.suggest_float("score_gate_q", 0.50,  0.95)
            # Gate steepness controls the sharpness of the sigmoid transition.
            score_gate_steep = trial.suggest_float("score_gate_steep", 1.0, 20.0)
        cop_eps_corr = trial.suggest_float("cop_eps_corr", 1e-5,  1e-1, log=True)
        t_df         = trial.suggest_float("t_df", 3.0, 30.0) if "t" in mode_l else 8.0

        # α of the skew copulas is always estimated by maximum pseudo-likelihood
        # (detector._estimate_skew_mle). The method-of-moments value is only
        # its starting point: on its own it is biased towards α = 0, so it is
        # no longer a search option.
        estimate_alpha = "mle"

        if _use_pca(n_features):
            pca_min = 16 if image_dataset else int(vae_base_params.get("latent_dim", 8))
            pca_max = min(n_features, 32)
            pca_max = max(pca_min, pca_max)
            n_pca   = trial.suggest_int("n_pca_components", pca_min, pca_max)
        else:
            n_pca   = None

        params = dict(vae_base_params)
        params.update(dict(
            score_alpha=score_alpha,
            score_gate_q=score_gate_q,
            score_gate_steep=score_gate_steep,
            cop_eps_corr=cop_eps_corr,
            cop_eps_marg=1e-6,
            t_df=t_df,
            estimate_alpha=estimate_alpha,
            n_pca_components=n_pca,
        ))

        mean_v, std_split, std_seed = eval_cv_copula_frozen(
            params, mode_l, cache, metric=metric)
        if not np.isfinite(mean_v):
            raise optuna.TrialPruned("CV returned NaN.")
        return float(mean_v - 0.20 * std_split - 0.10 * std_seed)
    return objective


def run_two_stage_benchmark(
    X_train_inliers, X_test, y_test,
    n_trials_vae    = 30,
    n_trials_copula = 20,
    cv_obj          = None,
    split_seed      = 999,
    optuna_seeds    = (0, 1, 2),
    refit_seeds     = tuple(range(20)),
    device          = "cuda",
    modes           = ("vae", "hybrid_gauss", "hybrid_t", "hybrid_skew_normal", "hybrid_skew_t"),
    recall_fracs    = (0.01, 0.05, 0.10),
    pruner_type     = "median",
    image_dataset   = False,
    objective       = None,
    fixed_best_params = None,
    ablation        = True,
    X_val_fixed     = None,
    y_val_fixed     = None,
):
    """
    Full benchmark with two-stage Optuna optimisation.

    Stage 1: tune VAE architecture (n_trials_vae trials).
    Stage 2: freeze VAE, tune copula and gate per mode (n_trials_copula trials).
             The Stage-1 VAE is trained once per (fold, seed) and reused by
             every Stage-2 trial (build_frozen_vae_cache).

    objective : {"ap", "auc"} or None
        Metric optimised in both stages (None = OBJECTIVE_METRIC).
    fixed_best_params : dict or None
        {mode: params}. If given, both Optuna stages are skipped and these
        hyperparameters are used for the paired refit (used to reuse the
        hyperparameters tuned on the first split).
    ablation : bool
        Record the ablation variants of every hybrid mode.
    X_val_fixed, y_val_fixed : ndarray or None
        Explicit validation (tuning) set. When given, X_test / y_test are
        used entirely as the holdout and split_seed is ignored (protocol
        tune="fixed" of run_dataset_multisplit).

    All modes share the same VAE weights, so auc_recon is identical across
    modes and any improvement is attributable to the copula component alone.
    """
    import time
    t0         = time.time()
    n_features = X_train_inliers.shape[1]
    metric     = objective or OBJECTIVE_METRIC
    print(f"Optuna objective: {metric.upper()} (both stages)")

    if X_val_fixed is not None:
        X_val, y_val = X_val_fixed, np.asarray(y_val_fixed).astype(int)
        X_holdout, y_holdout = X_test, np.asarray(y_test).astype(int)
    else:
        X_val, X_holdout, y_val, y_holdout = train_test_split(
            X_test, y_test, test_size=0.50,
            random_state=int(split_seed), stratify=y_test
        )
    cv = cv_obj if cv_obj is not None else StratifiedKFold(
        n_splits=3, shuffle=True, random_state=42
    )

    print(f"n_features={n_features} | X_val={X_val.shape} | X_holdout={X_holdout.shape}")
    print(f"outlier_rate val={float(np.mean(y_val)):.4f} | "
          f"holdout={float(np.mean(y_holdout)):.4f}")

    vae_cache = None
    t_opt = time.time()
    if fixed_best_params is None:
        # ── Estágio 1: otimizar VAE ───────────────────────────────────────────────
        print(f"\n{'='*60}\n  STAGE 1 — VAE optimisation ({n_trials_vae} trials)\n{'='*60}")

        pruner_s1 = (optuna.pruners.NopPruner() if pruner_type == "none"
                     else optuna.pruners.MedianPruner(
                         n_startup_trials=max(3, int(0.15 * n_trials_vae))))

        study_vae = optuna.create_study(
            direction="maximize", pruner=pruner_s1,
            sampler=optuna.samplers.TPESampler(seed=OPTUNA_SAMPLER_SEED))
        study_vae.optimize(
            make_objective_vae(X_val, y_val, cv, device, optuna_seeds, n_features,
                               metric=metric),
            n_trials=int(n_trials_vae),
            callbacks=[_make_trial_callback('vae')]
        )

        complete_vae = study_vae.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
        if not complete_vae:
            warnings.warn("[Stage 1] All VAE trials pruned — falling back to defaults.")
            vae_best_p = {}
        else:
            vae_best_p = study_vae.best_params.copy()
            print(f"  Complete trials: {len(complete_vae)}/{n_trials_vae} | "
                  f"best CV: {study_vae.best_value:.4f}")
            print(f"  VAE params: latent_dim={vae_best_p.get('latent_dim')} | "
                  f"width={vae_best_p.get('width')} | "
                  f"epoch_num={vae_best_p.get('epoch_num')} | "
                  f"lr={vae_best_p.get('lr', 0):.5f}")

        # — assemble complete vae_base_params
        w = int(vae_best_p.pop("width", 128))
        vae_base_params = dict(
            preprocessing=True,
            scaler_type  = vae_best_p.get("scaler_type", "standard"),
            lr           = float(vae_best_p.get("lr",           1e-3)),
            weight_decay = float(vae_best_p.get("weight_decay", 1e-5)),
            epoch_num    = int(vae_best_p.get("epoch_num",      30)),
            batch_size   = int(vae_best_p.get("batch_size",     256)),
            latent_dim   = int(vae_best_p.get("latent_dim",     8)),
            encoder_layers = (w, w//2, w//4),
            decoder_layers = (w//4, w//2, w),
            dropout      = float(vae_best_p.get("dropout",      0.0)),
            capacity     = float(vae_best_p.get("capacity",     0.0)),
            beta         = 1.0,
            warmup_epochs= 0,
            score_use_robust = True,
            cop_eps_marg = 1e-6,
            cop_eps_corr = 1e-3,
            n_pca_components = None,
            score_alpha  = 0.0,
            score_gate_q = 0.70,
            t_df         = 8.0,
        )

        # ── Stage 2: optimise copula for each hybrid mode ────────────────────────
        # Train the Stage-1 VAE once per (fold, seed); all Stage-2 trials of all
        # modes reuse these frozen VAEs and refit only the copula and the gate.
        best_params_by_mode = {}
        studies_by_mode     = {}
        vae_cache = None
        if any(m != "vae" for m in modes):
            t_cache = time.time()
            vae_cache = build_frozen_vae_cache(vae_base_params, X_val, y_val, cv,
                                               seed_list=optuna_seeds, device=device)
            print(f"\n  Frozen VAEs for Stage 2: {len(vae_cache)} folds x "
                  f"{len(optuna_seeds)} seeds ({time.time() - t_cache:.0f}s)")

        for mode in modes:
            print(f"\n{'='*60}\n  MODE: {mode.upper()}\n{'='*60}")

            if mode == "vae":
                best_params = dict(vae_base_params)
                best_params["score_mode"] = "recon"
                study_used  = study_vae
            else:
                print(f"  Stage 2 — copula optimisation ({n_trials_copula} trials)")
                pruner_s2 = (optuna.pruners.NopPruner() if pruner_type == "none"
                             else optuna.pruners.MedianPruner(
                                 n_startup_trials=max(3, int(0.15 * n_trials_copula))))
                study_cop = optuna.create_study(
                    direction="maximize", pruner=pruner_s2,
                    sampler=optuna.samplers.TPESampler(seed=OPTUNA_SAMPLER_SEED))
                study_cop.optimize(
                    make_objective_copula(
                        vae_base_params, mode=mode, cache=vae_cache,
                        n_features=n_features,
                        image_dataset=image_dataset,
                        metric=metric,
                    ),
                    n_trials=int(n_trials_copula),
                    callbacks=[_make_trial_callback(mode)]
                )
                complete_cop = study_cop.get_trials(
                    states=(optuna.trial.TrialState.COMPLETE,))
                if not complete_cop:
                    warnings.warn(f"[{mode}] All copula trials pruned — falling back to defaults.")
                    cop_best_p = {}
                else:
                    cop_best_p = study_cop.best_params.copy()
                    print(f"  Complete trials: {len(complete_cop)}/{n_trials_copula} | "
                          f"best CV: {study_cop.best_value:.4f}")
                    print(f"  Copula params: alpha={cop_best_p.get('score_alpha','?')} | "
                          f"gate_q={cop_best_p.get('score_gate_q','?')} | "
                          f"n_pca={cop_best_p.get('n_pca_components','?')} | "
                          f"t_df={cop_best_p.get('t_df','?')}")

                best_params = dict(vae_base_params)
                best_params.update(cop_best_p)
                if GATE_POLICY == "off":
                    best_params["score_gate_q"] = None
                # safe fallback if all trials were pruned
                if best_params.get("n_pca_components") is None and _use_pca(n_features):
                    pca_min = 16 if image_dataset else int(vae_base_params.get("latent_dim", 8))
                    best_params["n_pca_components"] = min(pca_min, n_features)
                study_used = study_cop

            best_params_by_mode[mode] = best_params
            studies_by_mode[mode]     = study_used

    else:
        print("\n  Optuna skipped — reusing fixed hyperparameters for all modes.")
        best_params_by_mode = {m: dict(fixed_best_params[m]) for m in modes}
        studies_by_mode     = {m: None for m in modes}
    optuna_minutes = (time.time() - t_opt) / 60.0

    # ── Paired refit with shared VAE weights ─────────────────────────────────
    print(f"\n{'='*60}\n  PAIRED REFIT — {len(refit_seeds)} seeds "
          f"with shared VAE\n{'='*60}")
    shared_payloads, run_records, ablation_records = refit_holdout_shared_vae(
        best_params_by_mode=best_params_by_mode,
        X_train_inliers=X_train_inliers,
        X_holdout=X_holdout, y_holdout=y_holdout,
        seeds=refit_seeds, device=device, recall_fracs=recall_fracs,
        X_val=X_val, ablation=ablation,
    )

    # ── Assemble payloads in the format expected by downstream functions ─────
    payloads = {}
    for mode in modes:
        refit = shared_payloads[mode]["refit"]
        payloads[mode] = {
            "best_params": best_params_by_mode[mode],
            "refit":       refit,
            "study":       studies_by_mode[mode],
        }

        print(f"\n  {mode.upper()}")
        print(f"  AUC  rz={refit['recon_auc_mean']:.4f}±{refit['recon_auc_std']:.4f} | "
              f"hyb={refit['hyb_auc_mean']:.4f}±{refit['hyb_auc_std']:.4f}")
        print(f"  AP   rz={refit['recon_ap_mean']:.4f}±{refit['recon_ap_std']:.4f} | "
              f"hyb={refit['hyb_ap_mean']:.4f}±{refit['hyb_ap_std']:.4f}")
        for f in recall_fracs:
            k = int(round(100 * f))
            print(f"  Rec@{k}% rz={refit.get(f'recon_recall@{k}%_mean', np.nan):.4f} | "
                  f"hyb={refit.get(f'hyb_recall@{k}%_mean', np.nan):.4f}")
        if mode != "vae":
            print(f"  gate_norm={refit['gate_rate_norm_mean']:.3f} | "
                  f"gate_anom={refit['gate_rate_anom_mean']:.3f} | "
                  f"corr(rz,cz)={refit['corr_recon_copula_mean']:.3f}")
    # — testes estatísticos
    print(f"\n{'='*60}\n  STATISTICAL TESTS\n{'='*60}")
    df_tests = run_paired_tests(payloads, baseline="vae", recall_fracs=recall_fracs)
    if not df_tests.empty:
        cols = ["compare", "metric", "n", "delta_mean", "delta_ci_lo", "delta_ci_hi",
                "p_wilcoxon", "cohens_dz", "rank_biserial", "p_holm_primary"]
        with pd.option_context("display.float_format", "{:.4f}".format):
            print(df_tests[cols].to_string(index=False))

    print(f"\nTotal Time: {(__import__('time').time()-t0)/60:.1f} min")
    del vae_cache
    safe_cuda_reset()
    return {
        "payloads": payloads,
        "df_tests": df_tests,
        "X_holdout": X_holdout,
        "y_holdout": y_holdout,
        "objective": metric,
        "n_anom_val": int(np.sum(y_val)),
        "n_anom_holdout": int(np.sum(y_holdout)),
        "n_train": int(len(X_train_inliers)),
        "n_val": int(len(y_val)),
        "n_holdout": int(len(y_holdout)),
        "best_params_by_mode": best_params_by_mode,
        "run_records": run_records,
        "ablation_records": ablation_records,
        "optuna_minutes": optuna_minutes,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_roc_pr(payloads, X_train_inliers, X_test, y_test,
                split_seed, out_dir, dataset_name, holdout=None):
    if holdout is not None:
        X_hold, y_hold = holdout
    else:
        _, X_hold, _, y_hold = train_test_split(
            X_test, y_test, test_size=0.50,
            random_state=int(split_seed), stratify=y_test
        )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"{dataset_name} — ROC and PR curves (holdout, seed=0)", fontsize=13)

    for mode, payload in payloads.items():
        bp = dict(payload["best_params"])
        bp.update(dict(random_state=0, contamination=float(np.mean(y_hold)),
                       device=BENCHMARK_BASE["device"]))
        try:
            det = make_detector(bp, mode=mode,
                                device=BENCHMARK_BASE["device"], verbose=0)
            det.fit(X_train_inliers)
            parts = det.decision_parts(X_hold)
            sc    = parts["rz"] if mode == "vae" else parts.get("hybrid", parts["rz"])
            auc_v = roc_auc_score(y_hold, sc)
            fpr, tpr, _ = roc_curve(y_hold, sc)
            prec, rec, _ = precision_recall_curve(y_hold, sc)
            axes[0].plot(fpr, tpr, color=MODE_COLORS[mode], lw=2,
                         label=f"{MODE_LABELS[mode]} (AUC={auc_v:.3f})")
            axes[1].plot(rec, prec, color=MODE_COLORS[mode], lw=2,
                         label=MODE_LABELS[mode])
        except Exception as e:
            warnings.warn(f"[plot_roc_pr:{mode}] {e}")

    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    for ax, xl, yl, ttl in [(axes[0],"FPR","TPR","ROC"),
                             (axes[1],"Recall","Precision","PR")]:
        ax.set_xlabel(xl, fontsize=11); ax.set_ylabel(yl, fontsize=11)
        ax.set_title(ttl, fontsize=12); ax.legend(fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout()
    fpath = out_dir / "roc_pr_curves.png"
    plt.savefig(fpath, dpi=150, bbox_inches="tight")
    print(f"  [saved] {fpath.name}")
    L_en = PLOT_LABELS["en"]
    for ax, xl, yl, ttl in [
        (axes[0], L_en["fpr"],    L_en["tpr"],       L_en["roc_title"]),
        (axes[1], L_en["recall"], L_en["precision"], L_en["pr_title"]),
    ]:
        ax.set_xlabel(xl, fontsize=11); ax.set_ylabel(yl, fontsize=11)
        ax.set_title(ttl, fontsize=12)
    fpath_en = out_dir / "roc_pr_curves_en.png"
    plt.savefig(fpath_en, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  [saved] {fpath_en.name}")


def plot_vae_elbo(payloads, X_train_inliers, out_dir, dataset_name):
    if "vae" not in payloads:
        return
    bp = dict(payloads["vae"]["best_params"])
    bp.update(dict(random_state=0, contamination=0.1,
                   device=BENCHMARK_BASE["device"]))
    try:
        det = make_detector(bp, mode="vae",
                            device=BENCHMARK_BASE["device"], verbose=0)
        det.fit(X_train_inliers)
        history = det.history_
    except Exception as e:
        warnings.warn(f"[plot_elbo] {e}"); return

    epochs = range(1, len(history["loss"]) + 1)
    _elbo_keys = [
        ("loss",  "elbo_loss",  "#4C72B0"),
        ("recon", "elbo_recon", "#DD8452"),
        ("kl",    "elbo_kl",   "#55A868"),
    ]
    for lang, suffix in [("pt", ""), ("en", "_en")]:
        L = PLOT_LABELS[lang]
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        fig.suptitle(L["elbo_title"].format(ds=dataset_name), fontsize=13)
        for ax, (key, lkey, color) in zip(axes, _elbo_keys):
            title = L[lkey]
            if key in history and history[key]:
                ax.plot(epochs, history[key], color=color, lw=2)
            ax.set_xlabel(L["elbo_epoch"], fontsize=11)
            ax.set_ylabel(title, fontsize=11)
            ax.set_title(title, fontsize=12); ax.grid(alpha=0.3)
        plt.tight_layout()
        fpath = out_dir / f"vae_training_elbo{suffix}.png"
        plt.savefig(fpath, dpi=150, bbox_inches="tight"); plt.close()
        print(f"  [saved] {fpath.name}")


def _plot_copula_one(det, base_cop, mode, X_train_inliers, row_axes, lang="pt"):
    L = PLOT_LABELS[lang]
    sample = X_train_inliers[:min(2000, len(X_train_inliers))]
    ax1 = row_axes[0]
    try:
        cz = det.decision_parts(sample).get("cz")
        if cz is not None and np.isfinite(cz).sum() > 10:
            cz_fin = cz[np.isfinite(cz)]
            (osm, osr), (slope, intercept, r) = stats.probplot(cz_fin, dist="norm")
            ax1.plot(osm, osr, "o", ms=2, alpha=0.35, color=MODE_COLORS[mode])
            ax1.plot(osm, slope * np.array(osm) + intercept, "r-", lw=1.5)
            ax1.set_title(L["qq_title"].format(r2=r**2), fontsize=10)
        else:
            ax1.text(0.5, 0.5, "cz indisponível" if lang=="pt" else "cz unavailable",
                     ha="center", va="center", transform=ax1.transAxes)
        ax1.set_xlabel(L["qq_xlabel"]); ax1.set_ylabel(L["qq_ylabel"]); ax1.grid(alpha=0.3)
    except Exception as e:
        ax1.text(0.5, 0.5, str(e), ha="center", va="center", transform=ax1.transAxes, fontsize=7)
    ax2 = row_axes[1]
    try:
        R = getattr(base_cop, "R_", None)
        if R is not None:
            k_show = min(R.shape[0], 20)
            im = ax2.imshow(R[:k_show, :k_show], cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
            plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
            ax2.set_title(L["heatmap_title"].format(k=k_show), fontsize=10)
            ax2.set_xlabel(L["heatmap_xlabel"]); ax2.set_ylabel(L["heatmap_ylabel"])
        else:
            ax2.text(0.5, 0.5, "R_ indisponível" if lang=="pt" else "R_ unavailable",
                     ha="center", va="center", transform=ax2.transAxes)
    except Exception as e:
        ax2.text(0.5, 0.5, str(e), ha="center", va="center", transform=ax2.transAxes, fontsize=7)
    ax3 = row_axes[2]
    try:
        R = getattr(base_cop, "R_", None)
        if R is not None:
            eigs = np.sort(np.linalg.eigvalsh(R))[::-1]
            ax3.bar(range(len(eigs)), eigs, color=MODE_COLORS[mode], alpha=0.7)
            ax3.axhline(0, color="red", lw=1, linestyle="--")
            cond = eigs.max() / max(float(eigs.min()), 1e-12)
            ax3.set_title(L["eig_title"].format(mn=eigs.min(), cond=cond), fontsize=10)
            ax3.set_xlabel(L["eig_xlabel"]); ax3.set_ylabel(L["eig_ylabel"]); ax3.grid(alpha=0.3)
        else:
            ax3.text(0.5, 0.5, "R_ indisponível" if lang=="pt" else "R_ unavailable",
                     ha="center", va="center", transform=ax3.transAxes)
    except Exception as e:
        ax3.text(0.5, 0.5, str(e), ha="center", va="center", transform=ax3.transAxes, fontsize=7)


def plot_copula_diagnostics(payloads, X_train_inliers, out_dir, dataset_name):
    """Three-panel row per hybrid mode — saves PT and EN versions."""
    modes_hyb = [m for m in ("hybrid_gauss", "hybrid_t", "hybrid_skew_normal", "hybrid_skew_t") if m in payloads]
    if not modes_hyb:
        return
    for lang, suffix in [("pt", ""), ("en", "_en")]:
        L = PLOT_LABELS[lang]
        n_rows = len(modes_hyb)
        fig, axes_all = plt.subplots(n_rows, 3, figsize=(15, 4.5 * n_rows), squeeze=False)
        fig.suptitle(L["cop_diag_title"].format(ds=dataset_name), fontsize=13)
        for row_axes, mode in zip(axes_all, modes_hyb):
            row_axes[0].annotate(
                MODE_LABELS[mode], xy=(0, 0.5),
                xytext=(-row_axes[0].yaxis.labelpad - 30, 0),
                xycoords=row_axes[0].yaxis.label, textcoords="offset points",
                ha="right", va="center", fontsize=11, fontweight="bold", rotation=90,
            )
            bp = dict(payloads[mode]["best_params"])
            bp.update(dict(random_state=0, contamination=0.1, device=BENCHMARK_BASE["device"]))
            try:
                det = make_detector(bp, mode=mode, device=BENCHMARK_BASE["device"], verbose=0)
                det.fit(X_train_inliers)
                base_cop = getattr(det.copula_, "base_copula", det.copula_)
                _plot_copula_one(det, base_cop, mode, X_train_inliers, row_axes, lang=lang)
            except Exception as e:
                warnings.warn(f"[plot_copula:{mode}] {e}")
                for ax in row_axes:
                    ax.text(0.5, 0.5, f"Error:\n{e}", ha="center", va="center",
                            transform=ax.transAxes, fontsize=7)
        plt.tight_layout()
        fpath = out_dir / f"copula_diagnostics{suffix}.png"
        plt.savefig(fpath, dpi=150, bbox_inches="tight"); plt.close()
        print(f"  [saved] {fpath.name}")


def _scatter_one_mode(fig, outer_spec, col_idx, payload_mode, payloads,
                      X_train_inliers, y_hold, rz, cz, L):
    """"Fill scatter plot and marginal histograms for one mode."""
    from scipy.stats import spearmanr
    inner = outer_spec[col_idx].subgridspec(
        2, 2, width_ratios=[4, 1], height_ratios=[1, 4],
        hspace=0.08, wspace=0.08,
    )
    ax_sc  = fig.add_subplot(inner[1, 0])
    ax_top = fig.add_subplot(inner[0, 0], sharex=ax_sc)
    ax_rgt = fig.add_subplot(inner[1, 1], sharey=ax_sc)

    rng        = np.random.default_rng(42)
    idx_norm   = np.where(y_hold == 0)[0]
    idx_anom   = np.where(y_hold == 1)[0]
    idx_norm_s = rng.choice(idx_norm, size=min(600, len(idx_norm)), replace=False)

    ax_sc.scatter(rz[idx_norm_s], cz[idx_norm_s],
                  c="#4C72B0", alpha=0.25, s=10, label=L["scatter_normal"])
    ax_sc.scatter(rz[idx_anom], cz[idx_anom],
                  c="#C44E52", alpha=0.80, s=22, label=L["scatter_anomaly"], zorder=5)

    corr_p = float(np.corrcoef(rz, cz)[0, 1])
    corr_s, _ = spearmanr(rz, cz)
    ax_sc.set_xlabel(L["scatter_xlabel"], fontsize=11)
    ax_sc.set_ylabel(L["scatter_ylabel"], fontsize=11)
    ax_sc.set_title(
        f"{MODE_LABELS[payload_mode]}\nρ_P={corr_p:.3f}   ρ_S={corr_s:.3f}",
        fontsize=10, pad=8)
    ax_sc.legend(fontsize=9, markerscale=1.5, loc="upper right")
    ax_sc.grid(alpha=0.3)

    bins = 35
    ax_top.hist(rz[idx_norm_s], bins=bins, color="#4C72B0", alpha=0.55, density=True)
    ax_top.hist(rz[idx_anom],   bins=bins, color="#C44E52", alpha=0.75, density=True)
    ax_top.set_ylabel(L["hist_dens"], fontsize=8)
    ax_top.set_title(L["hist_rz_title"], fontsize=9, pad=3)
    plt.setp(ax_top.get_xticklabels(), visible=False)
    ax_top.grid(alpha=0.3)

    ax_rgt.hist(cz[idx_norm_s], bins=bins, color="#4C72B0",
                alpha=0.55, density=True, orientation="horizontal")
    ax_rgt.hist(cz[idx_anom],   bins=bins, color="#C44E52",
                alpha=0.75, density=True, orientation="horizontal")
    ax_rgt.set_xlabel(L["hist_dens"], fontsize=8)
    ax_rgt.set_title(L["hist_cz_title"], fontsize=9, pad=3)
    plt.setp(ax_rgt.get_yticklabels(), visible=False)
    ax_rgt.grid(alpha=0.3)


def _make_scatter_fig(payloads, X_train_inliers, X_test, y_test,
                      split_seed, out_dir, dataset_name, lang, holdout=None):
    """Generate and save the r_z vs c_z scatter figure in the specified language."""
    from scipy.stats import spearmanr
    if holdout is not None:
        X_hold, y_hold = holdout
    else:
        _, X_hold, _, y_hold = train_test_split(
            X_test, y_test, test_size=0.50,
            random_state=int(split_seed), stratify=y_test
        )
    L = PLOT_LABELS[lang]
    suffix = "" if lang == "pt" else f"_{lang}"
    modes_hyb = [m for m in ("hybrid_gauss", "hybrid_t", "hybrid_skew_normal", "hybrid_skew_t") if m in payloads]
    if not modes_hyb:
        return
    n_modes = len(modes_hyb)

    fig = plt.figure(figsize=(10 * n_modes, 10))
    fig.suptitle(L["scatter_title"].format(ds=dataset_name), fontsize=14, y=1.01)
    outer = fig.add_gridspec(1, n_modes, wspace=0.30)

    for col_idx, mode in enumerate(modes_hyb):
        bp = dict(payloads[mode]["best_params"])
        bp.update(dict(random_state=0, contamination=float(np.mean(y_hold)),
                       device=BENCHMARK_BASE["device"]))
        try:
            det = make_detector(bp, mode=mode, device=BENCHMARK_BASE["device"], verbose=0)
            det.fit(X_train_inliers)
            parts = det.decision_parts(X_hold)
            rz = parts.get("rz"); cz = parts.get("cz")
            if rz is None or cz is None:
                continue
            _scatter_one_mode(fig, outer, col_idx, mode, payloads,
                              X_train_inliers, y_hold, rz, cz, L)
        except Exception as e:
            warnings.warn(f"[scatter:{mode}] {e}")

    fig.tight_layout()
    fpath = out_dir / f"scatter_rz_cz{suffix}.png"
    plt.savefig(fpath, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  [saved] {fpath.name}")


def plot_scatter_rz_cz(payloads, X_train_inliers, X_test, y_test,
                        split_seed, out_dir, dataset_name, holdout=None):
    """Scatter r_z vs c_z by class — saves PT and EN versions."""
    _make_scatter_fig(payloads, X_train_inliers, X_test, y_test,
                      split_seed, out_dir, dataset_name, lang="pt", holdout=holdout)
    _make_scatter_fig(payloads, X_train_inliers, X_test, y_test,
                      split_seed, out_dir, dataset_name, lang="en", holdout=holdout)


def plot_baselines_comparison(payloads, baseline_results, out_dir, dataset_name):
    """
    Bar chart comparing all methods on AUC, AP, and Recall@1%.
    Includes VAE, hybrid modes, Isolation Forest, LOF, and plain AE.
    Error bars show std across 20 seeds.
    """
    methods, auc_m, auc_s, ap_m, ap_s, r1_m, r1_s = [], [], [], [], [], [], []

    # — VAE modes
    for mode in ("vae", "hybrid_gauss", "hybrid_t", "hybrid_skew_normal", "hybrid_skew_t"):
        if mode not in payloads:
            continue
        r = payloads[mode]["refit"]
        key_auc = "recon_auc" if mode == "vae" else "hyb_auc"
        key_ap  = "recon_ap"  if mode == "vae" else "hyb_ap"
        key_r1  = "recon_recall@1%_mean" if mode == "vae" else "hyb_recall@1%_mean"
        methods.append(MODE_LABELS[mode])
        auc_m.append(r.get(f"{key_auc}_mean", np.nan))
        auc_s.append(r.get(f"{key_auc}_std",  np.nan))
        ap_m.append(r.get(f"{key_ap}_mean",   np.nan))
        ap_s.append(r.get(f"{key_ap}_std",    np.nan))
        r1_m.append(r.get(key_r1,             np.nan))
        r1_s.append(r.get(key_r1.replace("mean","std"), np.nan))

    # — external baselines
    for bname in BASELINE_LABELS:
        if bname not in baseline_results or not baseline_results[bname]:
            continue
        br = baseline_results[bname]
        methods.append(BASELINE_LABELS[bname])
        auc_m.append(br.get("auc_mean", np.nan))
        auc_s.append(br.get("auc_std",  np.nan))
        ap_m.append(br.get("ap_mean",   np.nan))
        ap_s.append(br.get("ap_std",    np.nan))
        r1_m.append(br.get("rec1_mean", np.nan))
        r1_s.append(br.get("rec1_std",  np.nan))

    # colours: VAE modes = blue/orange/green; baselines = purple/red/cyan
    all_colors = (
        [MODE_COLORS.get(m, "#999999") for m in ("vae", "hybrid_gauss", "hybrid_t",
         "hybrid_skew_normal", "hybrid_skew_t") if m in payloads]
        + [BASELINE_COLORS[b] for b in BASELINE_LABELS
           if b in baseline_results and baseline_results[b]]
    )
    # align lengths
    n = len(methods)
    all_colors = all_colors[:n]

    x = np.arange(n)
    w = 0.6

    for _bl_lang, _bl_suffix in [("pt", ""), ("en", "_en")]:
        _BL = PLOT_LABELS[_bl_lang]
        fig, axes = plt.subplots(1, 3, figsize=(max(15, 1.3 * n + 4), 5))
        fig.suptitle(_BL["bar_title"].format(ds=dataset_name), fontsize=13)
        for ax, ym, ys, title in [
            (axes[0], auc_m, auc_s, _BL["bar_auc"]),
            (axes[1], ap_m,  ap_s,  _BL["bar_ap"]),
            (axes[2], r1_m,  r1_s,  _BL["bar_rec1"]),
        ]:
            bars = ax.bar(x, ym, width=w, color=all_colors, alpha=0.85,
                          yerr=[np.where(np.isfinite(s), s, 0) for s in [ys]][0],
                          capsize=4, error_kw=dict(elinewidth=1.2))
            ax.set_xticks(x)
            ax.set_xticklabels(methods, rotation=30, ha="right", fontsize=9)
            ax.set_title(title, fontsize=11)
            ax.set_ylabel(title, fontsize=10)
            ax.grid(axis="y", alpha=0.3)
            ax.set_ylim(0, min(1.05, max([v for v in ym if np.isfinite(v)] or [1]) + 0.15))
            for bar, val in zip(bars, ym):
                if np.isfinite(val):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                            f"{val:.3f}", ha="center", va="bottom", fontsize=7.5)
        plt.tight_layout()
        fpath = out_dir / f"baselines_comparison{_bl_suffix}.png"
        plt.savefig(fpath, dpi=150, bbox_inches="tight"); plt.close()
        print(f"  [saved] {fpath.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Per-dataset runner
# ─────────────────────────────────────────────────────────────────────────────

def make_summary_df(payloads, recall_fracs=(0.01, 0.05, 0.10)):
    """
    One row per VAE mode with mean ± std over refit seeds.

    Column names follow the baseline rows appended in run_dataset:
    *_recon_* = reconstruction-only score r_z, *_hyb_* = hybrid score.
    """
    rows = []
    for mode, payload in payloads.items():
        r = payload["refit"]
        row = {"mode": mode}
        for met in ("auc", "ap"):
            for src, key in (("recon", f"recon_{met}"), ("hyb", f"hyb_{met}")):
                row[f"{met}_{src}_mean"] = r.get(f"{key}_mean", np.nan)
                row[f"{met}_{src}_std"]  = r.get(f"{key}_std",  np.nan)
        for f in recall_fracs:
            k = int(round(100 * f))
            for src, key in (("rz", "recon"), ("hyb", "hyb")):
                row[f"rec@{k}%_{src}_mean"] = r.get(f"{key}_recall@{k}%_mean", np.nan)
                row[f"rec@{k}%_{src}_std"]  = r.get(f"{key}_recall@{k}%_std",  np.nan)
        for key in ("gate_rate_norm", "gate_rate_anom", "corr_recon_copula"):
            row[f"{key}_mean"] = r.get(f"{key}_mean", np.nan)
            row[f"{key}_std"]  = r.get(f"{key}_std",  np.nan)
        bp = payload.get("best_params", {})
        for key in ("n_pca_components", "score_alpha", "score_gate_q",
                    "score_gate_steep", "t_df", "estimate_alpha"):
            row[key] = bp.get(key, np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def save_csvs(df_summary, df_tests, out_dir):
    df_summary.to_csv(out_dir / "metrics_summary.csv", index=False)
    df_tests[df_tests["is_primary"]].to_csv(
        out_dir / "tests_primary.csv", index=False)
    df_tests[~df_tests["is_primary"]].to_csv(
        out_dir / "tests_secondary.csv", index=False)
    print("  [saved] CSVs")


def run_dataset(name, X_train_inliers, X_test, y_test,
                n_trials_vae=30, n_trials_copula=20,
                image_dataset=False, baselines=None):
    print(f"\n{'='*65}")
    print(f"  DATASET: {name.upper()}  |  image_dataset={image_dataset}")
    print(f"  inliers={X_train_inliers.shape} | test={X_test.shape} | "
          f"outlier_rate={float(np.mean(y_test)):.4f}")
    print(f"{'='*65}")

    out_dir = _ensure_dir(BASE_RESULTS / name)
    CV      = StratifiedKFold(n_splits=3, shuffle=True, random_state=777)

     # — two-stage VAE benchmark
    res = run_two_stage_benchmark(
        X_train_inliers = X_train_inliers,
        X_test          = X_test,
        y_test          = y_test,
        n_trials_vae    = n_trials_vae,
        n_trials_copula = n_trials_copula,
        cv_obj          = CV,
        image_dataset   = image_dataset,
        **BENCHMARK_BASE,
    )

    # — baselines externos (B1)
    print(f"\n  External baselines (evaluated on holdout subset)...")
    baseline_res = run_baselines(
        X_train_inliers, res["X_holdout"], res["y_holdout"],
        seeds=BENCHMARK_BASE["refit_seeds"],
        device=BENCHMARK_BASE["device"],
        include=baselines,
    )

    df_summary = make_summary_df(res["payloads"])
    df_tests   = res["df_tests"]
    df_summary.insert(0, "dataset", name)
    df_tests.insert(0,   "dataset", name)
    for df_ in (df_summary, df_tests):
        df_.insert(1, "objective", res["objective"])
    df_summary["n_anom_val"]     = res["n_anom_val"]
    df_summary["n_anom_holdout"] = res["n_anom_holdout"]

    # — append baseline rows to summary
    bl_rows = []
    for bname, br in baseline_res.items():
        if not br: continue
        bl_rows.append({
            "dataset": name, "mode": bname,
            "auc_recon_mean": br.get("auc_mean"), "auc_recon_std": br.get("auc_std"),
            "ap_recon_mean":  br.get("ap_mean"),  "ap_recon_std":  br.get("ap_std"),
            "rec@1%_rz_mean": br.get("rec1_mean"),"rec@1%_rz_std": br.get("rec1_std"),
            "rec@5%_rz_mean": br.get("rec5_mean"),
            "rec@10%_rz_mean":br.get("rec10_mean"),
            "fit_time_s":     br.get("fit_time_mean"),
        })
    if bl_rows:
        df_summary = pd.concat([df_summary, pd.DataFrame(bl_rows)],
                                ignore_index=True)

    save_csvs(df_summary, df_tests, out_dir)

    plot_roc_pr(res["payloads"], X_train_inliers, X_test, y_test,
                split_seed=BENCHMARK_BASE["split_seed"],
                out_dir=out_dir, dataset_name=name)

    plot_vae_elbo(res["payloads"], X_train_inliers,
                  out_dir=out_dir, dataset_name=name)

    plot_copula_diagnostics(res["payloads"], X_train_inliers,
                            out_dir=out_dir, dataset_name=name)

    plot_scatter_rz_cz(res["payloads"], X_train_inliers, X_test, y_test,
                       split_seed=BENCHMARK_BASE["split_seed"],
                       out_dir=out_dir, dataset_name=name)

    plot_baselines_comparison(res["payloads"], baseline_res,
                              out_dir=out_dir, dataset_name=name)

    print(f"\n  Results saved to: {out_dir}")
    return res, df_summary, df_tests



# ─────────────────────────────────────────────────────────────────────────────
# Repeated splits: protocol, split-level inference and outputs
# ─────────────────────────────────────────────────────────────────────────────
#
# Split i uses loader seed 42 + i (train/test) and split_seed 999 + i
# (validation/holdout); split 0 is the split of the submitted manuscript.
# Inference treats the split as the unit: for each split the metric is
# averaged over refit seeds, and methods are compared on the paired
# split-level differences (exact Wilcoxon + Holm, and the corrected
# resampled t-test of Nadeau & Bengio, 2003).

SPLIT_LOADER_SEED0 = 42
SPLIT_HOLDOUT_SEED0 = 999

# Protocol tune="fixed": a stratified tuning set (TUNING_FRAC of the data)
# is set aside once, before any split, with TUNING_SEED. Optuna runs once on
# it. The remaining data are resampled into train (70 % of the total) and
# holdout (15 % of the total) on every split.
TUNING_FRAC  = 0.15
HOLDOUT_FRAC = 0.15
TUNING_SEED  = 2024


class _XYCaptured(Exception):
    def __init__(self, X, y):
        super().__init__("captured")
        self.X, self.y = X, y


def load_xy(name, seed=SPLIT_LOADER_SEED0):
    """
    Full (X, y) of a registered dataset, before any train/test split.

    Every loader ends with _split_and_impute(X, y, ...). It is replaced for
    the duration of the call by a function that returns (X, y) unchanged,
    so the loaders' own preprocessing (label coding, subsampling, feature
    selection) is reused as is. seed only matters for loaders that
    subsample (KDDCup99, ADBench with n_max).
    """
    global _split_and_impute
    original = _split_and_impute

    def _capture(X, y, test_size=0.30, seed=42):
        raise _XYCaptured(np.asarray(X, dtype=np.float32), np.asarray(y, dtype=int))

    _split_and_impute = _capture
    try:
        DATASET_LOADERS[name][0](seed=int(seed))
    except _XYCaptured as c:
        return c.X, c.y
    finally:
        _split_and_impute = original
    raise RuntimeError(f"Loader of {name!r} did not reach _split_and_impute.")


def _impute_own_medians(X):
    X = np.array(X, dtype=np.float32, copy=True)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    for j in range(X.shape[1]):
        m = np.isnan(X[:, j])
        if m.any():
            X[m, j] = med[j]
    return X
PRIMARY_METRICS = ("ap", "recall@1%")
HYBRID_MODES = ("hybrid_gauss", "hybrid_t", "hybrid_skew_normal", "hybrid_skew_t")


def _baseline_records(baseline_res, seeds, recall_fracs=(0.01, 0.05, 0.10)):
    """Long-format rows (seed, method) for the external baselines."""
    rows = []
    for bname, br in baseline_res.items():
        if not br:
            continue
        for i, s in enumerate(seeds):
            def _get(key):
                lst = br.get(key, [])
                return float(lst[i]) if i < len(lst) else np.nan
            rows.append({"seed": int(s), "method": bname, "kind": "baseline",
                         "ap": _get("ap_list"), "auc": _get("auc_list"),
                         "recall@1%": _get("rec1_list"),
                         "recall@5%": _get("rec5_list"),
                         "recall@10%": _get("rec10_list"),
                         "fit_time_s": br.get("fit_time_mean", np.nan)})
    return rows


def _nadeau_bengio(d, n_train, n_test):
    """Corrected resampled t-test (Nadeau & Bengio, 2003), two-sided p-value."""
    from scipy.stats import t as _t
    d = np.asarray(d, dtype=float); d = d[np.isfinite(d)]
    J = d.size
    if J < 2:
        return np.nan, np.nan
    var = float(np.var(d, ddof=1))
    if var <= 1e-24:
        return np.nan, np.nan
    se = np.sqrt((1.0 / J + n_test / max(n_train, 1)) * var)
    tt = float(np.mean(d)) / se
    return tt, float(2.0 * _t.sf(abs(tt), df=J - 1))


def split_level_tests(runs, n_train, n_test, baseline="vae",
                      metrics=("ap", "auc", "recall@1%", "recall@5%", "recall@10%")):
    """
    Paired split-level comparison of every method against the VAE.

    For each split the metric is averaged over refit seeds; the test unit is
    the split. Holm–Bonferroni is applied within each dataset to the
    primary metrics (AP, Recall@1%) of the four hybrid modes (8 tests);
    baselines form a separate Holm family (AP and Recall@1%).
    """
    from scipy.stats import wilcoxon as _wil
    cols = [m for m in metrics if m in runs.columns]
    per = runs.groupby(["split", "method"])[cols].mean()
    splits = sorted(runs["split"].unique())
    rows, fam_h, fam_b = [], {}, {}
    if baseline not in runs["method"].unique():
        return pd.DataFrame()
    base = per.xs(baseline, level="method").reindex(splits)
    for method in [m for m in runs["method"].unique() if m != baseline]:
        kind = runs.loc[runs["method"] == method, "kind"].iloc[0]
        other = per.xs(method, level="method").reindex(splits)
        for met in cols:
            d = (other[met] - base[met]).to_numpy(dtype=float)
            d = d[np.isfinite(d)]
            n = d.size
            if n >= 2 and np.any(np.abs(d) > 1e-12):
                try:
                    p_w = float(_wil(d, zero_method="wilcox", alternative="two-sided").pvalue)
                except ValueError:
                    p_w = np.nan
            else:
                p_w = np.nan
            t_nb, p_nb = _nadeau_bengio(d, n_train, n_test)
            dm, lo, hi = bootstrap_ci(d) if n >= 2 else (float(np.mean(d)) if n else np.nan, np.nan, np.nan)
            row = {"compare": f"{method} vs {baseline}", "method": method, "kind": kind,
                   "metric": met, "n_splits": n,
                   "baseline_mean": float(np.nanmean(base[met])),
                   "method_mean": float(np.nanmean(other[met])),
                   "delta_mean": dm, "delta_ci_lo": lo, "delta_ci_hi": hi,
                   "prop_splits_gain": float(np.mean(d > 0)) if n else np.nan,
                   "p_wilcoxon": p_w, "t_nadeau_bengio": t_nb, "p_nadeau_bengio": p_nb,
                   "cohens_dz": cohens_dz(d), "is_primary": met in PRIMARY_METRICS}
            rows.append(row)
            if met in PRIMARY_METRICS:
                key = f"{method}:{met}"
                (fam_h if kind == "hybrid" else fam_b)[key] = p_w
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    adj = {**holm_bonferroni(fam_h), **holm_bonferroni(fam_b)}
    df["p_holm"] = [adj.get(f"{m}:{k}", np.nan) if prim else np.nan
                    for m, k, prim in zip(df["method"], df["metric"], df["is_primary"])]
    # Holm on the Nadeau–Bengio p-values, same families.
    fam_h_nb = {f"{r.method}:{r.metric}": r.p_nadeau_bengio for r in df.itertuples()
                if r.is_primary and r.kind == "hybrid"}
    fam_b_nb = {f"{r.method}:{r.metric}": r.p_nadeau_bengio for r in df.itertuples()
                if r.is_primary and r.kind != "hybrid"}
    adj_nb = {**holm_bonferroni(fam_h_nb), **holm_bonferroni(fam_b_nb)}
    df["p_holm_nb"] = [adj_nb.get(f"{m}:{k}", np.nan) if prim else np.nan
                       for m, k, prim in zip(df["method"], df["metric"], df["is_primary"])]
    return df


def summarise_splits(runs):
    """Mean ± sd over splits (of the per-split seed means) for every method."""
    num = [c for c in ("ap", "auc", "recall@1%", "recall@5%", "recall@10%",
                       "rho_train", "rho_val", "rho_val_gated", "rho_hold",
                       "gate_norm", "gate_anom", "skew_alpha_maxabs",
                       "vae_fit_time_s", "copula_fit_time_s", "infer_ms_per_1k",
                       "fit_time_s") if c in runs.columns]
    per = runs.groupby(["method", "split"])[num].mean()
    g = per.groupby(level="method")
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd"))
    out.insert(0, "n_splits", g.size())
    kind = runs.groupby("method")["kind"].first()
    out.insert(0, "kind", kind)
    return out.reset_index()


def run_dataset_multisplit(name, n_splits=10, tune="fixed",
                           n_trials_vae=30, n_trials_copula=20,
                           baselines=None, ablation=True, plots=True):
    """
    Run the full protocol on n_splits stratified splits of one dataset.

    tune = "fixed" (default): a stratified tuning set (TUNING_FRAC = 15 %)
        is set aside once, before any split, and never enters a training set
        or a holdout. Optuna runs once, on it. The remaining 85 % are
        resampled on every split into train (70 % of the total) and holdout
        (15 % of the total). Split-level tests then capture partition and
        initialisation variability, with hyperparameters fixed in advance.
    tune = "each": both Optuna stages are rerun on every split, using the
        validation half of each split's test set (protocol of the
        submitted manuscript, repeated). Most expensive.
    tune = "once": hyperparameters tuned on split 0 are reused on the other
        splits. Optimistic: validation points of split 0 may fall in the
        holdout of another split. Prefer "fixed".

    Writes to results/<name>/:
        runs.csv            one row per (split, seed, method): metrics, ρ_P on
                            train/val/val∩gate/holdout, gate rates, times,
                            hyperparameters
        ablation.csv        one row per (split, seed, hybrid mode, variant)
        tests_splits.csv    split-level tests vs the VAE (Wilcoxon + Holm,
                            Nadeau–Bengio + Holm, d_z, bootstrap CI)
        summary_splits.csv  mean ± sd over splits per method
        meta.json           sizes, anomaly counts per split, settings
        split_XX/           per-split seed-level CSVs; figures for split 00
    """
    import json
    loader, is_image = DATASET_LOADERS[name]
    root = _ensure_dir(BASE_RESULTS / name)
    seeds = BENCHMARK_BASE["refit_seeds"]
    all_runs, all_abl, meta_splits = [], [], []
    fixed = None
    t_all = time.time()

    tuning_info = None
    if tune == "fixed":
        X_all, y_all = load_xy(name)
        X_rest, X_tune, y_rest, y_tune = train_test_split(
            X_all, y_all, test_size=TUNING_FRAC, stratify=y_all,
            random_state=TUNING_SEED)
        X_tune = _impute_own_medians(X_tune)
        holdout_frac_rest = HOLDOUT_FRAC / (1.0 - TUNING_FRAC)
        tuning_info = {"tuning_frac": TUNING_FRAC, "tuning_seed": TUNING_SEED,
                       "n_total": int(len(y_all)), "n_tuning": int(len(y_tune)),
                       "n_anom_tuning": int(y_tune.sum())}
        print(f"[fixed] {name}: n={len(y_all)} | tuning set={len(y_tune)} "
              f"({int(y_tune.sum())} anomalies, seed {TUNING_SEED}) | "
              f"resampled pool={len(y_rest)}")

    for i in range(int(n_splits)):
        s_tt, s_vh = SPLIT_LOADER_SEED0 + i, SPLIT_HOLDOUT_SEED0 + i
        out_dir = _ensure_dir(root / f"split_{i:02d}")
        CV = StratifiedKFold(n_splits=3, shuffle=True, random_state=777)
        base = {**BENCHMARK_BASE, "split_seed": s_vh}
        t_split = time.time()
        if tune == "fixed":
            print(f"\n{'#'*65}\n  {name.upper()} — split {i+1}/{n_splits} "
                  f"(split seed {s_tt}, tuning set fixed)\n{'#'*65}")
            X_tr, X_te, y_te = _split_and_impute(X_rest, y_rest,
                                                 test_size=holdout_frac_rest, seed=s_tt)
            res = run_two_stage_benchmark(
                X_train_inliers=X_tr, X_test=X_te, y_test=y_te,
                n_trials_vae=n_trials_vae, n_trials_copula=n_trials_copula,
                cv_obj=CV, image_dataset=is_image,
                fixed_best_params=fixed, ablation=ablation,
                X_val_fixed=X_tune, y_val_fixed=y_tune, **base)
            if fixed is None:
                fixed = res["best_params_by_mode"]
            s_vh = None
        else:
            print(f"\n{'#'*65}\n  {name.upper()} — split {i+1}/{n_splits} "
                  f"(loader seed {s_tt}, holdout seed {s_vh})\n{'#'*65}")
            X_tr, X_te, y_te = loader(seed=s_tt)
            res = run_two_stage_benchmark(
                X_train_inliers=X_tr, X_test=X_te, y_test=y_te,
                n_trials_vae=n_trials_vae, n_trials_copula=n_trials_copula,
                cv_obj=CV, image_dataset=is_image,
                fixed_best_params=fixed, ablation=ablation, **base)
            if tune == "once" and fixed is None:
                fixed = res["best_params_by_mode"]

        print(f"\n  External baselines (holdout of split {i})...")
        baseline_res = run_baselines(X_tr, res["X_holdout"], res["y_holdout"],
                                     seeds=seeds, device=BENCHMARK_BASE["device"],
                                     include=baselines)

        # — per-split seed-level outputs (as in the submitted version)
        df_summary = make_summary_df(res["payloads"])
        df_tests = res["df_tests"]
        for df_ in (df_summary, df_tests):
            df_.insert(0, "dataset", name); df_.insert(1, "split", i)
        bl_rows = [{"dataset": name, "split": i, "mode": b,
                    "ap_recon_mean": r.get("ap_mean"), "ap_recon_std": r.get("ap_std"),
                    "auc_recon_mean": r.get("auc_mean"), "auc_recon_std": r.get("auc_std"),
                    "rec@1%_rz_mean": r.get("rec1_mean"), "fit_time_s": r.get("fit_time_mean")}
                   for b, r in baseline_res.items() if r]
        if bl_rows:
            df_summary = pd.concat([df_summary, pd.DataFrame(bl_rows)], ignore_index=True)
        save_csvs(df_summary, df_tests, out_dir)

        # — long-format records
        stamp = {"dataset": name, "split": i, "objective": res["objective"],
                 "n_train": res["n_train"], "n_holdout": res["n_holdout"],
                 "n_anom_holdout": res["n_anom_holdout"]}
        for r in res["run_records"]:
            all_runs.append({**stamp, **r})
        for r in _baseline_records(baseline_res, seeds):
            all_runs.append({**stamp, **r})
        for r in res["ablation_records"]:
            all_abl.append({"dataset": name, "split": i, **r})
        meta_splits.append({"split": i, "loader_seed": s_tt, "holdout_seed": s_vh,
                            "n_train_inliers": res["n_train"], "n_val": res["n_val"],
                            "n_holdout": res["n_holdout"],
                            "n_anom_val": res["n_anom_val"],
                            "n_anom_holdout": res["n_anom_holdout"],
                            "optuna_minutes": res["optuna_minutes"],
                            "split_minutes": (time.time() - t_split) / 60.0,
                            "best_params": {m: {k: (v if isinstance(v, (int, float, str, type(None)))
                                                    else str(v)) for k, v in bp.items()}
                                            for m, bp in res["best_params_by_mode"].items()}})

        if plots and i == 0:
            kw = dict(out_dir=out_dir, dataset_name=name)
            hold = (res["X_holdout"], res["y_holdout"])
            plot_roc_pr(res["payloads"], X_tr, X_te, y_te, split_seed=s_vh or 0,
                        holdout=hold, **kw)
            plot_vae_elbo(res["payloads"], X_tr, **kw)
            plot_copula_diagnostics(res["payloads"], X_tr, **kw)
            plot_scatter_rz_cz(res["payloads"], X_tr, X_te, y_te, split_seed=s_vh or 0,
                               holdout=hold, **kw)
            plot_baselines_comparison(res["payloads"], baseline_res, **kw)

        # — write cumulative outputs after every split (safe to interrupt)
        runs = pd.DataFrame(all_runs)
        runs.to_csv(root / "runs.csv", index=False)
        pd.DataFrame(all_abl).to_csv(root / "ablation.csv", index=False)
        summarise_splits(runs).to_csv(root / "summary_splits.csv", index=False)
        n_tr = int(np.mean([m["n_train_inliers"] for m in meta_splits]))
        n_ho = int(np.mean([m["n_holdout"] for m in meta_splits]))
        tests = split_level_tests(runs, n_train=n_tr, n_test=n_ho)
        if not tests.empty:
            tests.insert(0, "dataset", name)
            tests.to_csv(root / "tests_splits.csv", index=False)
        with open(root / "meta.json", "w") as fh:
            json.dump({"dataset": name, "n_splits_done": i + 1, "n_splits": n_splits,
                       "tune": tune, "tuning": tuning_info, "objective": res["objective"],
                       "refit_seeds": list(seeds),
                       "optuna_seeds": list(BENCHMARK_BASE["optuna_seeds"]),
                       "n_trials_vae": n_trials_vae, "n_trials_copula": n_trials_copula,
                       "ablation": ablation,
                       "pca_policy": PCA_POLICY, "no_pca_max_d": NO_PCA_MAX_D,
                       "gate_policy": GATE_POLICY, "omega_min": OMEGA_MIN,
                       "adbench_commit": ADBENCH_COMMIT if name in ADBENCH_FILES else None,
                       "total_minutes": (time.time() - t_all) / 60.0,
                       "splits": meta_splits}, fh, indent=2, default=str)

    tests = pd.read_csv(root / "tests_splits.csv") if (root / "tests_splits.csv").exists() else pd.DataFrame()
    if not tests.empty:
        cols = ["compare", "metric", "n_splits", "delta_mean", "delta_ci_lo", "delta_ci_hi",
                "p_wilcoxon", "p_holm", "p_nadeau_bengio", "p_holm_nb", "cohens_dz"]
        with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 200):
            print(f"\n{'='*65}\n  SPLIT-LEVEL TESTS — {name} ({n_splits} splits)\n{'='*65}")
            print(tests[tests["metric"].isin(PRIMARY_METRICS)][cols].to_string(index=False))
    print(f"\n  {name}: {(time.time() - t_all)/60:.1f} min | results in {root}")
    return pd.DataFrame(all_runs), tests


# ─────────────────────────────────────────────────────────────────────────────
# Dataset registry and entry point
# ─────────────────────────────────────────────────────────────────────────────

# name: (loader, image_dataset)
def _make_synthetic_loader(scenario):
    def _loader(seed=42, test_size=0.30):
        """Controlled synthetic scenario (see synthetic.py); data are fixed,
        only the train/test split depends on seed."""
        from synthetic import make_synthetic
        X, y = make_synthetic(scenario)
        X_inliers, X_test, y_test = _split_and_impute(X, y, test_size, seed)
        print(f"[loader] synthetic/{scenario}: n={len(y)} | d={X.shape[1]} | "
              f"inliers={X_inliers.shape[0]} | test={X_test.shape[0]} | "
              f"anomalies test={int(y_test.sum())}")
        return X_inliers, X_test, y_test
    _loader.__name__ = f"load_synth_{scenario}"
    return _loader


DATASET_LOADERS = {
    # datasets of the submitted manuscript
    "unsw_backdoor":    (load_backdoor,          False),
    "kddcup99":         (load_kddcup99,          False),
    "annthyroid":       (load_thyroid,           False),
    "arrhythmia":       (load_arrhythmia,        False),
    "satellite":        (load_satellite,         False),
    "cardiotocography": (load_cardiotocography,  False),
    "cardiotocography_openml": (load_cardiotocography_openml, False),
    # added in the revision (ADBench, pinned files)
    "musk":             (load_musk,              False),
    "census":           (load_census,            False),
    "fraud":            (load_fraud,             False),
    # optional ADBench extras
    "speech":           (load_speech,            False),
    "internetads":      (load_internetads,       False),
    # controlled synthetic scenarios (synthetic.py)
    "synth_shift":      (_make_synthetic_loader("shift"),    False),
    "synth_manifold":   (_make_synthetic_loader("manifold"), False),
    "synth_corr":       (_make_synthetic_loader("corr"),     False),
    "synth_tail":       (_make_synthetic_loader("tail"),     False),
}


def run_named(name, n_trials_vae=30, n_trials_copula=20, baselines=None,
              n_splits=1, tune="fixed", ablation=True, plots=True):
    """Run a registered dataset (see run_dataset_multisplit)."""
    return run_dataset_multisplit(name, n_splits=n_splits, tune=tune,
                                  n_trials_vae=n_trials_vae,
                                  n_trials_copula=n_trials_copula,
                                  baselines=baselines, ablation=ablation, plots=plots)


def _parse_args(argv=None):
    import argparse
    ap = argparse.ArgumentParser(
        description="Benchmark VAE + copulas. Exemplos:\n"
                    "  python runner.py musk\n"
                    "  python runner.py musk census --quick\n"
                    "  python runner.py satellite --n-splits 10 --refit-seeds 2\n"
                    "  python runner.py unsw_backdoor --trials-vae 10 --trials-copula 10 "
                    "--refit-seeds 5 --baselines iforest copod ecod",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", default=["unsw_backdoor"],
                    help=f"Um ou mais de: {', '.join(DATASET_LOADERS)}")
    ap.add_argument("--quick", action="store_true",
                    help="Teste rápido: 5 trials por etapa, 3 sementes de refit, "
                         "1 semente no Optuna e baselines iforest/copod/ecod/deepsvdd.")
    ap.add_argument("--trials-vae", type=int, default=None, help="Trials do Estágio 1 (padrão 30).")
    ap.add_argument("--trials-copula", type=int, default=None, help="Trials do Estágio 2 por família (padrão 20).")
    ap.add_argument("--refit-seeds", type=int, default=None, help="Número de sementes de refit (padrão 20).")
    ap.add_argument("--optuna-seeds", type=int, default=None, help="Sementes por trial do Optuna (padrão 3).")
    ap.add_argument("--baselines", nargs="*", default=None,
                    help=f"Baselines a rodar (padrão: {', '.join(DEFAULT_BASELINES)}). "
                         f"Opções: {', '.join(BASELINE_LABELS)}")
    ap.add_argument("--device", choices=["cuda", "cpu"], default=None,
                    help="Padrão: cuda se disponível, senão cpu.")
    ap.add_argument("--objective", choices=["ap", "auc"], default=None,
                    help=f"Métrica otimizada pelo Optuna nos dois estágios (padrão {OBJECTIVE_METRIC}).")
    ap.add_argument("--n-splits", type=int, default=1,
                    help="Número de splits estratificados (split 0 = split do artigo). "
                         "Rodada final: 10. Padrão 1.")
    ap.add_argument("--tune", choices=["fixed", "each", "once"], default="fixed",
                    help="fixed (padrão): conjunto de ajuste de 15%% separado antes de "
                         "tudo, Optuna uma vez, 85%% reamostrados em cada split. "
                         "each: Optuna em todo split (protocolo do artigo, caro). "
                         "once: Optuna só no split 0 (otimista, evite).")
    ap.add_argument("--pca", choices=["auto", "always"], default="auto",
                    help="auto (padrão): cópula sem PCA quando d <= 64, com PCA acima. "
                         "always: PCA em todo dataset (versão submetida).")
    ap.add_argument("--gate", choices=["off", "tuned"], default="off",
                    help="off (padrão): s = (r_z + ω c_z)/(1 + ω), ω ∈ [0, 2]. "
                         "tuned: gate da versão submetida, ω ∈ [0,3; 2].")
    ap.add_argument("--no-ablation", action="store_true", help="Não roda a ablação.")
    ap.add_argument("--no-plots", action="store_true", help="Não gera figuras.")
    ap.add_argument("--list", action="store_true", help="Lista datasets e baselines e sai.")
    return ap.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    if args.list:
        print("Datasets: ", ", ".join(DATASET_LOADERS))
        print("Baselines:", ", ".join(BASELINE_LABELS))
        raise SystemExit(0)

    unknown = [n for n in args.datasets if n not in DATASET_LOADERS]
    if unknown:
        raise SystemExit(f"Dataset(s) desconhecido(s): {unknown}. "
                         f"Opções: {list(DATASET_LOADERS)}")
    if args.baselines is not None:
        bad = [b for b in args.baselines if b not in BASELINE_LABELS]
        if bad:
            raise SystemExit(f"Baseline(s) desconhecido(s): {bad}. "
                             f"Opções: {list(BASELINE_LABELS)}")

    trials_vae, trials_cop, baselines = 30, 20, args.baselines
    if args.quick:
        trials_vae, trials_cop = 5, 5
        BENCHMARK_BASE.update(refit_seeds=tuple(range(3)), optuna_seeds=(0,))
        if baselines is None:
            baselines = ["iforest", "copod", "ecod", "deepsvdd"]
    if args.trials_vae is not None:
        trials_vae = args.trials_vae
    if args.trials_copula is not None:
        trials_cop = args.trials_copula
    if args.refit_seeds is not None:
        BENCHMARK_BASE["refit_seeds"] = tuple(range(args.refit_seeds))
    if args.optuna_seeds is not None:
        BENCHMARK_BASE["optuna_seeds"] = tuple(range(args.optuna_seeds))
    BENCHMARK_BASE["device"] = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.objective is not None:
        OBJECTIVE_METRIC = args.objective
    PCA_POLICY = args.pca
    GATE_POLICY = args.gate

    print(f"[config] pca={PCA_POLICY} (no PCA when d <= {NO_PCA_MAX_D}) | "
          f"gate={GATE_POLICY} (omega >= {OMEGA_MIN if GATE_POLICY == 'off' else 0.3}) | datasets={args.datasets} | trials VAE/cópula={trials_vae}/{trials_cop} | "
          f"refit_seeds={len(BENCHMARK_BASE['refit_seeds'])} | "
          f"optuna_seeds={len(BENCHMARK_BASE['optuna_seeds'])} | "
          f"device={BENCHMARK_BASE['device']} | objective={OBJECTIVE_METRIC} | "
          f"splits={args.n_splits} (tune={args.tune}) | ablation={not args.no_ablation} | "
          f"baselines={baselines or list(DEFAULT_BASELINES)}")

    for name in args.datasets:
        run_named(name, n_trials_vae=trials_vae, n_trials_copula=trials_cop,
                  baselines=baselines, n_splits=args.n_splits, tune=args.tune,
                  ablation=not args.no_ablation, plots=not args.no_plots)
    print("\nPara as tabelas entre datasets: python analyze_results.py")
