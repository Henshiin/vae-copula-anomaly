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
Edit the __main__ block at the bottom to select a dataset and output
directory, then run:

    python runner.py
"""
import time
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
from scipy.stats import ttest_rel, wilcoxon as scipy_wilcoxon

optuna.logging.set_verbosity(optuna.logging.WARNING)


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
    n_pca  = params.get("n_pca_components", None)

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
        score_gate_q     = float(params.get("score_gate_q", 0.70)),
        score_gate_steep = float(params.get("score_gate_steep", 5.0)),  # V3-1
        score_use_robust = bool(params.get("score_use_robust", True)),
        random_state     = int(params.get("random_state", 0)),
        verbose          = int(verbose),
        device           = device,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Section 5 — Cross-validation for Optuna
# ─────────────────────────────────────────────────────────────────────────────

def eval_cv_auc(params, mode, X_all, y_all, cv,
                seed_list=(0, 1, 2), device=None,
                catch_exceptions=True, min_folds=1,
                verbose_folds=False):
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
                aucs.append(float(roc_auc_score(y_te, scores)))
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
def refit_holdout_shared_vae(
    best_params_by_mode,
    X_train_inliers, X_holdout, y_holdout,
    seeds=tuple(range(20)),
    device=None,
    recall_fracs=(0.01, 0.05, 0.10),
):
    """
    Paired refit: for each seed, train the VAE once and reuse its weights
    across all hybrid modes via refit_copula_only().

    This guarantees that r_z is numerically identical across modes for the
    same seed, so any performance difference between 'recon' and 'hybrid'
    reflects the copula component alone. Required for a methodologically
    sound paired Wilcoxon test.

    Parameters
    ----------
    best_params_by_mode : dict
        {'vae': params_vae, 'hybrid_gauss': params_g, ...}
        All modes share the same VAE hyperparameters and differ only in
        copula and gate hyperparameters.
    X_train_inliers : ndarray
    X_holdout : ndarray
    y_holdout : ndarray
    seeds : sequence of int
    device : str or None
    recall_fracs : tuple of float

    Returns
    -------
    payloads : dict
        {mode: {'best_params': ..., 'refit': {...}}}
    """
    y_holdout = np.asarray(y_holdout).astype(int)
    modes     = list(best_params_by_mode.keys())

    # Initialise per-mode collectors.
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

    # Main loop: each seed trains the VAE once.
    for s in seeds:
        # 1) Train the VAE once with the 'vae' mode hyperparameters.
        params_vae = dict(best_params_by_mode["vae"])
        params_vae["random_state"]  = int(s)
        params_vae["contamination"] = float(np.mean(y_holdout))
        params_vae["device"]        = device

        det = make_detector(params_vae, mode="vae", device=device, verbose=0)
        det.fit(X_train_inliers)

        # 2) Evaluate all modes reusing the same trained VAE.
        for mode in modes:
            params = dict(best_params_by_mode[mode])
            params["random_state"]  = int(s)
            params["contamination"] = float(np.mean(y_holdout))
            params["device"]        = device

            if mode == "vae":
                # Reconstruction-only mode — no copula needed.
                det.refit_copula_only(
                    X_train_inliers,
                    new_copula_model=None,
                    new_score_mode="recon",
                )
            else:
                # Build the corresponding copula instance via make_detector.
                tmp_det = make_detector(params, mode=mode, device=device, verbose=0)
                new_cop = tmp_det.copula_model
                det.refit_copula_only(
                    X_train_inliers,
                    new_copula_model=new_cop,
                    new_score_mode="hybrid",
                    new_score_alpha=params.get("score_alpha"),
                    new_score_gate_q=params.get("score_gate_q"),
                    new_score_gate_steep=params.get("score_gate_steep"),
                )
                del tmp_det

            parts      = det.decision_parts(X_holdout)
            scores_rz  = parts["rz"]
            scores_cop = parts.get("copula")
            scores_hyb = parts.get("hybrid")

            m_recon = metrics_pack(y_holdout, scores_rz, recall_fracs=recall_fracs)
            per_mode[mode]["recon_auc_list"].append(m_recon["auc"])
            per_mode[mode]["recon_ap_list"].append(m_recon["ap"])
            for f in recall_fracs:
                per_mode[mode]["recon_rec_lists"][f].append(
                    m_recon[f"recall@{int(round(100*f))}%"])

            if scores_cop is None or scores_hyb is None:
                for key in ("cop_auc_list", "cop_ap_list",
                            "hyb_auc_list", "hyb_ap_list", "gain_auc_list",
                            "gate_rate_norm_list", "gate_rate_anom_list",
                            "corr_recon_copula_list"):
                    per_mode[mode][key].append(np.nan)
                for f in recall_fracs:
                    per_mode[mode]["hyb_rec_lists"][f].append(np.nan)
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
            per_mode[mode]["gate_rate_norm_list"].append(
                float(np.mean(gate[y_holdout == 0])) if np.any(y_holdout == 0) else np.nan)
            per_mode[mode]["gate_rate_anom_list"].append(
                float(np.mean(gate[y_holdout == 1])) if np.any(y_holdout == 1) else np.nan)

            r = scores_rz.astype(float)
            c = (parts["cz"].astype(float) if parts.get("cz") is not None
                 else np.full_like(r, np.nan))
            corr = float(np.corrcoef(r, c)[0, 1]) if (np.std(r) > 1e-12 and np.std(c) > 1e-12) else np.nan
            per_mode[mode]["corr_recon_copula_list"].append(corr)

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

    return payloads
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
    "iforest": "#8172B2",
    "lof":     "#C44E52",
    "ae":      "#64B5CD",
}
BASELINE_LABELS = {
    "iforest": "Isolation Forest",
    "lof":     "LOF",
    "ae":      "AE simples",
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

def _load_adbench_openml(name, openml_id, normal_label,
                          cache_key, test_size=0.30, seed=42):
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

    X_df = df.drop(columns=[tcol]).apply(pd.to_numeric, errors="coerce")
    X_df = X_df.replace([np.inf, -np.inf], np.nan)
    X    = X_df.values.astype(np.float32)

    print(f"[loader] {name}: shape={X.shape} | outlier_rate={rate:.4f}")
    X_inliers, X_test, y_test = _split_and_impute(X, y_bin, test_size, seed)
    print(f"[loader] {name}: inliers={X_inliers.shape} | test={X_test.shape} | "
          f"outlier_rate_test={float(np.mean(y_test)):.4f}")
    return X_inliers, X_test, y_test


def load_thyroid(seed=42, test_size=0.30):
    return _load_adbench_openml("Annthyroid", 40, normal_label=3,
                                 cache_key="thyroid",
                                 test_size=test_size, seed=seed)


def load_arrhythmia(seed=42, test_size=0.30):
    return _load_adbench_openml("Arrhythmia", 5, normal_label=1,
                                 cache_key="arrhythmia",
                                 test_size=test_size, seed=seed)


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
    return _load_adbench_openml("cardiotocography", 1466, normal_label=1,
                                 cache_key="cardio",
                                 test_size=test_size, seed=seed)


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


def run_baselines(X_train_inliers, X_test, y_test, seeds, device="cuda"):
    """
    Run the three external baselines with the same seeds used for VAE refit.

    Returns
    -------
    dict
        {baseline_name: {auc_mean, auc_std, ap_mean, ap_std, ...}}
    """
    baselines = {
        "iforest": _IForestBaseline(),
        "lof":     _LOFBaseline(),
        "ae":      _AEBaseline(device=device),
    }
    results = {}
    for bname, bl in baselines.items():
        print(f"  [baseline] {BASELINE_LABELS[bname]}...", end=" ")
        try:
            scores_list = bl.fit_predict_seeds(X_train_inliers, X_test, seeds)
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

            results[bname] = dict(
                auc_mean=auc_m,  auc_std=auc_s,
                ap_mean=ap_m,    ap_std=ap_s,
                rec1_mean=r1_m,  rec1_std=r1_s,
                rec5_mean=r5_m,  rec5_std=r5_s,
                rec10_mean=r10_m,rec10_std=r10_s,
                scores_list=scores_list,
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
                              'beta', 'n_pca_components', 'cop_eps_corr'],
        'hybrid_t':          ['score_alpha', 'score_gate_q', 'score_gate_steep',
                              'beta', 't_df', 'n_pca_components', 'cop_eps_corr'],
        'hybrid_skew_normal':['score_alpha', 'score_gate_q', 'score_gate_steep',
                              'beta', 'n_pca_components', 'cop_eps_corr',
                              'estimate_alpha'],
        'hybrid_skew_t':     ['score_alpha', 'score_gate_q', 'score_gate_steep',
                              'beta', 't_df', 'n_pca_components', 'cop_eps_corr',
                              'estimate_alpha'],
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


def make_objective_vae(X_all, y_all, cv, device, seed_list, n_features):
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
            min_folds=1, verbose_folds=False,
        )
        if not np.isfinite(mean_auc):
            raise optuna.TrialPruned("CV returned NaN.")
        return float(mean_auc - 0.20 * std_split - 0.10 * std_seed)
    return objective


def make_objective_copula(vae_base_params, mode, X_all, y_all, cv,
                           device, seed_list, n_features,
                           image_dataset=False):
    """
    Stage 2 Optuna objective: tune copula and gate hyperparameters with VAE frozen.

    score_gate_steep ∈ [1, 20] is included in the search space, replacing
    the previously hardcoded value of 5.

    Parameters
    ----------
    vae_base_params : dict
        Fixed VAE hyperparameters from Stage 1.
    mode : str
    image_dataset : bool
        If True, enforces n_pca >= 16 and score_alpha <= 1.0.
    """
    mode_l = str(mode).strip().lower()

    def objective(trial):
        beta         = trial.suggest_float("beta",         0.001, 0.5,  log=True)
        score_alpha  = trial.suggest_float("score_alpha",  0.3,   1.0 if image_dataset else 2.0)
        score_gate_q = trial.suggest_float("score_gate_q", 0.50,  0.95)
        # Gate steepness controls the sharpness of the sigmoid transition.
        score_gate_steep = trial.suggest_float("score_gate_steep", 1.0, 20.0)
        cop_eps_corr = trial.suggest_float("cop_eps_corr", 1e-5,  1e-1, log=True)
        t_df         = trial.suggest_float("t_df", 3.0, 30.0) if "t" in mode_l else 8.0

        # α estimation method for skew copulas.
        if "skew" in mode_l:
            estimate_alpha = trial.suggest_categorical("estimate_alpha", ["moments", "mle"])
        else:
            estimate_alpha = "mle"

        pca_min = 16 if image_dataset else int(vae_base_params.get("latent_dim", 8))
        pca_max = min(n_features, 32)
        pca_max = max(pca_min, pca_max)
        n_pca   = trial.suggest_int("n_pca_components", pca_min, pca_max)

        params = dict(vae_base_params)
        params.update(dict(
            beta=beta,
            warmup_epochs=max(1, int(round(params.get("epoch_num", 30) * 0.10))),
            score_alpha=score_alpha,
            score_gate_q=score_gate_q,
            score_gate_steep=score_gate_steep,   # B3
            cop_eps_corr=cop_eps_corr,
            cop_eps_marg=1e-6,
            t_df=t_df,
            estimate_alpha=estimate_alpha,
            n_pca_components=n_pca,
            contamination=0.1,
            random_state=0,
        ))

        mean_auc, std_split, std_seed = eval_cv_auc(
            params, mode=mode_l, X_all=X_all, y_all=y_all,
            cv=cv, seed_list=seed_list, device=device,
            min_folds=1, verbose_folds=False,
        )
        if not np.isfinite(mean_auc):
            raise optuna.TrialPruned("CV returned NaN.")
        return float(mean_auc - 0.20 * std_split - 0.10 * std_seed)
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
):
    """
    Full benchmark with two-stage Optuna optimisation.

    Stage 1: tune VAE architecture (n_trials_vae trials).
    Stage 2: freeze VAE, tune copula and gate per mode (n_trials_copula trials).

    All modes share the same VAE weights, so auc_recon is identical across
    modes and any improvement is attributable to the copula component alone.
    """
    import time
    t0         = time.time()
    n_features = X_train_inliers.shape[1]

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

    # ── Estágio 1: otimizar VAE ───────────────────────────────────────────────
    print(f"\n{'='*60}\n  STAGE 1 — VAE optimisation ({n_trials_vae} trials)\n{'='*60}")

    pruner_s1 = (optuna.pruners.NopPruner() if pruner_type == "none"
                 else optuna.pruners.MedianPruner(
                     n_startup_trials=max(3, int(0.15 * n_trials_vae))))

    study_vae = optuna.create_study(direction="maximize", pruner=pruner_s1)
    study_vae.optimize(
        make_objective_vae(X_val, y_val, cv, device, optuna_seeds, n_features),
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
    # Collect best_params for all modes before running the paired refit.
    best_params_by_mode = {}
    studies_by_mode     = {}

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
            study_cop = optuna.create_study(direction="maximize", pruner=pruner_s2)
            study_cop.optimize(
                make_objective_copula(
                    vae_base_params, mode=mode,
                    X_all=X_val, y_all=y_val, cv=cv,
                    device=device, seed_list=optuna_seeds,
                    n_features=n_features,
                    image_dataset=image_dataset,
                ),
                n_trials=int(n_trials_copula),
                callbacks=[_make_trial_callback(mode)]
            )
            complete_cop = study_cop.get_trials(
                states=(optuna.trial.TrialState.COMPLETE,))
            if not complete_cop:
                warnings.warn(ff"[{mode}] All copula trials pruned — falling back to defaults.")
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
            # safe fallback if all trials were pruned
            if best_params.get("n_pca_components") is None:
                pca_min = 16 if image_dataset else int(vae_base_params.get("latent_dim", 8))
                best_params["n_pca_components"] = min(pca_min, n_features)
            study_used = study_cop

        best_params_by_mode[mode] = best_params
        studies_by_mode[mode]     = study_used

    # ── Paired refit with shared VAE weights ─────────────────────────────────
    print(f"\n{'='*60}\n  PAIRED REFIT — {len(refit_seeds)} seeds "
          f"with shared VAE\n{'='*60}")
    shared_payloads = refit_holdout_shared_vae(
        best_params_by_mode=best_params_by_mode,
        X_train_inliers=X_train_inliers,
        X_holdout=X_holdout, y_holdout=y_holdout,
        seeds=refit_seeds, device=device, recall_fracs=recall_fracs,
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
    return {
        "payloads": payloads,
        "df_tests": df_tests,
        "X_holdout": X_holdout,
        "y_holdout": y_holdout,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_roc_pr(payloads, X_train_inliers, X_test, y_test,
                split_seed, out_dir, dataset_name):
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
                      split_seed, out_dir, dataset_name, lang):
    """Generate and save the r_z vs c_z scatter figure in the specified language."""
    from scipy.stats import spearmanr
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
                        split_seed, out_dir, dataset_name):
    """Scatter r_z vs c_z by class — saves PT and EN versions."""
    _make_scatter_fig(payloads, X_train_inliers, X_test, y_test,
                      split_seed, out_dir, dataset_name, lang="pt")
    _make_scatter_fig(payloads, X_train_inliers, X_test, y_test,
                      split_seed, out_dir, dataset_name, lang="en")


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
    for bname in ("iforest", "lof", "ae"):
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
        + [BASELINE_COLORS[b] for b in ("iforest", "lof", "ae")
           if b in baseline_results and baseline_results[b]]
    )
    # align lengths
    n = len(methods)
    all_colors = all_colors[:n]

    x = np.arange(n)
    w = 0.6

    for _bl_lang, _bl_suffix in [("pt", ""), ("en", "_en")]:
        _BL = PLOT_LABELS[_bl_lang]
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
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

def save_csvs(df_summary, df_tests, out_dir):
    df_summary.to_csv(out_dir / "metrics_summary.csv", index=False)
    df_tests[df_tests["is_primary"]].to_csv(
        out_dir / "tests_primary.csv", index=False)
    df_tests[~df_tests["is_primary"]].to_csv(
        out_dir / "tests_secondary.csv", index=False)
    print("  [saved] CSVs")


def run_dataset(name, X_train_inliers, X_test, y_test,
                n_trials_vae=30, n_trials_copula=20,
                image_dataset=False):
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
    )

    df_summary = make_summary_df(res["payloads"])
    df_tests   = res["df_tests"]
    df_summary.insert(0, "dataset", name)
    df_tests.insert(0,   "dataset", name)

    # — append baseline rows to summary
    bl_rows = []
    for bname, br in baseline_res.items():
        if not br: continue
        bl_rows.append({
            "dataset": name, "mode": bname,
            "auc_recon_mean": br.get("auc_mean"), "auc_recon_std": br.get("auc_std"),
            "ap_recon_mean":  br.get("ap_mean"),  "ap_recon_std":  br.get("ap_std"),
            "rec@1%_rz_mean": br.get("rec1_mean"),"rec@5%_rz_mean": br.get("rec5_mean"),
            "rec@10%_rz_mean":br.get("rec10_mean"),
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
# Entry point — edit the loader call and dataset name to run a different dataset.
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import pandas as pd

    X_tr, X_te, y_te = load_backdoor()

    res, df_summary, df_tests = run_dataset(
        name            = "unsw_backdoor",
        X_train_inliers = X_tr,
        X_test          = X_te,
        y_test          = y_te,
        n_trials_vae    = 30,
        n_trials_copula = 20,
        image_dataset   = False,
    )

    with pd.option_context("display.float_format", "{:.4f}".format,
                           "display.max_columns", 30):
        print(df_summary.to_string(index=False))
    print("\nResults saved to:", BASE_RESULTS / "unsw_backdoor")
