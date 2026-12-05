"""
residual_diagnostics.py — how much dependence is there for the copula to model?

For each dataset already run with the "fixed" protocol, rebuilds split 0,
refits the VAE with the stored hyperparameters (seed 0) and measures, on the
training residuals of normal data (x − x̂):

    tau_raw          mean |Kendall τ| over pairs of residual coordinates
    tail_raw         mean excess joint-tail probability over a Gaussian copula
                     with the same τ (q = 0.95, both tails averaged):
                     λ̂(q) − λ_Gauss(q); > 0 means heavier joint tails
    tau_pca_<mode>   same, on what the copula of <mode> actually sees: the PCA
    tail_pca_<mode>  scores (n_pca_components from that mode's parameters), or
                     the raw residuals when that mode has no PCA
    frac_discrete    share of input features with ≤ 10 distinct values
    n, d             training normals and input dimension

PCA scores are uncorrelated by construction, so tau_pca measures only the
rank dependence left after the linear rotation; tail_pca measures the tail
dependence left. These are the quantities the copula can exploit.

Writes results/<dataset>/residual_diagnostics.json, read by analyze_results.py.

Usage (from the project root, same place as runner.py runs):
    uv run python vae-copula-anomaly/residual_diagnostics.py            # all
    uv run python vae-copula-anomaly/residual_diagnostics.py satellite  # subset
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runner as R  # noqa: E402

HYBRIDS = ["hybrid_gauss", "hybrid_t", "hybrid_skew_normal", "hybrid_skew_t"]


# ─────────────────────────────────────────────────────────────────────────────
# Dependence measures
# ─────────────────────────────────────────────────────────────────────────────

def _pairs(d, max_pairs, rng):
    allp = [(i, j) for i in range(d) for j in range(i + 1, d)]
    if len(allp) <= max_pairs:
        return allp
    idx = rng.choice(len(allp), size=max_pairs, replace=False)
    return [allp[k] for k in idx]


def _pseudo_obs(x):
    return (stats.rankdata(x) - 0.5) / len(x)


def _gauss_joint_tail(rho, q):
    """P(U > q, V > q) / (1 − q) under a Gaussian copula with correlation rho."""
    z = stats.norm.ppf(q)
    cov = [[1.0, rho], [rho, 1.0]]
    both_below = stats.multivariate_normal(mean=[0, 0], cov=cov).cdf([z, z])
    p = 1.0 - 2.0 * q + both_below
    return p / (1.0 - q)


def dependence_summary(Z, q=0.95, max_n=3000, max_pairs=300, seed=0):
    """Mean |τ| and mean tail excess over a Gaussian copula, over pairs of columns."""
    rng = np.random.default_rng(seed)
    Z = np.asarray(Z, dtype=float)
    if len(Z) > max_n:
        Z = Z[rng.choice(len(Z), size=max_n, replace=False)]
    keep = np.std(Z, axis=0) > 1e-12
    Z = Z[:, keep]
    if Z.shape[1] < 2:
        return np.nan, np.nan
    taus, excess = [], []
    for i, j in _pairs(Z.shape[1], max_pairs, rng):
        tau = stats.kendalltau(Z[:, i], Z[:, j]).statistic
        if not np.isfinite(tau):
            continue
        u, v = _pseudo_obs(Z[:, i]), _pseudo_obs(Z[:, j])
        if tau < 0:                       # align so that co-movement is positive
            v = 1.0 - v
        lam_up = np.mean((u > q) & (v > q)) / (1 - q)
        lam_lo = np.mean((u < 1 - q) & (v < 1 - q)) / (1 - q)
        rho = np.sin(np.pi * abs(tau) / 2)
        excess.append(0.5 * (lam_up + lam_lo) - _gauss_joint_tail(rho, q))
        taus.append(abs(tau))
    return float(np.mean(taus)), float(np.mean(excess))


# ─────────────────────────────────────────────────────────────────────────────
# Rebuild split 0 and the VAE residuals
# ─────────────────────────────────────────────────────────────────────────────

def split0_train(name):
    X_all, y_all = R.load_xy(name)
    X_rest, _, y_rest, _ = train_test_split(
        X_all, y_all, test_size=R.TUNING_FRAC, stratify=y_all,
        random_state=R.TUNING_SEED)
    frac = R.HOLDOUT_FRAC / (1.0 - R.TUNING_FRAC)
    X_tr, _, _ = R._split_and_impute(X_rest, y_rest, test_size=frac,
                                     seed=R.SPLIT_LOADER_SEED0)
    return X_tr


def vae_residuals(params, X_tr, device):
    p = {k: v for k, v in params.items() if not isinstance(v, str)}
    det = R.make_detector(p, "vae", device=device)
    det.random_state = 0
    det.fit(X_tr)
    X_np = det._preprocess_transform(det._to_dataframe(X_tr))
    out = []
    det.model_.eval()
    with torch.no_grad():
        for k in range(0, len(X_np), 4096):
            xb = torch.tensor(X_np[k:k + 4096], dtype=torch.float32, device=det.device)
            x_rec, _, _ = det.model_.reconstruct_deterministic(xb)
            out.append((xb - x_rec).cpu().numpy())
    return np.vstack(out)


def diagnose(name, device):
    root = R.BASE_RESULTS / name
    meta = json.loads((root / "meta.json").read_text())
    if meta.get("tune") != "fixed":
        print(f"[skip] {name}: protocol {meta.get('tune')!r} (needs 'fixed')")
        return None
    bp = meta["splits"][0]["best_params"]
    X_tr = split0_train(name)
    frac_disc = float(np.mean([len(np.unique(X_tr[:, j])) <= 10
                               for j in range(X_tr.shape[1])]))
    print(f"[diag] {name}: n={len(X_tr)} d={X_tr.shape[1]} — fitting VAE...")
    Rz = vae_residuals(bp["vae"], X_tr, device)

    out = {"dataset": name, "n": int(len(X_tr)), "d": int(X_tr.shape[1]),
           "frac_discrete": frac_disc}
    out["tau_raw"], out["tail_raw"] = dependence_summary(Rz)
    for m in HYBRIDS:
        if m not in bp:
            continue
        nc = bp[m].get("n_pca_components")
        if nc is None or (isinstance(nc, str) and nc.lower() == "none"):
            # copula fitted on all residual coordinates (no PCA): what it
            # sees is the raw residual dependence
            out[f"n_pca_{m}"] = None
            out[f"tau_pca_{m}"], out[f"tail_pca_{m}"] = out["tau_raw"], out["tail_raw"]
            continue
        if isinstance(nc, str):
            continue
        nc = int(min(int(nc), Rz.shape[1], len(Rz) - 1))
        S = PCA(n_components=nc, svd_solver="full").fit_transform(Rz)
        out[f"n_pca_{m}"] = nc
        out[f"tau_pca_{m}"], out[f"tail_pca_{m}"] = dependence_summary(S)
    (root / "residual_diagnostics.json").write_text(json.dumps(out, indent=2))
    print("       " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                for k, v in out.items() if k != "dataset"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    names = args.datasets or sorted(
        p.name for p in R.BASE_RESULTS.iterdir()
        if p.is_dir() and (p / "meta.json").exists())
    for name in names:
        if name not in R.DATASET_LOADERS:
            print(f"[skip] {name}: not a registered dataset (renamed folder?)")
            continue
        try:
            diagnose(name, args.device)
        except Exception as e:  # keep going over the other datasets
            print(f"[error] {name}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
