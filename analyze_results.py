"""
analyze_results.py — cross-dataset tables for the revision.

Reads results/<dataset>/{runs.csv, tests_splits.csv, ablation.csv, meta.json}
written by runner.py and produces, in results/_analysis/:

    table_ap.{csv,md,tex}          AP, mean ± sd over splits; VAE, hybrids, baselines
    table_recall1.{csv,md,tex}     Recall@1%, same layout
    tests_hybrids.{csv,md}         split-level tests of each hybrid vs VAE
    tests_baselines.{csv,md}       split-level tests of each baseline vs VAE
    rho_by_config.{csv,md}         ρ_P on train / val / val∩gate / holdout with
                                   bootstrap CIs, next to ΔAP, per dataset × family
    rho_diagnostic.{csv,md}        sign(ρ_P) × sign(ΔAP) tables and Spearman
                                   correlations, for each ρ_P set
    ablation.{csv,md}              ΔAP of each ablation variant vs the full score
    timing.{csv,md}                fit / inference times and Optuna minutes
    datasets.{csv,md,tex}          sizes and anomaly counts per partition
    family_counts.{csv,md}         significant gains / losses per family
    rho_within.{csv,md}            ρ_P vs ΔAP across splits within each dataset ×
                                   family (removes the family effect on ρ_P)
    residual_diag.{csv,md}         residual dependence per dataset (needs
                                   residual_diagnostics.py), copula-only lift
    residual_diag_tests.{csv,md}   Spearman across datasets: ΔAP vs diagnostics
    report.md                      everything above in one file

Usage:
    python analyze_results.py                 # all datasets under results/
    python analyze_results.py satellite musk  # a subset
    python analyze_results.py --alpha 0.05 --results results
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu

HYBRIDS = ["hybrid_gauss", "hybrid_t", "hybrid_skew_normal", "hybrid_skew_t"]
FAMILY = {"hybrid_gauss": "Gaussian", "hybrid_t": "Student-t",
          "hybrid_skew_normal": "skew-normal", "hybrid_skew_t": "skew-t"}
BASELINES = ["iforest", "lof", "ae", "copod", "ecod", "deepsvdd", "icl", "dif", "neutral"]
BASELINE_LABEL = {"iforest": "IForest", "lof": "LOF", "ae": "AE", "copod": "COPOD",
                  "ecod": "ECOD", "deepsvdd": "DeepSVDD", "icl": "ICL", "dif": "DIF",
                  "neutral": "NeuTraL"}
RHO_SETS = {"rho_train": "train inliers", "rho_val": "validation (unlabelled)",
            "rho_val_gated": "validation, gate open", "rho_hold": "mixed holdout"}


# ─────────────────────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────────────────────

def load(results_dir: Path, names=None):
    runs, tests, abl, meta = [], [], [], {}
    for d in sorted(p for p in results_dir.iterdir() if p.is_dir() and not p.name.startswith("_")):
        if names and d.name not in names:
            continue
        if not (d / "runs.csv").exists():
            continue
        runs.append(pd.read_csv(d / "runs.csv"))
        if (d / "tests_splits.csv").exists():
            tests.append(pd.read_csv(d / "tests_splits.csv"))
        if (d / "ablation.csv").exists() and (d / "ablation.csv").stat().st_size > 1:
            try:
                abl.append(pd.read_csv(d / "ablation.csv"))
            except pd.errors.EmptyDataError:
                pass
        if (d / "meta.json").exists():
            meta[d.name] = json.loads((d / "meta.json").read_text())
    if not runs:
        raise SystemExit(f"No runs.csv found under {results_dir}.")
    cat = lambda xs: pd.concat(xs, ignore_index=True) if xs else pd.DataFrame()
    return cat(runs), cat(tests), cat(abl), meta


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def split_means(runs, cols):
    """Mean over refit seeds within each (dataset, split, method)."""
    cols = [c for c in cols if c in runs.columns]
    return runs.groupby(["dataset", "split", "method"])[cols].mean().reset_index()


def boot_ci(x, n_boot=2000, alpha=0.05, seed=0):
    x = np.asarray(x, dtype=float); x = x[np.isfinite(x)]
    if x.size < 2:
        return (float(x.mean()) if x.size else np.nan), np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = np.array([rng.choice(x, x.size, replace=True).mean() for _ in range(n_boot)])
    return float(x.mean()), float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def fmt(m, s, d=3):
    if not np.isfinite(m):
        return "—"
    return f"{m:.{d}f} ± {s:.{d}f}" if np.isfinite(s) else f"{m:.{d}f}"


def write(df, out: Path, stem, md=True, tex=False, index=False, caption=""):
    df.to_csv(out / f"{stem}.csv", index=index)
    text = ""
    if md:
        text = df.to_markdown(index=index)
        (out / f"{stem}.md").write_text(text + "\n")
    if tex:
        body = df.to_latex(index=index, escape=False)
        (out / f"{stem}.tex").write_text(
            f"% {caption}\n% ↑/↓: significant gain/loss vs VAE (split-level Wilcoxon, Holm); ≈: significant but |ΔAP| < MIN_EFFECT\n"
            + body.replace("↑", r"$^{\uparrow}$").replace("↓", r"$^{\downarrow}$").replace("≈", r"$^{\approx}$")
                  .replace("±", r"$\pm$").replace("—", "--"))
    return text


# ─────────────────────────────────────────────────────────────────────────────
# Tables
# ─────────────────────────────────────────────────────────────────────────────

MIN_EFFECT = 0.005   # |Δ| below this is reported as practically null, even if significant


def _label(p, delta, alpha):
    if not (np.isfinite(p) and p < alpha):
        return "n.s."
    if abs(delta) < MIN_EFFECT:
        return "negligible"
    return "gain" if delta > 0 else "loss"


def metric_table(runs, tests, metric, alpha):
    sm = split_means(runs, [metric])
    agg = sm.groupby(["dataset", "method"])[metric].agg(["mean", "std"]).reset_index()
    sig = {}
    if not tests.empty:
        t = tests[tests["metric"] == metric]
        for r in t.itertuples():
            lab = _label(r.p_holm, r.delta_mean, alpha)
            if lab != "n.s.":
                sig[(r.dataset, r.method)] = {"gain": "↑", "loss": "↓", "negligible": "≈"}[lab]
    order = ["vae"] + HYBRIDS + [b for b in BASELINES if b in set(agg["method"])]
    rows = []
    for ds in sorted(agg["dataset"].unique()):
        row = {"dataset": ds}
        a = agg[agg["dataset"] == ds].set_index("method")
        for m in order:
            label = ("VAE" if m == "vae" else FAMILY.get(m, BASELINE_LABEL.get(m, m)))
            if m in a.index:
                row[label] = fmt(a.loc[m, "mean"], a.loc[m, "std"]) + sig.get((ds, m), "")
            else:
                row[label] = "—"
        rows.append(row)
    return pd.DataFrame(rows)


def tests_table(tests, kind, alpha):
    if tests.empty:
        return pd.DataFrame()
    t = tests[(tests["kind"] == kind) & (tests["is_primary"])].copy()
    t["method"] = t["method"].map(lambda m: FAMILY.get(m, BASELINE_LABEL.get(m, m)))
    t["result"] = [_label(p, d, alpha) for p, d in zip(t["p_holm"], t["delta_mean"])]
    cols = ["dataset", "method", "metric", "n_splits", "delta_mean", "delta_ci_lo",
            "delta_ci_hi", "prop_splits_gain", "p_wilcoxon", "p_holm",
            "p_nadeau_bengio", "p_holm_nb", "cohens_dz", "result"]
    return t[[c for c in cols if c in t.columns]].sort_values(["dataset", "metric", "method"]).round(4)


def rho_tables(runs, tests, alpha):
    hyb = runs[runs["method"].isin(HYBRIDS)]
    cols = [c for c in RHO_SETS if c in hyb.columns]
    sm = split_means(hyb, cols + ["ap"])
    vae = split_means(runs[runs["method"] == "vae"], ["ap"]).rename(columns={"ap": "ap_vae"})
    sm = sm.merge(vae[["dataset", "split", "ap_vae"]], on=["dataset", "split"], how="left")
    sm["d_ap"] = sm["ap"] - sm["ap_vae"]

    rows = []
    for (ds, m), g in sm.groupby(["dataset", "method"]):
        row = {"dataset": ds, "family": FAMILY[m], "n_splits": len(g)}
        for c in cols:
            mu, lo, hi = boot_ci(g[c])
            row[c] = round(mu, 3)
            row[f"{c}_ci"] = f"[{lo:.2f}, {hi:.2f}]" if np.isfinite(lo) else "—"
        row["delta_ap"] = round(float(g["d_ap"].mean()), 4)
        res = "n.s."
        if not tests.empty:
            t = tests[(tests["dataset"] == ds) & (tests["method"] == m) & (tests["metric"] == "ap")]
            if len(t):
                res = _label(t["p_holm"].iloc[0], t["delta_mean"].iloc[0], alpha)
        row["result"] = res
        rows.append(row)
    by_cfg = pd.DataFrame(rows)

    diag = []
    for c in cols:
        x = by_cfg[c].to_numpy(float); y = by_cfg["delta_ap"].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y, res = x[ok], y[ok], by_cfg.loc[ok, "result"].to_numpy()
        n = int(ok.sum())
        sp, pp = spearmanr(x, y) if n >= 3 else (np.nan, np.nan)
        sa, pa = spearmanr(x, np.abs(y)) if n >= 3 else (np.nan, np.nan)
        neg = x < 0
        sig = res != "n.s."
        diag.append({
            "rho_set": RHO_SETS[c], "n_configs": n,
            "spearman(rho, dAP)": round(float(sp), 3), "p": round(float(pp), 4),
            "spearman(rho, |dAP|)": round(float(sa), 3), "p_abs": round(float(pa), 4),
            # 2×2 over all configurations
            "rho<0 & dAP>0": int(np.sum(neg & (y > 0))), "rho<0 & dAP<=0": int(np.sum(neg & (y <= 0))),
            "rho>=0 & dAP>0": int(np.sum(~neg & (y > 0))), "rho>=0 & dAP<=0": int(np.sum(~neg & (y <= 0))),
            # 2×2 restricted to significant effects
            "sig: rho<0 & gain": int(np.sum(neg & sig & (y > 0))),
            "sig: rho<0 & loss": int(np.sum(neg & sig & (y <= 0))),
            "sig: rho>=0 & gain": int(np.sum(~neg & sig & (y > 0))),
            "sig: rho>=0 & loss": int(np.sum(~neg & sig & (y <= 0))),
        })
    return by_cfg, pd.DataFrame(diag)


RHO_THRESHOLDS = (-0.6, -0.4, -0.2, 0.0, 0.2, 0.4)


def rho_thresholds(by_cfg, thresholds=RHO_THRESHOLDS):
    """
    Threshold analysis of ρ_P (Reviewer 2, CW1).

    Decision rule: keep the copula when ρ_P < t. For each ρ_P set and each t,
    count how many significant gains, significant losses and other
    configurations the rule keeps. Threshold-free summary: AUC of −ρ_P for
    separating significant gains from all other configurations, and from
    significant losses only (Mann–Whitney, two-sided). Computed over all
    families and over the heavy-tailed families alone, since the sign of ρ_P
    is largely set by the family.
    """
    sets = [c for c in ("rho_train", "rho_val", "rho_hold") if c in by_cfg.columns]
    scopes = {"all families": by_cfg,
              "Student-t and skew-t": by_cfg[by_cfg["family"].isin(["Student-t", "skew-t"])]}
    sweep, auc_rows = [], []
    for scope, d in scopes.items():
        res = d["result"].to_numpy()
        gain, loss = res == "gain", res == "loss"
        for c in sets:
            x = d[c].to_numpy(float)
            ok = np.isfinite(x)
            for t in thresholds:
                keep = ok & (x < t)
                n_g, n_l = int(gain.sum()), int(loss.sum())
                kg, kl = int((keep & gain).sum()), int((keep & loss).sum())
                ko = int((keep & ~gain & ~loss).sum())
                tpr = kg / n_g if n_g else np.nan
                tnr = 1 - kl / n_l if n_l else np.nan
                sweep.append({"scope": scope, "rho_set": RHO_SETS[c], "t": t,
                              "kept": int(keep.sum()), "of": int(ok.sum()),
                              "gains kept": kg, "gains": n_g,
                              "losses kept": kl, "losses": n_l,
                              "other kept": ko, "other": int(ok.sum()) - n_g - n_l,
                              "balanced acc. (gain vs loss)": round(0.5 * (tpr + tnr), 3)})
            for label, neg in (("gain vs rest", ~gain), ("gain vs loss", loss)):
                a, b = -x[ok & gain], -x[ok & neg]
                if len(a) and len(b):
                    u, p = mannwhitneyu(a, b, alternative="two-sided")
                    auc = u / (len(a) * len(b))
                else:
                    auc, p = np.nan, np.nan
                auc_rows.append({"scope": scope, "rho_set": RHO_SETS[c], "contrast": label,
                                 "n_gain": int(len(a)), "n_other": int(len(b)),
                                 "AUC of -rho_P": round(float(auc), 3), "p (Mann-Whitney)": round(float(p), 4)})
    return pd.DataFrame(sweep), pd.DataFrame(auc_rows)


def rho_within(runs):
    """
    Spearman(ρ_P, ΔAP) across splits, inside each dataset × family.

    Pooling configurations mixes families, and the sign of ρ_P is largely set
    by the family; within a configuration only the split varies, so a real
    diagnostic should still track ΔAP there.
    """
    hyb = runs[runs["method"].isin(HYBRIDS)]
    cols = [c for c in RHO_SETS if c in hyb.columns]
    sm = split_means(hyb, cols + ["ap"])
    vae = split_means(runs[runs["method"] == "vae"], ["ap"]).rename(columns={"ap": "ap_vae"})
    sm = sm.merge(vae[["dataset", "split", "ap_vae"]], on=["dataset", "split"], how="left")
    sm["d_ap"] = sm["ap"] - sm["ap_vae"]
    per_cfg = []
    for (ds, m), g in sm.groupby(["dataset", "method"]):
        if len(g) < 5:
            continue
        row = {"dataset": ds, "family": FAMILY[m], "n_splits": len(g)}
        for c in cols:
            x, y = g[c].to_numpy(float), g["d_ap"].to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y)
            row[c] = (round(float(spearmanr(x[ok], y[ok])[0]), 3)
                      if ok.sum() >= 5 and np.std(x[ok]) > 0 else np.nan)
        per_cfg.append(row)
    per_cfg = pd.DataFrame(per_cfg)
    if per_cfg.empty:
        return per_cfg, per_cfg
    summ = []
    for fam, g in per_cfg.groupby("family"):
        for c in cols:
            v = g[c].dropna().to_numpy()
            if v.size == 0:
                continue
            p_sign = (2 * min(np.mean(v > 0), np.mean(v < 0)) if v.size else np.nan)
            summ.append({"family": fam, "rho_set": RHO_SETS[c], "n_configs": int(v.size),
                         "mean spearman": round(float(v.mean()), 3),
                         "n positive": int(np.sum(v > 0)), "n negative": int(np.sum(v < 0))})
    return per_cfg, pd.DataFrame(summ)


def residual_tables(root, runs, abl, tests, alpha):
    """Residual-dependence diagnostics next to the effect of each copula family."""
    rows = []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        f = d / "residual_diagnostics.json"
        if f.exists() and d.name in set(runs["dataset"]):
            rows.append(json.loads(f.read_text()))
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    diag = pd.DataFrame(rows).set_index("dataset")

    prev = runs.groupby("dataset").apply(
        lambda g: float((g["n_anom_holdout"] / g["n_holdout"]).mean()))
    sm = split_means(runs, ["ap"])
    ap = sm.groupby(["dataset", "method"])["ap"].mean().unstack()
    lift = pd.DataFrame()
    if not abl.empty and "copula_only" in set(abl["variant"]):
        co = (abl[abl["variant"] == "copula_only"]
              .groupby(["dataset", "method"])["ap"].mean().unstack())
        lift = co.div(prev, axis=0)

    table, long = [], []
    for ds in diag.index:
        r = diag.loc[ds]
        row = {"dataset": ds, "d": int(r["d"]), "frac_discrete": round(r["frac_discrete"], 2),
               "prevalence": round(prev.get(ds, np.nan), 3),
               "AP VAE": round(ap.loc[ds, "vae"], 3) if ds in ap.index else np.nan,
               "|tau| raw": round(r["tau_raw"], 3), "tail raw": round(r["tail_raw"], 3)}
        for m in HYBRIDS:
            fam = FAMILY[m]
            tp, tl = r.get(f"tau_pca_{m}", np.nan), r.get(f"tail_pca_{m}", np.nan)
            dap = (ap.loc[ds, m] - ap.loc[ds, "vae"]) if (ds in ap.index and m in ap) else np.nan
            cl = lift.loc[ds, m] if (ds in lift.index and m in lift) else np.nan
            if m in ("hybrid_gauss", "hybrid_t"):
                row[f"|tau| seen by copula ({fam})"] = round(tp, 3) if np.isfinite(tp) else np.nan
                row[f"tail seen by copula ({fam})"] = round(tl, 3) if np.isfinite(tl) else np.nan
            row[f"dAP {fam}"] = round(dap, 4) if np.isfinite(dap) else np.nan
            long.append({"dataset": ds, "family": fam, "d_ap": dap,
                         "tau_raw": r["tau_raw"], "tail_raw": r["tail_raw"],
                         "tau_pca": tp, "tail_pca": tl, "copula_only_lift": cl,
                         "frac_discrete": r["frac_discrete"]})
        row["copula-only AP / prevalence (mean over families)"] = (
            round(float(lift.loc[ds].mean()), 2) if ds in lift.index else np.nan)
        table.append(row)
    long = pd.DataFrame(long)

    tests_rows = []
    for fam, g in long.groupby("family"):
        for c in ["tau_raw", "tail_raw", "tau_pca", "tail_pca", "copula_only_lift", "frac_discrete"]:
            x, y = g[c].to_numpy(float), g["d_ap"].to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 4 or np.std(x[ok]) == 0:
                continue
            rs, p = spearmanr(x[ok], y[ok])
            tests_rows.append({"family": fam, "diagnostic": c, "n_datasets": int(ok.sum()),
                               "spearman(diag, dAP)": round(float(rs), 3),
                               "p": round(float(p), 4)})
    return pd.DataFrame(table), pd.DataFrame(tests_rows)


def omega_table(runs, tests, alpha, on_threshold=0.05):
    """Copula weight ω selected on the tuning set, per dataset × family."""
    if "score_alpha" not in runs.columns:
        return pd.DataFrame()
    hyb = runs[runs["method"].isin(HYBRIDS)]
    sm = split_means(runs, ["ap"])
    ap = sm.groupby(["dataset", "method"])["ap"].mean().unstack()
    rows = []
    for (ds, m), g in hyb.groupby(["dataset", "method"]):
        w = float(g["score_alpha"].median())
        res = "n.s."
        if not tests.empty:
            t = tests[(tests["dataset"] == ds) & (tests["method"] == m) & (tests["metric"] == "ap")]
            if len(t):
                res = _label(t["p_holm"].iloc[0], t["delta_mean"].iloc[0], alpha)
        rows.append({"dataset": ds, "family": FAMILY[m], "omega": round(w, 3),
                     "copula on": bool(w > on_threshold),
                     "dAP": round(float(ap.loc[ds, m] - ap.loc[ds, "vae"]), 4),
                     "result": res})
    out = pd.DataFrame(rows)
    return out


def ablation_table(abl):
    if abl.empty:
        return pd.DataFrame()
    sm = abl.groupby(["dataset", "split", "method", "variant"])["ap"].mean().reset_index()
    piv = sm.pivot_table(index=["dataset", "split", "method"], columns="variant", values="ap")
    full = piv["full"]
    rows = []
    for v in [c for c in ["recon", "copula_only", "no_gate", "fixed_gate", "with_gate", "no_pca", "with_pca", "zscore"] if c in piv]:
        d = (piv[v] - full).groupby(level=["dataset", "method"])
        rows.append(d.mean().rename(f"dAP {v} − full"))
    out = pd.concat(rows, axis=1).reset_index()
    out.insert(2, "AP full", piv["full"].groupby(level=["dataset", "method"]).mean().to_numpy())
    out["method"] = out["method"].map(FAMILY)
    return out.round(4)


def timing_table(runs, meta):
    rows = []
    for ds, g in runs.groupby("dataset"):
        row = {"dataset": ds}
        v = g[g["method"] == "vae"]
        row["VAE fit (s)"] = round(v["vae_fit_time_s"].mean(), 2) if "vae_fit_time_s" in g else np.nan
        row["VAE infer (ms/1k)"] = round(v["infer_ms_per_1k"].mean(), 2) if "infer_ms_per_1k" in g else np.nan
        for m in HYBRIDS:
            h = g[g["method"] == m]
            if len(h):
                row[f"{FAMILY[m]} copula fit (s)"] = round(h["copula_fit_time_s"].mean(), 2)
                row[f"{FAMILY[m]} infer (ms/1k)"] = round(h["infer_ms_per_1k"].mean(), 2)
        for b in BASELINES:
            h = g[g["method"] == b]
            if len(h) and "fit_time_s" in h:
                row[f"{BASELINE_LABEL[b]} fit (s)"] = round(h["fit_time_s"].mean(), 2)
        if ds in meta:
            sp = meta[ds].get("splits", [])
            row["Optuna (min/split)"] = round(np.mean([s.get("optuna_minutes", np.nan) for s in sp]), 1)
            row["total (min)"] = round(meta[ds].get("total_minutes", np.nan), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def datasets_table(meta, runs):
    rows = []
    for ds, m in sorted(meta.items()):
        sp = m.get("splits", [])
        if not sp:
            continue
        a_ho = [s["n_anom_holdout"] for s in sp]
        a_va = [s["n_anom_val"] for s in sp]
        rows.append({
            "dataset": ds,
            "train inliers": int(np.mean([s["n_train_inliers"] for s in sp])),
            "validation": int(np.mean([s["n_val"] for s in sp])),
            "holdout": int(np.mean([s["n_holdout"] for s in sp])),
            "anomalies val": f"{np.mean(a_va):.0f}" + (f" ({min(a_va)}–{max(a_va)})" if len(set(a_va)) > 1 else ""),
            "anomalies holdout": f"{np.mean(a_ho):.0f}" + (f" ({min(a_ho)}–{max(a_ho)})" if len(set(a_ho)) > 1 else ""),
            "splits": m.get("n_splits_done"), "tune": m.get("tune"),
            "objective": m.get("objective"),
        })
    return pd.DataFrame(rows)


def family_counts(tests, alpha):
    if tests.empty:
        return pd.DataFrame()
    t = tests[(tests["kind"] == "hybrid") & (tests["metric"] == "ap")]
    rows = []
    for m in HYBRIDS:
        g = t[t["method"] == m]
        lab = [_label(p, d, alpha) for p, d in zip(g["p_holm"], g["delta_mean"])]
        rows.append({"family": FAMILY[m], "datasets": len(g),
                     "gains": lab.count("gain"), "losses": lab.count("loss"),
                     "negligible": lab.count("negligible"), "n.s.": lab.count("n.s.")})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    global MIN_EFFECT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", help="Subset of datasets (default: all).")
    ap.add_argument("--results", default="results")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--min-effect", type=float, default=MIN_EFFECT,
                    help="|ΔAP| below this is labelled 'negligible' even when significant.")
    args = ap.parse_args()
    MIN_EFFECT = args.min_effect

    root = Path(args.results)
    out = root / "_analysis"; out.mkdir(parents=True, exist_ok=True)
    runs, tests, abl, meta = load(root, args.datasets or None)
    n_splits = {ds: m.get("n_splits_done") for ds, m in meta.items()}
    sections = [f"# Results — {len(runs['dataset'].unique())} datasets\n",
                f"Splits per dataset: {n_splits}. Significance: split-level Wilcoxon, "
                f"Holm within dataset, α = {args.alpha}; significant differences with "
                f"|ΔAP| < {MIN_EFFECT} are labelled negligible (≈). Means ± sd are over splits "
                f"(each split averaged over refit seeds).\n"]
    if any((v or 0) < 2 for v in n_splits.values()):
        sections.append("> **Warning:** some datasets have a single split — split-level "
                        "tests need ≥ 2 splits, and Holm-significance needs ≥ 9 splits "
                        "(exact Wilcoxon, 8 tests).\n")

    def add(title, df, stem, tex=False, caption=""):
        if df is None or df.empty:
            sections.append(f"## {title}\n\n(no data)\n"); return
        sections.append(f"## {title}\n\n" + write(df, out, stem, tex=tex, caption=caption) + "\n")

    add("Datasets and anomaly counts", datasets_table(meta, runs), "datasets", tex=True,
        caption="Partition sizes and anomaly counts (mean over splits; range in brackets)")
    add("AP (mean ± sd over splits)", metric_table(runs, tests, "ap", args.alpha), "table_ap",
        tex=True, caption="Average precision")
    add("Recall@1% (mean ± sd over splits)", metric_table(runs, tests, "recall@1%", args.alpha),
        "table_recall1", tex=True, caption="Recall@1%")
    for met, stem in (("auc", "table_auc"), ("recall@5%", "table_recall5"),
                      ("recall@10%", "table_recall10")):
        if met in runs.columns:
            add(f"{met} (mean ± sd over splits; secondary, no tests)",
                metric_table(runs, tests, met, args.alpha), stem, tex=True, caption=met)
    add("Split-level tests — hybrids vs VAE", tests_table(tests, "hybrid", args.alpha), "tests_hybrids")
    add("Split-level tests — baselines vs VAE", tests_table(tests, "baseline", args.alpha), "tests_baselines")
    add("Significant AP gains / losses per copula family", family_counts(tests, args.alpha), "family_counts")
    by_cfg, diag = rho_tables(runs, tests, args.alpha)
    add("ρ_P per dataset × family (bootstrap 95 % CI over splits)", by_cfg, "rho_by_config")
    add("ρ_P as a diagnostic: sign tables and Spearman correlations", diag, "rho_diagnostic")
    thr, thr_auc = rho_thresholds(by_cfg)
    add("ρ_P thresholds: configurations kept by the rule ρ_P < t", thr, "rho_thresholds")
    add("ρ_P as a classifier of significant gains (AUC of −ρ_P, threshold-free)", thr_auc, "rho_threshold_auc")
    add("Copula weight ω selected on the tuning set (ω ≤ 0.05: copula switched off)",
        omega_table(runs, tests, args.alpha), "omega", tex=True,
        caption="Copula weight selected on the tuning set")
    per_cfg, within = rho_within(runs)
    add("ρ_P vs ΔAP within each dataset × family (Spearman across splits)", per_cfg, "rho_within_configs")
    add("ρ_P within configurations: summary per family", within, "rho_within")
    add("Ablation: ΔAP of each variant relative to the full hybrid score", ablation_table(abl), "ablation", tex=True,
        caption="Ablation: change in AP of each variant relative to the full score")
    rtab, rtests = residual_tables(root, runs, abl, tests, args.alpha)
    add("Residual dependence diagnostics (run residual_diagnostics.py first)", rtab, "residual_diag")
    add("Do the diagnostics track ΔAP? (Spearman across datasets, per family)", rtests,
        "residual_diag_tests")
    add("Computation time", timing_table(runs, meta), "timing")

    (out / "report.md").write_text("\n".join(sections))
    print("\n".join(sections))
    print(f"\nTables written to {out}/")


if __name__ == "__main__":
    main()
