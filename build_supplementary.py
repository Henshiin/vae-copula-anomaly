"""
build_supplementary.py — Supplementary material (LaTeX) from results/_analysis.

Usage:  python build_supplementary.py --results results --out supplementary.tex
Reads the CSV tables written by analyze_results.py and meta.json of each dataset.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DS_ORDER = ["unsw_backdoor", "kddcup99", "annthyroid", "arrhythmia", "satellite",
            "cardiotocography", "musk", "internetads",
            "synth_shift", "synth_manifold", "synth_corr", "synth_tail"]
DS_NAME = {"unsw_backdoor": "UNSW-NB15", "kddcup99": "KDDCup99", "annthyroid": "Annthyroid",
           "arrhythmia": "Arrhythmia", "satellite": "Satellite",
           "cardiotocography": "Cardiotocography", "musk": "Musk", "internetads": "InternetAds",
           "synth_shift": "synth\\_shift", "synth_manifold": "synth\\_manifold",
           "synth_corr": "synth\\_corr", "synth_tail": "synth\\_tail"}
FAM_ORDER = ["Gaussian", "Student-t", "skew-normal", "skew-t"]
BL_ORDER = ["IForest", "LOF", "AE", "COPOD", "ECOD", "DeepSVDD", "DIF"]
MODE_FAM = {"hybrid_gauss": "Gaussian", "hybrid_t": "Student-t",
            "hybrid_skew_normal": "skew-normal", "hybrid_skew_t": "skew-t"}
RES = {"gain": "gain", "loss": "loss", "negligible": "$\\approx$", "n.s.": "n.s."}
SET_NAME = {"train inliers": "training", "validation (unlabelled)": "tuning",
            "mixed holdout": "holdout"}
DIAG_NAME = {"tau_raw": "mean $|\\tau|$, all coordinates", "tail_raw": "excess tail, all coordinates",
             "tau_pca": "mean $|\\tau|$, seen by copula", "tail_pca": "excess tail, seen by copula",
             "copula_only_lift": "copula-only AP / prevalence$^\\ast$",
             "frac_discrete": "fraction of discrete coordinates"}


def f3(v, sign=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    return f"{v:+.3f}" if sign else f"{v:.3f}"


def fp(v):
    if v is None or not np.isfinite(v):
        return "--"
    return "$<0.001$" if v < 0.001 else f"{v:.3f}"


def longtab(rows, header, colspec, caption, label=None, group=None, size="\\footnotesize"):
    """rows: list of lists of LaTeX strings. group: column index whose change adds a rule
    and whose repeated values are blanked."""
    ncol = len(header)
    h = " & ".join(header) + " \\\\"
    out = [size, f"\\begin{{longtable}}{{{colspec}}}",
           f"\\caption{{{caption}}}" + (f"\\label{{{label}}}" if label else "") + "\\\\",
           "\\toprule", h, "\\midrule", "\\endfirsthead",
           f"\\multicolumn{{{ncol}}}{{l}}{{\\textit{{(continued)}}}}\\\\", "\\toprule", h, "\\midrule",
           "\\endhead", "\\bottomrule", "\\endlastfoot"]
    prev = None
    for r in rows:
        r = list(r)
        if group is not None:
            if prev is not None and r[group] != prev:
                out.append("\\midrule")
            cur = r[group]
            if cur == prev:
                r[group] = ""
            prev = cur
        out.append(" & ".join(str(x) for x in r) + " \\\\")
    out += ["\\end{longtable}", "\\normalsize", ""]
    return "\n".join(out)


def ds_key(d):
    return DS_ORDER.index(d) if d in DS_ORDER else 99


def fam_key(f):
    return (FAM_ORDER + BL_ORDER).index(f) if f in FAM_ORDER + BL_ORDER else 99


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="supplementary.tex")
    a = ap.parse_args()
    root = Path(a.results); an = root / "_analysis"
    R = lambda n: pd.read_csv(an / f"{n}.csv")
    S = []
    S.append(r"""\documentclass[10pt]{article}
\usepackage[a4paper,margin=2cm]{geometry}
\usepackage{booktabs,longtable,amsmath,amssymb,needspace}
\usepackage[hidelinks]{hyperref}
\setlength{\LTcapwidth}{\linewidth}
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.05}
\newcommand{\sect}[1]{\needspace{12\baselineskip}\section{#1}}
\title{Supplementary material\\[4pt]\large Parametric Copulas on Reconstruction Residuals for Semi-Supervised Anomaly Detection with Variational Autoencoders}
\date{}
\begin{document}
\maketitle
\noindent All tables are produced by \texttt{analyze\_results.py} and \texttt{build\_supplementary.py} from the saved results (repository tag \texttt{v2-revision}). Each dataset has ten splits, and each split is the mean of two refit seeds. $\Delta$: difference to the VAE. Significance: exact Wilcoxon test on the split-level differences, with Holm--Bonferroni correction within each dataset over the primary comparisons with a non-degenerate difference (at most eight for the hybrid modes and 14 for the baselines; comparisons whose split-level differences are all zero have no test); $\alpha = 0.05$; $\approx$: significant but $|\Delta\text{AP}| < 0.005$. $p_{\text{NB}}$: corrected resampled $t$-test of Nadeau and Bengio. CI: 95\% bootstrap interval over splits ($B = 2{,}000$).
\tableofcontents
""")

    # 1 Partitions
    d = R("datasets"); d = d.iloc[sorted(range(len(d)), key=lambda i: ds_key(d.dataset[i]))]
    rows = [[DS_NAME[r.dataset], f"{int(r['train inliers']):,}", f"{int(r['validation']):,}",
             f"{int(r['holdout']):,}", int(r["anomalies val"]), int(r["anomalies holdout"])]
            for _, r in d.iterrows()]
    S.append("\\sect{Partitions}\n")
    S.append(longtab(rows, ["Dataset", "Training inliers", "Tuning set", "Holdout",
                            "Anomalies (tuning)", "Anomalies (holdout)"],
                     "lrrrrr", "Partition sizes and anomaly counts (mean over splits)."))

    # 2 Hyperparameters
    S.append("\\sect{Hyperparameters}\nSearch spaces are given in Section~3.4 of the paper. Values were selected once on the tuning set and are the same in every split. The TPE sampler uses the same seed for every dataset and family, and its first trials are drawn at random; identical values across datasets or families (for example, the VAE of Musk and synth\\_tail, or the Student-t and skew-t copulas of InternetAds) arise when the best trial was one of these initial random trials.\n")
    rv, rc = [], []
    for ds in DS_ORDER:
        mf = root / ds / "meta.json"
        if not mf.exists():
            continue
        bp = json.loads(mf.read_text())["splits"][0]["best_params"]
        v = bp["vae"]
        rv.append([DS_NAME[ds], v["latent_dim"], str(v["encoder_layers"]).replace(" ", "").replace(",", ", "),
                   f"{float(v['lr']):.1e}", f"{float(v['weight_decay']):.1e}", v["epoch_num"],
                   v["batch_size"], f"{float(v['dropout']):.2f}", f"{float(v['capacity']):.2f}"])
        for m, fam in MODE_FAM.items():
            if m not in bp:
                continue
            p = bp[m]; nc = p.get("n_pca_components")
            rc.append([DS_NAME[ds], fam, f"{float(p['score_alpha']):.3f}", f"{float(p['cop_eps_corr']):.1e}",
                       "--" if nc in (None, "None") else str(nc),
                       f"{float(p['t_df']):.1f}" if fam in ("Student-t", "skew-t") else "--"])
    S.append(longtab(rv, ["Dataset", "$k$", "Encoder widths", "Learning rate", "Weight decay",
                          "Epochs", "Batch", "Dropout", "KL capacity"],
                     "lrlrrrrrr", "VAE hyperparameters selected in Stage~1."))
    S.append(longtab(rc, ["Dataset", "Family", "$\\omega$", "$\\lambda$", "$p$", "$\\nu$"],
                     "llrrrr", "Copula hyperparameters selected in Stage~2: weight $\\omega$, shrinkage $\\lambda$, number of principal components $p$ (only when $d > 64$) and degrees of freedom $\\nu$ (Student-t and skew-t only).",
                     group=0))

    # 3 Secondary metrics: two tables per metric (VAE + hybrids; baselines)
    S.append("\\sect{Secondary metrics}\nMean $\\pm$ sd over splits on the holdouts; these metrics are not tested.\n")
    for n, cap in (("table_auc", "AUC-ROC"), ("table_recall5", "Recall@5\\%"), ("table_recall10", "Recall@10\\%")):
        t = R(n); t = t.iloc[sorted(range(len(t)), key=lambda i: ds_key(t.dataset[i]))]
        cols = list(t.columns[1:])
        hyb = [c for c in cols if c in ["VAE"] + FAM_ORDER]
        bl = [c for c in cols if c not in hyb]
        for part, cs in (("VAE and hybrid modes", hyb), ("baselines", bl)):
            rows = [[DS_NAME[r.dataset]] + [str(r[c]).replace("±", "$\\pm$").replace("↑", "").replace("↓", "") for c in cs]
                    for _, r in t.iterrows()]
            S.append(longtab(rows, ["Dataset"] + cs, "l" + "c" * len(cs),
                             f"{cap}, {part}.", size="\\scriptsize" if len(cs) > 5 else "\\footnotesize"))

    # 4 Tests
    S.append("\\sect{Split-level tests}\nPrimary metrics (AP and Recall@1\\%). Splits $+$: fraction of the ten splits in favour of the method; Holm-adjusted $p$-values for both tests.\n")
    for fn, cap in (("tests_hybrids", "Hybrid modes against the VAE."), ("tests_baselines", "Baselines against the VAE.")):
        t = R(fn)
        t["_d"] = t.dataset.map(ds_key); t["_k"] = t.metric.map({"ap": 0, "recall@1%": 1}); t["_m"] = t.method.map(fam_key)
        t = t.sort_values(["_d", "_k", "_m"])
        rows = []
        for _, r in t.iterrows():
            rows.append([DS_NAME[r.dataset], "AP" if r.metric == "ap" else "R@1\\%", r.method,
                         f3(r.delta_mean, True), f"[{r.delta_ci_lo:+.3f}, {r.delta_ci_hi:+.3f}]",
                         f"{r.prop_splits_gain:.1f}", fp(r.p_holm), fp(r.p_holm_nb),
                         "--" if not np.isfinite(r.cohens_dz) else f"{r.cohens_dz:+.2f}",
                         RES.get(r.result, r.result)])
        S.append(longtab(rows, ["Dataset", "Metric", "Method", "$\\Delta$", "95\\% CI", "Splits $+$",
                                "$p_{\\text{W}}$ Holm", "$p_{\\text{NB}}$ Holm", "$d_z$", "Result"],
                         "lllrcrrrrl", cap, group=0, size="\\scriptsize"))

    # 5 Ablation
    S.append("\\sect{Ablation, four families}\n")
    t = R("ablation"); t["_d"] = t.dataset.map(ds_key); t["_m"] = t.method.map(fam_key)
    t = t.sort_values(["_d", "_m"])
    rows = [[DS_NAME[r.dataset], r.method, f"{r['AP full']:.3f}", f3(r["dAP recon − full"], True),
             f3(r["dAP copula_only − full"], True), f3(r["dAP with_gate − full"], True),
             f3(r["dAP with_pca − full"], True), f3(r["dAP zscore − full"], True)] for _, r in t.iterrows()]
    S.append(longtab(rows, ["Dataset", "Family", "AP (full)", "Recon.\\ only", "Copula only", "Gate", "PCA", "$z$-score"],
                     "llrrrrrr", "Change in AP of each variant relative to the full hybrid score (mean over splits). PCA: copula on principal components also when $d \\le 64$ (-- when $d > 64$).",
                     group=0))

    # 6 rho_P
    S.append("\\sect{Correlation between the two scores}\n")
    t = R("rho_by_config"); t["_d"] = t.dataset.map(ds_key); t["_m"] = t.family.map(fam_key)
    t = t.sort_values(["_d", "_m"])
    rows = [[DS_NAME[r.dataset], r.family, f3(r.rho_train, True), r.rho_train_ci.replace(" ", "\\,"),
             f3(r.rho_val, True), r.rho_val_ci.replace(" ", "\\,"), f3(r.rho_hold, True), r.rho_hold_ci.replace(" ", "\\,"),
             f3(r.delta_ap, True), RES.get(r.result, r.result)] for _, r in t.iterrows()]
    S.append(longtab(rows, ["Dataset", "Family", "Training", "CI", "Tuning", "CI", "Holdout", "CI", "$\\Delta$AP", "Result"],
                     "llrcrcrcrl", "$\\rho_{\\text{P}}$ between $r_z$ and $c_z$ on the training inliers, on the tuning set with its labels discarded and on the holdout, with 95\\% bootstrap intervals over splits.",
                     group=0, size="\\scriptsize"))
    dg = R("rho_diagnostic"); dg = dg[dg["rho_set"] != "validation, gate open"].set_index("rho_set")
    lab = [("n_configs", "Configurations", "n"),
           ("spearman(rho, dAP)", "Spearman($\\rho_{\\text{P}}$, $\\Delta$AP)", "r"), ("p", "\\quad $p$", "p"),
           ("spearman(rho, |dAP|)", "Spearman($\\rho_{\\text{P}}$, $|\\Delta$AP$|$)", "r"), ("p_abs", "\\quad $p$", "p"),
           ("rho<0 & dAP>0", "$\\rho_{\\text{P}}<0$, $\\Delta$AP $>0$", "n"), ("rho<0 & dAP<=0", "$\\rho_{\\text{P}}<0$, $\\Delta$AP $\\le 0$", "n"),
           ("rho>=0 & dAP>0", "$\\rho_{\\text{P}}\\ge 0$, $\\Delta$AP $>0$", "n"), ("rho>=0 & dAP<=0", "$\\rho_{\\text{P}}\\ge 0$, $\\Delta$AP $\\le 0$", "n"),
           ("sig: rho<0 & gain", "Significant: $\\rho_{\\text{P}}<0$, gain", "n"), ("sig: rho<0 & loss", "Significant: $\\rho_{\\text{P}}<0$, loss", "n"),
           ("sig: rho>=0 & gain", "Significant: $\\rho_{\\text{P}}\\ge 0$, gain", "n"), ("sig: rho>=0 & loss", "Significant: $\\rho_{\\text{P}}\\ge 0$, loss", "n")]
    sets = list(dg.index)
    rows = []
    for k, l, kind in lab:
        rows.append([l] + [(str(int(dg.loc[s, k])) if kind == "n" else (f3(dg.loc[s, k], True) if kind == "r" else fp(dg.loc[s, k]))) for s in sets])
    S.append(longtab(rows, [""] + [SET_NAME.get(s, s).capitalize() for s in sets], "lrrr",
                     "Pooled over the 48 configurations: Spearman correlation between $\\rho_{\\text{P}}$ and $\\Delta$AP, and sign tables of $\\rho_{\\text{P}}$ against $\\Delta$AP over all configurations and over those with a significant effect (negligible effects counted as significant)."))
    t = R("rho_within_configs"); t["_d"] = t.dataset.map(ds_key); t["_m"] = t.family.map(fam_key)
    t = t.sort_values(["_d", "_m"])
    rows = [[DS_NAME[r.dataset], r.family, f3(r.rho_train, True), f3(r.rho_val, True), f3(r.rho_hold, True)] for _, r in t.iterrows()]
    S.append(longtab(rows, ["Dataset", "Family", "Training", "Tuning", "Holdout"], "llrrr",
                     "Within each dataset--family configuration: Spearman correlation between $\\rho_{\\text{P}}$ and $\\Delta$AP across the ten splits (-- when AP is constant).",
                     group=0))
    t = R("rho_within"); t = t[t["rho_set"] != "validation, gate open"]
    t["_m"] = t.family.map(fam_key); t = t.sort_values(["_m"], kind="stable")
    rows = [[r.family, SET_NAME.get(r.rho_set, r.rho_set), int(r.n_configs), f3(r["mean spearman"], True),
             int(r["n positive"]), int(r["n negative"])] for _, r in t.iterrows()]
    S.append(longtab(rows, ["Family", "Set", "Configurations", "Mean Spearman", "Positive", "Negative"], "llrrrr",
                     "Summary of the within-configuration correlations per family.", group=0))

    # 7 thresholds
    S.append("\\sect{Threshold analysis of $\\rho_{\\text{P}}$}\nDecision rule: keep the copula when $\\rho_{\\text{P}} < t$. For each set and threshold, the table counts the significant gains, significant losses and other configurations that the rule keeps; balanced accuracy is computed between gains and losses. The analysis is repeated within the Student-t and skew-t families, where the family no longer sets the sign of $\\rho_{\\text{P}}$. Thresholds are evaluated on the same configurations, so the best value in each block is optimistic.\n")
    th = R("rho_thresholds"); th = th[th["rho_set"] != "validation, gate open"]
    for scope in th.scope.unique():
        b = th[th.scope == scope]
        r0 = b.iloc[0]
        rows = [[SET_NAME.get(r.rho_set, r.rho_set), f"{r.t:+.1f}", f"{int(r.kept)}",
                 f"{int(r['gains kept'])}", f"{int(r['losses kept'])}", f"{int(r['other kept'])}",
                 f"{r['balanced acc. (gain vs loss)']:.3f}"] for _, r in b.iterrows()]
        S.append(longtab(rows, ["Set", "$t$", f"Kept (of {int(r0['of'])})", f"Gains (of {int(r0.gains)})",
                                f"Losses (of {int(r0.losses)})", f"Other (of {int(r0.other)})", "Balanced acc."],
                         "lrrrrrr", f"Configurations kept by the rule $\\rho_{{\\text{{P}}}} < t$, {scope}. Negligible effects are counted as other (unlike the sign tables, where they count as significant).", group=0))
    t = R("rho_threshold_auc")
    rows = [[r.scope, SET_NAME.get(r.rho_set, r.rho_set), r.contrast, int(r.n_gain), int(r.n_other),
             f"{r['AUC of -rho_P']:.3f}", fp(r["p (Mann-Whitney)"])] for _, r in t.iterrows()]
    S.append(longtab(rows, ["Families", "Set", "Contrast", "Gains", "Others", "AUC of $-\\rho_{\\text{P}}$", "$p$"],
                     "lllrrrr", "Threshold-free summary: AUC of $-\\rho_{\\text{P}}$ for separating the significant gains from all other configurations and from the significant losses (Mann--Whitney test). Negligible effects are counted as other.",
                     group=0))

    # 8 residual dependence
    S.append("\\sect{Residual dependence}\n")
    rd = R("residual_diag"); rd = rd.iloc[sorted(range(len(rd)), key=lambda i: ds_key(rd.dataset[i]))]
    rows = [[DS_NAME[r.dataset], int(r.d), f"{r.frac_discrete:.2f}", f3(r["|tau| raw"]), f3(r["tail raw"], True),
             f3(r["|tau| seen by copula (Gaussian)"]), f3(r["tail seen by copula (Gaussian)"], True),
             f"{r['copula-only AP / prevalence (mean over families)']:.2f}"] for _, r in rd.iterrows()]
    S.append(longtab(rows, ["Dataset", "$d$", "Discrete", "$|\\tau|$", "Tail", "$|\\tau|$ (copula)", "Tail (copula)", "Copula-only lift$^\\ast$"],
                     "lrrrrrrr", "Residual-dependence indicators on the training inliers of split~0, on all residual coordinates and on the coordinates seen by the copula (after PCA when $d > 64$). Tail: excess joint-tail probability over a Gaussian copula with the same $\\tau$. $^\\ast$AP of the copula score alone divided by the prevalence, averaged over the ten splits, the two seeds and the four families; it requires labels."))
    t = R("residual_diag_tests"); t["_m"] = t.family.map(fam_key); t = t.sort_values(["_m"], kind="stable")
    rows = [[r.family, DIAG_NAME.get(r.diagnostic, r.diagnostic), int(r.n_datasets), f3(r["spearman(diag, dAP)"], True), fp(r.p)]
            for _, r in t.iterrows()]
    S.append(longtab(rows, ["Family", "Indicator", "Datasets", "Spearman with $\\Delta$AP", "$p$"], "llrrr",
                     "Spearman correlation across the twelve datasets between each indicator and $\\Delta$AP, per family. $^\\ast$Requires labels.",
                     group=0))

    S.append("\\end{document}\n")
    Path(a.out).write_text("".join(S))
    print(f"written {a.out}")


if __name__ == "__main__":
    main()
