# vae-copula-anomaly

Code for the paper:

> **Parametric Copulas on Reconstruction Residuals for Semi-Supervised Anomaly Detection with Variational Autoencoders**
> Gabriel Dantas Morais and Paulo Henrique Ferreira da Silva

| Tag | Content |
|---|---|
| `v2-revision` | Code of the revised manuscript. Reproduces every table of the paper and of the supplementary material. |
| `v1-submitted` | Repository as it was when the original manuscript was submitted (kept for reference; see the response to the reviewers). |

---

## Method

A VAE is trained on normal data only. A parametric copula is fitted to the reconstruction residuals `e = x − f_θ(μ_z)` of the training inliers, and each instance is scored by

```
s(x) = (r_z + ω · c_z) / (1 + ω),    ω ∈ [0, 2]
```

where `r_z` is the squared reconstruction error and `c_z` the copula negative log-density, both normalised by median and MAD on the training inliers. The weight ω is selected on a labelled tuning set; ω = 0 recovers the VAE.

- Copula families: Gaussian, Student-t, skew-normal (Azzalini and Dalla Valle, 1996) and skew-t (Azzalini and Capitanio, 2003), the skew families parameterised by δ with R obtained by moments.
- Marginals: bounded Hazen ECDF on the training residuals, clipped at 6 · 1.4826 · MAD.
- Correlation: shrinkage R_λ = (1 − λ) R̂ + λ I; Kendall's τ for the Student-t copulas.
- No PCA when d ≤ 64; above that, the copula is fitted on p ≤ 32 principal components.

---

## Repository structure

```
detector.py               VAE, copula classes, TabularVAEDetector
runner.py                 loaders, two-stage Optuna search, multi-split protocol, baselines, ablation, tests
synthetic.py              the four controlled synthetic scenarios
analyze_results.py        aggregates results/: tables of the paper, ρ_P analyses, threshold analysis
residual_diagnostics.py   residual-dependence indicators (Kendall τ, excess tail dependence)
build_supplementary.py    builds the supplementary material (LaTeX) from results/_analysis
check_leak_cardio.py      shows the label leakage in OpenML Cardiotocography (data_id 1466/1560)
tests/                    numerical validation of the copulas (Appendix B.5) and detector checks
```

---

## Requirements

Python 3.10 or 3.11.

```bash
pip install -r requirements.txt
pip install deepod==0.4.1 --no-deps      # DeepSVDD and DIF baselines
```

For CUDA, install the matching PyTorch wheel first (e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu121`). With `uv`, prefix the commands below with `uv run`.

---

## Datasets

None are included. All except UNSW-NB15 are downloaded on first use.

| Name in `runner.py` | Source | Notes |
|---|---|---|
| `unsw_backdoor` | DevNet preprocessed file (Pang et al., 2019), <https://github.com/GuansongPang/deviation-network> | Place it at `data/UNSW_NB15_traintest_backdoor.csv`. SHA-256 `dc49c0880fab0619cf486235ab572ae81baf9f3a4fdd7f7b08e489749b2cee7d`. 93,000 normal records and 2,329 backdoor attacks, 196 features. |
| `kddcup99` | `sklearn.datasets.fetch_kddcup99`, subset SA | 10% random subsample (fixed seed). |
| `annthyroid` | OpenML 40497 | Class 3 = normal. |
| `arrhythmia` | OpenML 5 | Class 1 = normal; anomalies subsampled to 14.6% (seed 42): 245 + 42 = 287 instances. |
| `satellite` | OpenML 40900 | |
| `cardiotocography` | ADBench `7_Cardiotocography.npz` | The OpenML versions leak the label (see `check_leak_cardio.py`). |
| `musk` | ADBench `25_musk.npz` | |
| `internetads` | ADBench `17_InternetAds.npz` | |
| `synth_shift`, `synth_manifold`, `synth_corr`, `synth_tail` | `synthetic.py` | Generated with fixed seeds. |

ADBench files are downloaded from a pinned commit of the ADBench repository and checked against their SHA-256 before use.

---

## Reproducing the paper

**1. Run the protocol** (tuning set of 15% with seed 2024, ten stratified splits, two refit seeds; 30 VAE trials and 20 copula trials per family):

```bash
python runner.py unsw_backdoor kddcup99 annthyroid arrhythmia satellite \
    cardiotocography musk internetads \
    synth_shift synth_manifold synth_corr synth_tail \
    --n-splits 10 --refit-seeds 2
```

Each dataset is written to `results/<dataset>/` (`meta.json`, per-split metrics, tests, ablation). Runtimes are reported in Appendix E of the paper (on an NVIDIA RTX 4060, from about 30 minutes for the small datasets to several hours for UNSW-NB15 and KDDCup99).

**2. Residual-dependence indicators** (Table 6):

```bash
python residual_diagnostics.py
```

**3. Tables of the paper and analyses of ρ_P:**

```bash
python analyze_results.py --results results
```

Writes `results/_analysis/` with `report.md`, one CSV per table and LaTeX tables.

**4. Supplementary material:**

```bash
python build_supplementary.py --results results --out supplementary.tex
pdflatex supplementary.tex
```

**5. Numerical validation of the copulas** (Appendix B.5: densities integrate to 1, uniform marginals, skew copulas reduce to the symmetric ones at α = 0, recovery of α):

```bash
python tests/test_copulas.py .
python tests/test_detector.py .
```

Useful options of `runner.py`: `--list` (datasets and baselines), `--quick` (smoke test), `--no-ablation`, `--no-plots`, `--pca always` and `--gate tuned` (settings of the submitted version). Run `python runner.py --help` for all options.

---

## Using the detector on your own data

```python
import numpy as np
from detector import TabularVAEDetector, StudentTCopulaSklar

X_train = np.load("my_inliers.npy")   # normal data only
X_test  = np.load("my_test.npy")

det = TabularVAEDetector(copula_model=StudentTCopulaSklar(df=8.0),
                         score_mode="hybrid", score_alpha=1.0,   # ω
                         score_gate_q=None,                      # no gate, as in the paper
                         latent_dim=8)
det.fit(X_train)
scores = det.decision_function(X_test)   # higher = more anomalous
```

The weight `score_alpha` (ω) should be selected on labelled data; with ω = 0 the score is the VAE reconstruction error. The constructor keeps the gate of the submitted version as its default (`score_gate_q=0.70`), so pass `score_gate_q=None` to obtain the score of the paper. For d > 64, wrap the copula as in the paper: `PCAReducedCopula(StudentTCopulaSklar(), n_components=p)`.

---

## Acknowledgements

Developed at the Instituto de Matemática e Estatística, Universidade Federal da Bahia (IME/UFBA), as part of a Statistics undergraduate thesis advised by Prof. Dr. Paulo Henrique Ferreira da Silva. Generative AI tools were used for editorial assistance in code documentation; all methodological decisions, implementations and experimental results are the authors' own.
