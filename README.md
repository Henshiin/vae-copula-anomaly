
Code for the paper:

> **Incorporating Parametric Copulas into the Anomaly Score of Variational Autoencoders: Residual Dependence Modelling in Tabular Data**
> Gabriel Dantas Morais and Paulo Henrique Ferreira da Silva
---

## Method

We propose a semi-supervised anomaly detector for tabular data that augments a Variational Autoencoder (VAE) with a parametric copula fitted on reconstruction residuals. During training, the VAE learns a latent representation of normal behaviour from unlabelled inliers. At inference, residuals between input and deterministic reconstruction (`x - f_θ(μ_z)`) are transformed into a copula negative log-likelihood score that captures multivariate dependence structure missed by the scalar MSE.

Four copula families are supported: Gaussian, Student-t, skew-normal (Azzalini & Dalla Valle, 1996), and skew-t (Azzalini & Capitanio, 2003). Correlation matrices are estimated via Kendall's τ converted to Pearson ρ through the relation ρ = sin(πτ/2), which is the consistent estimator for elliptical copulas under heavy tails. All Cholesky decompositions replace direct matrix inversion for numerical stability.

The hybrid anomaly score combines the normalised reconstruction error *r_z* and the normalised copula NLL *c_z* through an adaptive sigmoid gate:

```
score = (r_z + gate(r_z) · α · c_z) / (1 + gate(r_z) · α)
gate(r_z) = σ(κ · (r_z − q_p(r_z)))
```

The gate is near zero in the low-error region (protecting inlier rankings from spurious copula promotions) and near one in the high-error region (allowing the copula to act as a second evidence source and demote false positives). Hyperparameters are tuned with a two-stage Optuna search: VAE architecture first, then copula and gate parameters with VAE weights frozen.

---

## Repository structure

```
vae-copula-anomaly/
├── detector.py       # Core: VAE, copula classes, TabularVAEDetector
├── runner.py         # Benchmark pipeline: loaders, Optuna, evaluation, plots
├── data/             # Put dataset CSV files here (not versioned)
├── results/          # Output directory created by the runner (not versioned)
├── requirements.txt
├── LICENSE
├── CITATION.cff
└── README.md
```

`detector.py` contains all modelling classes and can be imported independently. `runner.py` is the executable pipeline; edit the `__main__` block at the bottom to select datasets and trial counts.

---

## Requirements

Python 3.10 or 3.11 recommended.

```bash
pip install -r requirements.txt
```

For CUDA support, install the matching PyTorch wheel before running pip:

```bash
# Example for CUDA 12.1
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

---

## Datasets

The paper evaluates on six tabular datasets. None are included in this repository.

### UNSW-NB15 Backdoor (CSV)

Download the processed version from Kaggle:
https://www.kaggle.com/datasets/dbzadnen/unsw-nb15-processed

Place the file at `data/UNSW_NB15_traintest_backdoor.csv`. The path is already set correctly in `runner.py`.

### KDDCup99 SA

Downloaded automatically via `sklearn.datasets.fetch_kddcup99`. No manual step required.

### ADBench tabular datasets (OpenML)

Downloaded automatically via `sklearn.datasets.fetch_openml` on first run.

| Dataset | OpenML ID |
|---|---|
| Annthyroid | 40 |
| Arrhythmia | 5 |
| Statlog Satellite | 40900 |
| Cardiotocography | 1466 |

---

## Reproducing the paper results

**Step 1.** Download the UNSW-NB15 file and place it in `data/`.

**Step 2.** Edit the `__main__` block at the bottom of `runner.py` to select the dataset:

```python
if __name__ == "__main__":
    X_tr, X_te, y_te = load_backdoor()        # or load_thyroid(), load_arrhythmia(), etc.
    run_dataset("unsw_backdoor", X_tr, X_te, y_te,
                n_trials_vae=30, n_trials_copula=20)
```

**Step 3.** Run:

```bash
python runner.py
```

Each run saves under `results/<dataset_name>/`:

```
metrics_summary.csv
tests_primary.csv
tests_secondary.csv
roc_pr_curves.png / _en.png
vae_training_elbo.png / _en.png
copula_diagnostics.png / _en.png
scatter_rz_cz.png / _en.png
baselines_comparison.png / _en.png
```

Expected wall time: 30–60 minutes per dataset on a single GPU.

---

## Using with your own data

```python
import numpy as np
from detector import TabularVAEDetector, StudentTCopulaSklar

# X_train: inliers only (no labels needed)
X_train = np.load("my_inliers.npy")
X_test  = np.load("my_test.npy")

detector = TabularVAEDetector(
    copula_model  = StudentTCopulaSklar(df=8.0),
    score_mode    = "hybrid",
    score_alpha   = 1.0,
    score_gate_q  = 0.70,
    latent_dim    = 8,
    epoch_num     = 30,
    contamination = 0.05,
)

detector.fit(X_train)
scores = detector.decision_function(X_test)   # higher = more anomalous
labels = detector.predict(X_test)             # 0 = normal, 1 = anomaly
```

For high-dimensional data (features > training inliers), wrap the copula:

```python
from detector import PCAReducedCopula, GaussianCopulaSklar

copula = PCAReducedCopula(GaussianCopulaSklar(), n_components=16)
```

---

## Reproducibility notes

- Refit phase uses seeds 0–19; Optuna cross-validation uses seeds (0, 1, 2).
- VAE uses deterministic reconstruction `x̂ = f_θ(μ_z)` for copula fitting and scoring.
- R estimated via Kendall τ (Student-t, skew-t) or Pearson ρ (Gaussian).
- Statistical tests: two-sided Wilcoxon signed-rank with Holm-Bonferroni correction on AP and Recall@1%. Effect sizes: Cohen's *d_z* and rank-biserial correlation.

---

## Acknowledgements

Developed at the Instituto de Matemática e Estatística, Universidade Federal da Bahia (IM/UFBA), as part of a Statistics undergraduate thesis advised by Prof. Dr. Paulo Henrique Ferreira da Silva.

Generative AI tools were used for editorial assistance in code documentation. All methodological decisions, implementations, and experimental results are the authors' own.
