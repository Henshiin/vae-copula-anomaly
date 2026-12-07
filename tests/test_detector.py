"""End-to-end smoke and determinism tests for TabularVAEDetector (CPU)."""
import sys, warnings, numpy as np, torch
sys.path.insert(0, sys.argv[1]); import detector as D
warnings.filterwarnings("ignore"); torch.use_deterministic_algorithms(True)
rng = np.random.default_rng(0)
Xtr = rng.standard_t(5, size=(1500, 10)) @ rng.normal(size=(10, 10)) * 0.5
Xte = np.vstack([rng.standard_t(5, size=(300, 10)) @ rng.normal(size=(10, 10)) * 0.5,
                 rng.normal(4, 1, size=(30, 10))])
ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(f"[{'OK ' if cond else 'FALHOU'}] {name} {info}")

kw = dict(epoch_num=5, batch_size=64, latent_dim=4, encoder_layers=(32, 16), decoder_layers=(16, 32),
          verbose=0, device="cpu", random_state=7, score_mode="hybrid")
def run(cop_factory, consume_rng=False):
    det = D.TabularVAEDetector(copula_model=cop_factory(), **kw)
    if consume_rng:
        np.random.rand(100); torch.rand(100)     # something else uses the global RNG before fit
    det.fit(Xtr); return det, det.decision_function(Xte)

for name, fac in (("gaussian", lambda: D.GaussianCopulaSklar()),
                  ("student_t", lambda: D.StudentTCopulaSklar(df=6.0)),
                  ("skew_normal", lambda: D.PCAReducedCopula(D.SkewNormalCopulaSklar(), n_components=6)),
                  ("skew_t", lambda: D.PCAReducedCopula(D.SkewTCopulaSklar(df=6.0), n_components=6))):
    d1, s1 = run(fac); d2, s2 = run(fac, consume_rng=True)
    check(f"determinismo {name}: mesma semente -> mesmos escores, mesmo com RNG global consumido antes do fit",
          np.array_equal(s1, s2))
    parts = d1.decision_parts(Xte)
    check(f"{name}: decision_parts finito", all(np.all(np.isfinite(parts[k])) for k in ("rz", "cz", "hybrid")))
    # score of a point does not depend on what else is scored with it
    a = d1.decision_function(Xte[:5]); b = d1.decision_function(np.vstack([Xte[:5], Xte[-30:]]))[:5]
    check(f"{name}: escore independe do lote", np.allclose(a, b, atol=1e-6), f"(dif {np.max(np.abs(a-b)):.1e})")

# refit_copula_only path (shared VAE)
det, _ = run(lambda: D.GaussianCopulaSklar())
r_before = det.decision_parts(Xte)["rz"]
det.refit_copula_only(Xtr, new_copula_model=D.SkewTCopulaSklar(df=6.0), new_score_mode="hybrid")
p = det.decision_parts(Xte)
dr = np.max(np.abs(r_before - p["rz"]))
check("refit_copula_only com skew-t: VAE inalterado (r_z igual) e escores finitos",
      dr < 1e-5 and np.all(np.isfinite(p["hybrid"])), f"(dif r_z {dr:.1e})")
from sklearn.metrics import roc_auc_score
y = np.r_[np.zeros(300), np.ones(30)]
print(f"    AUC (sanidade) r_z={roc_auc_score(y, p['rz']):.3f}  híbrido skew-t={roc_auc_score(y, p['hybrid']):.3f}")
print("\nRESULTADO:", "todos os testes passaram" if ok else "HÁ FALHAS")
