"""Validity and regression tests for the copula changes in detector.py."""
import sys, time, warnings
import numpy as np
from scipy import integrate, stats
from scipy.stats import norm, skewnorm, t as student_t

sys.path.insert(0, sys.argv[1])
import detector as D
warnings.filterwarnings("ignore")
rng = np.random.default_rng(0)
ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond)
    print(f"[{'OK ' if cond else 'FALHOU'}] {name} {info}")

def make_skew(cls, R, alpha, **kw):
    c = cls(**kw); c.k_ = R.shape[0]; c.R_ = R; c.L_ = np.linalg.cholesky(R)
    c.logdet_R_ = D._logdet_from_chol(c.L_); c.alpha_ = np.asarray(alpha, float)
    c.alpha_star_ = D._alpha_star(R, c.alpha_)
    c._x_grid = D._base_x_grid(c._family, c._nu)
    c._lf_grids = [D._skew_logit_cdf_grid(float(a), c._family, c._nu, c._x_grid) for a in c.alpha_star_]
    return c

# 1. Quantile machinery vs exact references
x = np.linspace(-6, 6, 41); a = 3.0
q = D._skew_quantile(skewnorm.cdf(x, a), a, "normal", 8.0, D._base_x_grid("normal", 8.0))
check("1a quantil SN vs scipy.skewnorm", np.max(np.abs(q - x)) < 1e-4, f"(erro max {np.max(np.abs(q-x)):.1e})")
for nu in (3.0, 8.0, 30.0):
    for a in (-6.0, 2.0):
        xs = np.array([-8., -3., -1., 0., 1., 4., 8.])
        F = np.array([integrate.quad(lambda s: np.exp(D._dst_logpdf(np.array([s]), a, nu))[0], -np.inf, xx, epsabs=1e-13, limit=500)[0] for xx in xs])
        keep = (F > 1e-6) & (F < 1 - 1e-6)          # working range of U (eps_marg = 1e-6)
        q = D._skew_quantile(F[keep], a, "t", nu, D._base_x_grid("t", nu))
        err = np.max(np.abs(q - xs[keep]) / (1 + np.abs(xs[keep])))
        check(f"1b quantil ST nu={nu} a={a}", err < 1e-3, f"(erro rel max {err:.1e})")

# 2. Copula density integrates to 1 and has uniform marginals (d = 2)
R = np.array([[1, .5], [.5, 1.]]); al = np.array([2.0, -1.0])
for cls, kw in ((D.SkewNormalCopulaSklar, {}), (D.SkewTCopulaSklar, {"df": 4.0})):
    c = make_skew(cls, R, al, **kw)
    f = lambda v, u: np.exp(c.log_density_u(np.array([[u, v]])))[0]
    tot = integrate.dblquad(f, 0, 1, 0, 1, epsabs=1e-5)[0]
    half = integrate.dblquad(f, 0, 0.3, 0, 1, epsabs=1e-5)[0]   # P(U1 <= 0.3)
    half2 = integrate.dblquad(f, 0, 1, 0, 0.3, epsabs=1e-5)[0]  # P(U2 <= 0.3)
    check(f"2 {cls.__name__}: integral=1, marginais uniformes",
          abs(tot-1) < 5e-3 and abs(half-0.3) < 5e-3 and abs(half2-0.3) < 5e-3,
          f"(integral={tot:.4f}, P(U1<=.3)={half:.4f}, P(U2<=.3)={half2:.4f})")

# 3. Simulation: SN_k / ST_k samples -> marginal CDF -> uniform (checks alpha*)
k = 4; A = rng.normal(size=(k, k)); S = A @ A.T + k*np.eye(k); dd = np.sqrt(np.diag(S)); Rk = S/np.outer(dd, dd)
alk = np.array([3.0, -2.0, 0.5, 1.5]); n = 40000
delta = Rk @ alk / np.sqrt(1 + alk @ Rk @ alk)
Omega = np.block([[np.ones((1, 1)), delta[None, :]], [delta[:, None], Rk]])
X = rng.multivariate_normal(np.zeros(k+1), Omega, size=n)
Zsn = np.where(X[:, :1] > 0, X[:, 1:], -X[:, 1:])                  # SN_k(0, R, alpha)
nu = 5.0; W = rng.chisquare(nu, size=(n, 1)) / nu; Zst = Zsn / np.sqrt(W)  # ST_k
for name, Zs, fam in (("SN", Zsn, "normal"), ("ST", Zst, "t")):
    cop = make_skew(D.SkewNormalCopulaSklar if fam == "normal" else D.SkewTCopulaSklar, Rk, alk,
                    **({} if fam == "normal" else {"df": nu}))
    pmin = 1.0
    for j in range(k):
        lf = cop._lf_grids[j]; xg = cop._x_grid
        Uj = D.expit(np.interp(Zs[:, j], xg, lf))
        pmin = min(pmin, stats.kstest(Uj, "uniform").pvalue)
    check(f"3 simulação {name}_k: F_1(Z_j; alpha*_j) ~ U(0,1)", pmin > 0.01, f"(menor p KS = {pmin:.3f})")
    # wrong marginal (old code: alpha_j instead of alpha*_j) should fail
    lf_bad = D._skew_logit_cdf_grid(alk[0], fam, nu, cop._x_grid)
    p_bad = stats.kstest(D.expit(np.interp(Zs[:, 0], cop._x_grid, lf_bad)), "uniform").pvalue
    check(f"3b controle {name}: com alpha_j (código antigo) a uniformidade é rejeitada", p_bad < 1e-6, f"(p = {p_bad:.1e})")

# 4. alpha = 0 reduces to the Gaussian / Student-t copula
Zr = rng.normal(size=(3000, 3)) @ np.linalg.cholesky(np.array([[1, .4, .2], [.4, 1, .3], [.2, .3, 1.]])).T
for sk, sym, kw in ((D.SkewNormalCopulaSklar, D.GaussianCopulaSklar, {}), (D.SkewTCopulaSklar, D.StudentTCopulaSklar, {"df": 6.0})):
    c1 = sk(estimate_alpha="moments", **kw).fit(Zr); c1.alpha_ = np.zeros(3)
    c1.alpha_star_ = D._alpha_star(c1.R_, c1.alpha_)
    c1._lf_grids = [D._skew_logit_cdf_grid(0.0, c1._family, c1._nu, c1._x_grid)] * 3
    c2 = sym(**kw).fit(Zr)
    d = np.max(np.abs(c1.logpdf(Zr[:500]) - c2.logpdf(Zr[:500])))
    check(f"4 {sk.__name__} com alpha=0 = {sym.__name__}", d < 1e-3, f"(dif max {d:.1e})")

# 5. Frozen clipping: a point's score no longer depends on its batch
Ztr = rng.standard_t(4, size=(4000, 3)); probe = Ztr[:5] * 3
for cls, kw in ((D.GaussianCopulaSklar, {}), (D.StudentTCopulaSklar, {}), (D.SkewNormalCopulaSklar, {}), (D.SkewTCopulaSklar, {})):
    c = cls(**kw).fit(Ztr)
    s1 = c.logpdf(np.vstack([probe, rng.normal(size=(251, 3))]))[:5]
    s2 = c.logpdf(np.vstack([probe, 50 * rng.standard_cauchy(size=(251, 3))]))[:5]
    check(f"5 {cls.__name__}: escore independe do lote", np.allclose(s1, s2), f"(dif max {np.max(np.abs(s1-s2)):.1e})")

# 6. MLE on simulated data recovers alpha; timing
def sim(kk, nn, alt, nu=None, seed=1):
    r = np.random.default_rng(seed)
    A = r.normal(size=(kk, kk)); S = A @ A.T + kk*np.eye(kk); dd = np.sqrt(np.diag(S)); Rk2 = S/np.outer(dd, dd)
    delta = Rk2 @ alt / np.sqrt(1 + alt @ Rk2 @ alt)
    Om = np.block([[np.ones((1, 1)), delta[None, :]], [delta[:, None], Rk2]])
    X = r.multivariate_normal(np.zeros(kk+1), Om, size=nn)
    Zs = np.where(X[:, :1] > 0, X[:, 1:], -X[:, 1:])
    if nu is not None:
        Zs = Zs / np.sqrt(r.chisquare(nu, size=(nn, 1)) / nu)
    return Zs
alt4 = np.array([2.5, -2.0, 0.0, 0.0])
for cls, nu in ((D.SkewNormalCopulaSklar, None), (D.SkewTCopulaSklar, 8.0)):
    Zs = sim(4, 8000, alt4, nu)
    c = cls(**({} if nu is None else {"df": nu})).fit(Zs)
    err = np.max(np.abs(c.alpha_ - alt4))
    check(f"6 {cls.__name__}: MLE recupera alpha (k=4, n=8000)", err < 0.8,
          f"(verdadeiro {alt4}, estimado {c.alpha_.round(2)})")
for kk in (16, 32):
    alt = np.zeros(kk); alt[0], alt[1] = 2.5, -2.0
    Zs = sim(kk, 5000, alt)
    for cls in (D.SkewNormalCopulaSklar, D.SkewTCopulaSklar):
        t0 = time.time(); c = cls().fit(Zs); dt = time.time() - t0
        t1 = time.time(); c.logpdf(Zs[:1000]); dti = time.time() - t1
        print(f"    tempo {cls.__name__} k={kk} n=5000: ajuste {dt:.1f}s, inferência 1000 pts {dti*1000:.0f} ms")

print("\nRESULTADO:", "todos os testes passaram" if ok else "HÁ FALHAS")
