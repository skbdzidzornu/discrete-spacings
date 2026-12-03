"""
CHAPTER 4 -- REPRODUCTION PIPELINE
=============================================
Single entry point. Running this file regenerates every number and figure
quoted in the chapter. The noise-floor percentiles of Section 4.2 are produced
by setting RUN_NOISE_FLOOR = True (switched off by default, as it takes about
an hour).

    python run_all.py

Every parent pmf is built once from scipy.stats and used exactly as returned. 
For the three infinite-support families (Geometric, Negative Binomial, Poisson),
the support is truncated at X_MAX and left as is; verify_truncation() confirms 
the missing tail probability is at or below double-precision noise across the 
whole range the optimiser searches.

The exact spacing pmf (Theorem 3.1) is implemented twice: theo_general(), the
fast vectorised version used throughout the fitting and plotting below, and
theo_bruteforce(), a direct transcription of the theorem's own zeta/nu/tau
sums using comb() term by term. verify_theorem1() checks the two agree to
machine precision at every rank for each parent, with the slow version being the
audit trail for the fast one.

The parent parameter is estimated by maximum likelihood based on the spacings:
each simulated sample contributes the exact joint probability of its full
spacing vector, given by Theorem 3.4 (joint distribution of the spacing vector).
exact_loglik() evaluates that likelihood for all samples at once, and
verify_joint_law() checks it against a direct, term-by-term evaluation of
Theorem 3.4.

Requires: numpy, scipy, matplotlib
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import minimize_scalar
from scipy.special import comb, gammaln, logsumexp
from collections import Counter
import math
from scipy.signal import correlate

OUT_DIR = "./figs"
N_SIM = 10000
N = 7

# fixed, deterministic seeds -- NOT Python's hash(), which is randomised
# per process and gives a different value on every run
SEEDS_MAIN   = {"Bernoulli": 101, "Binomial": 102, "Geometric": 103,
                "NegBinom": 104, "Poisson": 105}
SEEDS_GROWTH = {("Bernoulli", n): 201 + i
                 for i, n in enumerate((7, 15, 30, 50, 100))}
# (extended below per distribution)

TRUE  = {"Bernoulli": 0.6, "Binomial": 0.5, "Geometric": 0.3,
         "NegBinom": 0.4, "Poisson": 3.0}
PARAMSYM = {"Bernoulli": r"\theta", "Binomial": r"\theta", "Geometric": r"\theta",
            "NegBinom": r"\theta", "Poisson": r"\lambda"}
LABEL = {"Bernoulli": "Bernoulli", "Binomial": "Binomial",
         "Geometric": "Geometric", "NegBinom": "Negative Binomial",
         "Poisson": "Poisson"}
FNAME = {"Bernoulli": "bernoulli", "Binomial": "binomial",
         "Geometric": "geometric", "NegBinom": "nb",
         "Poisson": "poisson"}
COL = {"Bernoulli": "#1f77b4", "Binomial": "#1f77b4", "Geometric": "#1f77b4",
       "NegBinom": "#1f77b4", "Poisson": "#1f77b4"}
# BND (per-distribution optimiser bounds) and X_MAX (truncation for the three
# infinite-support parents) are defined together in Step 1a below, next to the
# truncation-negligibility check that justifies them.

# =============================================================================
#  STEP 1a.  Parent distributions.
#
#  Every PMF is built from scipy.stats, the same library functions used
#  throughout the thesis for the parametric families themselves, evaluated
#  on an explicit support array. For the three infinite-support families used
#  (Geometric, Negative Binomial, Poisson), the array is truncated at X_MAX and
#  used as is. X_MAX is chosen, and verified below, so that the resulting 
# truncation error is far below any precision at which this chapter reports.
# =============================================================================
X_MAX = 200          # truncation for Geometric, Negative Binomial, Poisson
BND   = {"Bernoulli": (0.2, 0.9), "Binomial": (0.2, 0.8),
         "Geometric": (0.15, 0.5), "NegBinom": (0.2, 0.6),
         "Poisson": (1.0, 6.0)}
         # bounds contain the true parameter and are wide relative to the
         # sampling error at N_sim=10,000 (more than 30 SEs on either side
         # of the true value for every parent at n=7).
         # see verify_truncation() for why this matters for X_MAX

def f_bernoulli(x, p):
    """Bernoulli(p) pmf."""
    return stats.bernoulli.pmf(x, p)

def f_binomial(x, p):
    """Binomial(10, p) pmf."""
    return stats.binom.pmf(x, 10, p)

def f_geometric(x, p):
    """Geometric(p) pmf, shifted to start at 0 (number of failures before
    the first success), truncated at X_MAX."""
    return stats.geom.pmf(x + 1, p)   # scipy's geom is on {1,2,...}; shift by 1

def f_negbinom(x, p):
    """Negative Binomial(r=3, p) pmf, truncated at X_MAX."""
    return stats.nbinom.pmf(x, 3, p)

def f_poisson(x, lam):
    """Poisson(lambda) pmf, truncated at X_MAX."""
    return stats.poisson.pmf(x, lam)

PMF_FN = {"Bernoulli": f_bernoulli, "Binomial": f_binomial,
          "Geometric": f_geometric, "NegBinom": f_negbinom,
          "Poisson": f_poisson}
SUPPORT_MAX = {"Bernoulli": 1, "Binomial": 10, "Geometric": X_MAX,
               "NegBinom": X_MAX, "Poisson": X_MAX}

def pmf_of(name, theta):
    """The parent pmf as an array over its (possibly truncated) support --
    built once from scipy.stats, used exactly as returned."""
    x = np.arange(SUPPORT_MAX[name] + 1)
    return PMF_FN[name](x, theta)

def verify_truncation():
    """Confirms X_MAX leaves negligible mass outside the support, across the
    whole bound to which each optimiser search is confined, not just at the true
    parameter, since that is where truncation error could actually enter
    the log-likelihood during fitting."""
    worst = {}
    for name in ("Geometric", "NegBinom", "Poisson"):
        lo, hi = BND[name]
        thetas = np.linspace(lo, hi, 9)
        worst[name] = max(1 - pmf_of(name, th).sum() for th in thetas)
    print("Truncation check (max missing probability across the search bounds,"
          " and the bound n*P(X > X_MAX) at n=100):")
    for name, w in worst.items():
        print(f"  {name}: {w:.2e}   bound at n=100: {100 * w:.2e}")

# =============================================================================
#  STEP 1b.  Exact spacing PMF (Theorem 3.1).
#
#  theo_general() is the fast, vectorised evaluation used throughout this
#  chapter (build once, reuse at every likelihood evaluation during fitting).
#  It implements the same algebraic collapse as the brute-force sum below --
#  a(y) = F(y)^i - F(y-1)^i is the probability that the largest of i
#  observations is exactly y (it is not P(X_{i:n} = y)); 
#  b(t) = Sbar(t-1)^{n-i} - Sbar(t)^{n-i} is the probability the
#  smallest of the remaining n-i observations is exactly t; correlating them
#  and scaling by C(n,i) gives P(G_{i:n}=y+k-y)=P(G_{i:n}=k) summed over y,
#  which is exactly Theorem 3.1's zeta/nu (or zeta/tau) sums performed in
#  closed form rather than by explicit loop.
# =============================================================================
def theo_general(i, n, pmf):
    pmf = np.asarray(pmf, float)
    M = len(pmf) - 1
    F = np.cumsum(pmf)
    # Fext[y+1] = F(y); Fext[0] = F(-1) = 0
    Fext = np.concatenate(([0.0], F))
    Sb = 1.0 - F
    # Sbext[t+1] = Sbar(t); Sbext[0] = Sbar(-1) = 1
    Sbext = np.concatenate(([1.0], Sb))
    C = np.exp(gammaln(n + 1) - gammaln(i + 1) - gammaln(n - i + 1))
    a = Fext[1:] ** i - Fext[:-1] ** i           # a(y), y = 0..M
    b = Sbext[:-1] ** (n - i) - Sbext[1:] ** (n - i)   # b(t), t = 0..M
    p = correlate(b, a, mode="full", method="direct")[len(a) - 1:]
    p = np.clip(p, 0, None) * C
    # k=0 by complement, as in Theorem 3.1's own split
    p[0] = max(0.0, 1.0 - p[1:].sum())
    return p[:M + 1]

def theo_bruteforce(i, n, name, theta):
    """Theorem 3.1, exactly as stated: explicit sums over zeta (and nu, for
    k=0) or zeta and tau (for k>=1), using comb() directly. This is used
    to audit theo_general(), and every line maps onto a term in the theorem 
    statement."""
    pmf = pmf_of(name, theta)
    M = len(pmf) - 1
    Fcdf = np.cumsum(pmf)
    Fm = lambda y: Fcdf[y - 1] if y >= 1 else 0.0   # F(y-1)
    fx = lambda y: pmf[y] if 0 <= y <= M else 0.0    # p(y)
    support = [y for y in range(M + 1) if pmf[y] > 0]
    out = np.zeros(M + 1)

    # k = 0: ties -- Theorem 3.1, zeta and nu sums
    total0 = 0.0
    for y in support:
        for zeta in range(0, i):
            for nu in range(i + 1 - zeta, n - zeta + 1):
                total0 += (
                    comb(n, zeta) * comb(n - zeta, nu)
                    * Fm(y) ** zeta * fx(y) ** nu
                    * (1 - Fcdf[y]) ** (n - zeta - nu)
                )
    out[0] = total0

    # k >= 1: distinct endpoints -- Theorem 3.1, zeta and tau sums
    for k in range(1, M + 1):
        total = 0.0
        for y in support:
            if y + k > M:
                continue
            for zeta in range(0, i):
                for tau in range(1, n - i + 1):
                    total += (
                        comb(n, i) * comb(i, zeta) * comb(n - i, tau)
                        * Fm(y) ** zeta * fx(y) ** (i - zeta)
                        * fx(y + k) ** tau
                        * (1 - Fcdf[y + k]) ** (n - i - tau)
                    )
        out[k] = total
    return out

def verify_theorem1():
    """theo_general() checked against theo_bruteforce(), the literal
    theorem statement, at n=7 for every rank and every parent, at each
    parent's true parameter value."""
    worst = 0.0
    for name in TRUE:
        pmf = pmf_of(name, TRUE[name])
        for i in range(1, N):
            fast = theo_general(i, N, pmf)
            slow = theo_bruteforce(i, N, name, TRUE[name])
            L = min(len(fast), len(slow))
            worst = max(worst, np.abs(fast[:L] - slow[:L]).max())
    print(f"theo_general() vs theo_bruteforce() (literal Theorem 3.1), "
          f"n=7, every rank, every parent: worst discrepancy = {worst:.2e}")
    return worst

# =============================================================================
#  STEP 2.  Simulate + fit, at n=7, deterministic seeds.
# =============================================================================
def draw(name, n, theta, rng):
    if name == "Bernoulli":
        return rng.binomial(1, theta, size=(N_SIM, n))
    if name == "Binomial":
        return rng.binomial(10, theta, size=(N_SIM, n))
    if name == "Geometric":
        return rng.geometric(theta, size=(N_SIM, n)) - 1
    if name == "NegBinom":
        return rng.negative_binomial(3, theta, size=(N_SIM, n))
    if name == "Poisson":
        return rng.poisson(theta, size=(N_SIM, n))

# =============================================================================
#  STEP 2a.  Exact spacing likelihood (Theorem 3.4).
#
#  For a sample with spacing vector g, Theorem 3.4 gives
#      P(G_n = g) = n!/(m_1!...m_r!) * sum_y prod_j p(y + s_j),
#  where s_j are the partial sums of g and m_1..m_r the tie-block sizes.
#  The coefficient does not depend on theta, so it is dropped from the
#  log-likelihood. Writing u = x - min(x) and h(u) = #{x = min(x) + u},
#      prod_j p(y + s_j) = prod_u p(y + u)^h(u),
#  so log prod_j p(y + s_j) = sum_u h(u) log p(y + u) for every shift y at
#  once is a single matrix product. Identical histograms are grouped.
# =============================================================================
def spacing_histograms(X):
    """Value histogram of each sample relative to its minimum, grouped."""
    U = X - X.min(axis=1, keepdims=True)
    H = np.zeros((X.shape[0], U.max() + 1))
    np.add.at(H, (np.repeat(np.arange(X.shape[0]), X.shape[1]), U.ravel()), 1)
    Hu, w = np.unique(H, axis=0, return_counts=True)
    return Hu, w

def exact_loglik(theta, name, Hu, w):
    """Sum over samples of log P_theta(G_n = g), up to the theta-free
    coefficients n!/(m_1!...m_r!) (Theorem 3.4). The outer sum over y is
    truncated at X_MAX for the infinite-support parents."""
    pmf = pmf_of(name, theta)
    with np.errstate(divide="ignore"):
        lp = np.log(pmf)
    W, Y = Hu.shape[1], len(pmf)
    L = np.full((W, Y), -1e300)
    for u in range(min(W, Y)):
        L[u, :Y - u] = np.where(np.isfinite(lp[u:]), lp[u:], -1e300)
    S = Hu @ L                       # S[g, y] = sum_u h_g(u) log p(y+u)
    S[S < -1e250] = -np.inf          # shifts y that put a value off the support
    return float(np.sum(w * logsumexp(S, axis=1)))

def verify_joint_law(n=7, m=40, seed=11):
    """exact_loglik() checked against a direct, term-by-term evaluation of
    Theorem 3.4 on m samples of size n from every parent at its true value."""
    worst = 0.0
    rng = np.random.default_rng(seed)
    for name in TRUE:
        th = TRUE[name]
        pmf = pmf_of(name, th)
        X = draw(name, n, th, rng)[:m]
        direct, const = 0.0, 0.0
        for x in X:
            s = np.sort(x) - np.min(x)
            coef = math.factorial(n)
            for mult in Counter(s.tolist()).values():
                coef //= math.factorial(mult)
            tot = sum(np.prod([pmf[y + v] if y + v < len(pmf) else 0.0
                               for v in s]) for y in range(len(pmf)))
            direct += math.log(coef * tot)
            const += math.log(coef)
        Hu, w = spacing_histograms(X)
        worst = max(worst, abs(exact_loglik(th, name, Hu, w) + const - direct))
    print(f"exact_loglik() vs direct evaluation of Theorem 3.4, n={n}, "
          f"{m} samples per parent: worst discrepancy = {worst:.2e}")
    return worst

def fit_year(name, n, seed):
    """Simulate N_SIM samples of size n at the true parameter and fit theta
    by maximum likelihood based on the spacings (Theorem 3.4). Returns the
    estimate, the per-rank spacing counts C_i(k) used for the empirical
    distributions, and the grouped histograms used by the likelihood."""
    rng = np.random.default_rng(seed)
    X = draw(name, n, TRUE[name], rng)
    Xs = np.sort(X, axis=1)
    G = np.diff(Xs, axis=1)
    C = {i: np.bincount(G[:, i - 1]) for i in range(1, n)}
    Hu, w = spacing_histograms(X)
    res = minimize_scalar(
        lambda th: -exact_loglik(th, name, Hu, w),
        bounds=BND[name], method="bounded", options=dict(xatol=1e-10))
    theta_hat = res.x
    return theta_hat, C, (Hu, w)

def se_observed_information(theta_hat, name, Hw):
    """SE from the observed information, by second finite difference of the
    exact spacing log-likelihood."""
    Hu, w = Hw
    h = max(abs(theta_hat) * 1e-4, 1e-6)
    ll = lambda th: exact_loglik(th, name, Hu, w)
    fpp = (ll(theta_hat + h) - 2 * ll(theta_hat) + ll(theta_hat - h)) / h ** 2
    return np.sqrt(1.0 / (-fpp)) if fpp < 0 else np.nan

def fit_and_report_n7(name):
    """Full n=7 analysis: point estimate, SE (observed information of the
    exact spacing log-likelihood), empirical vs theoretical at every rank, TVD."""
    theta_hat, C, Hw = fit_year(name, N, SEEDS_MAIN[name])
    se = se_observed_information(theta_hat, name, Hw)
    ci = (theta_hat - 1.96 * se, theta_hat + 1.96 * se)

    pmf_hat = pmf_of(name, theta_hat)
    emp, theo, tvd = {}, {}, {}
    for i in range(1, N):
        c = C[i]
        e = c / c.sum()
        t = theo_general(i, N, pmf_hat)
        L = max(len(e), len(t))
        ee = np.zeros(L); ee[:len(e)] = e
        tt = np.zeros(L); tt[:len(t)] = t
        emp[i] = ee; theo[i] = tt
        tvd[i] = 0.5 * np.abs(ee - tt).sum()
    return dict(name=name, theta_hat=theta_hat, se=se, ci=ci,
                emp=emp, theo=theo, tvd=tvd)

# =============================================================================
#  STEP 2b.  Noise floor of the TVD (Section 4.2).
#
#  At a known parameter value, every discrepancy between the empirical and
#  theoretical spacing distributions is sampling noise. noise_floor() repeats
#  the whole procedure (simulate N_SIM samples, fit theta by the exact spacing
#  likelihood, compute TVD_i at the fitted value) `reps` times and returns, for
#  each rank, the 95th percentile of the TVD over the repetitions. The thesis
#  reports that the largest of these is below 0.02 for every parent and n.
#  Repetitions used for the reported check: 300 at n=7; 150 at n=15, 30, 50;
#  300 for the Geometric and Negative Binomial and 60 for the other parents at
#  n=100. This takes about an hour, so it is switched off by default.
# =============================================================================
RUN_NOISE_FLOOR = False
NOISE_REPS = {7: 300, 15: 150, 30: 150, 50: 150, 100: 300}

def noise_floor(name, n, reps, seed_base=700000):
    T = []
    for r in range(reps):
        X = draw(name, n, TRUE[name], np.random.default_rng(seed_base + 1000 * n + r))
        Hu, w = spacing_histograms(X)
        th = minimize_scalar(lambda t: -exact_loglik(t, name, Hu, w),
                             bounds=BND[name], method="bounded",
                             options=dict(xatol=1e-8)).x
        G = np.diff(np.sort(X, axis=1), axis=1)
        pmf = pmf_of(name, th)
        row = []
        for i in range(1, n):
            c = np.bincount(G[:, i - 1]); e = c / c.sum()
            t = theo_general(i, n, pmf)
            L = max(len(e), len(t))
            ee = np.zeros(L); ee[:len(e)] = e
            tt = np.zeros(L); tt[:len(t)] = t
            row.append(0.5 * np.abs(ee - tt).sum())
        T.append(row)
    return np.quantile(np.array(T), 0.95, axis=0)

# =============================================================================
#  STEP 2c.  Quantities quoted in the text of Sections 4.4 and 4.5.
# =============================================================================
def report_ties_and_modes(results):
    """Fitted tie probabilities P(G_{i:7}=0) and spacing modes at each rank."""
    print("\nFitted tie probabilities P(G_{i:7}=0) and spacing modes, i=1..6:")
    for name, r in results.items():
        pmf = pmf_of(name, r["theta_hat"])
        laws = [theo_general(i, N, pmf) for i in range(1, N)]
        print(f"  {name:10}" + "".join(f"{q[0]:>8.4f}" for q in laws)
              + "   modes k: " + " ".join(str(int(np.argmax(q))) for q in laws))

def report_sign_runs(results, mass=1e-3):
    """Longest run of same-signed differences Delta_i(k) over the values of k
    whose theoretical mass exceeds `mass` (Section 4.5.3)."""
    print("\nLongest same-sign run of Delta_i(k) (cells with mass > 0.001), i=1..6:")
    for name, r in results.items():
        runs = []
        for i in range(1, N):
            d = r["emp"][i] - r["theo"][i]
            s = np.sign(d[r["theo"][i] > mass])
            best = cur = 1
            for a, b in zip(s[:-1], s[1:]):
                cur = cur + 1 if (a == b and a != 0) else 1
                best = max(best, cur)
            runs.append(f"{best}/{len(s)}")
        print(f"  {name:10}" + "".join(f"{x:>7}" for x in runs))

def identifiability_check():
    """Section 4.4: P(G_{n-1:n}=0) is strictly monotone in the parameter over
    each search interval, and the Binomial SE at n=7 is largest at 0.5."""
    print("\nStrict monotonicity of P(G_{n-1:n}=0) over the search interval:")
    for name in ("Geometric", "NegBinom", "Poisson"):
        lo, hi = BND[name]
        ths = np.linspace(lo, hi, 120)
        flags = []
        for n in (7, 15, 30, 50, 100):
            v = np.array([theo_general(n - 1, n, pmf_of(name, t))[0] for t in ths])
            d = np.diff(v)
            flags.append(bool((d > 0).all() or (d < 0).all()))
        print(f"  {name:10} n=7,15,30,50,100: {flags}")
    print("Binomial SE at n=7 by true parameter:")
    for th0 in (0.3, 0.5, 0.7):
        X = np.random.default_rng(5).binomial(10, th0, size=(N_SIM, N))
        Hu, w = spacing_histograms(X)
        th = minimize_scalar(lambda t: -exact_loglik(t, "Binomial", Hu, w),
                             bounds=(0.05, 0.95), method="bounded",
                             options=dict(xatol=1e-9)).x
        print(f"  theta={th0}: SE = {se_observed_information(th, 'Binomial', (Hu, w)):.5f}")

# =============================================================================
#  STEP 3.  n-growth study: n = 7, 15, 30, 50, 100, deterministic seeds.
# =============================================================================
def representative_ranks(n, k=6):
    """Six ranks spanning the low, middle, and high portions of 1..n-1,
    the same representative-rank convention used in the application
    chapter. Returns all ranks directly if n-1 <= k."""
    if n - 1 <= k:
        return list(range(1, n))
    idx = np.linspace(1, n - 1, k)
    ranks = sorted(set(int(round(x)) for x in idx))
    pool = [r for r in range(1, n) if r not in ranks]
    while len(ranks) < k and pool:
        ranks.append(pool.pop(0))
        ranks = sorted(set(ranks))
    return ranks[:k]

def supplementary_growth_figs(out_dir=OUT_DIR):
    """Produces the emp-vs-theo and signed-diff figures for n=15,30,50,100
    referenced in the chapter as available in the Appendix. Reuses the identical 
    deterministic seeds as growth_study(), so theta_hat is exactly what Table 4.4
    reports."""
    for name in TRUE:
        for n in (15, 30, 50, 100):
            seed = SEEDS_MAIN[name] * 1000 + n
            theta_hat, C, _ = fit_year(name, n, seed)
            pmf_hat = pmf_of(name, theta_hat)
            ranks = representative_ranks(n, k=6)
            results = {"emp": {}, "theo": {}, "tvd": {}}
            for i in ranks:
                c = C[i]
                e = c / c.sum()
                t = theo_general(i, n, pmf_hat)
                L = max(len(e), len(t))
                ee = np.zeros(L); ee[:len(e)] = e
                tt = np.zeros(L); tt[:len(t)] = t
                results["emp"][i] = ee
                results["theo"][i] = tt
                results["tvd"][i] = 0.5 * np.abs(ee - tt).sum()

            fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5))
            for ax, i in zip(axes.ravel(), ranks):
                e, t = results["emp"][i], results["theo"][i]
                kmax = shared_kmax(e, t)
                k = np.arange(kmax)
                for kk in k:
                    ax.plot([kk, kk], [0, e[kk]], color="#1f77b4", lw=1.2,
                            alpha=.7, zorder=1)
                ax.plot(k, e[:kmax], "o", ms=5, color="#1f77b4",
                        label="Empirical", zorder=3)
                off = 0.06
                for kk in k:
                    ax.plot([kk + off, kk + off], [0, t[kk]], color="#d95f02",
                            lw=1.2, ls="--", alpha=.8, zorder=1)
                ax.plot(k + off, t[:kmax], "s", ms=5, mfc="none",
                        mec="#d95f02", mew=1.3,
                        label="Theoretical", zorder=3)
                ax.set_title(rf"$G_{{{i},{n}}}$", fontsize=10)
                ax.set_xlabel("$k$"); ax.set_ylabel(rf"$P(G_{{{i},{n}}}=k)$")
                ax.set_xticks(np.arange(0, kmax, max(1, kmax // 8)))
                ax.set_xlim(-0.5, kmax - 0.5 + off)
                if i == ranks[0]:
                    ax.legend(frameon=False, fontsize=8)
            fig.suptitle(
                f"Empirical vs theoretical spacing distributions, {LABEL[name]} "
                rf"parent ($n={n}$, $\hat{{{PARAMSYM[name]}}}={theta_hat:.4f}$)",
                fontsize=12.5)
            fig.tight_layout(rect=[0, 0, 1, 0.93])
            fig.savefig(
                f"{out_dir}/{FNAME[name]}_n{n}_emp_vs_theo_grid.png", dpi=175)
            plt.close(fig)

            fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.0))
            for ax, i in zip(axes.ravel(), ranks):
                e, t = results["emp"][i], results["theo"][i]
                kmax = shared_kmax(e, t)
                k = np.arange(kmax); d = e[:kmax] - t[:kmax]
                ax.stem(k, d, basefmt=" ")
                ax.axhline(0, color="0.3", lw=0.8)
                ax.set_title(
                    rf"$\Delta_{{{i}}}(k)$, TVD$={results['tvd'][i]:.4f}$",
                    fontsize=10)
                ax.set_xlabel("$k$"); ax.set_ylabel(rf"$\Delta_i(k)$")
                ax.set_xticks(np.arange(0, kmax, max(1, kmax // 8)))
                ax.set_xlim(-0.3, kmax - 0.7)
            fig.suptitle(f"Signed differences, {LABEL[name]} parent ($n={n}$)",
                        fontsize=12.5)
            fig.tight_layout(rect=[0, 0, 1, 0.93])
            fig.savefig(
                f"{out_dir}/{FNAME[name]}_n{n}_signed_diff_grid.png", dpi=175)
            plt.close(fig)
    print("Supplementary n=15,30,50,100 figures written.")

def growth_study():
    out = {}
    for name in TRUE:
        out[name] = {}
        for j, n in enumerate((7, 15, 30, 50, 100)):
            seed = SEEDS_MAIN[name] if n == 7 else SEEDS_MAIN[name] * 1000 + n
            # n=7 uses the identical seed as Table 4.2's dedicated analysis, so
            # the two tables agree exactly at their one shared sample size;
            # n=15,30,50,100 each use their own distinct, deterministic seed
            theta_hat, C, Hw = fit_year(name, n, seed)
            se = se_observed_information(theta_hat, name, Hw)
            pmf_hat = pmf_of(name, theta_hat)
            tvds, d0s = [], []
            for i in range(1, n):
                c = C[i]
                e = c / c.sum()
                t = theo_general(i, n, pmf_hat)
                L = max(len(e), len(t))
                ee = np.zeros(L); ee[:len(e)] = e
                tt = np.zeros(L); tt[:len(t)] = t
                tvds.append(0.5 * np.abs(ee - tt).sum())
                d0s.append(ee[0] - tt[0])
            p0 = theo_general(1, n, pmf_of(name, TRUE[name]))[0]  # at TRUE theta
            out[name][n] = dict(theta_hat=theta_hat, se=se,
                                mean_tvd=np.mean(tvds), max_tvd=np.max(tvds),
                                mean_d0=np.mean(d0s), p0=p0)
    return out

# =============================================================================
#  STEP 4.  Figures.
# =============================================================================
def fig_emp_vs_theo(results, out_dir=OUT_DIR):
    for name, r in results.items():
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
        for ax, i in zip(axes.ravel(), range(1, 7)):
            e, t = r["emp"][i], r["theo"][i]
            kmax = shared_kmax(e, t)
            k = np.arange(kmax)
            for kk in k:
                ax.plot([kk, kk], [0, e[kk]], color="#1f77b4", lw=1.2,
                        alpha=.7, zorder=1)
            ax.plot(k, e[:kmax], "o", ms=5, color="#1f77b4",
                    label="Empirical", zorder=3)
            off = 0.06
            for kk in k:
                ax.plot([kk + off, kk + off], [0, t[kk]], color="#d95f02",
                        lw=1.2, ls="--", alpha=.8, zorder=1)
            ax.plot(k + off, t[:kmax], "s", ms=5, mfc="none",
                    mec="#d95f02", mew=1.3,
                    label="Theoretical", zorder=3)
            ax.set_title(f"$G_{{{i},7}}$", fontsize=10)
            ax.set_xlabel("$k$"); ax.set_ylabel(f"$P(G_{{{i},7}}=k)$")
            ax.set_xticks(np.arange(0, kmax, 1))
            ax.set_xlim(-0.5, kmax - 0.5 + off)
            if i == 1:
                ax.legend(frameon=False, fontsize=8)
        fig.suptitle(
            f"Empirical vs theoretical spacing distributions, "
            f"{LABEL[name]} parent "
            rf"($\hat{{{PARAMSYM[name]}}}={r['theta_hat']:.4f}$)",
            fontsize=12.5)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(f"{out_dir}/{FNAME[name]}_emp_vs_theo_grid.png", dpi=175)
        plt.close(fig)

def shared_kmax(e, t):
    """Single k-range rule used by both fig_emp_vs_theo and fig_signed_diff,
    so the two figure types align on what range of k a rank displays:
    extend to the 99.9% theoretical mass point, to the largest k
    at which the empirical distribution has any observed mass, or to 4,
    whichever reaches furthest, capped by the arrays' own lengths."""
    kmax = max(int(np.searchsorted(np.cumsum(t), 0.999)) + 1, 4,
               int(np.nonzero(e)[0].max()) + 1)
    return min(kmax, len(e), len(t))

def fig_signed_diff(results, out_dir=OUT_DIR):
    """Stem-plot style: one vertical stem per k, no fill."""
    for name, r in results.items():
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.0))
        for ax, i in zip(axes.ravel(), range(1, 7)):
            e, t = r["emp"][i], r["theo"][i]
            kmax = shared_kmax(e, t)
            k = np.arange(kmax); d = e[:kmax] - t[:kmax]
            ax.stem(k, d, basefmt=" ")
            ax.axhline(0, color="0.3", lw=0.8)
            ax.set_title(
                rf"$\Delta_{{{i}}}(k)$, TVD$={r['tvd'][i]:.4f}$", fontsize=10)
            ax.set_xlabel("$k$"); ax.set_ylabel(r"$\Delta_i(k)$")
            ax.set_xticks(np.arange(0, kmax, max(1, kmax // 8)))
            ax.set_xlim(-0.3, kmax - 0.7)
        fig.suptitle(f"Signed differences, {LABEL[name]} parent", fontsize=12.5)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(f"{out_dir}/{FNAME[name]}_signed_diff_grid.png", dpi=175)
        plt.close(fig)

def fig_n_growth_tvd(growth, out_dir=OUT_DIR):
    """Mean TVD against n, one line per parent distribution, complementing
    the n-growth table with a single comparative view of how fast each
    parent's empirical-theoretical agreement improves as n grows."""
    ns = (7, 15, 30, 50, 100)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    markers = {"Bernoulli": "o", "Binomial": "s", "Geometric": "^",
               "NegBinom": "D", "Poisson": "v"}
    for name in TRUE:
        tvds = [growth[name][n]["mean_tvd"] for n in ns]
        ax.plot(ns, tvds, marker=markers[name], ms=6, lw=1.6, label=LABEL[name])
    ax.set_xlabel("$n$"); ax.set_ylabel("Mean TVD")
    ax.set_title(
        "Mean total variation distance against $n$, by parent distribution")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/n_growth_tvd.png", dpi=175)
    plt.close(fig)

# =============================================================================
#  RUN
# =============================================================================
if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Checking that truncation is negligible across the "
          "optimiser's search range...")
    verify_truncation()

    print("\nVerifying Theorem 3.1 implementation against "
          "brute-force enumeration...")
    verify_theorem1()

    print("\nVerifying the exact spacing likelihood against Theorem 3.4...")
    verify_joint_law()

    print("\nFitting n=7 main results...")
    results = {name: fit_and_report_n7(name) for name in TRUE}
    print(f"\n{'Parent':10}{'theta_hat':>12}{'SE':>10}{'95% CI':>22}")
    for name, r in results.items():
        ci_str = f"[{r['ci'][0]:.4f},{r['ci'][1]:.4f}]"
        print(f"{name:10}{r['theta_hat']:>12.4f}{r['se']:>10.4f}{ci_str:>22}")

    print("\nTVD by rank:")
    for name, r in results.items():
        print(f"  {name:10}"
              + "".join(f"{r['tvd'][i]:>8.4f}" for i in range(1, 7)))

    if RUN_NOISE_FLOOR:
        print("\nNoise floor: largest rank-wise 95th percentile of the TVD")
        for n_ in (7, 15, 30, 50, 100):
            for name in TRUE:
                reps = NOISE_REPS[n_]
                if n_ == 100 and name not in ("Geometric", "NegBinom"):
                    reps = 60
                print(f"  n={n_:3d} {name:10}"
                      f"{noise_floor(name, n_, reps).max():8.4f}")

    report_ties_and_modes(results)
    report_sign_runs(results)
    identifiability_check()

    print("\nRunning n-growth study (n=7,15,30,50,100)...")
    growth = growth_study()
    print(f"\n{'Parent':10}{'n':>5}{'theta_hat':>11}{'SE':>9}{'MeanTVD':>10}{'MaxTVD':>9}")
    for name in TRUE:
        for n in (7, 15, 30, 50, 100):
            g = growth[name][n]
            print(f"{name:10}{n:>5}{g['theta_hat']:>11.4f}{g['se']:>9.4f}"
                  f"{g['mean_tvd']:>10.4f}{g['max_tvd']:>9.4f}")
        m7, m100 = growth[name][7]['mean_tvd'], growth[name][100]['mean_tvd']
        print(f"{'':10}reduction in mean TVD from n=7 to n=100: "
              f"{100 * (1 - m100 / m7):.1f}%")

    print("\nWriting figures...")
    fig_emp_vs_theo(results)
    fig_signed_diff(results)
    fig_n_growth_tvd(growth)
    print(f"All 11 in-chapter figures written to {OUT_DIR}")

    print("\nWriting supplementary n=15,30,50,100 figures "
          "(referenced in the chapter as available in the "
          "Appendix)...")
    supplementary_growth_figs()
    print(f"All 40 supplementary figures written to {OUT_DIR}")
