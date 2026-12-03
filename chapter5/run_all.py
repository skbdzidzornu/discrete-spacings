"""
CHAPTER 5 -- REPRODUCTION PIPELINE
============================================
Single entry point. Running this one file, unmodified except for the two
paths below, regenerates every value quoted in the chapter, every table,
and every figure, from the raw data.

    python run_all_ch5.py

Requires: numpy, pandas, scipy, matplotlib, openpyxl
Requires in the same folder: spacing.py, sppoint.py, tail_sample.py,
exact_spacing.py, forward_endpoint.py

Each year's parent is estimated twice. The marginal DGPD likelihood (5.2)
serves the fit assessment (Table 5.2, Figure 5.1). The exact spacing
likelihood (5.5), built on the joint distribution of the spacing vector
(Theorem 3.4), gives the parent used everywhere else. Uncertainty about each
year's endpoint and each year's forward age is given by 95% profile-
likelihood intervals; summary rows report averages over the thirty years.

Runtime: about 60 minutes on two cores. Set RUN_KS = False to skip the
bootstrap KS test (about 30 minutes of it).
"""
import os
import json
from multiprocessing import Pool
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.special import gammaln

# marginal DGPD MLE, exact PMF (Theorem 1), survival fn
from spacing import fit, theo, _S
# point evaluation, incl. the k=0 (tied) branch
from sppoint import logpmf_points
# threshold, record and top-q excesses of each year
from tail_sample import load_year
# exact spacing likelihood (Theorem 3.4), its MLE and profile intervals
import exact_spacing as ES
# conditional leadership gap, k*
from forward_endpoint import kstar, H_cond

# ---------------------------------------------------------------- CONFIGURE
DATA_DIR = "."                       # <-- folder holding the two .xlsx files
OUT_DIR  = "./output"                # <-- where figures and results are written
KS_B     = 200                       # bootstrap replicates for the KS test
KS_SEED  = 0
RUN_KS   = True
N_PROC   = 2                         # processes for the yearly fits
# ---------------------------------------------------------------------------

D = 365.25
COL = {"Men": "#1f77b4", "Women": "#b8202f"}
SPEC = [("ages_19862015__men.xlsx", "Men", 1000),
        ("ages_19862015__women.xlsx", "Women", 1500)]
REP_YEARS = (1990, 1995, 2000, 2005, 2010, 2015)
ALPHAS = (0.05, 0.01, 0.005, 0.001)  # probability levels of Table alpha-sens
DROP_95 = 1.920729410347062          # chi2_1(0.95)/2, two-sided 95% interval
DROP_90 = 1.352771727047702          # chi2_1(0.90)/2, one-sided 95% bounds
REF = {"Men": 114.1, "Women": 115.7}     # Einmahl et al. (2019), mean endpoint
REF_UB = {"Men": 119.6, "Women": 120.3}  # mean one-sided 95% upper bound

# the six representative ranks used for the top-q alignment check,
# to give a representative spread across the low, middle, and high
# portions of the tail
ALIGN_RANKS = {"Men": [151, 241, 316, 391, 512, 635],
               "Women": [31, 376, 496, 691, 830, 1025]}

# =============================================================================
#  STEP 1.  Fit every year: marginal MLE (fit assessment) and the exact
#  spacing MLE (the parent used for alignment and the endpoint analysis).
# =============================================================================
def print_descriptive_stats(data_dir=DATA_DIR):
    """Table t51: descriptive statistics of the pooled ages at death, by sex.
    Computed directly from the raw spreadsheets."""
    print("\n" + "=" * 78)
    print("TABLE t51: Descriptive statistics of ages at death, 1986-2015")
    print("=" * 78)
    for fname, lab, _ in SPEC:
        path = os.path.join(data_dir, fname)
        df = pd.read_excel(path, header=None)
        all_ages_days = []
        cohort_sizes = {}
        for j in range(30):
            yr = 1986 + j
            col = df.iloc[:, j].dropna().to_numpy()
            all_ages_days.append(col)
            cohort_sizes[yr] = len(col)
        ages_days = np.concatenate(all_ages_days)
        ages_yr = ages_days / D
        smallest_yr = min(cohort_sizes, key=cohort_sizes.get)
        largest_yr = max(cohort_sizes, key=cohort_sizes.get)
        print(f"\n{lab}")
        print(f"  Total observations       : {len(ages_days):,}")
        print(f"  Number of annual cohorts : 30")
        print(f"  Minimum age (years)      : {ages_yr.min():.2f}")
        print(f"  Maximum age (years)      : {ages_yr.max():.2f}  "
              f"({ages_days.max():.0f} days)")
        print(f"  Mean age (years)         : {ages_yr.mean():.2f}")
        print(f"  Median age (years)       : {np.median(ages_yr):.2f}")
        print(f"  Standard deviation (yrs) : {ages_yr.std(ddof=1):.2f}")
        print(f"  95th percentile (years)  : {np.percentile(ages_yr, 95):.2f}")
        print(f"  99th percentile (years)  : {np.percentile(ages_yr, 99):.2f}")
        print(f"  Smallest annual cohort   : "
              f"{cohort_sizes[smallest_yr]:,} ({smallest_yr})")
        print(f"  Largest annual cohort    : "
              f"{cohort_sizes[largest_yr]:,} ({largest_yr})")

def endpoint_days(u, xi, sig):
    """Largest age in the support of the fitted parent, eq. (5.6), in days."""
    return u + 1 + np.floor(-sig / xi)

def fit_one_year(args):
    """Marginal MLE, exact spacing MLE, and 95% profile-likelihood intervals
    for the endpoint and for the forward age at each level in ALPHAS."""
    lab, yr, q, u, rec, ex = args
    ex = np.sort(ex)
    xm, sm, se_xm, se_sm = fit(ex.astype(float))           # marginal MLE
    f = ES.fit_spacing(ex)                                   # exact spacing MLE
    e = int(ex.max())
    end_q = lambda xi, s: endpoint_days(u, xi, s) / D
    age_q = {a: (lambda xi, s, a=a: (rec + kstar(a, e, q, xi, s)) / D)
             for a in ALPHAS}
    R95 = ES.LikelihoodRegion(ex, f, DROP_95)
    R90 = ES.LikelihoodRegion(ex, f, DROP_90)
    fwd = {}
    for a in ALPHAS:
        lo, hi = R95.range_of(age_q[a])
        fwd[str(a)] = (float((rec + kstar(a, e, q, f["xi"], f["sig"])) / D),
                       float(lo), float(hi))
    end_ci = R95.range_of(end_q)
    print(f"  {lab} {yr}: xi={f['xi']:.4f} sig={f['sig']:.2f} "
          f"end={end_q(f['xi'], f['sig']):.2f} "
          f"[{end_ci[0]:.2f}, {end_ci[1]:.2f}]",
          flush=True)
    return dict(yr=yr, u=int(u), rec=int(rec), g=int(np.diff(ex)[-1]), n=q,
                ex=ex.tolist(), e=e, xi=f["xi"], sig=f["sig"],
                se_xi=f["se_xi"], se_sig=f["se_sig"], converged=f["success"],
                end=float(end_q(f["xi"], f["sig"])),
                end_ci=(float(end_ci[0]), float(end_ci[1])),
                end_ub=float(R90.range_of(end_q)[1]), fwd=fwd,
                xi_marg=xm, sig_marg=sm, se_xi_marg=se_xm, se_sig_marg=se_sm)

def _fit_tied(args):
    """Exact spacing fit of one tied cohort with every age tied at the q-th
    largest retained (sample size q + m - 1 for m tied ages)."""
    lab, yr, u, ex = args
    f = ES.fit_spacing(np.sort(ex))
    return lab, yr, float(endpoint_days(u, f["xi"], f["sig"]) / D)

def tie_sensitivity(res, data_dir=DATA_DIR):
    """Cohorts in which the q-th and (q+1)-th largest ages are tied. The main
    analysis keeps exactly q ages above a threshold one day below the q-th
    largest; here every age tied at the q-th largest is retained instead,
    and the fitted endpoint is compared (Section 5.4.1)."""
    print("\n" + "=" * 78)
    print("TIES AT THE THRESHOLD: fitted endpoint with all tied ages retained")
    print("=" * 78)
    jobs = []
    for fname, lab, q in SPEC:
        df = pd.read_excel(os.path.join(data_dir, fname), header=None)
        for j in range(30):
            v = np.sort(df.iloc[:, j].dropna().astype(int).values)
            if v[-q] == v[-(q + 1)]:
                u = v[-q] - 1
                jobs.append((lab, 1986 + j, int(u), v[v >= v[-q]] - u - 1))
    with Pool(N_PROC) as P:
        out = P.map(_fit_tied, jobs)
    summ = {}
    for _, lab, q in SPEC:
        rows = {r["yr"]: r for r in res[lab]}
        ch = [(yr, e - rows[yr]["end"],
               rows[yr]["end_ci"][1] - rows[yr]["end_ci"][0])
              for l, yr, e in out if l == lab]
        d = np.array([c[1] for c in ch])
        summ[lab] = dict(n_tied=len(ch), max_abs=float(np.abs(d).max()),
                         mean_change=float(d.sum() / len(rows)))
        print(f"  {lab}: {len(ch)} tied cohorts; largest change in a cohort's "
              f"endpoint {np.abs(d).max():.2f} years; change in the 30-year mean "
              f"endpoint {d.sum() / len(rows):+.4f} years")
        for yr, dd, w in ch:
            print(f"    {yr}: change {dd:+.4f} years "
                  f"(profile-interval width {w:.2f})")
    return summ

def build_all(data_dir=DATA_DIR):
    """Returns {sex: [ {yr, u, rec, g, n, ex, e, xi, sig, se_xi, se_sig,
    end, end_ci, end_ub, fwd, xi_marg, sig_marg, ...}, ... 30 years ... ]}."""
    jobs = []
    for fname, lab, q in SPEC:
        df = pd.read_excel(os.path.join(data_dir, fname), header=None)
        for j in range(30):
            u, rec, ex = load_year(df, j, q)
            jobs.append((lab, 1986 + j, q, int(u), int(rec), np.asarray(ex)))
    with Pool(N_PROC) as P:
        out = P.map(fit_one_year, jobs)
    res = {"Men": [], "Women": []}
    for job, r in zip(jobs, out):
        r["ex"] = np.array(r["ex"])
        res[job[0]].append(r)
    return res

def print_exact_fit_table(res):
    """Table gapparams: exact spacing fits with SEs and the observed gap."""
    print("\n" + "=" * 78)
    print("TABLE gapparams: exact spacing likelihood fits")
    print("=" * 78)
    for lab, rows in res.items():
        print(f"\n{lab}")
        for r in rows:
            if r["yr"] in REP_YEARS:
                print(f"  {r['yr']}  xi={r['xi']:.4f} ({r['se_xi']:.4f})  "
                      f"sig={r['sig']:.2f} ({r['se_sig']:.2f})  g={r['g']}")
        xi = np.array([r["xi"] for r in rows])
        print(f"  all 30 fits converged: {all(r['converged'] for r in rows)}; "
              f"xi in [{xi.min():.4f}, {xi.max():.4f}], all > -0.5: "
              f"{bool((xi > -0.5).all())}")
        print(f"  median observed gap {np.median([r['g'] for r in rows]):.0f} d")

# =============================================================================
#  STEP 2.  DGPD fit assessment: marginal MLE, Wald test for xi<0, and a
#  parametric-bootstrap KS test.  (Table q1, Figure f51.)
# =============================================================================
def sample_dgpd(xi, sig, n, rng):
    """Inverse-CDF sampling from the fitted DGPD."""
    W = int(np.floor(-sig / xi))
    # Fcdf[m+1] = P(X<=m), m=-1..W
    Fcdf = 1 - _S(np.arange(-1, W + 1) + 1, xi, sig)
    u = rng.uniform(size=n)
    idx = np.searchsorted(Fcdf, u, side="left")
    return np.clip(idx - 1, 0, W)

def ks_stat(x, xi, sig):
    """KS statistic for the bootstrap goodness-of-fit test. At each observed
    value v it compares the empirical distribution function at v and just
    below v with the fitted value at v, and returns the largest absolute
    difference. The same statistic is computed for every bootstrap sample
    (ks_bootstrap_pvalue), so the p-value is calibrated for it."""
    xs = np.sort(x)
    n = len(xs)
    vals = np.unique(xs)
    Femp_at = np.searchsorted(xs, vals, side="right") / n
    Femp_before = np.searchsorted(xs, vals, side="left") / n
    Ffit_at = 1 - _S(vals + 1, xi, sig)
    return max(np.abs(Femp_at - Ffit_at).max(),
               np.abs(Femp_before - Ffit_at).max())

def ks_bootstrap_pvalue(x, xi_hat, sig_hat, B=KS_B, seed=KS_SEED):
    rng = np.random.default_rng(seed)
    D_obs = ks_stat(x, xi_hat, sig_hat)
    n = len(x)
    count = 0
    for _ in range(B):
        xb = sample_dgpd(xi_hat, sig_hat, n, rng)
        xb_xi, xb_sig, _, _ = fit(xb.astype(float))
        if ks_stat(xb, xb_xi, xb_sig) >= D_obs:
            count += 1
    return count / B

def ks_all(res):
    """Bootstrap KS p-value and one-sided Wald p-value for every cohort
    (marginal MLE). Tables q1 and app-q1."""
    out = {}
    for lab, rows in res.items():
        out[lab] = []
        for r in rows:
            out[lab].append(dict(
                yr=r["yr"], xi=r["xi_marg"], se_xi=r["se_xi_marg"],
                sig=r["sig_marg"], se_sig=r["se_sig_marg"],
                phi=float(norm.cdf(r["xi_marg"] / r["se_xi_marg"])),
                ks=ks_bootstrap_pvalue(r["ex"], r["xi_marg"], r["sig_marg"])))
    return out

def print_fit_assessment_table(ks):
    print("\n" + "=" * 78)
    print("TABLE q1: DGPD fit assessment (marginal MLE)")
    print("=" * 78)
    for lab, rows in ks.items():
        print(f"\n{lab}")
        for r in rows:
            if r["yr"] in REP_YEARS:
                phi = "<0.001" if r["phi"] < 0.001 else f"{r['phi']:.3f}"
                print(f"  {r['yr']}  xi {r['xi']:.4f} ({r['se_xi']:.4f})  "
                      f"sig {r['sig']:.2f} ({r['se_sig']:.2f})  Phi {phi}  "
                      f"KS p {r['ks']:.3f}")
        rej = [r["yr"] for r in rows if r["ks"] < 0.05]
        print(f"  KS rejects at 5% in {len(rej)} of 30 years: {rej}")
        print(f"  all thirty xi_marg < 0: {all(r['xi'] < 0 for r in rows)}; "
              f"largest Phi(z) = {max(r['phi'] for r in rows):.4f}")

def fig_dgpd_fit(res, data_dir=DATA_DIR, out_dir=OUT_DIR):
    """Figure f51: empirical vs fitted DGPD survival functions, three
    representative years, both sexes. Empirical in black (matches every
    other empirical-vs-theoretical figure's convention of a neutral colour
    for the data side), fitted DGPD in the sex colour, solid. 
    """
    fig, axes = plt.subplots(2, 3, figsize=(13.4, 7.6))
    for r_, lab in enumerate(("Men", "Women")):
        rows = res[lab]
        q = rows[0]["n"]
        for c_, y in enumerate((1990, 2000, 2015)):
            d = [row for row in rows if row["yr"] == y][0]
            ex = d["ex"]
            xi, sig = d["xi_marg"], d["sig_marg"]
            xs = np.sort(ex)
            n = len(xs)
            vals = np.unique(xs)
            emp_surv = 1 - (np.searchsorted(xs, vals, side="left") / n)
            # append a terminal point one unit past the observed maximum,
            # with survival effectively zero: nothing was observed beyond
            # the maximum, so the true empirical survival function must
            # drop to zero there, not hold flat at the last step's height
            vals_plot = np.append(vals, vals[-1] + 1)
            emp_surv_plot = np.append(emp_surv, 1e-6)
            k_full = np.arange(0, int(-sig / xi) + 1)
            fit_surv_full = _S(k_full, xi, sig)
            keep = fit_surv_full > 1e-4
            k, fit_surv = k_full[keep], fit_surv_full[keep]
            ax = axes[r_, c_]
            ax.step((vals_plot + d["u"]) / D, emp_surv_plot, where="post",
                    color="black", lw=1.3, label="Empirical")
            ax.plot((k + d["u"]) / D, fit_surv, "-", color=COL[lab], lw=2.0,
                    label="Fitted dGPD")
            ax.set_yscale("log"); ax.set_ylim(1e-4, 1.5)
            ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xlabel("Age (years)"); ax.set_ylabel("Survival (log)")
            ax.set_title(f"{lab}, {y}  (top {q})\n"
                        rf"$\hat\gamma={xi:.4f}$ (SE {d['se_xi_marg']:.4f})",
                        fontsize=10)
            if r_ == 0 and c_ == 0:
                ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/dgpd_fit.png", dpi=185)
    plt.close(fig)

# =============================================================================
#  STEP 3. Top-q alignment: empirical vs predicted spacing distribution at
#  six representative ranks, pooled across the thirty years.
#  (Table topq-align, Figures topq_align_men / topq_align_women.)
# =============================================================================
def align_one_rank(res, lab, q, i):
    """For rank i: pool the years' observed gaps into an empirical
    distribution, and average the years' own predicted distributions
    (each at that year's own fit) into the comparison target."""
    rows = res[lab]
    n_years = len(rows)
    obs_gaps, theo_pmfs = [], []
    for r in rows:
        ex = r["ex"]
        g = int(ex[i] - ex[i - 1])
        obs_gaps.append(g)
        theo_pmfs.append(theo(i, q, r["xi"], r["sig"]))
    maxlen = max(len(p) for p in theo_pmfs)
    theo_avg_full = np.zeros(maxlen)
    for p in theo_pmfs:
        theo_avg_full[:len(p)] += p
    theo_avg_full /= n_years
    cum = np.cumsum(theo_avg_full)
    kmax = max(int(np.searchsorted(cum, 0.99)) + 1, max(obs_gaps) + 1, 6)
    emp = np.bincount(obs_gaps, minlength=kmax)[:kmax] / n_years
    # theo_avg_full may be shorter than kmax (if some observed gap exceeds
    # every pooled year's own theoretical support; rare but must be
    # handled explicitly, not silently truncated by slicing past the end)
    theo_avg = np.zeros(kmax)
    theo_avg[:min(kmax, len(theo_avg_full))] = theo_avg_full[:kmax]
    tvd = 0.5 * np.abs(emp - theo_avg).sum()
    return emp, theo_avg, tvd

def compute_alignment(res):
    """Returns {sex: {rank: (emp, theo, tvd)}}."""
    out = {}
    for fname, lab, q in SPEC:
        out[lab] = {}
        for i in ALIGN_RANKS[lab]:
            out[lab][i] = align_one_rank(res, lab, q, i)
    return out

def print_alignment_table(align):
    print("\n" + "=" * 78)
    print("TABLE topq-align: total variation distance at "
          "six representative ranks")
    print("=" * 78)
    for lab in ("Men", "Women"):
        print(f"\n{lab}")
        for i in ALIGN_RANKS[lab]:
            _, _, tvd = align[lab][i]
            print(f"  i={i:5d}: TVD = {tvd:.4f}")

def fig_topq_alignment(align, out_dir=OUT_DIR):
    for lab in ("Men", "Women"):
        ranks = ALIGN_RANKS[lab]
        fig, axes = plt.subplots(2, 3, figsize=(14, 7.2))
        for idx, (ax, i) in enumerate(zip(axes.ravel(), ranks)):
            emp, th, tvd = align[lab][i]
            kmax = len(emp); k = np.arange(kmax)
            for kk in k:
                ax.plot([kk, kk], [0, emp[kk]], color=COL[lab], lw=1.1,
                        alpha=.7, zorder=1)
            ax.plot(k, emp, "o", ms=4.5, color=COL[lab], label="Empirical",
                    zorder=3)
            off = max(0.06, kmax * 0.01)
            for kk in k:
                ax.plot([kk + off, kk + off], [0, th[kk]], color="black", lw=1.1,
                        ls="--", alpha=.8, zorder=1)
            ax.plot(k + off, th, "s", ms=4.5, mfc="none", mec="black", mew=1.1,
                    label="Theoretical", zorder=3)
            ax.set_title(f"rank $i={i}$ (TVD={tvd:.4f})", fontsize=9.5)
            ax.set_xlabel("$k$"); ax.set_ylabel(f"$P(G_{{{i},q}}=k)$")
            step = max(1, kmax // 8)
            ax.set_xticks(np.arange(0, kmax, step))
            if idx == 0:
                ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(f"{out_dir}/topq_align_{lab.lower()}.png", dpi=170)
        plt.close(fig)

# =============================================================================
#  STEP 4.  Endpoint tables (kstar-summary, endpoint-comparison, alpha-sens)
#  and the whole-tail tie proportion.
# =============================================================================
def print_alignment_details(align):
    """Modes, tie mass and distinct-gap mass at the representative ranks."""
    print("\nAlignment details (modes; P(k=0); |difference in P(k>=1)|)")
    for lab in ("Men", "Women"):
        for i in ALIGN_RANKS[lab]:
            emp, th, tvd = align[lab][i]
            em = np.flatnonzero(emp == emp.max()).tolist()
            print(f"  {lab} i={i:5d}: mode emp {em} (mass {emp.max():.4f}) "
                  f"pred {int(np.argmax(th))}  P0 pred {th[0]:.4f}  "
                  f"|diff P(k>=1)| {abs(emp[0] - th[0]):.4f}")

def print_proposition_check(res):
    """Proposition 5.1: H_t(k) = H_t(1) Fbar(r_t+k-1)/Fbar(r_t) for k >= 1,
    and the age at alpha -> 0 equals the fitted endpoint (5.6)."""
    worst, worst_end, h1 = 0.0, 0.0, []
    for lab, rows in res.items():
        for r in rows:
            H = H_cond(r["e"], r["n"], r["xi"], r["sig"])
            W = int(np.floor(-r["sig"] / r["xi"]))
            Sb = _S(np.arange(W + 2), r["xi"], r["sig"])   # P(X >= y)
            k = np.arange(1, len(H))
            worst = max(worst, np.abs(H[1:] - H[1] * Sb[r["e"] + k]
                                      / Sb[r["e"] + 1]).max())
            a0 = (r["rec"] + kstar(0.0, r["e"], r["n"], r["xi"], r["sig"])) / D
            worst_end = max(worst_end, abs(a0 - r["end"]) * D)
            h1.append(H[1])
    print(f"\nProposition 5.1 check: largest |H_t(k) - H_t(1) Fbar ratio| = "
          f"{worst:.2e}; largest |alpha->0 age - fitted endpoint| = "
          f"{worst_end:.0f} days; H_t(1) in [{min(h1):.4f}, {max(h1):.4f}]")

def summary_rows(res):
    """Averages over the thirty years: age, average profile bounds."""
    out = {}
    for lab, rows in res.items():
        d = {}
        for a in ALPHAS:
            v = np.array([r["fwd"][str(a)] for r in rows])
            K = np.array([kstar(a, r["e"], r["n"], r["xi"], r["sig"])
                          for r in rows])
            d[a] = (K.mean(), v[:, 0].mean(), v[:, 1].mean(), v[:, 2].mean())
        K0 = np.array([kstar(0.0, r["e"], r["n"], r["xi"], r["sig"])
                       for r in rows])
        E = np.array([r["end"] for r in rows])
        C = np.array([r["end_ci"] for r in rows])
        d[0.0] = (K0.mean(), E.mean(), C[:, 0].mean(), C[:, 1].mean())
        d["ub"] = float(np.mean([r["end_ub"] for r in rows]))
        d["width"] = C[:, 1] - C[:, 0]
        out[lab] = d
    return out

def print_endpoint_tables(res):
    S = summary_rows(res)
    print("\n" + "=" * 78)
    print("TABLE alpha-sens: mean k*, mean age, mean 95% profile bounds")
    print("=" * 78)
    for lab in ("Men", "Women"):
        print(f"\n{lab}")
        for a in ALPHAS + (0.0,):
            k, m, lo, hi = S[lab][a]
            print(f"  alpha={a:<6} k* {k:7.1f} d ({k/D:.2f} yr)  age {m:.2f}"
                  f"  mean profile bounds [{lo:.2f}, {hi:.2f}]")
        w = S[lab]["width"]
        print(f"  mean one-sided 95% upper bound of the endpoint "
              f"{S[lab]['ub']:.2f} (Einmahl et al. {REF_UB[lab]})")
        print(f"  endpoint profile-interval width: median {np.median(w):.2f}, "
              f"range [{w.min():.2f}, {w.max():.2f}]")
    print("\nTABLE kstar-summary: representative years")
    for lab, rows in res.items():
        print(f"\n{lab}")
        for r in rows:
            if r["yr"] in REP_YEARS:
                k5 = kstar(0.05, r["e"], r["n"], r["xi"], r["sig"])
                k0 = kstar(0.0, r["e"], r["n"], r["xi"], r["sig"])
                a5 = r["fwd"]["0.05"]
                print(f"  {r['yr']}  r_t {r['rec']/D:.2f}  k*(0.05) {k5} d "
                      f"({k5/D:.2f})  age {a5[0]:.2f} [{a5[1]:.2f}, {a5[2]:.2f}]"
                      f"   k*(0) {k0} d ({k0/D:.2f})  endpoint {r['end']:.2f} "
                      f"[{r['end_ci'][0]:.2f}, {r['end_ci'][1]:.2f}]")

def print_tie_table(res, data_dir=DATA_DIR):
    print("\n" + "=" * 78)
    print("TABLE: whole-tail tie proportion, observed vs predicted")
    print("=" * 78)
    for fname, lab, q in SPEC:
        rows = res[lab]
        O, T = [], []
        for r in rows:
            ex = r["ex"]
            gaps = np.diff(ex)
            lp = np.exp(logpmf_points(q, r["xi"], r["sig"],
                                       list(range(1, q)), [0] * (q - 1)))
            O.append(np.mean(gaps == 0))
            T.append(lp.mean())
        O, T = np.array(O), np.array(T)
        print(f"  {lab}: observed {O.mean():.4f}  predicted {T.mean():.4f}")

# =============================================================================
#  STEP 5.  Remaining figures: leadership-gap PMF, k*, forward endpoint by
#  year, and the alpha-convergence curve.
# =============================================================================
def fig_leadership_pmf(res, out_dir=OUT_DIR):
    fig, axes = plt.subplots(2, 3, figsize=(13.4, 7.2))
    for r_, lab in enumerate(("Men", "Women")):
        rows = res[lab]
        for c_, y in enumerate((1990, 2000, 2015)):
            d = [row for row in rows if row["yr"] == y][0]
            q = d["n"]
            p = theo(q - 1, q, d["xi"], d["sig"])
            k = np.arange(len(p))
            m = p > 1e-7
            ax = axes[r_, c_]
            ax.plot(k[m] / D, p[m], color=COL[lab], lw=1.6)
            ax.fill_between(k[m] / D, 1e-7, p[m], color=COL[lab], alpha=0.15,
                            lw=0)
            ax.axvline(d["g"] / D, ls="--", lw=1.3, color="black",
                       label="Observed gap $g_t$")
            ax.set_yscale("log"); ax.set_ylim(1e-7, 1e-2)
            ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xlim(0, min((-d["sig"] / d["xi"]) / D, 10))
            ax.set_xlabel("Leadership gap (years)")
            ax.set_ylabel("PMF (log scale)")
            ax.set_title(
                f"{lab}, {y}  ($n_t^{{\\mathrm{{tail}}}}={q}$)\n"
                f"$g_t={d['g']}$ d ({d['g']/D:.2f} yr)",
                fontsize=9.5)
            if r_ == 0 and c_ == 0:
                ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/leadership_pmf.png", dpi=185)
    plt.close(fig)

def fig_kstar(res, out_dir=OUT_DIR):
    """alpha=0.05 marked with an OPEN circle, alpha->0 with a FILLED circle."""
    for lab in ("Men", "Women"):
        rows = [r for r in res[lab] if r["yr"] in REP_YEARS]
        fig, axes = plt.subplots(2, 3, figsize=(13.4, 7.0))
        for ax, r in zip(axes.ravel(), rows):
            H = H_cond(r["e"], r["n"], r["xi"], r["sig"])
            k5 = kstar(0.05, r["e"], r["n"], r["xi"], r["sig"])
            k0 = kstar(0.0, r["e"], r["n"], r["xi"], r["sig"])
            kk = np.arange(1, len(H))
            ax.plot(kk / D, H[1:], color=COL[lab], lw=1.8)
            ax.plot([k5 / D], [0.05], "o", ms=6.5, mfc="white", mec="black",
                    mew=1.3, zorder=5)
            ax.annotate(rf"$\alpha=0.05$" "\n" rf"$k^*={k5}$ d ({k5/D:.2f} yr)",
                        xy=(k5 / D, 0.05), xytext=(0.34, 0.62),
                        textcoords="axes fraction",
                        fontsize=8.5, ha="left", va="center",
                        arrowprops=dict(arrowstyle="-", lw=.7, color="0.45",
                                        shrinkB=4))
            ax.plot([k0 / D], [0.0], "o", ms=7, color="black", zorder=5)
            ax.annotate(rf"$\alpha\to0$" "\n" rf"$k^*={k0}$ d ({k0/D:.2f} yr)",
                        xy=(k0 / D, 0.0), xytext=(0.97, 0.20),
                        textcoords="axes fraction",
                        fontsize=8.5, ha="right", va="center",
                        arrowprops=dict(arrowstyle="-", lw=.7, color="0.45",
                                        shrinkB=6))
            ax.set_xlim(0, k0 / D * 1.10); ax.set_ylim(-0.06, 1.04)
            ax.set_title(f"{lab}, {r['yr']}   ($r_t={r['rec']/D:.2f}$ yr)",
                        fontsize=9.5)
            ax.set_xlabel("Further advance $k$ (years)")
            ax.set_ylabel("$H_t(k)$")
        fig.tight_layout()
        fig.savefig(f"{out_dir}/kstar_{lab.lower()}.png", dpi=185)
        plt.close(fig)

def fig_forward_endpoint(res, out_dir=OUT_DIR):
    """Both panels are given the same vertical scale (computed from the
    combined range of both thresholds, both sexes), so that the visibly
    greater volatility of the alpha->0 series is a legitimate visual
    comparison, not an artifact of independently auto-scaled axes."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    all_vals = []
    for a in (0.05, 0.0):
        for lab in ("Men", "Women"):
            for r in res[lab]:
                all_vals.append(
                    (r["rec"] + kstar(a, r["e"], r["n"], r["xi"], r["sig"])) / D)
    ymin, ymax = min(all_vals), max(all_vals)
    pad = 0.05 * (ymax - ymin)
    for ax, (a, ttl) in zip(
            axes, [(0.05, r"(a)  $\alpha=0.05$"), (0.0, r"(b)  $\alpha\to0$")]):
        for lab in ("Men", "Women"):
            rows = res[lab]
            ax.plot(
                [r["yr"] for r in rows],
                [(r["rec"] + kstar(a, r["e"], r["n"], r["xi"], r["sig"])) / D
                 for r in rows],
                "-", marker="s", ms=4.5, lw=1.6, color=COL[lab], label=lab)
        ax.set_xlabel("Year"); ax.set_ylabel("Endpoint (years)")
        ax.set_ylim(ymin - pad, ymax + pad)
        ax.set_title(ttl, fontsize=11); ax.legend(frameon=False, fontsize=9)
        ax.grid(alpha=.22, lw=.5)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/forward_endpoint.png", dpi=185)
    plt.close(fig)

def fig_alpha_convergence(res, out_dir=OUT_DIR):
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.2))
    for ax, lab, ref in zip(axes, ("Men", "Women"), (114.1, 115.7)):
        rows = res[lab]
        a_lin = np.linspace(0, 0.05, 600)
        cur = [np.mean([(r["rec"]
                         + kstar(a, r["e"], r["n"], r["xi"], r["sig"])) / D
                        for r in rows])
               for a in a_lin]
        v005, lim = cur[-1], cur[0]
        ax.plot(a_lin, cur, "-", lw=1.8, color=COL[lab], zorder=2)
        ax.plot([0.05], [v005], "o", ms=8, mfc="white", mec="black", mew=1.4,
                zorder=5, label=rf"$\alpha=0.05$  ({v005:.2f} yr)")
        ax.plot([0], [lim], "o", ms=8, color="black", zorder=5,
                label=rf"$\alpha\to0$  ({lim:.2f} yr)")
        ax.axhline(ref, ls="--", lw=1.3, color="0.35",
                   label="Einmahl et al. (2019)", zorder=1)
        ax.set_xlim(0.0515, -0.0015)
        ax.set_xlabel(r"Threshold $\alpha$  (decreasing $\rightarrow$)")
        ax.set_ylabel("Endpoint (years)"); ax.set_title(lab)
        ax.legend(loc="center left", frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/alpha_convergence.png", dpi=195)
    plt.close(fig)

def tie_forecast(res):
    """Tie proportion of each year t = 1987..2015 predicted from the parent
    fitted to year t-1, used unchanged. Gaps do not depend on the threshold,
    so nothing from year t enters the prediction."""
    print("\n" + "=" * 78)
    print("TIE PROPORTION: predicted from the preceding year's parent")
    print("=" * 78)
    out = {}
    for fname, lab, q in SPEC:
        rows = res[lab]
        P, O = [], []
        for prev, cur in zip(rows[:-1], rows[1:]):
            g, s = prev["xi"], prev["sig"]
            p0 = np.exp(logpmf_points(q, g, s, list(range(1, q)), [0] * (q - 1)))
            P.append(p0.mean())
            O.append(np.mean(np.diff(cur["ex"]) == 0))
        P, O = np.array(P), np.array(O)
        print(f"  {lab}: years {rows[1]['yr']}-{rows[-1]['yr']}: observed "
              f"{O.mean():.4f}, predicted {P.mean():.4f}, mean abs error "
              f"{np.abs(O - P).mean():.4f}, largest {np.abs(O - P).max():.4f}")
        out[lab] = (O.mean(), P.mean(), np.abs(O - P).mean())
    return out

GAP_SIZES = (0, 1, 2, 3, 4, 5)       # rows of Table gap-forecast, then "> 5"

def gap_forecast(res):
    """Distribution of gap sizes over the whole top-q tail of each year
    t = 1987..2015, predicted from the parent fitted to year t-1, used
    unchanged, so nothing from year t enters the prediction. Table
    gap-forecast: mean observed and predicted
    proportions of adjacent pairs at each gap size, the mean absolute error
    across years, and the mean total variation distance per year."""
    print("\n" + "=" * 78)
    print("TABLE gap-forecast: gap sizes predicted from the preceding year")
    print("=" * 78)
    out = {}
    for fname, lab, q in SPEC:
        rows = res[lab]
        ranks = list(range(1, q))
        P, O = [], []
        for prev, cur in zip(rows[:-1], rows[1:]):
            g, s = prev["xi"], prev["sig"]
            p = [np.exp(logpmf_points(q, g, s, ranks, [k] * (q - 1))).mean()
                 for k in GAP_SIZES]
            gaps = np.diff(cur["ex"])
            o = [np.mean(gaps == k) for k in GAP_SIZES]
            P.append(p + [1 - sum(p)])
            O.append(o + [np.mean(gaps > GAP_SIZES[-1])])
        P, O = np.array(P), np.array(O)
        out[lab] = dict(obs=O.mean(0), pred=P.mean(0),
                        mae=np.abs(O - P).mean(0),
                        tvd=0.5 * np.abs(O - P).sum(1).mean())
        print(f"\n{lab} ({rows[1]['yr']}-{rows[-1]['yr']}): mean TVD "
              f"{out[lab]['tvd']:.4f}")
        for j, k in enumerate(list(GAP_SIZES) + ["> 5"]):
            print(f"  k={k!s:>3}: observed {out[lab]['obs'][j]:.4f}  predicted "
                  f"{out[lab]['pred'][j]:.4f}  MAE {out[lab]['mae'][j]:.4f}")
    return out

EXT_KMAX = 365
EXT_BINS = [(k, k) for k in range(21)] + [(21, 30), (31, 50), (51, 100),
                                          (101, 365), (366, None)]

def tail_gap_pmf(n, xi, sig, kmax=EXT_KMAX):
    """Average over ranks i = 1..n-1 of P(G_{i:n} = k), k = 0..kmax, from
    Theorem 3.1 with the same factors a_i(y), b_{n-i}(y+k) as theo() and
    logpmf_points(); the sums over y are evaluated directly (no FFT), and the
    tied case is taken as the complement, as in logpmf_points()."""
    from numpy.lib.stride_tricks import sliding_window_view
    W = int(np.floor(-sig / xi))
    t = np.arange(-1, W + 1)
    z = 1.0 + xi * np.maximum(t + 1, 0) / sig
    Sb = np.where(t < 0, 1.0,
                  np.where(z <= 0, 0.0, np.where(z > 0, z, 1.0) ** (-1.0 / xi)))
    with np.errstate(divide="ignore"):
        lF = np.log(np.clip(1.0 - Sb, 1e-300, 1.0))
        lS = np.log(np.clip(Sb, 1e-300, 1.0))
    K = min(kmax, W)
    tot = np.zeros(kmax + 1)
    for i in range(1, n):
        lC = gammaln(n + 1) - gammaln(i + 1) - gammaln(n - i + 1)
        a = np.exp(i * lF[1:] + lC / 2) * (-np.expm1(i * (lF[:-1] - lF[1:])))
        b = (np.exp((n - i) * lS[:-1] + lC / 2)
             * (-np.expm1((n - i) * (lS[1:] - lS[:-1]))))
        bb = np.concatenate([b, np.zeros(K + 1)])
        p = sliding_window_view(bb, len(a))[:K + 1] @ a     # sum_y a(y) b(y+k)
        sb = np.exp((n - i) * lS[1:] + lC / 2)
        p[0] = max(0.0, 1.0 - np.dot(a, sb))                # tied case
        tot[:K + 1] += p
    return tot / (n - 1)

def gap_size_summary(res):
    """Table app-gapsummary: descriptive summary of the gap sizes of adjacent
    pairs in the top-q tail, pooled over the thirty years."""
    out = {}
    print("\nTABLE app-gapsummary: gap sizes in the top-q tail, 1986-2015")
    for fname, lab, q in SPEC:
        g = np.concatenate([np.diff(r["ex"]) for r in res[lab]])
        out[lab] = dict(pairs=len(g), max=int(g.max()),
                        distinct=len(np.unique(g)),
                        q90=float(np.quantile(g, 0.90)),
                        q99=float(np.quantile(g, 0.99)),
                        gt5=float(np.mean(g > 5)), gt20=float(np.mean(g > 20)),
                        gt100=float(np.mean(g > 100)))
        d = out[lab]
        print(f"  {lab}: pairs {d['pairs']}, largest {d['max']} d, distinct "
              f"{d['distinct']}, 90% point {d['q90']:.0f} d, 99% point "
              f"{d['q99']:.0f} d, share >5 {d['gt5']:.4f}, >20 {d['gt20']:.4f},"
              f" >100 {d['gt100']:.4f}")
    return out

def gap_forecast_extended(res):
    """Table app-gapforecast: as Table gap-forecast, with every gap size from
    0 to 20 days and the ranges 21-30, 31-50, 51-100, 101-365 and >365 days.
    The probability of a range is the sum of the probabilities of its gap
    sizes; that of '>365' is one minus the probability of 365 days or fewer."""
    print("\n" + "=" * 78)
    print("TABLE app-gapforecast: extended gap sizes predicted from the "
          "preceding year")
    print("=" * 78)
    out = {}
    for fname, lab, q in SPEC:
        rows = res[lab]
        P, O = [], []
        for prev, cur in zip(rows[:-1], rows[1:]):
            g, s = prev["xi"], prev["sig"]
            pm = tail_gap_pmf(q, g, s)
            gaps = np.diff(cur["ex"])
            o, p = [], []
            for lo, hi in EXT_BINS:
                if hi is None:
                    o.append(np.mean(gaps >= lo)); p.append(1.0 - pm[:lo].sum())
                else:
                    o.append(np.mean((gaps >= lo) & (gaps <= hi)))
                    p.append(pm[lo:hi + 1].sum())
            P.append(p); O.append(o)
        P, O = np.array(P), np.array(O)
        out[lab] = dict(obs=O.mean(0), pred=P.mean(0), mae=np.abs(O - P).mean(0),
                        tvd=0.5 * np.abs(O - P).sum(1).mean(),
                        n_obs_long=float(O[:, -1].sum() * (q - 1)),
                        n_pred_long=float(P[:, -1].sum() * (q - 1)))
        print(f"\n{lab}: mean TVD {out[lab]['tvd']:.4f}; gaps > 365 d: "
              f"{out[lab]['n_obs_long']:.1f} pairs observed, "
              f"{out[lab]['n_pred_long']:.1f} predicted")
        for j, (lo, hi) in enumerate(EXT_BINS):
            nm = str(lo) if hi == lo else (f"{lo}-{hi}" if hi else f">{lo - 1}")
            print(f"  {nm:>8}: observed {out[lab]['obs'][j]:.4f}  predicted "
                  f"{out[lab]['pred'][j]:.4f}  MAE {out[lab]['mae'][j]:.4f}")
    return out

def leadership_details(res):
    print("\nLeadership-gap PMF in the plotted panels: mode, P(S=0)/P(S=1), "
          "P(S >= g_t)")
    for lab in ("Men", "Women"):
        for r in res[lab]:
            if r["yr"] in (1990, 2000, 2015):
                p = theo(r["n"] - 1, r["n"], r["xi"], r["sig"])
                print(f"  {lab} {r['yr']}: mode {int(np.argmax(p))} d, "
                      f"ratio {p[0]/p[1]:.4f}, g={r['g']} d, "
                      f"P(S>=g) {p[r['g']:].sum():.4f}")

# =============================================================================
#  STEP 6.  LaTeX rows for the chapter and appendix tables (OUT_DIR/tables.tex)
# =============================================================================
def _i(v):
    return f"{v:,}".replace(",", "{,}")

def latex_tables(res, ks, gf=None, gs=None, ge=None, out_dir=OUT_DIR):
    S = summary_rows(res)
    T = []
    if gs is not None:
        T.append("% ---- tab:app-gapsummary")
        m, w = gs["Men"], gs["Women"]
        for nm, key, fmt in (("Adjacent pairs", "pairs", "int"),
                             ("Largest gap (days)", "max", "int"),
                             ("Distinct gap sizes", "distinct", "int"),
                             ("90th percentile (days)", "q90", "int"),
                             ("99th percentile (days)", "q99", "int"),
                             ("Share of gaps above 5 days", "gt5", "pct"),
                             ("Share of gaps above 20 days", "gt20", "pct"),
                             ("Share of gaps above 100 days", "gt100", "pct")):
            f = (lambda v: _i(int(round(v)))) if fmt == "int" else \
                (lambda v: f"{100 * v:.2f}\\%")
            T.append(f"{nm} & {f(m[key])} & {f(w[key])} \\\\")
    if ge is not None:
        T.append("% ---- tab:app-gapforecast")
        for j, (lo, hi) in enumerate(EXT_BINS):
            nm = ("0 (tie)" if lo == 0 else str(lo)) if hi == lo else \
                 (f"{lo}--{hi}" if hi else f"$>{lo - 1}$")
            c = [nm]
            for lab in ("Men", "Women"):
                c += [f"{ge[lab]['obs'][j]:.4f}", f"{ge[lab]['pred'][j]:.4f}",
                      f"{ge[lab]['mae'][j]:.4f}"]
            T.append(" & ".join(c) + r" \\")
        T.append(r"\addlinespace")
        T.append(rf"Mean TVD & "
                 rf"\multicolumn{{3}}{{c}}{{{ge['Men']['tvd']:.4f}}} & "
                 rf"\multicolumn{{3}}{{c}}{{{ge['Women']['tvd']:.4f}}} \\")
    if gf is not None:
        T.append("% ---- tab:gap-forecast")
        names = [r"0 (tie)"] + [str(k) for k in GAP_SIZES[1:]] + [r"$>5$"]
        for j, nm in enumerate(names):
            c = [nm]
            for lab in ("Men", "Women"):
                c += [f"{gf[lab]['obs'][j]:.4f}", f"{gf[lab]['pred'][j]:.4f}",
                      f"{gf[lab]['mae'][j]:.4f}"]
            T.append(" & ".join(c) + r" \\")
        T.append(r"\addlinespace")
        T.append(rf"Mean TVD & "
                 rf"\multicolumn{{3}}{{c}}{{{gf['Men']['tvd']:.4f}}} & "
                 rf"\multicolumn{{3}}{{c}}{{{gf['Women']['tvd']:.4f}}} \\")
    T.append("% ---- tab:q1")
    for lab in ("Men", "Women"):
        q = 1000 if lab == "Men" else 1500
        T.append(rf"\multicolumn{{6}}{{l}}{{{lab}}} \\")
        for r in ks[lab]:
            if r["yr"] in REP_YEARS:
                ph = "$<0.001$" if r["phi"] < 0.001 else f"${r['phi']:.3f}$"
                T.append(f"{r['yr']} & {_i(q)} & "
                         f"${r['xi']:.4f}\\ ({r['se_xi']:.4f})$"
                         f" & ${r['sig']:.2f}\\ ({r['se_sig']:.2f})$ & {ph} & "
                         f"${r['ks']:.3f}$ \\\\")
        if lab == "Men":
            T.append(r"\addlinespace")
    T.append("% ---- tab:app-q1")
    for rm, rw in zip(ks["Men"], ks["Women"]):
        c = [str(rm["yr"])]
        for r in (rm, rw):
            ph = "$<0.001$" if r["phi"] < 0.001 else f"${r['phi']:.3f}$"
            c += [f"${r['xi']:.4f}\\ ({r['se_xi']:.4f})$",
                  f"${r['sig']:.2f}\\ ({r['se_sig']:.2f})$", ph,
                  f"${r['ks']:.3f}$"]
        T.append(" & ".join(c) + r" \\")
    T.append("% ---- tab:gapparams")
    for lab in ("Men", "Women"):
        q = 1000 if lab == "Men" else 1500
        T.append(rf"\multicolumn{{5}}{{l}}{{{lab}}} \\")
        for r in res[lab]:
            if r["yr"] in REP_YEARS:
                T.append(f"{r['yr']} & {_i(q)} & "
                         f"${r['xi']:.4f}$ ({r['se_xi']:.4f}) & "
                         f"${r['sig']:.2f}$ ({r['se_sig']:.2f}) & "
                         f"{_i(r['g'])} \\\\")
        if lab == "Men":
            T.append(r"\addlinespace")
    T.append("% ---- tab:app-gapparams")
    for rm, rw in zip(res["Men"], res["Women"]):
        c = [str(rm["yr"])]
        for r in (rm, rw):
            c += [f"${r['xi']:.4f}$ ({r['se_xi']:.4f})",
                  f"${r['sig']:.2f}$ ({r['se_sig']:.2f})", _i(r["g"])]
        T.append(" & ".join(c) + r" \\")
    T.append("% ---- tab:kstar-summary")
    for lab in ("Men", "Women"):
        T.append(rf"\multicolumn{{6}}{{l}}{{{lab}}} \\")
        for r in res[lab]:
            if r["yr"] in REP_YEARS:
                k5 = kstar(0.05, r["e"], r["n"], r["xi"], r["sig"])
                k0 = kstar(0.0, r["e"], r["n"], r["xi"], r["sig"])
                a5 = r["fwd"]["0.05"]
                T.append(f"{r['yr']} & ${r['rec']/D:.2f}$ & "
                         f"{_i(k5)} ({k5/D:.2f}) & "
                         f"${a5[0]:.2f}$ $[{a5[1]:.2f},\\,{a5[2]:.2f}]$ & "
                         f"{_i(k0)} ({k0/D:.2f}) & ${r['end']:.2f}$ "
                         f"$[{r['end_ci'][0]:.2f},\\,{r['end_ci'][1]:.2f}]$ \\\\")
        if lab == "Men":
            T.append(r"\addlinespace")
    T.append("% ---- tab:app-kstar")
    for rm, rw in zip(res["Men"], res["Women"]):
        c = [str(rm["yr"])]
        for r in (rm, rw):
            k5 = kstar(0.05, r["e"], r["n"], r["xi"], r["sig"])
            k0 = kstar(0.0, r["e"], r["n"], r["xi"], r["sig"])
            a5 = r["fwd"]["0.05"]
            c += [f"${r['rec']/D:.2f}$", _i(k5),
                  f"${a5[0]:.2f}$ $[{a5[1]:.2f},\\,{a5[2]:.2f}]$", _i(k0),
                  f"${r['end']:.2f}$ "
                  f"$[{r['end_ci'][0]:.2f},\\,{r['end_ci'][1]:.2f}]$"]
        T.append(" & ".join(c) + r" \\")
    T.append("% ---- tab:alpha-sens")
    for a, nm in ((0.05, r"$\alpha=0.05$"), (0.01, r"$\alpha=0.01$"),
                  (0.005, r"$\alpha=0.005$"), (0.001, r"$\alpha=0.001$"),
                  (0.0, r"$\alpha\to0$")):
        c = [nm]
        for lab in ("Men", "Women"):
            k, m, lo, hi = S[lab][a]
            c += [_i(int(round(k))), f"{m:.2f}", f"$[{lo:.2f},{hi:.2f}]$"]
        T.append(" & ".join(c) + r" \\")
    T.append("% ---- tab:endpoint-comparison")
    m5 = [S[l][0.05] for l in ("Men", "Women")]
    m0 = [S[l][0.0] for l in ("Men", "Women")]
    T.append(r"Continuous EVT, \citet{einmahl2019limits} & Marginal tail, GPD"
             r" & $114.1$ & $115.7$ \\")
    T.append(r" & Mean one-sided $95\%$ upper bound & $119.6$ & $120.3$ \\")
    for lev, m in ((r"\alpha=0.05", m5), (r"\alpha\to0", m0)):
        T.append(rf"Spacing forward endpoint, ${lev}$ & "
                 rf"Conditional leadership gap, DGPD & "
                 rf"${m[0][1]:.2f}$ & ${m[1][1]:.2f}$ \\")
        T.append(rf" & Mean $95\%$ profile bounds"
                 rf" & $[{m[0][2]:.2f},{m[0][3]:.2f}]$"
                 rf" & $[{m[1][2]:.2f},{m[1][3]:.2f}]$ \\")
    T.append(rf" & Mean one-sided $95\%$ upper bound & ${S['Men']['ub']:.2f}$"
             rf" & ${S['Women']['ub']:.2f}$ \\")
    txt = "\n".join(T)
    open(os.path.join(out_dir, "tables.tex"), "w").write(txt)
    print("\n" + txt)

def _jsonable(res):
    return {lab: [{k: (v.tolist() if isinstance(v, np.ndarray) else v)
                   for k, v in r.items()} for r in rows]
            for lab, rows in res.items()}

# =============================================================================
#  RUN EVERYTHING
# =============================================================================
if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    print_descriptive_stats()                  # Table t51

    print("Fitting all 60 year-sex cohorts "
          "(marginal MLE + exact spacing MLE + profile intervals) ...")
    res = build_all()
    json.dump(_jsonable(res), open(os.path.join(OUT_DIR, "fits.json"), "w"),
              indent=1)

    ks = None
    if RUN_KS:
        ks = ks_all(res)                       # all 60 cohorts
        json.dump(ks, open(os.path.join(OUT_DIR, "ks.json"), "w"), indent=1)
        print_fit_assessment_table(ks)         # Tables q1, app-q1
    print_exact_fit_table(res)                 # Table gapparams
    print_proposition_check(res)               # Proposition 5.1
    print_endpoint_tables(res)                 # alpha-sens, kstar-summary
    print_tie_table(res)                       # tail tie proportion
    gf = gap_forecast(res)                     # Table gap-forecast
    gs = gap_size_summary(res)                 # Table app-gapsummary
    ge = gap_forecast_extended(res)            # Table app-gapforecast
    tie_forecast(res)                          # tie proportion
    tie_sensitivity(res)                       # ties at the threshold
    leadership_details(res)

    print("\nComputing top-q alignment (six representative ranks per sex) ...")
    align = compute_alignment(res)
    print_alignment_table(align)               # Table topq-align
    print_alignment_details(align)

    print("\nWriting figures ...")
    fig_dgpd_fit(res)                          # Figure f51
    fig_topq_alignment(align)                  # Figures topq_align_*
    fig_leadership_pmf(res)                    # Figure leadpmf
    fig_kstar(res)                             # Figures kstar_*
    fig_forward_endpoint(res)                  # Figure fwdend
    fig_alpha_convergence(res)                 # Figure alphaconv
    if ks is not None:
        latex_tables(res, ks, gf, gs, ge)
    print(f"\nAll 8 figures written to {OUT_DIR}")
    print("Done.")
