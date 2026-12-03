"""Exact spacing likelihood for the DGPD parent (Chapter 5).

The likelihood of the observed spacing vector of one year's q ordered
excesses is the joint law of Theorem 3.4 (Chapter 3), the same likelihood as
the simulation of Chapter 4:

    log P(G_q = g) = log[ q! / (m_1! ... m_r!) ] + log sum_y prod_j p(y + s_j),

where s_j = x_(j) - x_(1) are the offsets of the ordered sample from its
minimum and m_1, ..., m_r are the multiplicities of the distinct values.
The sum runs over the unknown position y of the sample minimum, so the
likelihood depends on the data only through the spacings.

DGPD convention (eq. 5.1): P(X >= k) = (1 + xi k / sigma)^(-1/xi).

Contents
    loglik_spacing      exact log-likelihood of one year's spacings
    fit_spacing         maximum likelihood estimate of (xi, sigma), with SEs
    LikelihoodRegion    the region {l_S >= max - c}, giving profile-likelihood
                        intervals for any quantity increasing in sigma
"""
import numpy as np
from scipy.optimize import minimize, minimize_scalar, brentq
from scipy.special import gammaln

CHI2_95 = 3.841458820694124


def log_surv(k, xi, sig):
    """log P(X >= k) for integer k >= 0; -inf beyond the support."""
    k = np.asarray(k, float)
    z = xi * k / sig
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(z > -1.0, -np.log1p(np.where(z > -1.0, z, 0.0)) / xi,
                        -np.inf)


def _log1mexp(d):
    d = np.asarray(d, float)
    out = np.full(d.shape, -np.inf)
    neg = d < 0
    small = neg & (d > -0.6931)
    out[small] = np.log(-np.expm1(d[small]))
    big = neg & ~small
    out[big] = np.log1p(-np.exp(d[big]))
    return out


def log_pmf(k, xi, sig):
    """log P(X = k) for integer k >= 0."""
    a = log_surv(k, xi, sig)
    b = log_surv(np.asarray(k) + 1.0, xi, sig)
    with np.errstate(invalid="ignore"):
        d = np.where(np.isfinite(a), b - a, -np.inf)
    return np.where(np.isfinite(a), a + _log1mexp(d), -np.inf)


def spacing_offsets(x):
    """Offsets from the sample minimum (distinct values, multiplicities) and
    the log multinomial coefficient of Theorem 3.4."""
    xs = np.sort(np.asarray(x, int))
    vals, counts = np.unique(xs - xs[0], return_counts=True)
    logcoef = gammaln(len(xs) + 1) - gammaln(counts + 1).sum()
    return vals, counts, logcoef


def loglik_spacing(xi, sig, offs, ystep=256, tol=40.0):
    """Exact log-likelihood of the spacing vector. Requires xi < 0 (bounded
    parent), which holds for every fit in the chapter. The sum over y stops
    when further terms fall below exp(-tol) of the largest term."""
    vals, counts, logcoef = offs
    R = int(vals[-1])
    if sig <= 0 or xi >= 0 or -sig / xi <= R:
        return -np.inf
    ymax = int(np.ceil(-sig / xi)) - 1 - R          # last admissible minimum
    terms, best, y0 = [], -np.inf, 0
    while y0 <= ymax:
        y1 = min(y0 + ystep, ymax + 1)
        lp = log_pmf(np.arange(y0, y1 + R), xi, sig)
        T = lp[np.arange(y1 - y0)[:, None] + vals[None, :]] @ counts
        terms.append(T)
        best = max(best, T.max())
        if T[-1] < best - tol:
            break
        y0 = y1
    T = np.concatenate(terms)
    m = T.max()
    if not np.isfinite(m):
        return -np.inf
    return float(logcoef + m + np.log(np.exp(T - m).sum()))


def _nelder_mead(negll, starts, maxiter=4000):
    best = None
    for s in starts:
        r = minimize(negll, s, method="Nelder-Mead",
                     options=dict(maxiter=maxiter, xatol=1e-8, fatol=1e-9))
        if best is None or r.fun < best.fun:
            best = r
    # refine from the best point; repeat once if the refinement reports that
    # it stopped before meeting its tolerances
    for _ in range(2):
        r = minimize(negll, best.x, method="Nelder-Mead",
                     options=dict(maxiter=maxiter, xatol=1e-10, fatol=1e-11))
        if r.fun <= best.fun:
            best = r
        if r.success:
            break
    return best


def _hessian(f, th, h):
    H = np.zeros((2, 2))
    for a in range(2):
        for b in range(2):
            ea = np.zeros(2); ea[a] = h[a]
            eb = np.zeros(2); eb[b] = h[b]
            H[a, b] = (f(th + ea + eb) - f(th + ea - eb)
                       - f(th - ea + eb) + f(th - ea - eb)) / (4 * h[a] * h[b])
    return H


def fit_spacing(x):
    """Maximum likelihood estimate of (xi, sigma) from the exact spacing
    likelihood, with SEs from the observed information (eqs 5.3-5.4)."""
    offs = spacing_offsets(x)

    def negll(th):
        v = loglik_spacing(th[0], np.exp(th[1]), offs)
        return 1e15 if not np.isfinite(v) else -v

    m = max(np.mean(x), 1.0)
    starts = [[xi0, np.log(s0)] for xi0 in (-0.25, -0.15, -0.05)
              for s0 in (m, 1.5 * m)]
    r = _nelder_mead(negll, starts)
    xi, sig = float(r.x[0]), float(np.exp(r.x[1]))
    # observed information in (xi, sigma)
    f = lambda t: -loglik_spacing(t[0], t[1], offs)
    H = _hessian(f, np.array([xi, sig]), np.array([1e-4, 1e-2 * sig / 100]))
    C = np.linalg.inv(H)
    return dict(xi=xi, sig=sig, se_xi=float(np.sqrt(C[0, 0])),
                se_sig=float(np.sqrt(C[1, 1])), loglik=-float(r.fun),
                success=bool(r.success), nit=int(r.nit),
                span=int(offs[0][-1]), omega=-sig / xi)


class LikelihoodRegion:
    """The region {(xi, sigma): l_S(xi, sigma) >= l_max - drop} of one year.

    For a quantity Q(xi, sigma) that increases with sigma at fixed xi, such as
    the fitted endpoint or the age reached beyond the record at a level alpha,
    the profile-likelihood interval {a : max_{Q=a} l_S >= l_max - drop} is the
    range of Q over this region. At each xi the region is an interval
    [sigma_lo(xi), sigma_hi(xi)], so the range of Q is attained on these
    boundary curves. drop = 1.92 gives the two-sided 95% interval and
    drop = 1.35 the one-sided 95% bounds (half the 0.95 and 0.90 quantiles of
    chi-square with one degree of freedom)."""

    def __init__(self, x, fitres, drop):
        self.offs = spacing_offsets(x)
        # every parent in the region must place the observed record inside
        # its support, so the excess endpoint -sigma/xi exceeds max(x)
        self.span = int(np.max(x))
        self.cut = fitres["loglik"] - drop
        self._cache = {}
        g = lambda xi: self._best(xi)[1] - self.cut
        xh = fitres["xi"]
        a = xh - 0.02
        while g(a) > 0:
            a -= 0.02
        self.xi_lo = brentq(g, a, xh, xtol=1e-8)
        b = xh + 0.02
        while g(b) > 0 and b < -1e-6:
            b = min(b + 0.02, -1e-6)
        self.xi_hi = brentq(g, xh, b, xtol=1e-8)

    def _ll(self, xi, sig):
        v = loglik_spacing(xi, sig, self.offs)
        return v if np.isfinite(v) else -1e15

    def _best(self, xi):
        lo = np.log(-xi * self.span * (1 + 1e-9))
        r = minimize_scalar(lambda ls: -self._ll(xi, np.exp(ls)),
                            bounds=(lo, lo + 4.0), method="bounded",
                            options=dict(xatol=1e-10))
        return float(np.exp(r.x)), -float(r.fun)

    def boundary(self, xi):
        """(sigma_lo, sigma_hat, sigma_hi) at shape xi."""
        key = round(float(xi), 12)
        if key in self._cache:
            return self._cache[key]
        sh, lmax = self._best(xi)
        if lmax <= self.cut:
            res = (sh, sh, sh)
        else:
            h = lambda s: self._ll(xi, s) - self.cut
            smin = -xi * self.span * (1 + 1e-9)
            s_lo = smin if h(smin) >= 0 else brentq(h, smin, sh, xtol=1e-7)
            top = sh * 1.2
            while h(top) > 0:
                top *= 1.2
            res = (s_lo, sh, brentq(h, sh, top, xtol=1e-7))
        self._cache[key] = res
        return res

    def range_of(self, Q, n_coarse=81, n_fine=41):
        """(min, max) of Q over the region: a coarse scan in xi, then two
        finer scans around the extreme points."""
        def vals(xi):
            return [Q(xi, s) for s in self.boundary(xi)]
        out = []
        for pick in (min, max):
            grid = np.linspace(self.xi_lo, self.xi_hi, n_coarse)
            for _ in range(3):
                v = [pick(vals(xi)) for xi in grid]
                i = int(np.argmin(v) if pick is min else np.argmax(v))
                best = v[i]
                a, b = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
                grid = np.linspace(a, b, n_fine)
            out.append(best)
        return tuple(out)

if __name__ == "__main__":
    # Check loglik_spacing against brute-force enumeration of every ordered
    # sample of size n from a small DGPD (support 0..W).
    import itertools
    xi, sig, n = -0.3, 3.0, 4
    W = int(np.ceil(-sig / xi)) - 1
    p = np.exp(log_pmf(np.arange(W + 1), xi, sig))
    prob = {}
    for xs in itertools.product(range(W + 1), repeat=n):
        g = tuple(np.diff(sorted(xs)))
        prob[g] = prob.get(g, 0.0) + np.prod(p[list(xs)])
    worst = 0.0
    for g, pr in prob.items():
        x = np.r_[0, np.cumsum(g)]
        ll = loglik_spacing(xi, sig, spacing_offsets(x))
        worst = max(worst, abs(np.exp(ll) - pr))
    print(f"{len(prob)} spacing vectors; "
          f"worst |exact - enumeration| = {worst:.2e}")
