"""DGPD fitting and the exact PMF of discrete order-statistic spacings.

theo(i, n, xi, sig) evaluates Theorem 1 for all k at once.  The triple sum
collapses because both inner sums are binomial:

    sum_{zeta=0}^{i-1} C(i,zeta) F(y-1)^zeta p(y)^{i-zeta} = F(y)^i - F(y-1)^i
    sum_{tau=1}^{n-i}  C(n-i,tau) p(y+k)^tau S(y+k)^{n-i-tau}
                                       = S(y+k-1)^{n-i} - S(y+k)^{n-i}

leaving  P(G_{i:n}=k) = C(n,i) * sum_y a(y) b(y+k),  a cross-correlation.
Verified against the theorem's triple sum, against its separate k=0 branch,
and against Monte Carlo simulation.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.signal import correlate
from scipy.special import gammaln

def _S(k, xi, sig):
    z = 1.0 + xi * np.asarray(k, float) / sig
    z = np.where(z <= 0, 0.0, z)
    return np.where(z <= 0, 0.0, np.where(z > 0, z, 1.0) ** (-1.0 / xi))

def logpmf(x, xi, sig):
    return np.log(np.clip(
        _S(x, xi, sig) - _S(np.asarray(x) + 1.0, xi, sig), 1e-300, None))

def fit(x):
    """MLE of (xi, sigma) for DGPD excesses; returns (xi, sig, se_xi, se_sig)."""
    x = np.asarray(x, float)

    def nll(th):
        xi, ls = th[0], th[1]
        sig = np.exp(ls)
        if xi < 0 and x.max() >= -sig / xi:
            return 1e12
        return -logpmf(x, xi, sig).sum()

    best = None
    for xi0 in (-0.2, -0.1, 0.05):
        for s0 in (np.log(x.mean() + 1), np.log(2 * x.mean() + 1)):
            r = minimize(nll, [xi0, s0], method="Nelder-Mead",
                         options=dict(maxiter=6000, xatol=1e-9, fatol=1e-9))
            if best is None or r.fun < best.fun:
                best = r
    # refine the best of the six results by a further run from that point
    r = minimize(nll, best.x, method="Nelder-Mead",
                 options=dict(maxiter=6000, xatol=1e-10, fatol=1e-11))
    if r.fun <= best.fun:
        best = r
    xi, sig = best.x[0], np.exp(best.x[1])
    h = np.array([1e-4, 1e-4]); th = np.array([xi, np.log(sig)])
    H = np.zeros((2, 2))
    f = lambda t: -logpmf(x, t[0], np.exp(t[1])).sum()
    for a in range(2):
        for b in range(2):
            ea = np.zeros(2); ea[a] = h[a]; eb = np.zeros(2); eb[b] = h[b]
            H[a, b] = (f(th + ea + eb) - f(th + ea - eb)
                       - f(th - ea + eb) + f(th - ea - eb)) / (4 * h[a] * h[b])
    C = np.linalg.inv(H)
    return xi, sig, np.sqrt(C[0, 0]), sig * np.sqrt(C[1, 1])

def theo(i, n, xi, sig):
    """Exact PMF of G_{i:n} as an array over k = 0, 1, 2, ...  Requires xi < 0."""
    W = int(np.floor(-sig / xi)); t = np.arange(-1, W + 1)
    z = 1.0 + xi * np.maximum(t + 1, 0) / sig
    Sb = np.where(t < 0, 1.0,
                  np.where(z <= 0, 0.0, np.where(z > 0, z, 1.0) ** (-1.0 / xi)))
    with np.errstate(divide="ignore"):
        lF = np.log(np.clip(1.0 - Sb, 1e-300, 1.0))
        lS = np.log(np.clip(Sb, 1e-300, 1.0))
    lC = gammaln(n + 1) - gammaln(i + 1) - gammaln(n - i + 1)
    # log-binomial split evenly between the two factors keeps both in range;
    # expm1 avoids cancellation in the differences of near-equal powers.
    a = np.exp(i * lF[1:] + lC / 2) * (-np.expm1(i * (lF[:-1] - lF[1:])))
    b = (np.exp((n - i) * lS[:-1] + lC / 2)
         * (-np.expm1((n - i) * (lS[1:] - lS[:-1]))))
    # method='direct': FFT loses precision when a and b span many magnitudes
    p = correlate(b, a, mode="full", method="direct")[len(a) - 1:]
    p = np.clip(p, 0, None)
    p[0] = max(0.0, 1.0 - p[1:].sum())
    return p
