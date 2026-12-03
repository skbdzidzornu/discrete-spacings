"""Literal transcription of the thesis theorem, for checking spacing.theo().

theo() evaluates the spacing mass function in a collapsed, vectorised form.
This file evaluates the same quantity by writing out the triple sum exactly as
it is stated in the thesis, with no algebraic simplification, so the two can be
compared term for term.

Distinct-gap branch, k >= 1:

    P(G_{i:n}=k) = sum_y sum_{zeta=0}^{i-1} sum_{tau=1}^{n-i}
                      C(n,i) C(i,zeta) C(n-i,tau)
                      F(y-1)^zeta p(y)^{i-zeta} p(y+k)^tau Sbar(y+k)^{n-i-tau}

Tied branch, k = 0:

    P(G_{i:n}=0) = sum_y sum_{zeta=0}^{i-1} sum_{nu=i+1-zeta}^{n-zeta}
                      C(n,zeta) C(n-zeta,nu)
                      F(y-1)^zeta p(y)^nu Sbar(y)^{n-zeta-nu}
"""
import numpy as np
from scipy.special import comb

from spacing import _S, theo

def dgpd_arrays(xi, sig):
    """p(y), F(y), Sbar(y)=1-F(y) on the finite support {0,...,floor(-sig/xi)}."""
    W = int(np.floor(-sig / xi))
    y = np.arange(W + 1)
    Sge = _S(y, xi, sig)                     # P(X >= y)
    p = np.maximum(Sge - _S(y + 1, xi, sig), 0.0)
    p = p / p.sum()
    F = np.cumsum(p)                          # P(X <= y)
    Sbar = 1.0 - F                            # P(X > y)
    return p, F, Sbar, W

def theo_bruteforce(i, n, xi, sig, kmax=None):
    """The triple sum above, evaluated literally, one term at a time."""
    p, F, Sbar, W = dgpd_arrays(xi, sig)
    kmax = W if kmax is None else min(kmax, W)
    out = np.zeros(kmax + 1)

    def Fm(y):
        return F[y - 1] if y >= 1 else 0.0

    # tied branch, k = 0
    tot = 0.0
    for y in range(W + 1):
        for zeta in range(0, i):
            for nu in range(i + 1 - zeta, n - zeta + 1):
                tot += (comb(n, zeta) * comb(n - zeta, nu)
                        * Fm(y) ** zeta * p[y] ** nu * Sbar[y] ** (n - zeta - nu))
    out[0] = tot

    # distinct-gap branch, k >= 1
    for k in range(1, kmax + 1):
        tot = 0.0
        for y in range(W + 1 - k):
            for zeta in range(0, i):
                for tau in range(1, n - i + 1):
                    tot += (comb(n, i) * comb(i, zeta) * comb(n - i, tau)
                            * Fm(y) ** zeta * p[y] ** (i - zeta)
                            * p[y + k] ** tau * Sbar[y + k] ** (n - i - tau))
        out[k] = tot
    return out

if __name__ == "__main__":
    # small enough that the literal triple sum is affordable
    xi, sig, n = -0.25, 6.0, 8
    print(f"DGPD(xi={xi}, sigma={sig}), n={n}\n")
    print(f"{'rank i':>7}{'max |brute - theo()|':>24}"
          f"{'sum(brute)':>13}{'sum(theo)':>12}")
    worst = 0.0
    for i in range(1, n):
        b = theo_bruteforce(i, n, xi, sig)
        t = theo(i, n, xi, sig)[: len(b)]
        d = np.abs(b - t).max()
        worst = max(worst, d)
        print(f"{i:>7}{d:>24.3e}{b.sum():>13.9f}{t.sum():>12.9f}")
    print(f"\nworst discrepancy across all ranks: {worst:.3e}")
