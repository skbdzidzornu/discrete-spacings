import numpy as np
from scipy.special import gammaln

def logpmf_points(n, xi, sig, ranks, ks):
    """log P(G_{i:n} = k_i) for many (i,k) pairs, without building full PMFs.

    P(G_{i:n}=k) = C(n,i) * sum_y a_i(y) b_{n-i}(y+k),
        a_i(y)     = F(y)^i - F(y-1)^i
        b_{n-i}(t) = S(t-1)^{n-i} - S(t)^{n-i}
    For a single k this is one dot product, O(W), instead of a full
    correlation, O(W^2). log C(n,i) is split evenly between the two
    factors to keep both in floating range.
    """
    W = int(np.floor(-sig/xi))
    t = np.arange(-1, W+1)
    z = 1.0 + xi*np.maximum(t+1, 0)/sig
    S = np.where(t < 0, 1.0,
                 np.where(z <= 0, 0.0, np.where(z > 0, z, 1.0)**(-1.0/xi)))
    with np.errstate(divide='ignore'):
        lF = np.log(np.clip(1.0 - S, 1e-300, 1.0))
        lS = np.log(np.clip(S, 1e-300, 1.0))
    out = np.empty(len(ranks))
    for j, (i, k) in enumerate(zip(ranks, ks)):
        if k > W: out[j] = -np.inf; continue
        lC = gammaln(n+1) - gammaln(i+1) - gammaln(n-i+1)
        # y = 0..W
        a = np.exp(i*lF[1:] + lC/2) * (-np.expm1(i*(lF[:-1] - lF[1:])))
        b = np.exp((n-i)*lS[:-1] + lC/2) * (-np.expm1((n-i)*(lS[1:] - lS[:-1])))
        if k >= 1:
            m = W - k + 1
            out[j] = np.log(max(np.dot(a[:m], b[k:k+m]), 1e-300))
        else:
            # k = 0 (a tie).
            # P(G>=1) = sum_y C(n,i)[F(y)^i - F(y-1)^i] S(y)^{n-i},
            # which is the telescoped sum of b over k>=1.
            # P(G=0) = 1 - P(G>=1).
            sb = np.exp((n-i)*lS[1:] + lC/2)
            p1 = np.dot(a, sb)
            out[j] = np.log(max(1.0 - p1, 1e-300))
    return out
