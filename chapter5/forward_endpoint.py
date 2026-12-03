"""Forward-looking endpoint: the conditional leadership gap and k*.

Everything here is the ratio in the chapter's definition of H_t, evaluated
term by term from the spacing distribution at i = n-1, and the integer search
for k* that the chapter prescribes.

    H_t(k) = P(S'_{n_t} >= k | X'_{n_t-1:n_t} = r_t)
           = sum_{j>=k} P(X'_{n_t-1:n_t} = r_t, S'_{n_t} = j)
             / sum_{j>=0} P(X'_{n_t-1:n_t} = r_t, S'_{n_t} = j)

    H_t(k*_t) = alpha,   u_t^fwd(alpha) = r_t + k*_t(alpha)

The joint terms in the two sums are the y = r_t term of the spacing
distribution at rank i = n-1, in its two branches. For a distinct gap
j >= 1 the runner-up is the (n-1)-th order statistic at r_t and the single
remaining observation is the leader at r_t + j,

    P(X_{n-1:n} = y, S = j) = n [ F(y)^{n-1} - F(y-1)^{n-1} ] p(y+j).

For a tie, j = 0, the two largest observations coincide at y, so every
observation is at most y and at least two equal y,

    P(X_{n-1:n} = y, S = 0) = F(y)^n - F(y-1)^n - n p(y) F(y-1)^{n-1}.
"""
import numpy as np

from spacing import _S

def parent_arrays(xi, sig):
    """p(y), F(y) on the support {0,...,floor(-sig/xi)} of the fitted parent."""
    W = int(np.floor(-sig / xi))
    y = np.arange(W + 1)
    p = np.maximum(_S(y, xi, sig) - _S(y + 1, xi, sig), 0.0)
    p = p / p.sum()
    return p, np.cumsum(p), W

def joint_terms(e, n, xi, sig):
    """P(X_{n-1:n} = e, S_n = j) for j = 0,1,...,W-e."""
    p, F, W = parent_arrays(xi, sig)
    Fe = F[e]
    Fm = F[e - 1] if e >= 1 else 0.0
    t = np.empty(W - e + 1)
    t[0] = Fe ** n - Fm ** n - n * p[e] * Fm ** (n - 1)
    t[1:] = n * (Fe ** (n - 1) - Fm ** (n - 1)) * p[e + 1: W + 1]
    return np.maximum(t, 0.0)

def H_cond(e, n, xi, sig):
    """H_t(k) for k = 0,1,...,W-e, as the ratio of the two sums."""
    t = joint_terms(e, n, xi, sig)
    tail = np.cumsum(t[::-1])[::-1]        # tail[k] = sum_{j>=k} t[j]
    return tail / tail[0]

def kstar(alpha, e, n, xi, sig):
    """The largest integer k at which H_t(k) >= alpha.

    H_t is evaluated at k = 0,1,2,... and the search stops at the first value
    below alpha, so the value returned is the preceding integer. At alpha = 0
    no value falls below the level and the whole admissible range is returned,
    the largest advance the fitted support permits.
    """
    H = H_cond(e, n, xi, sig)
    if alpha <= 0:
        return len(H) - 1
    below = np.nonzero(H < alpha)[0]
    return int(below[0] - 1) if len(below) else len(H) - 1
