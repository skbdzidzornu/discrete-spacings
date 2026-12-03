"""Threshold, record and top-q excesses of one year (Chapter 5)."""
import numpy as np


def load_year(df, j, q):
    """Threshold, record, and the excesses of the year's q largest ages.

    The threshold is the (q+1)-th largest age, except where ties at that value
    place an observation equal to it inside the retained sample. The excesses
    are formed as age - u - 1, so an observation equal to u would be given an
    excess of -1, outside the support of the fitted parent.  Stepping the
    threshold down to v[-q] - 1 in that case keeps every retained observation
    strictly above it and the excesses on {0, 1, 2, ...}, and leaves the
    threshold unchanged in every year where no such tie occurs.
    """
    v = np.sort(df.iloc[:, j].dropna().astype(int).values)
    u = min(v[-(q+1)], v[-q] - 1)
    return u, v[-1], (v[-q:] - u - 1).astype(int)
