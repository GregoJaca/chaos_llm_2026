"""Data-driven growth-window helper."""
import numpy as np


def rollmed(y, w=11):
    y = np.asarray(y, float)
    out = y.copy()
    h = w // 2
    for i in range(len(y)):
        a, b = max(0, i - h), min(len(y), i + h + 1)
        out[i] = np.nanmedian(y[a:b])
    return out


def growth_window(t, y, min_cut=200.0, factor=2.0):
    """Return t_cut, plateau, t95.

    Plateau = median of the last 20% of the smoothed curve; t95 = first
    sustained crossing of 0.95*plateau.  The fit window ends at max(min_cut,
    factor*t95), capped at the data end (so slow, non-saturating curves keep
    all their points).
    """
    ys = rollmed(y, 11)
    n = len(ys)
    k = max(int(0.8 * n), n - 20)
    P = float(np.nanmedian(ys[k:]))
    if not np.isfinite(P) or P <= 0:
        return float(t[-1]), P, float(t[-1])
    above = ys >= 0.95 * P
    t95 = float(t[-1])
    for i in range(n):
        if above[i] and np.all(above[i:min(i + 4, n)]):
            t95 = float(t[i])
            break
    tcut = min(float(t[-1]), max(min_cut, factor * t95))
    return tcut, P, t95
