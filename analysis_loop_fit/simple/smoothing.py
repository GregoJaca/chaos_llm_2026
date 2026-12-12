"""Light, endpoint-preserving smoothing for the median ratio curves."""
import numpy as np
from scipy.signal import savgol_filter


def ma(y, window=3, preserve_ends=True):
    """Centred moving average; the window shrinks at the two ends.

    The first and last samples are kept unchanged by default so that the
    initial jump (t=1) and the final plateau are not biased.
    """
    y = np.asarray(y, float)
    n = len(y)
    h = window // 2
    out = np.array([np.nanmean(y[max(0, i - h):min(n, i + h + 1)])
                    for i in range(n)])
    if preserve_ends and n >= 2:
        out[0], out[-1] = y[0], y[-1]
    return out


def sg(y, window=5, poly=2, preserve_ends=True):
    """Savitzky-Golay smoothing (quadratic, 5 points by default)."""
    y = np.asarray(y, float)
    out = savgol_filter(y, window, poly, mode="interp")
    if preserve_ends and len(y) >= 2:
        out[0], out[-1] = y[0], y[-1]
    return out
