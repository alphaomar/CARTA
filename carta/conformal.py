"""Split-conformal intervals for allocated counts (Section 7.8 of the paper).

Score r_i = |y_i - y_hat_i| / sqrt(y_hat_i + 1); interval y_hat_i +/- q sqrt(y_hat_i + 1), clipped at 0.
  'split'     q = ceil((n+1)(1-alpha))-th smallest score over calibration wards (Lei et al., 2018)
  'mondrian'  the same within terciles of y_hat (recommended)
  'district'  one random calibration ward per district (Dunn, Wasserman and Ramdas, 2023): valid for a ward of a new
              district, but wide when few districts are labelled
"""
from __future__ import annotations
import numpy as np


def _q(s, alpha):
    n = len(s); k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else np.sort(s)[k - 1]


def intervals(y_hat: np.ndarray, y: np.ndarray, calib: np.ndarray, alpha: float = 0.1, method: str = 'mondrian',
              district: np.ndarray | None = None, seed: int = 0):
    """Return (lower, upper) for every ward, calibrated on the labelled wards `calib` (indices)."""
    s = np.abs(y - y_hat) / np.sqrt(y_hat + 1); q = np.zeros(len(y_hat))
    if method == 'split': q[:] = _q(s[calib], alpha)
    elif method == 'mondrian':
        cuts = np.quantile(y_hat[calib], [1 / 3, 2 / 3]); grp = np.digitize(y_hat, cuts)
        for g in range(3): q[grp == g] = _q(s[calib][grp[calib] == g], alpha)
    elif method == 'district':
        rng = np.random.default_rng(seed)
        one = np.array([rng.choice(calib[district[calib] == d]) for d in np.unique(district[calib])])
        q[:] = _q(s[one], alpha)
    else: raise ValueError(method)
    half = q * np.sqrt(y_hat + 1)
    return np.maximum(0, y_hat - half), y_hat + half
