"""Sum-preserving allocation of district totals to wards (the parameter-free softmax layer).

    y_hat_i = T_d * lambda_i / sum_{j in d} lambda_j,   i in d

Writing lambda_i = exp(eta_i) gives y_hat = T_d * softmax(eta)_i within each district, so the allocation is invariant to
rescaling lambda inside a district and always reproduces the published totals. Under a Poisson working model it is the
posterior mean of y_i given T_d (Proposition 1 of the paper).
"""
from __future__ import annotations
import numpy as np


def allocate(lam: np.ndarray, district: np.ndarray, totals: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Allocate `totals[d]` over the wards of each district in proportion to `lam` (wards outside `mask` get 0)."""
    mask = np.ones(len(lam), bool) if mask is None else mask
    lam = np.clip(lam, 1e-12, None); s = np.bincount(district, weights=lam * mask, minlength=len(totals))
    return np.where(mask, totals[district] * lam / np.maximum(s[district], 1e-12), 0.0)


def allocate_truncated(score: np.ndarray, weight: np.ndarray, district: np.ndarray, totals: np.ndarray,
                       k: np.ndarray) -> np.ndarray:
    """Give records only to the k[d] wards with the highest `score` in each district, in proportion to `weight`
    (the 'K_d truncation' of the paper, for users who know the number of enumerated wards)."""
    out = np.zeros(len(score))
    for d in np.unique(district):
        i = np.where(district == d)[0]
        if k[d] <= 0 or totals[d] <= 0: continue
        keep = i[np.argsort(-score[i])[:int(k[d])]]; w = np.clip(weight[keep], 1e-12, None); out[keep] = totals[d] * w / w.sum()
    return out
