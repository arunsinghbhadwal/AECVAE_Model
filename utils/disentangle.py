"""Disentanglement metric: Mutual Information Gap (MIG, Chen et al. 2018).

For each property, MIG is the gap between the latent dimension with the
highest MI and the second-highest, normalized by the property entropy.
Range [0,1]; higher = better disentanglement.
"""
from typing import Sequence

import numpy as np


def _hist_mi(x: np.ndarray, y: np.ndarray, bins: int = 20) -> float:
    """Histogram-based MI between continuous x and continuous y."""
    h_xy, _, _ = np.histogram2d(x, y, bins=bins)
    p_xy = h_xy / h_xy.sum()
    p_x = p_xy.sum(axis=1, keepdims=True)
    p_y = p_xy.sum(axis=0, keepdims=True)
    nz = p_xy > 0
    return float(np.sum(p_xy[nz] * np.log(p_xy[nz] / (p_x * p_y)[nz])))


def _entropy(x: np.ndarray, bins: int = 20) -> float:
    h, _ = np.histogram(x, bins=bins)
    p = h / h.sum()
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def mig(z: np.ndarray, props: np.ndarray, bins: int = 20) -> float:
    """z: (N, D) latents; props: (N, P) ground-truth factors."""
    D = z.shape[1]; P = props.shape[1]
    gaps = []
    for p in range(P):
        mis = np.array([_hist_mi(z[:, d], props[:, p], bins) for d in range(D)])
        h = _entropy(props[:, p], bins) + 1e-12
        sorted_mi = np.sort(mis)[::-1]
        gaps.append((sorted_mi[0] - sorted_mi[1]) / h)
    return float(np.mean(gaps))


def per_property_top_dim(z: np.ndarray, props: np.ndarray, names: Sequence[str], bins: int = 20):
    """Returns {property_name: (top_dim_index, top_MI)} — the dim that "owns" each property."""
    D = z.shape[1]
    out = {}
    for p, n in enumerate(names):
        mis = np.array([_hist_mi(z[:, d], props[:, p], bins) for d in range(D)])
        d = int(np.argmax(mis))
        out[n] = (d, float(mis[d]))
    return out
