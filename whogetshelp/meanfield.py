"""Node-level mean-field approximation and friends' capacity."""

from __future__ import annotations

import numpy as np

from .config import MONTHS_PER_YEAR, ModelParams
from .network import Network


def _neighbour_product(net: Network, per_slot: np.ndarray) -> np.ndarray:
    """1 - prod over each node's friends of (1 - per_slot)."""
    log_fail = np.log1p(-np.minimum(per_slot, 1 - 1e-12))
    has = np.diff(net.indptr) > 0
    sums = np.zeros(net.n)
    sums[has] = np.add.reduceat(log_fail, net.indptr[:-1][has])
    return 1.0 - np.exp(sums)


def share_in_need(shock, capacity, access):
    s, c, a = (np.asarray(x, float) for x in (shock, capacity, access))
    u = (1 - c) * (1 - a)
    return s * u / (1 - u + s * u)


def stationary(net: Network, params: ModelParams) -> dict:
    s = params.shock_of(net.percentile)
    c = params.capacity_of(net.percentile)
    alpha = params.willingness
    src = np.repeat(np.arange(net.n), np.diff(net.indptr))
    pi = s * (1 - c)
    for _ in range(500):
        e = c * (1 - pi) * (1 - s)
        a = _neighbour_product(net, alpha * e[net.indices])
        pi_new = share_in_need(s, c, a)
        if np.max(np.abs(pi_new - pi)) < 1e-10:
            pi = pi_new
            break
        pi = 0.5 * pi + 0.5 * pi_new
    e = c * (1 - pi) * (1 - s)
    asking = (pi + (1 - pi) * s) * (1 - c)
    offers = np.bincount(src, weights=alpha * e[net.indices], minlength=net.n)
    others = np.maximum(offers[net.indices] - alpha * e[src], 0.0)
    lend = _neighbour_product(net, alpha * asking[net.indices] / (1.0 + others))
    lends_in_year = 1 - (1 - e * lend) ** MONTHS_PER_YEAR
    return {"access": a, "need": pi, "eligible": e, "asking": asking, "lend": lend,
            "lends_in_year": lends_in_year}


def exposure(net: Network, params: ModelParams) -> np.ndarray:
    """Friends' capacity: mean chance of having $400 among each person's friends."""
    src = np.repeat(np.arange(net.n), np.diff(net.indptr))
    c = params.capacity_of(net.percentile)
    return np.bincount(src, weights=c[net.indices], minlength=net.n) / np.maximum(net.degree, 1)
