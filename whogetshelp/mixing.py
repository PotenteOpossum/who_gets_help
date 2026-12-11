"""Mixing matrices between income groups, economic connectedness and the county mapping.

A mixing matrix e is symmetric and gives the share of tie ends between two
groups; its rows sum to the groups' shares of tie ends.

empirical   P(theta) = IPF(P ** theta), with P the national friendship matrix
            of Chetty et al. (2022) and IPF a symmetric iterative proportional
            fit that gives every percentile 1% of the tie ends. theta = 0 is
            random mixing and theta = 1 the national pattern.
uniform     e(h) = (1 - h) s s^T + h diag(s), with h the Coleman index.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .config import FRIENDSHIP_MATRIX, N_CLASSES


@lru_cache(maxsize=1)
def percentile_matrix() -> np.ndarray:
    """Row i: share of the friends of SES percentile i + 1 at each percentile."""
    frame = pd.read_csv(FRIENDSHIP_MATRIX).sort_values("own_ses_percentile")
    matrix = frame[[f"friend_prob_p{j}" for j in range(1, 101)]].to_numpy(dtype=float)
    return matrix / matrix.sum(axis=1, keepdims=True)


def percentile_classes(k: int = N_CLASSES) -> np.ndarray:
    return (np.arange(100) * k // 100).astype(int)


def symmetric_ipf(matrix: np.ndarray, margins: np.ndarray, tol: float = 1e-13,
                  max_iter: int = 20_000) -> np.ndarray:
    """Symmetrize the matrix and rescale it (D M D) so that its row sums equal `margins`."""
    m = np.asarray(matrix, float)
    m = (m + m.T) / 2.0
    margins = np.asarray(margins, float)
    m = m * (margins.sum() / m.sum())
    for _ in range(max_iter):
        rows = m.sum(axis=1)
        if np.max(np.abs(rows - margins)) < tol:
            break
        d = np.sqrt(margins / rows)
        m = d[:, None] * m * d[None, :]
    return m


def collapse(matrix: np.ndarray, labels: np.ndarray) -> np.ndarray:
    k = int(labels.max()) + 1
    out = np.zeros((k, k))
    for g in range(k):
        for h in range(k):
            out[g, h] = matrix[np.ix_(labels == g, labels == h)].sum()
    return out


@lru_cache(maxsize=512)
def _tilted_percentile(theta: float) -> np.ndarray:
    return symmetric_ipf(percentile_matrix() ** theta, np.full(100, 0.01))


def tilted_percentile_matrix(theta: float) -> np.ndarray:
    return _tilted_percentile(round(float(theta), 10))


def mean_friend_percentile(theta: float, own: float) -> float:
    row = tilted_percentile_matrix(theta)[min(int(own), 99)]
    return float(np.dot(row / row.sum(), np.arange(100) + 0.5))


def mixing_matrix(family: str, theta: float, stub_shares: np.ndarray) -> np.ndarray:
    """Target mixing matrix between the simulated income groups."""
    s = np.asarray(stub_shares, float)
    if family == "uniform":
        if not 0.0 <= theta <= 1.0:
            raise ValueError("the uniform family needs 0 <= theta <= 1")
        return (1.0 - theta) * np.outer(s, s) + theta * np.diag(s)
    if family == "empirical":
        return symmetric_ipf(collapse(tilted_percentile_matrix(theta), percentile_classes(s.size)), s)
    raise ValueError(f"unknown mixing family {family!r}")


def coleman_index(e: np.ndarray) -> float:
    s = e.sum(axis=1)
    baseline = float(np.sum(s ** 2))
    return float((np.trace(e) - baseline) / (1.0 - baseline))


def ec_median(e: np.ndarray) -> float:
    """Economic connectedness of a mixing matrix between an even number of equal income groups."""
    k = e.shape[0] // 2
    s = e.sum(axis=1)
    return float((e[:k, k:].sum() / s[:k].sum()) / s[k:].sum())


def mixing_from_graph(labels: np.ndarray, edges: np.ndarray, k: int | None = None) -> np.ndarray:
    k = int(labels.max()) + 1 if k is None else k
    counts = np.zeros((k, k))
    np.add.at(counts, (labels[edges[:, 0]], labels[edges[:, 1]]), 1.0)
    counts = counts + counts.T
    return counts / counts.sum()


def ec_median_split_of(matrix: np.ndarray) -> float:
    """Economic connectedness of a 100 x 100 percentile matrix (Chetty et al. 2022)."""
    rows = matrix / matrix.sum(axis=1, keepdims=True)
    return float(2.0 * rows[:50, 50:].sum(axis=1).mean())


def national_ec() -> float:
    return ec_median_split_of(percentile_matrix())


def ec_of_theta(theta: float) -> float:
    return ec_median_split_of(tilted_percentile_matrix(theta))


def theta_for_ec(ec: float, lo: float = -6.0, hi: float = 80.0) -> float:
    return float(brentq(lambda t: ec_of_theta(t) - ec, lo, hi, xtol=1e-6))


def degree_ratio_implied(k: int = N_CLASSES) -> np.ndarray:
    """Mean degree of each income group, relative to the first, implied by the asymmetry of the raw matrix.

    With equal group sizes, d_g E[g, h] = d_h E[h, g]; solved by least squares on the log scale.
    """
    raw = collapse(percentile_matrix() / 100.0, percentile_classes(k))
    rows, rhs = [], []
    for g in range(k):
        for h in range(g + 1, k):
            r = np.zeros(k)
            r[h], r[g] = 1.0, -1.0
            rows.append(r)
            rhs.append(np.log(raw[g, h] / raw[h, g]))
    r = np.zeros(k)
    r[0] = 1.0
    rows.append(r)
    rhs.append(0.0)
    sol, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
    return np.exp(sol)


def theta_for_county_ec(ec_county: float, method: str = "anchored") -> float:
    """theta of a county from its EC.

    anchored: log EC_model(theta_c) = log(EC_c) / log(EC_nat) * log EC_model(1), as in the paper.
    direct:   EC_model(theta_c) = EC_c.
    """
    if method == "direct":
        return theta_for_ec(float(ec_county))
    ratio = np.log(ec_county) / np.log(national_ec())
    return theta_for_ec(float(np.exp(ratio * np.log(ec_of_theta(1.0)))))
