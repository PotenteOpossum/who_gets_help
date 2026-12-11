"""Network interventions compared at equal budgets (experiment E3).

The budget is a number of ties, given as a share of the existing ties.
People are chosen at random within their income decile.

random_ties      new ties between random people
extreme_ties     new ties between decile 1 and decile 10
poor_ties        new ties within decile 1
rich_ties        new ties within decile 10
extreme_rewire   a tie within decile 1 and a tie within decile 10 become two ties
                 between the two deciles, so that nobody gains friends
"""

from __future__ import annotations

import numpy as np

from .config import N_CLASSES
from .network import Network, from_edges

EDGE_STRATEGIES = ("random_ties", "extreme_ties", "poor_ties", "rich_ties")
ALL_STRATEGIES = EDGE_STRATEGIES + ("extreme_rewire",)
STREAM = {"random_ties": 3, "extreme_ties": 7, "poor_ties": 8, "rich_ties": 9, "extreme_rewire": 10}


def _rebuild(net: Network, edges: np.ndarray, info: dict) -> Network:
    return from_edges(net.n, net.percentile, edges, net.target_mixing, {**net.info, **info})


def _groups(net: Network, strategy: str) -> tuple[np.ndarray, np.ndarray]:
    poor = np.flatnonzero(net.classes == 0)
    rich = np.flatnonzero(net.classes == N_CLASSES - 1)
    return {"extreme_ties": (poor, rich), "poor_ties": (poor, poor), "rich_ties": (rich, rich)}[strategy]


def add_edges(net: Network, strategy: str, budget: int, rng) -> Network:
    existing = set(map(tuple, net.edges.tolist()))
    new: list[tuple[int, int]] = []

    def place(u: int, v: int) -> bool:
        key = (min(u, v), max(u, v))
        if u == v or key in existing:
            return False
        existing.add(key)
        new.append(key)
        return True

    if strategy == "random_ties":
        attempts = 0
        while len(new) < budget:
            attempts += 1
            if attempts > 1000 * max(budget, 1):
                raise RuntimeError("could not place random ties")
            u, v = rng.choice(net.n, 2, replace=False)
            place(int(u), int(v))
    else:
        first, second = _groups(net, strategy)
        attempts = 0
        while len(new) < budget:
            attempts += 1
            if attempts > 1000 * max(budget, 1):
                raise RuntimeError(f"could not place ties for {strategy}")
            place(int(rng.choice(first)), int(rng.choice(second)))
    edges = np.vstack([net.edges, np.array(new, dtype=np.int64).reshape(-1, 2)])
    return _rebuild(net, edges, {"intervention_edges": len(new)})


def extreme_rewire(net: Network, budget: int, rng) -> Network:
    """Rewire until `budget` ties join deciles 1 and 10, or no ties within decile 1 or 10 are left."""
    edges = net.edges.copy()
    cls = net.classes
    lo, hi = 0, N_CLASSES - 1
    existing = set(map(tuple, edges.tolist()))
    inside_lo = list(np.flatnonzero((cls[edges[:, 0]] == lo) & (cls[edges[:, 1]] == lo)))
    inside_hi = list(np.flatnonzero((cls[edges[:, 0]] == hi) & (cls[edges[:, 1]] == hi)))
    made, attempts = 0, 0
    while made + 2 <= budget and inside_lo and inside_hi and attempts < 1000 * max(budget, 1):
        attempts += 1
        i = inside_lo[rng.integers(len(inside_lo))]
        j = inside_hi[rng.integers(len(inside_hi))]
        a, b = edges[i]
        c, d = edges[j]
        if rng.random() < 0.5:
            c, d = d, c
        e1, e2 = (min(a, c), max(a, c)), (min(b, d), max(b, d))
        if e1 in existing or e2 in existing:
            continue
        existing -= {tuple(edges[i]), tuple(edges[j])}
        existing |= {e1, e2}
        edges[i], edges[j] = e1, e2
        inside_lo.remove(i)
        inside_hi.remove(j)
        made += 2
    return _rebuild(net, edges, {"intervention_edges": made})


def apply(net: Network, strategy: str, fraction: float, seed: int) -> Network:
    budget = int(round(fraction * net.n_edges))
    rng = np.random.default_rng([seed, STREAM[strategy], int(round(fraction * 1000))])
    if strategy in EDGE_STRATEGIES:
        return add_edges(net, strategy, budget, rng)
    if strategy == "extreme_rewire":
        return extreme_rewire(net, budget, rng)
    raise ValueError(f"unknown strategy {strategy!r}")
