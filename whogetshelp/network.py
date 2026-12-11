"""Friendship networks: base graph, income percentiles and rewiring to a target mixing matrix."""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from . import mixing
from .config import N_CLASSES, ModelParams, percentile_grid


@dataclass
class Network:
    n: int
    percentile: np.ndarray   # income percentile in (0, 100)
    classes: np.ndarray      # income decile, 0-9
    edges: np.ndarray        # (E, 2), u < v
    indptr: np.ndarray       # CSR adjacency
    indices: np.ndarray
    degree: np.ndarray
    target_mixing: np.ndarray
    info: dict = field(default_factory=dict)

    @property
    def n_edges(self) -> int:
        return int(self.edges.shape[0])

    def to_networkx(self) -> nx.Graph:
        g = nx.Graph()
        g.add_nodes_from(range(self.n))
        g.add_edges_from(map(tuple, self.edges))
        return g


def base_graph(params: ModelParams, seed: int) -> nx.Graph:
    n, m = params.n_nodes, params.attachment_m
    if params.network_model == "ba":
        return nx.barabasi_albert_graph(n, m, seed=seed)
    if params.network_model == "holme_kim":
        return nx.powerlaw_cluster_graph(n, m, params.triad_prob, seed=seed)
    if params.network_model == "er":
        return nx.gnm_random_graph(n, m * (n - m), seed=seed)  # same number of ties as the BA graph
    raise ValueError(f"unknown network model {params.network_model!r}")


def group_counts(n: int, shares) -> np.ndarray:
    raw = np.asarray(shares, float) * n
    counts = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - counts))[: n - counts.sum()]:
        counts[i] += 1
    return counts


def assign_percentiles(degree: np.ndarray, params: ModelParams, rng: np.random.Generator) -> np.ndarray:
    """Income percentiles, evenly spaced over the population.

    balanced:   people are dealt to the deciles in order of their degree, so that every
                decile has the same degree distribution; percentiles are random within a decile.
    correlated: percentiles follow rho * z(degree rank) + sqrt(1 - rho^2) * noise.
    """
    n = degree.size
    grid = percentile_grid(n)
    pct = np.empty(n)
    if params.label_mode == "balanced":
        counts = group_counts(n, np.full(N_CLASSES, 1.0 / N_CLASSES))
        order = np.lexsort((rng.random(n), -degree))
        remaining = counts.astype(float).copy()
        decile = np.empty(n, dtype=int)
        for node in order:
            share_left = remaining / counts
            best = np.flatnonzero(share_left == share_left.max())
            g = best[rng.integers(best.size)]
            decile[node] = g
            remaining[g] -= 1
        bounds = np.r_[0, np.cumsum(counts)]
        for g in range(N_CLASSES):
            members = np.flatnonzero(decile == g)
            pct[members] = grid[bounds[g]:bounds[g + 1]][rng.permutation(members.size)]
        return pct
    if params.label_mode == "correlated":
        rank = np.argsort(np.argsort(degree + rng.random(n) * 1e-3))
        z = (rank - rank.mean()) / rank.std()
        rho = params.degree_ses_rho
        score = rho * z + np.sqrt(1.0 - rho ** 2) * rng.standard_normal(n)
        pct[np.argsort(score)] = grid
        return pct
    raise ValueError(f"unknown label mode {params.label_mode!r}")


def classes_of(percentile: np.ndarray) -> np.ndarray:
    return np.minimum((np.asarray(percentile) * N_CLASSES / 100.0).astype(int), N_CLASSES - 1).astype(np.int8)


def _pair_index(g: int, h: int) -> tuple[int, int]:
    return (g, h) if g <= h else (h, g)


def target_counts(e: np.ndarray, n_edges: int) -> np.ndarray:
    """Upper-triangular tie counts implied by a mixing matrix."""
    k = e.shape[0]
    t = np.zeros((k, k))
    for g in range(k):
        t[g, g] = e[g, g] * n_edges
        for h in range(g + 1, k):
            t[g, h] = 2.0 * e[g, h] * n_edges
    return t


def rewire_to_mixing(graph: nx.Graph, labels: np.ndarray, target: np.ndarray,
                     rng: np.random.Generator, triangle_floor: float | None = None,
                     tolerance: float = 0.0025) -> dict:
    """Degree-preserving swaps (a, b), (c, d) -> (a, c), (b, d) towards the target mixing.

    A swap is kept only if it reduces the L1 distance between the actual and the target
    tie counts. Rewiring stops when the distance is below `tolerance` of the ties (plus
    rounding), or when no swap improves it. With `triangle_floor`, the number of
    triangles may not fall below that share of its initial value.
    """
    k = target.shape[0]
    edges = [tuple(sorted(e)) for e in graph.edges()]
    n_edges = len(edges)
    adj = {v: set(graph.neighbors(v)) for v in graph.nodes()}
    tgt = target_counts(target, n_edges)
    cnt = np.zeros((k, k))
    keys = [(g, h) for g in range(k) for h in range(g, k)]
    cell_edges: dict[tuple[int, int], list[int]] = {key: [] for key in keys}
    position: dict[int, tuple[tuple[int, int], int]] = {}
    for idx, (u, v) in enumerate(edges):
        key = _pair_index(labels[u], labels[v])
        cnt[key] += 1
        position[idx] = (key, len(cell_edges[key]))
        cell_edges[key].append(idx)

    def distance() -> float:
        return float(np.abs(cnt - tgt)[np.triu_indices(k)].sum())

    triangles = None
    if triangle_floor is not None:
        triangles = sum(nx.triangles(graph).values()) // 3
        min_triangles = triangle_floor * triangles

    def remove_from_cell(i: int) -> None:
        key, pos = position[i]
        lst = cell_edges[key]
        last = lst[-1]
        lst[pos] = last
        position[last] = (key, pos)
        lst.pop()

    def add_to_cell(i: int, key: tuple[int, int]) -> None:
        position[i] = (key, len(cell_edges[key]))
        cell_edges[key].append(i)

    def over_cells() -> list[tuple[int, int]]:
        return [key for key in keys if cnt[key] > tgt[key] + 0.5 and cell_edges[key]]

    dist = distance()
    rounding = float(np.abs(tgt - np.round(tgt))[np.triu_indices(k)].sum())
    stop_at = tolerance * n_edges + rounding
    attempts, accepted, max_attempts = 0, 0, 400 * n_edges
    stall = 0
    over = over_cells()
    while dist > stop_at and attempts < max_attempts and stall < 40 * n_edges and over:
        attempts += 1
        stall += 1
        key = over[rng.integers(len(over))]
        i = cell_edges[key][rng.integers(len(cell_edges[key]))]
        j = int(rng.integers(n_edges))
        if i == j:
            continue
        a, b = edges[i]
        c, d = edges[j]
        if rng.random() < 0.5:
            c, d = d, c
        if len({a, b, c, d}) < 4 or c in adj[a] or d in adj[b]:
            continue
        old1, old2 = _pair_index(labels[a], labels[b]), _pair_index(labels[c], labels[d])
        new1, new2 = _pair_index(labels[a], labels[c]), _pair_index(labels[b], labels[d])
        cells = {old1, old2, new1, new2}
        before = sum(abs(cnt[c_] - tgt[c_]) for c_ in cells)
        cnt[old1] -= 1; cnt[old2] -= 1; cnt[new1] += 1; cnt[new2] += 1
        after = sum(abs(cnt[c_] - tgt[c_]) for c_ in cells)
        if after >= before:
            cnt[old1] += 1; cnt[old2] += 1; cnt[new1] -= 1; cnt[new2] -= 1
            continue
        if triangles is not None:
            lost = len(adj[a] & adj[b]) + len(adj[c] & adj[d])
            adj[a].discard(b); adj[b].discard(a); adj[c].discard(d); adj[d].discard(c)
            gained = len(adj[a] & adj[c]) + len(adj[b] & adj[d])
            if triangles - lost + gained < min_triangles:
                adj[a].add(b); adj[b].add(a); adj[c].add(d); adj[d].add(c)
                cnt[old1] += 1; cnt[old2] += 1; cnt[new1] -= 1; cnt[new2] -= 1
                continue
            triangles += gained - lost
        else:
            adj[a].discard(b); adj[b].discard(a); adj[c].discard(d); adj[d].discard(c)
        adj[a].add(c); adj[c].add(a); adj[b].add(d); adj[d].add(b)
        remove_from_cell(i); remove_from_cell(j)
        edges[i] = (min(a, c), max(a, c)); edges[j] = (min(b, d), max(b, d))
        add_to_cell(i, new1); add_to_cell(j, new2)
        dist += after - before
        accepted += 1
        stall = 0
        over = over_cells()
    graph.clear_edges()
    graph.add_edges_from(edges)
    return {"rewire_attempts": attempts, "rewire_swaps": accepted,
            "mixing_distance_edges": dist, "mixing_distance_share": dist / n_edges,
            "mixing_rounding_share": rounding / n_edges}


def _csr(n: int, edges: np.ndarray):
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    order = np.lexsort((dst, src))
    src, dst = src[order], dst[order]
    degree = np.bincount(src, minlength=n)
    indptr = np.concatenate([[0], np.cumsum(degree)])
    return indptr, dst.astype(np.int64), degree


def from_edges(n: int, percentile: np.ndarray, edges: np.ndarray, target: np.ndarray,
               info: dict | None = None) -> Network:
    edges = np.sort(np.asarray(edges, dtype=np.int64).reshape(-1, 2), axis=1)
    edges = edges[np.lexsort((edges[:, 1], edges[:, 0]))]
    indptr, indices, degree = _csr(n, edges)
    return Network(n, np.asarray(percentile, float), classes_of(percentile),
                   edges, indptr, indices, degree, target, dict(info or {}))


def describe(net: Network, with_structure: bool = True) -> dict:
    e = mixing.mixing_from_graph(net.classes, net.edges, N_CLASSES)
    src = np.repeat(np.arange(net.n), np.diff(net.indptr))
    friend_pct = np.bincount(src, weights=net.percentile[net.indices], minlength=net.n) / np.maximum(net.degree, 1)
    bottom, top = net.classes == 0, net.classes == N_CLASSES - 1
    row = {
        "n_nodes": net.n, "n_edges": net.n_edges, "mean_degree": float(net.degree.mean()),
        "max_degree": int(net.degree.max()),
        "coleman": mixing.coleman_index(e), "ec": mixing.ec_median(e),
        "target_coleman": mixing.coleman_index(net.target_mixing),
        "target_ec": mixing.ec_median(net.target_mixing),
        "friend_percentile_bottom_decile": float(friend_pct[bottom].mean()),
        "friend_percentile_top_decile": float(friend_pct[top].mean()),
        "degree_ratio_top_bottom": float(net.degree[top].mean() / net.degree[bottom].mean()),
    }
    if with_structure:
        g = net.to_networkx()
        row["transitivity"] = nx.transitivity(g)
        row["components"] = nx.number_connected_components(g)
        row["degree_assortativity"] = nx.degree_assortativity_coefficient(g)
    row.update(net.info)
    return row


def build_network(params: ModelParams, seed: int) -> Network:
    """The base graph and the percentiles depend only on the seed, not on the mixing."""
    graph = base_graph(params, seed)
    degree = np.array([graph.degree(v) for v in range(params.n_nodes)])
    pct = assign_percentiles(degree, params, np.random.default_rng([seed, 1]))
    classes = classes_of(pct)
    stub = np.bincount(classes, weights=degree, minlength=N_CLASSES) / degree.sum()
    target = mixing.mixing_matrix(params.mixing_family, params.theta, stub)
    floor = 0.9 if params.network_model == "holme_kim" else None
    info = rewire_to_mixing(graph, classes, target, np.random.default_rng([seed, 2]), triangle_floor=floor)
    info.update(network_seed=seed, theta=params.theta, mixing_family=params.mixing_family,
                network_model=params.network_model, label_mode=params.label_mode)
    edges = np.array([tuple(sorted(e)) for e in graph.edges()], dtype=np.int64).reshape(-1, 2)
    return from_edges(params.n_nodes, pct, edges, target, info)
