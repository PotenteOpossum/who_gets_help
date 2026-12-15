"""Calibration of the probability of an unexpected expense s and the willingness to lend alpha.

At theta = 1, the share of people in need must equal the SHED share behind on
bills and the share lending in a year the SCF share who gave. The two values are
first solved on the mean field. Each simulation then measures the gap between
simulation and mean field, and the mean field is solved again with the targets
shifted by that gap.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import brentq

from . import meanfield
from .config import RESULTS_DIR, ModelParams
from .model import simulate
from .network import Network, build_network

CAL_SEEDS = tuple(range(900_000, 900_006))       # sensitivity analysis
MAIN_CAL_SEEDS = tuple(range(900_000, 900_040))  # baseline and model versions
CAL_SIM_OFFSET = 20_000_000
CACHE = RESULTS_DIR / "calibration_cache.json"
BOUNDS = (1e-4, 0.999)       # willingness
LEVEL_BOUNDS = (1e-3, 20.0)  # expense frequency multiplier


def _simulated(nets: list[Network], seeds, p: ModelParams) -> tuple[float, float]:
    """Share of months in need and share lending in a year."""
    lent, n, need, months = 0.0, 0, 0.0, 0
    for net, s in zip(nets, seeds):
        out = simulate(net, p, CAL_SIM_OFFSET + s)
        years = out["lent_in_year"]
        lent += years.sum()
        n += years.size
        need += out["per_person"]["need_months"].sum()
        months += net.n * out["rounds"]
    return need / months, lent / n


def _solve(f, target: float, bounds) -> float:
    lo, hi = bounds
    if f(hi) < target:
        return hi
    if f(lo) > target:
        return lo
    return brentq(lambda x: f(x) - target, lo, hi, xtol=1e-6)


def calibrate(params: ModelParams, seeds=CAL_SEEDS, steps: int = 8, tol: float = 0.002) -> dict:
    p1 = params.with_(theta=1.0, mixing_family="empirical", willingness=None, shock_level=None)
    t_need, t_give = p1.target_need, p1.target_give
    nets = [build_network(p1, s) for s in seeds]

    def mf(level: float, alpha: float) -> tuple[float, float]:
        p = p1.with_(shock_level=level, willingness=alpha)
        res = [meanfield.stationary(net, p) for net in nets[:2]]
        return (float(np.mean([r["need"].mean() for r in res])),
                float(np.mean([r["lends_in_year"].mean() for r in res])))

    def mf_solve(goal_need: float, goal_give: float, level: float, alpha: float) -> tuple[float, float]:
        for _ in range(30):
            new_level = _solve(lambda x: mf(x, alpha)[0], goal_need, LEVEL_BOUNDS)
            new_alpha = _solve(lambda x: mf(new_level, x)[1], goal_give, BOUNDS)
            done = abs(new_level - level) < 1e-5 * level and abs(new_alpha - alpha) < 1e-6
            level, alpha = new_level, new_alpha
            if done:
                break
        return level, alpha

    level, alpha = mf_solve(t_need, t_give, 1.0, 0.03)
    history = []
    for _ in range(steps):
        need, give = _simulated(nets, seeds, p1.with_(shock_level=level, willingness=alpha))
        history.append({"shock_level": level, "willingness": alpha, "need": need, "give": give})
        if abs(need - t_need) < tol and abs(give - t_give) < tol:
            break
        m_need, m_give = mf(level, alpha)
        level, alpha = mf_solve(t_need - (need - m_need), t_give - (give - m_give), level, alpha)
    return {"willingness": alpha, "shock_level": level,
            "shock_mean": float(np.mean(p1.with_(shock_level=level).shock_of(nets[0].percentile))),
            "target_give": t_give, "simulated_give": give, "target_need": t_need, "simulated_need": need,
            "error": max(abs(give - t_give), abs(need - t_need)),
            "history": history,
            "feasible": bool(BOUNDS[0] < alpha < BOUNDS[1] and LEVEL_BOUNDS[0] < level < LEVEL_BOUNDS[1])}


def _key(params: ModelParams, seeds=CAL_SEEDS) -> str:
    key = json.dumps(params.calibration_key(), default=str)
    return key if tuple(seeds) == CAL_SEEDS else f"{key}|seeds={len(seeds)}"


_MEMO: dict = {"mtime": None, "data": {}}


def _load_cache() -> dict:
    if not CACHE.exists():
        return {}
    mtime = CACHE.stat().st_mtime
    if _MEMO["mtime"] != mtime:
        _MEMO["data"], _MEMO["mtime"] = json.loads(CACHE.read_text()), mtime
    return _MEMO["data"]


def _calibrate_key(item: tuple[ModelParams, tuple]) -> tuple[str, dict]:
    params, seeds = item
    return _key(params, seeds), calibrate(params, seeds)


def calibrate_many(params_list: list[ModelParams], n_jobs: int | None = None,
                   seeds=CAL_SEEDS) -> list[ModelParams]:
    """Set s and alpha for every parameter set.

    Calibrations are stored in results/calibration_cache.json, so each parameter set is calibrated once."""
    seeds = tuple(seeds)
    cache = dict(_load_cache())
    todo = {}
    for p in params_list:
        if not p.calibrated and _key(p, seeds) not in cache:
            todo[_key(p, seeds)] = (p.with_(theta=1.0, mixing_family="empirical"), seeds)
    if todo:
        n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 1)
        items = list(todo.values())
        CACHE.parent.mkdir(parents=True, exist_ok=True)

        def store(results) -> None:
            for i, (k, res) in enumerate(results, start=1):
                cache[k] = res
                if i % 250 == 0:
                    CACHE.write_text(json.dumps(cache))
            CACHE.write_text(json.dumps(cache))

        if n_jobs == 1 or len(items) == 1:
            store(map(_calibrate_key, items))
        else:
            with ProcessPoolExecutor(max_workers=n_jobs) as pool:
                store(pool.map(_calibrate_key, items, chunksize=max(1, len(items) // (n_jobs * 4))))
    return [p if p.calibrated else p.with_(willingness=cache[_key(p, seeds)]["willingness"],
                                           shock_level=cache[_key(p, seeds)]["shock_level"]) for p in params_list]


def calibrated(params: ModelParams, seeds=MAIN_CAL_SEEDS) -> ModelParams:
    return calibrate_many([params], n_jobs=1, seeds=seeds)[0]


def calibration_info(params: ModelParams, seeds=CAL_SEEDS) -> dict:
    key = _key(params.with_(willingness=None, shock_level=None), seeds)
    cache = _load_cache()
    if key not in cache:
        raise KeyError("parameter set not calibrated with these seeds")
    return cache[key]
