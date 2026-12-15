"""Experiments E0-E6 of the paper. Each writes a .csv.gz and a .json file to results/<mode>.

Network seed s fixes the base graph and the incomes, and simulation seed
SIM_OFFSET + s fixes all random draws, so conditions run with the same seed
differ only in the factor that the experiment changes.

Each run gives one row (record "run"); some experiments also store sums over
100 percentile bins (record "curve") and loans between deciles (record "flow").
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from . import interventions, meanfield, mixing, outcomes
from .calibration import CAL_SEEDS, MAIN_CAL_SEEDS, calibrate, calibrate_many, calibrated, calibration_info
from .config import BASELINE, COUNTY_DATA, N_CLASSES, ModelParams
from .model import simulate
from .network import build_network, describe

SIM_OFFSET = 10_000_000


def county_ec_p5() -> float:
    county = pd.read_csv(COUNTY_DATA)
    return float(county["ec_county"].dropna().quantile(0.05))


def theta_low_ec(method: str = "anchored") -> float:
    """theta of the county at the 5th percentile of county EC."""
    return round(mixing.theta_for_county_ec(county_ec_p5(), method), 2)


def mixing_scenarios() -> dict[str, float]:
    return {"random": 0.0, "national": 1.0, "low_ec": theta_low_ec()}


def baseline() -> ModelParams:
    return calibrated(BASELINE)


@lru_cache(maxsize=None)
def _degree_ratio_curve() -> tuple[np.ndarray, np.ndarray]:
    rhos = np.linspace(0.0, 0.95, 20)
    got = []
    for rho in rhos:
        vals = [describe(build_network(BASELINE.with_(theta=0.0, label_mode="correlated", degree_ses_rho=float(rho)),
                                       800_000 + s), with_structure=False)["degree_ratio_top_bottom"] for s in range(4)]
        got.append(np.mean(vals))
    return rhos, np.maximum.accumulate(got)


def rho_for_degree_ratio(ratio: float) -> float:
    """Correlation between degree and income that gives this ratio of mean degrees (decile 10 / decile 1)."""
    if ratio <= 1.0:
        return 0.0
    rhos, got = _degree_ratio_curve()
    return float(np.interp(ratio, got, rhos))


CHETTY_DEGREE_RATIO = float(mixing.degree_ratio_implied()[-1])


def _run_task(task: dict) -> list[dict]:
    params: ModelParams = task["params"]
    seed = task["network_seed"]
    labels = task.get("labels", {})
    net = build_network(params, seed)
    if "intervention" in task:
        strategy, fraction = task["intervention"]
        net = interventions.apply(net, strategy, fraction, seed)
    out = simulate(net, params, SIM_OFFSET + seed)
    row = {"record": "run", **labels, "network_seed": seed, **outcomes.summary(net, out, params)}
    net_row = describe(net, with_structure=task.get("structure", False))
    row.update({f"net_{k}": v for k, v in net_row.items() if not isinstance(v, (dict, list, np.ndarray))})
    if task.get("meanfield"):
        mf = meanfield.stationary(net, params)
        vals = outcomes.smooth(net.percentile, mf["need"], np.ones(net.n))
        for q, v in zip(outcomes.AT, vals):
            row[f"mf_need_p{q}"] = float(v)
        row["mf_need_all"] = float(mf["need"].mean())
    rows = [row]
    if task.get("curves"):
        bins = outcomes.curve_bins(net, out, params)
        for b in range(100):
            rows.append({"record": "curve", **labels, "network_seed": seed, "bin": b,
                         **{k: float(v[b]) for k, v in bins.items()}})
    if task.get("flow"):
        f = out["flow"]
        for gh in range(N_CLASSES):
            for gr in range(N_CLASSES):
                rows.append({"record": "flow", **labels, "network_seed": seed, "lender_decile": gh + 1,
                             "borrower_decile": gr + 1, "loans": f[gh, gr]})
    return rows


def run_tasks(tasks: list[dict], n_jobs: int | None = None) -> pd.DataFrame:
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 1)
    rows: list[dict] = []
    if n_jobs == 1:
        for t in tasks:
            rows.extend(_run_task(t))
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            for result in pool.map(_run_task, tasks, chunksize=max(1, len(tasks) // (n_jobs * 8))):
                rows.extend(result)
    return pd.DataFrame(rows)


def _save(frame: pd.DataFrame, name: str, meta: dict, out_dir: Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / f"{name}.csv.gz", index=False)
    (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=2, default=str))
    return frame


def _meta(**extra) -> dict:
    return {"baseline_params": asdict(baseline()), "sim_seed_offset": SIM_OFFSET, **extra}


def _cal_labels(p: ModelParams, seeds=CAL_SEEDS) -> dict:
    info = calibration_info(p, seeds)
    return {"willingness": p.willingness, "shock_level": p.shock_level, "shock_mean": info["shock_mean"],
            "cal_error": info["error"], "cal_feasible": info["feasible"]}


def _calibrate_tasks(tasks: list[dict], n_jobs=None, seeds=CAL_SEEDS) -> list[dict]:
    filled = calibrate_many([t["params"] for t in tasks], n_jobs, seeds)
    return [{**t, "params": p, "labels": {**t["labels"], **_cal_labels(p, seeds)}} for t, p in zip(tasks, filled)]


def _with_random_twin(tasks: list[dict]) -> list[dict]:
    """Add a run under random mixing, with the same parameters and seed, for every task."""
    out = []
    for t in tasks:
        out.append({**t, "labels": {**t["labels"], "condition": "sampled"}})
        out.append({**t, "params": t["params"].with_(theta=0.0), "labels": {**t["labels"], "condition": "random"}})
    return out


# E0: calibration of the baseline, and the same calibration continued for 8 iterations

def exp_calibration(n_networks: int, out_dir: Path, n_jobs=None, steps: int = 8) -> pd.DataFrame:
    info = calibration_info(baseline(), MAIN_CAL_SEEDS)
    check = calibrate(BASELINE, MAIN_CAL_SEEDS, steps=steps, tol=0.0)
    frame = pd.DataFrame(check["history"]).rename_axis("iteration").reset_index()
    return _save(frame, "e0_calibration", _meta(calibration=info, target_need=check["target_need"],
                                                 target_give=check["target_give"], history=check["history"]),
                 out_dir)


# E1: levels of segregation

EMPIRICAL_THETAS = (-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)
UNIFORM_THETAS = tuple(float(x) for x in np.round(np.linspace(0, 1, 11), 2))


def sweep_thetas() -> tuple[float, ...]:
    return tuple(sorted(set(EMPIRICAL_THETAS) | {theta_low_ec(), theta_low_ec("direct")}))


def exp_sweep(n_networks: int, out_dir: Path, n_jobs=None) -> pd.DataFrame:
    p0 = baseline()
    tasks = []
    empirical = sweep_thetas()
    for family, thetas in (("empirical", empirical), ("uniform", UNIFORM_THETAS)):
        for theta, seed in product(thetas, range(n_networks)):
            tasks.append({"params": p0.with_(mixing_family=family, theta=float(theta)), "network_seed": seed,
                          "meanfield": True, "structure": True, "flow": True,
                          "curves": family == "empirical",
                          "labels": {"family": family, "theta": float(theta)}})
    frame = run_tasks(tasks, n_jobs)
    return _save(frame, "e1_sweep", _meta(n_networks=n_networks, empirical_thetas=empirical,
                                          uniform_thetas=UNIFORM_THETAS), out_dir)


# E2: differences in cash availability and the frequency of unexpected expenses

def exp_mechanisms(n_networks: int, out_dir: Path, n_jobs=None) -> pd.DataFrame:
    tasks = []
    for (cname, cg), (sname, sg), (mname, theta), seed in product(
            (("shed", 1.0), ("equal", 0.0)), (("equal", 0.0), ("shed", 1.0)), mixing_scenarios().items(),
            range(n_networks)):
        tasks.append({"params": BASELINE.with_(capacity_gradient=cg, shock_gradient=sg, theta=theta),
                      "network_seed": seed, "curves": True,
                      "labels": {"capacity_profile": cname, "shock_profile": sname, "mixing": mname, "theta": theta}})
    frame = run_tasks(_calibrate_tasks(tasks, n_jobs, MAIN_CAL_SEEDS), n_jobs)
    return _save(frame, "e2_mechanisms", _meta(n_networks=n_networks, thetas=mixing_scenarios()), out_dir)


# E3: network interventions

BUDGETS = (0.02, 0.04, 0.06, 0.08, 0.10)


def exp_interventions(n_networks: int, out_dir: Path, n_jobs=None) -> pd.DataFrame:
    p0 = baseline()
    tasks = []
    mixes = {k: v for k, v in mixing_scenarios().items() if k != "random"}
    for (mname, theta), seed in product(mixes.items(), range(n_networks)):
        p = p0.with_(theta=theta)
        lab = {"mixing": mname, "theta": theta}
        tasks.append({"params": p, "network_seed": seed, "curves": True,
                      "labels": {**lab, "strategy": "none", "budget": 0.0}})
        for strategy, budget in product(interventions.ALL_STRATEGIES, BUDGETS):
            tasks.append({"params": p, "network_seed": seed, "intervention": (strategy, budget),
                          "curves": budget == max(BUDGETS),
                          "labels": {**lab, "strategy": strategy, "budget": budget}})
    frame = run_tasks(tasks, n_jobs)
    return _save(frame, "e3_interventions", _meta(n_networks=n_networks, thetas=mixes, budgets=BUDGETS,
                                                  strategies=interventions.ALL_STRATEGIES), out_dir)


# E4: alternative versions of the model, each recalibrated

def robustness_variants() -> dict[str, dict]:
    return {
        "Baseline": {},
        "Erdos-Renyi (no hubs)": {"network_model": "er"},
        "Holme-Kim (clustered)": {"network_model": "holme_kim"},
        "Richer people have more friends": {"label_mode": "correlated",
                                            "degree_ses_rho": rho_for_degree_ratio(CHETTY_DEGREE_RATIO)},
        "N = 4000": {"n_nodes": 4000},
        "Mean degree 20": {"attachment_m": 10},
        "Simultaneous requests": {"processing": "simultaneous"},
        "Ask 3 friends": {"ask_k": 3},
        "Lenders pause 1 month": {"lend_cooldown": 1},
    }


def exp_robustness(n_networks: int, out_dir: Path, n_jobs=None) -> pd.DataFrame:
    variants = robustness_variants()
    tasks = [{"params": BASELINE.with_(theta=theta, **change), "network_seed": seed, "meanfield": True,
              "structure": True, "labels": {"variant": vname, "mixing": mname, "theta": theta}}
             for (vname, change), (mname, theta), seed in product(variants.items(), mixing_scenarios().items(),
                                                                  range(n_networks))]
    frame = run_tasks(_calibrate_tasks(tasks, n_jobs, MAIN_CAL_SEEDS), n_jobs)
    return _save(frame, "e4_robustness", _meta(n_networks=n_networks, thetas=mixing_scenarios(),
                                               variants=variants), out_dir)


# E5: sensitivity analysis

# name: (low, high, integer, baseline)
FACTORS = {
    "theta": (0.0, 6.0, False, 1.0),
    "need_target": (0.75 * BASELINE.target_need, 1.25 * BASELINE.target_need, False, BASELINE.target_need),
    "shock_gradient": (-1.0, 1.0, False, 0.0),
    "capacity_level": (0.75, 1.25, False, 1.0),
    "capacity_gradient": (0.0, 2.0, False, 1.0),
    "give_target": (0.07, 0.21, False, BASELINE.target_give),
    "attachment_m": (2, 10, True, BASELINE.attachment_m),
    "degree_ratio": (1.0, 2.5, False, 1.0),
    "lend_cooldown": (0, 3, True, 0),
}
# order in tables and figures
FACTOR_ORDER = ("theta", "need_target", "give_target", "capacity_level", "capacity_gradient", "shock_gradient",
                "attachment_m", "degree_ratio", "lend_cooldown")


def factor_params(x: dict) -> ModelParams:
    """Model parameters (not yet calibrated) for given values of the inputs."""
    v = {k: spec[3] for k, spec in FACTORS.items()}
    v.update(x)
    ratio = float(v["degree_ratio"])
    return BASELINE.with_(
        theta=float(v["theta"]), need_target=float(v["need_target"]), shock_gradient=float(v["shock_gradient"]),
        capacity_level=float(v["capacity_level"]), capacity_gradient=float(v["capacity_gradient"]),
        give_target=float(v["give_target"]), attachment_m=int(round(v["attachment_m"])),
        label_mode="correlated" if ratio > 1.0 + 1e-9 else "balanced",
        degree_ses_rho=rho_for_degree_ratio(round(ratio, 3)), lend_cooldown=int(round(v["lend_cooldown"])))


def scale_unit(u: dict) -> dict:
    return {k: lo + u[k] * (hi - lo) for k, (lo, hi, _, _) in FACTORS.items() if k in u}


def exp_oat(n_networks: int, out_dir: Path, n_jobs=None, levels: int = 9) -> pd.DataFrame:
    tasks = []
    for factor, (lo, hi, integer, _) in FACTORS.items():
        values = np.unique(np.round(np.linspace(lo, hi, levels))) if integer else np.linspace(lo, hi, levels)
        mixes = {"swept": None} if factor == "theta" else mixing_scenarios()
        for value, (mname, theta), seed in product(values, mixes.items(), range(n_networks)):
            x = {factor: float(value)}
            if theta is not None:
                x["theta"] = theta
            tasks.append({"params": factor_params(x), "network_seed": seed,
                          "labels": {"factor": factor, "value": float(value), "mixing": mname}})
    frame = run_tasks(_calibrate_tasks(tasks, n_jobs), n_jobs)
    return _save(frame, "e5a_oat", _meta(n_networks=n_networks, levels=levels, factors=FACTORS), out_dir)


PAIRS = tuple((f, "theta") for f in FACTORS if f != "theta") + (("capacity_gradient", "shock_gradient"),)


def exp_pairs(n_networks: int, out_dir: Path, n_jobs=None, levels: int = 7) -> pd.DataFrame:
    tasks = []
    for fx, fy in PAIRS:
        for vx, vy, seed in product(np.linspace(*FACTORS[fx][:2], levels),
                                    np.linspace(*FACTORS[fy][:2], levels), range(n_networks)):
            x = {fx: float(vx), fy: float(vy)}
            if "theta" not in x:
                x["theta"] = theta_low_ec()
            tasks.append({"params": factor_params(x), "network_seed": seed,
                          "labels": {"pair": f"{fx}|{fy}", "x_factor": fx, "y_factor": fy,
                                     "x": float(vx), "y": float(vy)}})
    frame = run_tasks(_calibrate_tasks(_with_random_twin(tasks), n_jobs), n_jobs)
    return _save(frame, "e5b_pairs", _meta(n_networks=n_networks, levels=levels, pairs=PAIRS), out_dir)


def morris_design(r: int, levels: int, seed: int = 7) -> pd.DataFrame:
    """Morris (1991) trajectories on a grid in the unit hypercube."""
    rng = np.random.default_rng(seed)
    names = list(FACTORS)
    k = len(names)
    delta = levels / (2 * (levels - 1))
    grid = np.arange(levels) / (levels - 1)
    rows = []
    for traj in range(r):
        x = rng.choice(grid[grid <= 1 - delta + 1e-12], size=k)
        rows.append({"trajectory": traj, "step": 0, "factor": "start", **dict(zip(names, x))})
        for step, f in enumerate(rng.permutation(k), start=1):
            x = x.copy()
            x[f] = x[f] + delta if x[f] + delta <= 1 + 1e-12 else x[f] - delta
            rows.append({"trajectory": traj, "step": step, "factor": names[f], **dict(zip(names, x))})
    return pd.DataFrame(rows)


def exp_morris(n_networks: int, out_dir: Path, n_jobs=None, r: int = 50, levels: int = 6) -> pd.DataFrame:
    design = morris_design(r, levels)
    tasks = []
    for idx, row in design.iterrows():
        u = {k: row[k] for k in FACTORS}
        for seed in range(n_networks):
            tasks.append({"params": factor_params(scale_unit(u)), "network_seed": seed,
                          "labels": {"point": idx, "trajectory": row["trajectory"], "step": row["step"],
                                     "factor": row["factor"], **{f"unit_{k}": u[k] for k in FACTORS}}})
    frame = run_tasks(_calibrate_tasks(_with_random_twin(tasks), n_jobs), n_jobs)
    return _save(frame, "e5c_morris", _meta(n_networks=n_networks, r=r, levels=levels, factors=FACTORS), out_dir)


def saltelli_design(names: list[str], n: int, seed: int = 11) -> pd.DataFrame:
    from scipy.stats import qmc
    k = len(names)
    base = qmc.Sobol(d=2 * k, scramble=True, seed=seed).random(n)
    A, B = base[:, :k], base[:, k:]
    rows = []
    for j in range(n):
        rows.append({"sample": j, "matrix": "A", **dict(zip(names, A[j]))})
        rows.append({"sample": j, "matrix": "B", **dict(zip(names, B[j]))})
        for i, name in enumerate(names):
            ab = A[j].copy()
            ab[i] = B[j, i]
            rows.append({"sample": j, "matrix": f"AB_{name}", **dict(zip(names, ab))})
    return pd.DataFrame(rows)


def exp_sobol(n_networks: int, out_dir: Path, n_jobs=None, n: int = 1024) -> pd.DataFrame:
    names = list(FACTORS)
    design = saltelli_design(names, n)
    tasks = []
    for idx, row in design.iterrows():
        x = scale_unit({k: row[k] for k in names})
        for seed in range(n_networks):
            tasks.append({"params": factor_params(x), "network_seed": seed,
                          "labels": {"row": idx, "sample": row["sample"], "matrix": row["matrix"]}})
    frame = run_tasks(_calibrate_tasks(_with_random_twin(tasks), n_jobs), n_jobs)
    return _save(frame, "e5d_sobol", _meta(n_networks=n_networks, n=n, factors=names), out_dir)


CONCL_THETA_RANGE = (0.5, 6.0)
CONCL_BUDGET = 0.05


def exp_conclusions(n_networks: int, out_dir: Path, n_jobs=None, n: int = 1000) -> pd.DataFrame:
    """Random combinations of the inputs, each run under random mixing, at a drawn theta,
    and at that theta with random ties or ties between deciles 1 and 10."""
    from scipy.stats import qmc
    names = [k for k in FACTORS if k != "theta"]
    sample = qmc.LatinHypercube(d=len(names), seed=5).random(n)
    lo, hi = CONCL_THETA_RANGE
    thetas = lo + qmc.LatinHypercube(d=1, seed=6).random(n)[:, 0] * (hi - lo)
    tasks = []
    for j in range(n):
        x = scale_unit(dict(zip(names, sample[j])))
        for seed in range(n_networks):
            for cond, theta, interv in (("random", 0.0, None), ("segregated", thetas[j], None),
                                        ("random_ties", thetas[j], ("random_ties", CONCL_BUDGET)),
                                        ("extreme_ties", thetas[j], ("extreme_ties", CONCL_BUDGET))):
                task = {"params": factor_params({**x, "theta": float(theta)}), "network_seed": seed,
                        "labels": {"sample": j, "condition": cond, "theta_sample": float(thetas[j]),
                                   **{f"x_{k}": v for k, v in x.items()}}}
                if interv:
                    task["intervention"] = interv
                tasks.append(task)
    frame = run_tasks(_calibrate_tasks(tasks, n_jobs), n_jobs)
    return _save(frame, "e5e_conclusions", _meta(n_networks=n_networks, n=n), out_dir)


def exp_convergence(n_networks: int, out_dir: Path, n_jobs=None) -> pd.DataFrame:
    p0 = baseline()
    tasks = [{"params": p0.with_(theta=theta), "network_seed": seed, "labels": {"mixing": mname, "theta": theta}}
             for (mname, theta), seed in product(mixing_scenarios().items(), range(n_networks))]
    frame = run_tasks(tasks, n_jobs)
    return _save(frame, "e5f_convergence", _meta(n_networks=n_networks), out_dir)


def exp_noise(n_networks: int, out_dir: Path, n_jobs=None, n_points: int = 20) -> pd.DataFrame:
    from scipy.stats import qmc
    names = list(FACTORS)
    sample = qmc.LatinHypercube(d=len(names), seed=9).random(n_points)
    tasks = []
    for j in range(n_points):
        x = scale_unit(dict(zip(names, sample[j])))
        for seed in range(n_networks):
            tasks.append({"params": factor_params(x), "network_seed": seed, "labels": {"point": j}})
    frame = run_tasks(_calibrate_tasks(_with_random_twin(tasks), n_jobs), n_jobs)
    return _save(frame, "e5g_noise", _meta(n_networks=n_networks, n_points=n_points), out_dir)


def exp_runlength(n_networks: int, out_dir: Path, n_jobs=None) -> pd.DataFrame:
    p0 = baseline()
    tasks = [{"params": p0.with_(theta=theta, warmup=w, iterations=m), "network_seed": seed,
              "labels": {"mixing": mname, "theta": theta, "warmup": w, "measured": m}}
             for (w, m), (mname, theta), seed in product(((60, 120), (120, 120), (240, 240)),
                                                         mixing_scenarios().items(), range(n_networks))]
    frame = run_tasks(tasks, n_jobs)
    return _save(frame, "e5h_runlength", _meta(n_networks=n_networks), out_dir)


# E6: survey bootstrap (needs the SHED and SCF microdata)

def exp_bootstrap(n_networks: int, out_dir: Path, n_jobs=None, n_boot: int = 200) -> pd.DataFrame:
    import scf_giving
    import shed_capacity
    shed = shed_capacity.load()
    scf = scf_giving.load()
    families = scf["family"].unique()
    rng = np.random.default_rng(2026)
    tasks, draws = [], []
    for b in range(n_boot):
        s = shed.sample(len(shed), replace=True, random_state=int(rng.integers(2 ** 31)))
        need_coef = tuple(shed_capacity.fit_curve(s, "need"))
        cap_coef = tuple(shed_capacity.fit_curve(s, "capacity"))
        pick = rng.choice(families, size=families.size, replace=True)
        f = scf.set_index("family").loc[pick]
        give = float(np.average(f["gave"], weights=f["weight"]))
        ok = s["need"].notna()
        need = float(np.average(s.loc[ok, "need"], weights=s.loc[ok, "weight"]))
        draws.append({"boot": b, "give_target": give, "need_target": need, "need_coef": need_coef,
                      "capacity_coef": cap_coef})
        p = BASELINE.with_(shock_coef=need_coef, capacity_coef=cap_coef, give_target=give, need_target=need)
        for (mname, theta), seed in product(mixing_scenarios().items(), range(n_networks)):
            tasks.append({"params": p.with_(theta=theta), "network_seed": seed,
                          "labels": {"boot": b, "mixing": mname, "theta": theta}})
    frame = run_tasks(_calibrate_tasks(tasks, n_jobs), n_jobs)
    return _save(frame, "e6_bootstrap", _meta(n_networks=n_networks, n_boot=n_boot, draws=draws), out_dir)


EXPERIMENTS = {
    "calibration": exp_calibration,
    "sweep": exp_sweep,
    "mechanisms": exp_mechanisms,
    "interventions": exp_interventions,
    "robustness": exp_robustness,
    "oat": exp_oat,
    "pairs": exp_pairs,
    "morris": exp_morris,
    "sobol": exp_sobol,
    "conclusions": exp_conclusions,
    "convergence": exp_convergence,
    "noise": exp_noise,
    "runlength": exp_runlength,
    "bootstrap": exp_bootstrap,
}
