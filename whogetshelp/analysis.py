"""Summaries of the experiment results, shared by the figures and the LaTeX macros.

Outputs of the sensitivity analysis (each point is also run under random mixing):
need_p10      share of months in need at the 10th percentile
gain_poor     need added by segregation at the 10th percentile
cost_rich     need that random mixing adds at the 90th percentile
total_added   need added by segregation in the whole population
friend_share  share of expenses covered by friends
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import mixing
from .config import COUNTY_DATA, RESULTS_DIR, percentile_grid
from .outcomes import BANDWIDTH, smooth

Z95 = 1.96
SA_OUTPUTS = ("need_p10", "gain_poor", "cost_rich", "total_added", "friend_share")
GRID = np.arange(1, 100)
GRADED_CUT = 0.25         # $400 gradient above which having $400 clearly rises with income
CAL_TOLERANCE_PP = 0.2    # stopping rule of the calibration, in percentage points


def load(name: str, mode: str = "full", record: str = "run") -> pd.DataFrame:
    frame = pd.read_csv(RESULTS_DIR / mode / f"{name}.csv.gz", low_memory=False)
    return frame[frame["record"] == record].copy()


def meta(name: str, mode: str = "full") -> dict:
    return json.loads((RESULTS_DIR / mode / f"{name}.json").read_text())


def mean_ci(values) -> tuple[float, float]:
    v = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float)
    if v.size < 2:
        return (float(v.mean()) if v.size else np.nan), np.nan
    return float(v.mean()), float(Z95 * v.std(ddof=1) / np.sqrt(v.size))


def summarise(frame: pd.DataFrame, keys: list[str], cols=None) -> pd.DataFrame:
    """Mean and 95% CI half-width over networks."""
    cols = cols or [c for c in frame.columns if c not in keys + ["network_seed", "record"]
                    and pd.api.types.is_numeric_dtype(frame[c])]
    rows = []
    for key, grp in frame.groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(keys, key))
        row["networks"] = grp["network_seed"].nunique()
        for c in cols:
            row[c], row[f"{c}_ci"] = mean_ci(grp[c])
        rows.append(row)
    return pd.DataFrame(rows)


def paired(frame: pd.DataFrame, keys: list[str], ref: dict, cols) -> pd.DataFrame:
    """Differences from a reference condition on the same network."""
    mask = np.ones(len(frame), bool)
    for k, v in ref.items():
        mask &= np.isclose(frame[k].astype(float), v) if isinstance(v, float) else (frame[k] == v)
    idx = [k for k in keys if k not in ref] + ["network_seed"]
    base = frame[mask].set_index(idx)
    out = frame.copy()
    mi = pd.MultiIndex.from_frame(out[idx]) if len(idx) > 1 else pd.Index(out[idx[0]])
    for c in cols:
        out[f"d_{c}"] = out[c].to_numpy() - base[c].reindex(mi).to_numpy()
    return out


def at_theta(frame: pd.DataFrame, theta: float, family: str = "empirical") -> pd.DataFrame:
    f = frame[np.isclose(frame["theta"].astype(float), theta)]
    return f[f["family"] == family] if "family" in f.columns else f


def no_lend_need(params, at=(10, 50, 90)) -> np.ndarray:
    """Share of months in need when nobody lends, smoothed like the simulated outcomes."""
    q = percentile_grid(10_000)
    s, c = params.shock_of(q), params.capacity_of(q)
    pi0 = s * (1 - c) / (c + s * (1 - c))
    return smooth(q, pi0, np.ones_like(q), at)


def weighted_quantile(values, weights, q: float) -> float:
    order = np.argsort(values)
    v, w = np.asarray(values)[order], np.asarray(weights)[order]
    return float(np.interp(q, np.cumsum(w) / w.sum(), v))


def curves(frame: pd.DataFrame, keys: list[str], num: str, den: str, grid=GRID) -> pd.DataFrame:
    """Smoothed curve num / den over the income percentile: mean and CI over networks."""
    centres = frame["bin"].to_numpy() + 0.5
    w_all = np.exp(-0.5 * ((centres[:, None] - grid[None, :]) / BANDWIDTH) ** 2)
    frame = frame.assign(_row=np.arange(len(frame)))
    rows = []
    for key, grp in frame.groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        per_net = []
        for _, g in grp.groupby("network_seed"):
            w = w_all[g["_row"].to_numpy()]
            n = (w * g[num].to_numpy()[:, None]).sum(0)
            d = (w * g[den].to_numpy()[:, None]).sum(0)
            per_net.append(np.where(d > 0, n / np.maximum(d, 1e-12), np.nan))
        arr = np.array(per_net)
        mean = np.nanmean(arr, axis=0)
        ci = Z95 * np.nanstd(arr, axis=0, ddof=1) / np.sqrt(np.sum(np.isfinite(arr), axis=0))
        for q, m, c in zip(grid, mean, ci):
            rows.append({**dict(zip(keys, key)), "percentile": q, "value": m, "ci": c})
    return pd.DataFrame(rows)


def flows(frame: pd.DataFrame, theta: float) -> np.ndarray:
    """Share of the loans received by each decile (rows) that come from each decile of lenders."""
    f = at_theta(frame, theta)
    m = f.pivot_table(index="borrower_decile", columns="lender_decile", values="loans", aggfunc="sum")
    return (m.div(m.sum(axis=1), axis=0)).to_numpy()


def loans_per_lender(mode: str, theta: float = 1.0) -> np.ndarray:
    """Loans per lender and year, by income decile of the lender."""
    runs = at_theta(load("e1_sweep", mode), theta)
    fl = at_theta(load("e1_sweep", mode, "flow"), theta)
    loans = fl.groupby("lender_decile")["loans"].sum().sort_index().to_numpy()
    person_years = runs["net_n_nodes"] / 10 * 10  # people per decile x measured years
    lender_years = np.array([(runs[f"lends_d{d}"] * person_years).sum() for d in range(1, 11)])
    return loans / lender_years


def calibration_residuals(mode: str = "full") -> tuple[np.ndarray, int]:
    """Simulated minus target shares (percentage points) at each calibration iteration, and the stopping iteration."""
    info = meta("e0_calibration", mode)
    res = np.array([[100 * (row[field] - info[f"target_{field}"]) for row in info["history"]]
                    for field in ("need", "give")])
    stop = int(np.flatnonzero(np.max(np.abs(res), axis=0) < CAL_TOLERANCE_PP)[0])
    return res, stop


# Experiment summaries

def intervention_effects(frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["mixing", "strategy", "budget"]
    cols = ["need_p10", "need_p50", "need_p90", "need_all", "need_d1", "need_d10"]
    base = frame[frame["strategy"] == "none"].set_index(["mixing", "network_seed"])
    rows = frame[frame["strategy"] != "none"].copy()
    mi = pd.MultiIndex.from_frame(rows[["mixing", "network_seed"]])
    for c in cols:
        rows[f"d_{c}"] = rows[c].to_numpy() - base[c].reindex(mi).to_numpy()
    return summarise(rows[keys + ["network_seed"] + [f"d_{c}" for c in cols]], keys)


def robustness_summary(frame: pd.DataFrame) -> pd.DataFrame:
    per = paired(frame, ["variant", "mixing"], {"mixing": "random"}, ["need_p10", "need_p90", "need_all"])
    return summarise(per, ["variant", "mixing"])


def oat_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rel = paired(frame[frame["factor"] != "theta"], ["factor", "value", "mixing"], {"mixing": "random"},
                 ["need_p10", "need_p90", "need_all"])
    rel = rel.assign(gain_poor=rel["d_need_p10"])
    sw = frame[frame["factor"] == "theta"].copy()
    base = sw[np.isclose(sw["value"], 0.0)].set_index("network_seed")
    sw["gain_poor"] = sw["need_p10"].to_numpy() - base["need_p10"].reindex(sw["network_seed"]).to_numpy()
    both = pd.concat([rel, sw], ignore_index=True)
    return summarise(both[["factor", "value", "mixing", "network_seed", "need_p10", "gain_poor", "need_all",
                           "friend_share_all", "cal_feasible"]], ["factor", "value", "mixing"])


def twin_outcomes(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    """Per point and network: outcomes at the sampled mixing and the differences from random mixing."""
    s = frame[frame["condition"] == "sampled"].set_index([key, "network_seed"])
    r = frame[frame["condition"] == "random"].set_index([key, "network_seed"])
    r = r.reindex(s.index)
    out = pd.DataFrame(index=s.index)
    out["need_p10"] = s["need_p10"]
    out["gain_poor"] = s["need_p10"] - r["need_p10"]
    out["cost_rich"] = r["need_p90"] - s["need_p90"]
    out["total_added"] = s["need_all"] - r["need_all"]
    out["friend_share"] = s["friend_share_all"]
    return out.reset_index()


def point_outcomes(frame: pd.DataFrame, key: str, outputs=SA_OUTPUTS) -> pd.DataFrame:
    return twin_outcomes(frame, key).groupby(key)[list(outputs)].mean()


def pairs_summary(frame: pd.DataFrame) -> pd.DataFrame:
    f = frame.assign(cell=frame["pair"] + "|" + frame["x"].round(6).astype(str) + "|" + frame["y"].round(6).astype(str))
    t = twin_outcomes(f, "cell")
    info = f.drop_duplicates("cell").set_index("cell")[["pair", "x", "y"]]
    t = t.join(info, on="cell")
    return summarise(t[["pair", "x", "y", "network_seed", "need_p10", "gain_poor"]], ["pair", "x", "y"])


def morris_indices(frame: pd.DataFrame, factors: list[str], outputs=SA_OUTPUTS) -> pd.DataFrame:
    """mu* and sigma of the elementary effects (Morris 1991; Campolongo et al. 2007)."""
    out = point_outcomes(frame, "point", outputs)
    design = frame.drop_duplicates("point").set_index("point")[
        ["trajectory", "step", "factor"] + [f"unit_{k}" for k in factors]]
    pts = design.join(out).sort_values(["trajectory", "step"])
    rows = []
    for _, traj in pts.groupby("trajectory"):
        traj = traj.reset_index(drop=True)
        for i in range(1, len(traj)):
            factor = traj.loc[i, "factor"]
            dx = traj.loc[i, f"unit_{factor}"] - traj.loc[i - 1, f"unit_{factor}"]
            for o in outputs:
                rows.append({"factor": factor, "output": o, "ee": (traj.loc[i, o] - traj.loc[i - 1, o]) / dx})
    ee = pd.DataFrame(rows)
    return ee.groupby(["output", "factor"]).agg(
        mu=("ee", "mean"), mu_star=("ee", lambda x: np.abs(x).mean()), sigma=("ee", "std"),
        n=("ee", "size")).reset_index()


def sobol_indices(frame: pd.DataFrame, factors: list[str], outputs=SA_OUTPUTS,
                  n_boot: int = 500, seed: int = 3) -> pd.DataFrame:
    """First-order (Saltelli 2010) and total (Jansen 1999) Sobol indices with bootstrap intervals."""
    out = point_outcomes(frame, "row", outputs)
    design = frame.drop_duplicates("row").set_index("row")[["sample", "matrix"]].join(out)
    rng = np.random.default_rng(seed)
    rows = []
    for o in outputs:
        wide = design.pivot(index="sample", columns="matrix", values=o)
        centre = np.mean(np.concatenate([wide["A"].to_numpy(), wide["B"].to_numpy()]))
        wide = wide - centre
        fa, fb = wide["A"].to_numpy(), wide["B"].to_numpy()
        n = fa.size
        for name in factors:
            fab = wide[f"AB_{name}"].to_numpy()

            def est(idx):
                a, b, ab = fa[idx], fb[idx], fab[idx]
                var = np.var(np.concatenate([a, b]), ddof=1)
                return np.mean(b * (ab - a)) / var, 0.5 * np.mean((a - ab) ** 2) / var

            s1, st = est(np.arange(n))
            boot = np.array([est(rng.integers(0, n, n)) for _ in range(n_boot)])
            rows.append({"output": o, "factor": name, "S1": s1, "ST": st,
                         "S1_lo": np.percentile(boot[:, 0], 2.5), "S1_hi": np.percentile(boot[:, 0], 97.5),
                         "ST_lo": np.percentile(boot[:, 1], 2.5), "ST_hi": np.percentile(boot[:, 1], 97.5)})
    return pd.DataFrame(rows)


def noise_share(frame: pd.DataFrame, outputs=SA_OUTPUTS) -> dict[str, float]:
    """Share of the variance of each output that is due to the network and the random draws."""
    t = twin_outcomes(frame, "point")
    res = {}
    for o in outputs:
        within = t.groupby("point")[o].var(ddof=1).mean()
        total = t[o].var(ddof=1)
        res[o] = float(within / total) if total > 0 else np.nan
    return res


def conclusion_frame(frame: pd.DataFrame, scale: float = 1.0) -> pd.DataFrame:
    """One row per random combination: its inputs and the differences between the four cases.

    Shares are multiplied by `scale` (12 gives months a year)."""
    w = frame.groupby(["sample", "condition"])[["need_p10", "need_p90", "need_all", "need_d1"]].mean()
    w = w.unstack("condition") * scale
    info = frame.drop_duplicates("sample").set_index("sample").reindex(w.index)
    return pd.DataFrame({
        "gradient": info["x_capacity_gradient"], "expense_frequency_gradient": info["x_shock_gradient"],
        "theta": info["theta_sample"],
        "gain": w[("need_p10", "segregated")] - w[("need_p10", "random")],
        "cost": w[("need_p90", "random")] - w[("need_p90", "segregated")],
        "total": w[("need_all", "segregated")] - w[("need_all", "random")],
        "ties_d1": w[("need_d1", "random_ties")] - w[("need_d1", "extreme_ties")],
    })


def bootstrap_summary(frame: pd.DataFrame) -> pd.DataFrame:
    w = frame.groupby(["boot", "mixing"])[["need_p10"]].mean().unstack("mixing")
    out = pd.DataFrame(index=w.index)
    out["need_p10_today"] = w[("need_p10", "national")]
    out["gain_today"] = w[("need_p10", "national")] - w[("need_p10", "random")]
    out["gain_low_ec"] = w[("need_p10", "low_ec")] - w[("need_p10", "random")]
    return out.reset_index()


# Counties

CENSUS_DIVISIONS = {
    "New England": (9, 23, 25, 33, 44, 50), "Mid-Atlantic": (34, 36, 42),
    "East North Central": (17, 18, 26, 39, 55), "West North Central": (19, 20, 27, 29, 31, 38, 46),
    "South Atlantic": (10, 11, 12, 13, 24, 37, 45, 51, 54), "East South Central": (1, 21, 28, 47),
    "West South Central": (5, 22, 40, 48), "Mountain": (4, 8, 16, 30, 32, 35, 49, 56),
    "Pacific": (2, 6, 15, 41, 53),
}


def county_thetas() -> pd.DataFrame:
    county = pd.read_csv(COUNTY_DATA).dropna(subset=["ec_county"]).copy()
    thetas = np.concatenate([np.linspace(-6, 10, 321), np.linspace(10.25, 40, 120)])
    ecs = np.array([mixing.ec_of_theta(t) for t in thetas])
    target = np.exp(np.log(county["ec_county"]) / np.log(mixing.national_ec()) * np.log(mixing.ec_of_theta(1.0)))
    county["theta"] = np.interp(target, ecs[::-1], thetas[::-1])
    county["weight"] = county["num_below_p50"].fillna(0.0)
    return county


def county_predictions(sweep: pd.DataFrame, lo: float = -1.0, hi: float = 8.0) -> pd.DataFrame:
    """Need at the 10th percentile in each county, interpolated from experiment E1."""
    s = summarise(sweep[sweep["family"] == "empirical"], ["theta"], ["need_p10", "need_all"]).sort_values("theta")
    r = s.loc[np.isclose(s["theta"], 0.0)].iloc[0]
    county = county_thetas()
    county["clipped"] = (county["theta"] < lo) | (county["theta"] > hi)
    th = county["theta"].clip(lo, hi)
    county["pred_need_p10"] = np.interp(th, s["theta"], s["need_p10"])
    county["pred_gain_poor"] = county["pred_need_p10"] - r["need_p10"]
    return county


def county_divisions(county: pd.DataFrame) -> pd.DataFrame:
    """Counties with residents below the median income, with their Census division."""
    state_division = {state: d for d, states in CENSUS_DIVISIONS.items() for state in states}
    out = county[county["weight"] > 0].copy()
    out["division"] = (out["county"] // 1000).map(state_division)
    return out


def division_summary(county: pd.DataFrame) -> pd.DataFrame:
    """Need at the 10th percentile by division, weighted by residents below the median."""
    rows = []
    for division, g in county_divisions(county).groupby("division"):
        w = g["weight"].to_numpy()
        need, gain = g["pred_need_p10"].to_numpy(), g["pred_gain_poor"].to_numpy()
        rows.append({"division": division, "need_median": weighted_quantile(need, w, 0.5),
                     "need_p10": weighted_quantile(need, w, 0.1), "need_p90": weighted_quantile(need, w, 0.9),
                     "gain_median": weighted_quantile(gain, w, 0.5)})
    return pd.DataFrame(rows).sort_values("need_median").set_index("division")


def division_share(county: pd.DataFrame) -> float:
    """Share of the weighted variance of need across counties that lies between divisions."""
    c = county_divisions(county)
    mean = np.average(c["pred_need_p10"], weights=c["weight"])
    group_mean = c.groupby("division")["pred_need_p10"].transform(
        lambda g: np.average(g, weights=c.loc[g.index, "weight"]))
    between = np.average((group_mean - mean) ** 2, weights=c["weight"])
    return float(between / np.average((c["pred_need_p10"] - mean) ** 2, weights=c["weight"]))
