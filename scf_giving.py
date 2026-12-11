"""Giving to relatives and friends by family income: SCF 2025.

Input: data/scf2025/p25i6.dta (python download_data.py). Output: data/calibration_scf.json.

gave     during 2024 the family gave at least $400 of financial support (X5733 == 1, X5734 >= 400)
         to relatives or friends outside the household, not only to its own children
         (X5737-X5742 or X5743)
amount   the amount given in the year (X5734), among families who gave
income   total family income in 2024 (X5729), ranked within the sample with the weights
sample   respondents aged 25-44 (X14)
weights  X42001 / 5 (the data set holds five imputations of every family)

The share who gave is summarised by a weighted logistic curve in the income percentile,
and by the share in each income decile with 95% bootstrap intervals; the amount by a
kernel-weighted geometric mean.

    python scf_giving.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from shed_capacity import curve, fit_curve

ROOT = Path(__file__).resolve().parent
SCF = ROOT / "data" / "scf2025" / "p25i6.dta"
OUT = ROOT / "data" / "calibration_scf.json"
NOT_OWN_CHILDREN = ["x5737", "x5738", "x5739", "x5740", "x5741", "x5742"]


def load() -> pd.DataFrame:
    cols = ["yy1", "x42001", "x14", "x5729", "x5733", "x5734", "x5743"] + NOT_OWN_CHILDREN
    d = pd.read_stata(SCF, columns=cols, convert_categoricals=False)
    d = d[(d["x14"] >= 25) & (d["x14"] <= 44)].copy()
    d["weight"] = d["x42001"] / 5
    d["family"] = d["yy1"]  # shared by the five imputations of a family
    income = d["x5729"].clip(lower=0).to_numpy()
    order = np.argsort(income, kind="mergesort")
    cw = np.cumsum(d["weight"].to_numpy()[order])
    pct = np.empty(len(d))
    pct[order] = (cw - d["weight"].to_numpy()[order] / 2) / cw[-1] * 100
    d["percentile"] = pct
    others = (d[NOT_OWN_CHILDREN] == 1).any(axis=1) | d["x5743"].isin([1, 9, 10, 11])
    d["gave"] = ((d["x5733"] == 1) & (d["x5734"] >= 400) & others).astype(float)
    d["amount"] = np.where(d["gave"] == 1, d["x5734"], np.nan)
    return d


def kernel_geomean(d: pd.DataFrame, at, bandwidth: float = 10.0) -> list[float]:
    g = d[d["amount"].notna()]
    out = []
    for q in at:
        w = g["weight"] * np.exp(-0.5 * ((g["percentile"] - q) / bandwidth) ** 2)
        out.append(float(np.exp(np.average(np.log(g["amount"]), weights=w))))
    return out


def decile_intervals(d: pd.DataFrame, dec: pd.Series, n_boot: int = 2000, seed: int = 7) -> np.ndarray:
    """95% bootstrap intervals of the share who gave in each income decile, shape (10, 2).

    Families are resampled with replacement, with their five imputations kept together."""
    fam_id, fams = pd.factorize(d["family"])
    w = d["weight"].to_numpy()
    W = np.zeros((len(fams), 10))
    G = np.zeros((len(fams), 10))
    np.add.at(W, (fam_id, dec.to_numpy()), w)
    np.add.at(G, (fam_id, dec.to_numpy()), w * d["gave"].to_numpy())
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(fams), np.full(len(fams), 1.0 / len(fams)), size=n_boot)
    shares = (counts @ G) / (counts @ W)
    return np.nanpercentile(shares, [2.5, 97.5], axis=0).T


def main() -> None:
    d = load()
    coef = fit_curve(d, "gave")
    grid = list(range(5, 100, 5))
    dec = np.minimum((d["percentile"] // 10).astype(int), 9)
    ci = decile_intervals(d, dec)
    deciles = [{"percentile": float(np.average(g["percentile"], weights=g["weight"])),
                "share": float(np.average(g["gave"], weights=g["weight"])),
                "lo": float(ci[k, 0]), "hi": float(ci[k, 1]),
                "givers": int(round(g["gave"].sum() / 5))} for k, g in d.groupby(dec)]
    result = {
        "source": "Federal Reserve SCF 2025 public data (scf_giving.py)",
        "gave_definition": "gave at least $400 of financial support in 2024 to relatives or friends outside the "
                           "household, not only to own children (X5733, X5734, X5735-X5743)",
        "ages": [25, 44],
        "n_families": int(len(d) // 5),
        "n_givers": int(d["gave"].sum() // 5),
        "share_gave": float(np.average(d["gave"], weights=d["weight"])),
        "gave_coef": coef,
        "deciles": deciles,
        "fit_max_abs_error_deciles": float(max(abs(r["share"] - curve(coef, [r["percentile"]])[0]) for r in deciles)),
        "amount_grid": grid,
        "amount_geomean": kernel_geomean(d, grid),
    }
    OUT.write_text(json.dumps(result, indent=2))
    print(f"families aged 25-44: {result['n_families']:,}; share who gave: {result['share_gave']:.3f}")


if __name__ == "__main__":
    main()
