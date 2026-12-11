"""Having $400 and being behind on bills, by household income percentile: SHED 2024.

Input: data/shed/public2024.csv (python download_data.py). Output: data/calibration_shed.json.

capacity  would pay an unexpected $400 expense only with cash or its equivalent (EF3_a or EF3_c,
          and no other method), as defined by the Federal Reserve
need      did not pay all bills in full last month (EF5C == No)
income    household income bracket (I40), placed at its weighted midpoint percentile
sample    adults aged 25-44, the ages of the data of Chetty et al. (2022); all adults are
          kept for the share who could pay $400 with cash

Each share is summarised by a weighted logistic regression on the income percentile q,
logit p(q) = b0 + b1 z + b2 z^2 with z = q / 100.

    python shed_capacity.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent
SHED = ROOT / "data" / "shed" / "public2024.csv"
OUT = ROOT / "data" / "calibration_shed.json"

INCOME_ORDER = ["Less than $5,000", "$5,000 to $9,999", "$10,000 to $14,999", "$15,000 to $19,999",
                "$20,000 to $24,999", "$25,000 to $29,999", "$30,000 to $34,999", "$35,000 to $39,999",
                "$40,000 to $49,999", "$50,000 to $59,999", "$60,000 to $74,999", "$75,000 to $99,999",
                "$100,000 to $149,999", "$150,000 to $199,999", "$200,000 or more"]
SAMPLES = {"age_25_44": (25, 44), "all_adults": (18, 200)}
BASELINE_SAMPLE = "age_25_44"
COLUMNS = ("capacity", "need")


def load(sample: str = BASELINE_SAMPLE) -> pd.DataFrame:
    ef3 = [f"EF3_{c}" for c in "abcdefgh"]
    df = pd.read_csv(SHED, usecols=["weight", "I40", "EF5C", "ppage"] + ef3, low_memory=False)
    lo, hi = SAMPLES[sample]
    df = df[(df["ppage"] >= lo) & (df["ppage"] <= hi)].copy()
    df["bracket"] = df["I40"].map({lab: k for k, lab in enumerate(INCOME_ORDER, start=1)})
    if df["bracket"].isna().any():
        raise ValueError(f"unknown income labels: {df.loc[df['bracket'].isna(), 'I40'].unique()}")
    df = df[df["weight"] > 0].copy()
    said = df[ef3].eq("Yes")
    cash = said["EF3_a"] | said["EF3_c"]
    other = said[[c for c in ef3 if c not in ("EF3_a", "EF3_c")]].any(axis=1)
    df["capacity"] = (cash & ~other).astype(float)
    df["need"] = np.where(df["EF5C"].isin(["Yes", "No"]), (df["EF5C"] == "No").astype(float), np.nan)
    w = df.groupby("bracket")["weight"].sum().sort_index()
    cum = w.cumsum() / w.sum()
    df["percentile"] = df["bracket"].map((cum - w / w.sum() / 2) * 100)
    return df


def fit_curve(df: pd.DataFrame, col: str) -> list[float]:
    """Weighted logistic regression of `col` on (1, z, z^2), z = percentile / 100."""
    x = df[["percentile", col, "weight"]].dropna()
    z = x["percentile"].to_numpy() / 100.0
    X = np.column_stack([np.ones_like(z), z, z ** 2])
    y, w = x[col].to_numpy(), x["weight"].to_numpy() / x["weight"].mean()

    def nll(b):
        eta = X @ b
        return float(np.sum(w * (np.logaddexp(0.0, eta) - y * eta)))

    def grad(b):
        return X.T @ (w * (1.0 / (1.0 + np.exp(-(X @ b))) - y))

    return [float(v) for v in minimize(nll, np.zeros(3), jac=grad, method="BFGS").x]


def curve(coef, q) -> np.ndarray:
    z = np.asarray(q, float) / 100.0
    return 1.0 / (1.0 + np.exp(-(coef[0] + coef[1] * z + coef[2] * z ** 2)))


def by_bracket(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for b, x in df.groupby("bracket"):
        row = {"bracket": int(b), "label": INCOME_ORDER[int(b) - 1], "n": len(x),
               "percentile": float(x["percentile"].iloc[0])}
        for col in COLUMNS:
            ok = x[col].notna()
            row[f"n_{col}"] = int(ok.sum())
            row[col] = float(np.average(x.loc[ok, col], weights=x.loc[ok, "weight"])) if ok.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def summarise_sample(sample: str) -> dict:
    df = load(sample)
    brackets = by_bracket(df)
    coef = {col: fit_curve(df, col) for col in COLUMNS}
    share = {}
    for col in COLUMNS:
        brackets[f"{col}_fit"] = curve(coef[col], brackets["percentile"])
        ok = df[col].notna()
        share[col] = float(np.average(df.loc[ok, col], weights=df.loc[ok, "weight"]))
    return {
        "ages": list(SAMPLES[sample]),
        **{f"{col}_coef": coef[col] for col in COLUMNS},
        "fit_max_abs_error_brackets": {col: float(np.nanmax(np.abs(brackets[f"{col}_fit"] - brackets[col])))
                                       for col in COLUMNS},
        "brackets": brackets.to_dict(orient="records"),
        "share": share,
        "n_respondents": int(len(df)),
    }


def main() -> None:
    samples = {sample: summarise_sample(sample) for sample in SAMPLES}
    result = {
        "source": "Federal Reserve SHED 2024 public-use data (shed_capacity.py)",
        "capacity_definition": "would pay a $400 emergency expense exclusively with cash or its equivalent "
                               "(EF3_a or EF3_c and no other method)",
        "need_definition": "did not pay all bills in full last month (EF5C == No)",
        "curve_form": "logit p(q) = b0 + b1 z + b2 z^2, z = income percentile / 100 (weighted logistic fit)",
        "baseline_sample": BASELINE_SAMPLE,
        "samples": samples,
    }
    OUT.write_text(json.dumps(result, indent=2))
    for sample, info in samples.items():
        print(f"{sample}: n = {info['n_respondents']:,}, shares {info['share']}")


if __name__ == "__main__":
    main()
