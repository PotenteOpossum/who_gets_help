"""Outcomes of a run, smoothed over the income percentile with a Gaussian kernel."""

from __future__ import annotations

import numpy as np

from .config import N_CLASSES
from .meanfield import exposure as exposure_of
from .network import Network

BANDWIDTH = 5.0
AT = (10, 50, 90)


def smooth(q: np.ndarray, num: np.ndarray, den: np.ndarray, at=AT, bw: float = BANDWIDTH) -> np.ndarray:
    w = np.exp(-0.5 * ((np.asarray(q)[:, None] - np.asarray(at, float)[None, :]) / bw) ** 2)
    d = (w * np.asarray(den, float)[:, None]).sum(0)
    return np.where(d > 0, (w * np.asarray(num, float)[:, None]).sum(0) / np.maximum(d, 1e-12), np.nan)


def person_counts(net: Network, out: dict, params) -> dict[str, np.ndarray]:
    c = dict(out["per_person"])
    c["months"] = np.full(net.n, float(out["rounds"]))
    c["lent_years"] = out["lent_in_year"].sum(axis=1).astype(float)
    c["years"] = np.full(net.n, float(out["lent_in_year"].shape[1]))
    c["exposure"] = exposure_of(net, params)
    c["ones"] = np.ones(net.n)
    return c


# measure: (numerator, denominator)
RATIOS = {
    "need": ("need_months", "months"),            # share of months in need
    "duration": ("need_months", "spells"),        # months in need per expense not covered immediately
    "loan_chance": ("loans", "asking_months"),    # chance of a loan per month spent asking
    "friend_share": ("loans", "paid"),            # share of expenses covered by friends
    "lends": ("lent_years", "years"),             # share lending at least once in a year
    "exposure": ("exposure", "ones"),             # friends' capacity
}


def summary(net: Network, out: dict, params, at=AT) -> dict[str, float]:
    c = person_counts(net, out, params)
    c["paid"] = c["loans"] + c["self_pays"]
    row = {}
    for name, (num, den) in RATIOS.items():
        vals = smooth(net.percentile, c[num], c[den], at)
        for q, v in zip(at, vals):
            row[f"{name}_p{q}"] = float(v)
        row[f"{name}_all"] = float(c[num].sum() / max(c[den].sum(), 1e-12))
    for d in range(N_CLASSES):
        m = net.classes == d
        row[f"lends_d{d + 1}"] = float(c["lent_years"][m].sum() / c["years"][m].sum())
        row[f"need_d{d + 1}"] = float(c["need_months"][m].sum() / c["months"][m].sum())
    return row


def curve_bins(net: Network, out: dict, params) -> dict[str, np.ndarray]:
    """Sums of the counts in 100 percentile bins, to be pooled over networks."""
    c = person_counts(net, out, params)
    b = np.minimum(net.percentile.astype(int), 99)
    keys = ("ones", "months", "need_months", "spells", "loans", "asking_months", "self_pays", "lent_years",
            "years", "exposure", "problems")
    return {k: np.bincount(b, weights=c[k], minlength=100) for k in keys}
