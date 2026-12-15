"""Figures of the paper (PDF and PNG)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import analysis as A  # noqa: E402
from . import mixing  # noqa: E402
from .config import logistic_curve, scf_calibration, shed_calibration, shed_curve  # noqa: E402
from .experiments import FACTOR_ORDER, FACTORS, PAIRS, baseline, theta_low_ec  # noqa: E402
from .interventions import ALL_STRATEGIES  # noqa: E402

MONTHS = 12  # shares of months in need are shown as months per year
GREY = "#555555"
BLUE, ORANGE, GREEN, PURPLE = "#0072B2", "#D55E00", "#009E73", "#7B3294"
MIX_COLORS = {"random": "#999999", "national": "black", "low_ec": ORANGE}
MIX_LABELS = {"random": r"Random mixing ($\theta=0$)", "national": r"National pattern ($\theta=1$)",
              "low_ec": "Low-EC county scenario"}
STRATEGY_LABELS = {
    "random_ties": "Random ties", "extreme_ties": "Ties between deciles 1 and 10",
    "poor_ties": "Ties within decile 1", "rich_ties": "Ties within decile 10",
    "extreme_rewire": "Rewiring deciles 1 and 10 (no new ties)",
}
STRATEGY_COLORS = dict(zip(ALL_STRATEGIES, ["#999999", "black", GREEN, BLUE, ORANGE]))
STRATEGY_MARKERS = dict(zip(ALL_STRATEGIES, ["o", "s", "^", "v", "D"]))
FACTOR_LABELS = {
    "theta": r"segregation $\theta$", "need_target": "SHED share in need", "shock_gradient": "expense frequency gradient",
    "capacity_level": "\\$400 level", "capacity_gradient": "\\$400 gradient", "give_target": "SCF lending share",
    "attachment_m": "mean number of friends", "degree_ratio": "friends, decile 10 vs. 1",
    "lend_cooldown": "lender pause",
}
OUTPUT_LABELS = {"need_p10": "Months per year in need, 10th pct.", "gain_poor": "Added by segregation, 10th pct.",
                 "cost_rich": "Cost of mixing, 90th pct.", "total_added": "Added by segregation, all",
                 "friend_share": "Share paid by friends"}
PAIRS_DISPLAY = (tuple(sorted((p for p in PAIRS if p[1] == "theta"), key=lambda p: FACTOR_ORDER.index(p[0])))
                 + tuple(p for p in PAIRS if p[1] != "theta"))

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def _save(fig, name: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf")
    fig.savefig(out_dir / f"{name}.png", dpi=200)
    plt.close(fig)


def _band(ax, x, mean, ci, color, label=None, ls="-", marker=None, k=1.0, lw=1.4):
    x, mean = np.asarray(x, float), np.asarray(mean, float) * k
    ax.plot(x, mean, ls=ls, marker=marker, ms=3, color=color, label=label, lw=lw)
    if ci is not None:
        ci = np.asarray(ci, float) * k
        ax.fill_between(x, mean - ci, mean + ci, color=color, alpha=0.18, lw=0)


def _pct(ax, axis="y", decimals=0):
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=decimals)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def _scenarios():
    return {"random": 0.0, "national": 1.0, "low_ec": theta_low_ec()}


def _factor_display(name: str, values):
    """The mean number of friends is shown as 2m."""
    return 2 * np.asarray(values) if name == "attachment_m" else values


def fig_data(out_dir: Path) -> None:
    shed = pd.DataFrame(shed_calibration()["samples"]["age_25_44"]["brackets"])
    scf = scf_calibration()
    q = np.linspace(0.5, 99.5, 200)
    thetas = np.linspace(-1, 8, 91)
    county = A.county_thetas()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    ax = axes[0, 0]
    ax.scatter(shed["percentile"], shed["capacity"], s=9, color=BLUE, label="could pay \\$400 with cash: $c(q)$")
    ax.plot(q, shed_curve("capacity", q), color=BLUE)
    ax.scatter(shed["percentile"], shed["need"], s=9, marker="s", color=ORANGE,
               label="did not pay all bills\nlast month (target)")
    ax.plot(q, shed_curve("need", q), color=ORANGE)
    ax.set_ylim(0, 1)
    _pct(ax)
    ax.set_xlabel("Household income percentile")
    ax.set_title("(a) SHED 2024, ages 25-44")
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    ax = axes[0, 1]
    dec = pd.DataFrame(scf["deciles"])
    ax.scatter(dec["percentile"], dec["share"], s=9, color=GREEN)
    ax.plot(q, logistic_curve(scf["gave_coef"], q), color=GREEN, label="share who gave $\\geq$ \\$400")
    ax.set_ylim(0, 0.3)
    _pct(ax)
    ax.set_xlabel("Family income percentile")
    ax.set_ylabel("Share of families")
    ax2 = ax.twinx()
    ax2.plot(scf["amount_grid"], scf["amount_geomean"], color=GREY, ls="--", label="typical amount given")
    ax2.set_ylabel("Typical amount given (\\$)")
    ax2.spines["top"].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=6.5, loc="upper left")
    ax.set_title("(b) SCF 2025, ages 25-44: giving to others")
    ax = axes[1, 0]
    for own, col in ((10, ORANGE), (50, GREY), (90, BLUE)):
        ax.plot(thetas, [mixing.mean_friend_percentile(t, own) for t in thetas], color=col,
                label=f"{own}th percentile")
    for t, lab, y in ((0, "random mixing", 97), (1, "national pattern", 87),
                      (theta_low_ec(), "low-EC county scenario", 97)):
        ax.axvline(t, color=GREY, lw=0.6, ls=":")
        ax.text(t + 0.1, y, lab, fontsize=6.5, color=GREY, va="top")
    ax.set_ylim(0, 100)
    ax.set_xlabel(r"Segregation strength $\theta$")
    ax.set_ylabel("Mean income percentile of friends")
    ax.legend(frameon=False, fontsize=6.5, loc="center right", bbox_to_anchor=(1.0, 0.66))
    ax.set_title("(c) Whom people know (Chetty et al.)")
    ax = axes[1, 1]
    ax.hist(county["theta"].clip(-2, 9), bins=np.arange(-2, 9.25, 0.25),
            weights=county["weight"] / county["weight"].sum(), color=GREY, alpha=0.8)
    ax.axvline(1, color="black", lw=0.8, ls=":")
    ax.set_xlabel(r"County $\theta$ implied by its EC")
    ax.set_ylabel("Share of low-income population")
    _pct(ax)
    ax.set_title("(d) US counties")
    fig.tight_layout(h_pad=1.5, w_pad=1.5)
    _save(fig, "fig_data", out_dir)


def fig_check(mode: str, out_dir: Path) -> None:
    curves = A.at_theta(A.load("e1_sweep", mode, "curve"), 1.0)
    need = A.curves(curves, ["theta"], "need_months", "months")
    shed = pd.DataFrame(shed_calibration()["samples"]["age_25_44"]["brackets"])
    scf = scf_calibration()
    q = np.linspace(0.5, 99.5, 200)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax = axes[0]
    _band(ax, need["percentile"], need["value"], need["ci"], "black", "model (national pattern)", k=MONTHS)
    ax.plot(q, MONTHS * shed_curve("need", q), color=ORANGE, label="SHED 2024: behind on bills $\\times$ 12")
    ax.scatter(shed["percentile"], MONTHS * shed["need"], s=8, marker="s", color=ORANGE)
    ax.set_xlabel("Income percentile")
    ax.set_ylabel("Months per year in need")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    ax.set_title("(a) Who is behind on bills")
    ax = axes[1]
    runs = A.load("e1_sweep", mode)
    cols = [f"lends_d{d}" for d in range(1, 11)]
    mid = np.arange(5, 100, 10)
    for theta, color, label, ls, marker, lw in ((1.0, "black", "model, national pattern", "-", "s", 1.4),
                                                (0.0, MIX_COLORS["random"], "model, random mixing", "--", None, 1.1)):
        r = A.at_theta(runs, theta)[cols]
        _band(ax, mid, r.mean(), 1.96 * r.std(ddof=1) / np.sqrt(len(r)), color, label, ls=ls, marker=marker, lw=lw)
    dec = pd.DataFrame(scf["deciles"])
    ax.errorbar(mid + 1.8, dec["share"], yerr=[dec["share"] - dec["lo"], dec["hi"] - dec["share"]], fmt="o", ms=3.5,
                color=GREEN, elinewidth=1.0, capsize=2, label="SCF 2025: gave $\\geq$ \\$400 (95% CI)", zorder=3)
    ax.set_xlabel("Income decile")
    ax.set_xticks(mid)
    ax.set_xticklabels(range(1, 11))
    ax.set_xlim(0, 100)
    ax.set_ylabel("Share lending in a year")
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    _pct(ax)
    ax.set_ylim(0, 0.40)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    ax.set_title("(b) Who lends")
    fig.tight_layout(w_pad=1.5)
    _save(fig, "fig_check", out_dir)


def fig_income(mode: str, out_dir: Path) -> None:
    cur = A.load("e1_sweep", mode, "curve")
    cur = cur.assign(paid=cur["loans"] + cur["self_pays"])
    scen = _scenarios()
    panels = (("need_months", "months", "Months per year in need", "(a) Time in need"),
              ("loans", "asking_months", "Monthly probability of a loan", "(b) Access to friends' money"),
              ("loans", "paid", "Share of expenses covered by friends", "(c) Role of friends"))
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    need = {}
    for ax, (num, den, ylab, title) in zip(axes.flat, panels):
        for mix, theta in scen.items():
            c = A.curves(A.at_theta(cur, theta), ["theta"], num, den)
            _band(ax, c["percentile"], c["value"], c["ci"], MIX_COLORS[mix], MIX_LABELS[mix],
                  k=MONTHS if den == "months" else 1.0)
            if den == "months":
                need[mix] = c.set_index("percentile")["value"]
        if den == "months":
            qq = np.arange(1, 100)
            ax.plot(qq, MONTHS * A.no_lend_need(baseline(), qq), color=GREY, ls=":", lw=1.0, label="nobody lends")
        else:
            _pct(ax)
        ax.set_xlabel("Income percentile")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.set_ylim(0, None)
    axes[0, 0].legend(frameon=False, fontsize=7)
    ax = axes[1, 1]
    for mix in ("national", "low_ec"):
        d = need["random"] - need[mix]
        ax.plot(d.index, d * MONTHS, color=MIX_COLORS[mix],
                label="from the national pattern" if mix == "national" else "from the low-EC county scenario")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xlabel("Income percentile")
    ax.set_ylabel("Change in months per year in need")
    ax.set_title("(d) Effect of random mixing")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(h_pad=1.5, w_pad=1.5)
    _save(fig, "fig_income", out_dir)


def fig_sweep(mode: str, out_dir: Path) -> None:
    sw = A.load("e1_sweep", mode)
    s = A.summarise(sw[sw["family"] == "empirical"], ["theta"]).sort_values("theta")
    groups = (("p10", ORANGE, "percentile 10", "o"), ("p50", GREY, "percentile 50", "o"),
              ("p90", BLUE, "percentile 90", "o"), ("all", GREEN, "whole population", "s"))
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.6))
    ax = axes[0]
    for g, col, lab, mk in groups:
        _band(ax, s["theta"], s[f"need_{g}"], s[f"need_{g}_ci"], col, lab, marker=mk, k=MONTHS)
    ax.set_ylabel("Months per year in need")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=6, loc="center right", bbox_to_anchor=(1.0, 0.68))
    ax.set_title("(a) Time in need")
    ax = axes[1]
    for g, col, lab, mk in groups:
        _band(ax, s["theta"], s[f"friend_share_{g}"], s[f"friend_share_{g}_ci"], col, lab, marker=mk)
    _pct(ax)
    ax.set_ylabel("Expenses covered by friends (%)")
    ax.set_ylim(0, None)
    ax.set_title("(b) Role of friends")
    for ax in axes:
        ax.axvline(1.0, color=GREY, ls=":", lw=0.8)
        ax.set_xlabel(r"Segregation strength $\theta$")
    fig.tight_layout(w_pad=1.0)
    _save(fig, "fig_sweep", out_dir)


def fig_meanfield(mode: str, out_dir: Path) -> None:
    sw = A.load("e1_sweep", mode)
    s = A.summarise(sw[sw["family"] == "empirical"], ["theta"]).sort_values("theta")
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    _band(ax, s["theta"], s["need_all"], s["need_all_ci"], GREEN, "simulation", marker="s", k=MONTHS)
    ax.plot(s["theta"], MONTHS * s["mf_need_all"], color=GREEN, ls="--", lw=0.9, label="mean field")
    ax.set_ylabel("Months per year in need,\nwhole population")
    ax.legend(frameon=False, fontsize=6.5)
    ax.axvline(1.0, color=GREY, ls=":", lw=0.8)
    ax.set_xlabel(r"Segregation strength $\theta$")
    fig.tight_layout()
    _save(fig, "fig_meanfield", out_dir)


def fig_flows(mode: str, out_dir: Path) -> None:
    fl = A.load("e1_sweep", mode, "flow")
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.6))
    for ax, (mix, theta) in zip(axes, _scenarios().items()):
        m = A.flows(fl, theta)
        im = ax.imshow(m, origin="lower", cmap="Greys", vmin=0, vmax=0.4, extent=(0.5, 10.5, 0.5, 10.5))
        ax.set_xlabel("Lender's income decile")
        ax.set_title(MIX_LABELS[mix])
        ax.set_xticks(range(1, 11))
        ax.set_yticks(range(1, 11))
        ax.tick_params(labelsize=6)
    axes[0].set_ylabel("Borrower's income decile")
    fig.colorbar(im, ax=axes, shrink=0.8, label="Share of loans received")
    _save(fig, "fig_flows", out_dir)


def fig_families(mode: str, out_dir: Path) -> None:
    sw = A.load("e1_sweep", mode)
    sw = sw.assign(exposure_ratio=sw["exposure_p10"] / sw["exposure_p90"])
    s = A.summarise(sw[sw["theta"] >= 0], ["family", "theta"])
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.5), sharey=True)
    styles = {"empirical": ("o", "black", "Empirical pattern"), "uniform": ("^", "#CC79A7", "Uniform pattern")}
    for fam, (mk, col, lab) in styles.items():
        sub = s[s["family"] == fam].sort_values("theta")
        for ax, xcol in zip(axes, ("net_coleman", "net_ec", "exposure_ratio")):
            ax.errorbar(sub[xcol], MONTHS * sub["need_p10"], yerr=MONTHS * sub["need_p10_ci"], fmt=mk + "-", ms=3,
                        color=col, label=lab, lw=1)
    axes[0].set_xlabel("Coleman homophily index (deciles)")
    axes[1].set_xlabel("Economic connectedness (model)")
    axes[2].set_xlabel("Capacity ratio, 10th / 90th pct.")
    axes[1].invert_xaxis()
    axes[2].invert_xaxis()
    axes[0].set_ylabel("Months per year in need,\n10th percentile")
    axes[0].legend(frameon=False, fontsize=6.5)
    axes[0].set_title("(a) Overall homophily")
    axes[1].set_title("(b) Cross-median ties")
    axes[2].set_title("(c) Friends' \\$400 capacity")
    fig.tight_layout(w_pad=0.8)
    _save(fig, "fig_families", out_dir)


def fig_county(mode: str, out_dir: Path) -> None:
    sw = A.load("e1_sweep", mode)
    county = A.county_predictions(sw)
    counties, divisions = A.county_divisions(county), A.division_summary(county)
    s = A.summarise(sw[sw["family"] == "empirical"], ["theta"], ["need_p10"]).sort_values("theta")
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    n = len(divisions)
    for theta, ls, label in ((0.0, ":", "Random mixing"), (1.0, "--", "National pattern")):
        y = np.interp(theta, s["theta"], s["need_p10"]) * MONTHS
        ax.hlines(y, -0.6, n - 0.5, color=GREY, lw=0.8, ls=ls, zorder=1)
        ax.text(n - 0.45, y, label, va="center", fontsize=7, color=GREY)
    for i, (division, row) in enumerate(divisions.iterrows()):
        g = counties[counties["division"] == division].sort_values("weight", ascending=False)
        ax.scatter(i + rng.uniform(-0.3, 0.3, len(g)), g["pred_need_p10"] * MONTHS, s=2 + g["weight"] / 4000,
                   color="#7a7a7a", alpha=0.45, lw=0.3, edgecolor="white", zorder=2)
        y = row["need_median"] * MONTHS
        ax.plot([i - 0.38, i + 0.38], [y, y], color="black", lw=2, zorder=3, solid_capstyle="round")
        ax.text(i, 5.56, f"{y:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(range(n))
    ax.set_xticklabels([d.replace(" ", "\n") for d in divisions.index], fontsize=7.5)
    ax.set_xlim(-0.6, n + 0.65)
    ax.set_ylim(4.6, 5.64)
    ax.set_ylabel("Months per year in need,\n10th percentile (model)")
    fig.tight_layout()
    _save(fig, "fig_county", out_dir)


def fig_interventions(mode: str, out_dir: Path) -> None:
    eff = A.intervention_effects(A.load("e3_interventions", mode))
    panels = [("d_need_d1", "First income decile"), ("d_need_d10", "Tenth income decile"),
              ("d_need_all", "Everyone")]
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.0), sharex=True)
    for r, mix in enumerate(["national", "low_ec"]):
        for c, (col, lab) in enumerate(panels):
            ax = axes[r, c]
            for strat in STRATEGY_LABELS:
                sub = eff[(eff["mixing"] == mix) & (eff["strategy"] == strat)].sort_values("budget")
                if not sub.empty:
                    _band(ax, sub["budget"], sub[col], sub[f"{col}_ci"], STRATEGY_COLORS[strat],
                          STRATEGY_LABELS[strat], ls="--" if strat == "extreme_rewire" else "-", k=MONTHS,
                          marker=STRATEGY_MARKERS[strat], lw=0.9)
            ax.axhline(0, color="black", lw=0.5)
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
            if r == 0:
                ax.set_title(lab, fontsize=8)
            else:
                ax.set_xlabel("Budget (share of existing ties)")
        axes[r, 0].set_ylabel(f"{MIX_LABELS[mix]}\n(months per year)")
    fig.tight_layout(h_pad=1.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=7)
    _save(fig, "fig_interventions", out_dir)


ROBUSTNESS_GROUPS = (
    ("", {"Baseline": "Baseline"}),
    ("Network structure", {"Erdos-Renyi (no hubs)": "No hubs (Erdős–Rényi)",
                           "Holme-Kim (clustered)": "Clustering (Holme–Kim)",
                           "Mean degree 20": "20 friends on average", "N = 4000": "4,000 people"}),
    ("Number of friends", {"Richer people have more friends": "More friends at higher incomes"}),
    ("Lending behavior", {"Ask 3 friends": "Ask only 3 friends", "Lenders pause 1 month": "Lenders pause 1 month",
                          "Simultaneous requests": "Simultaneous requests"}),
)


def fig_robustness(mode: str, out_dir: Path) -> None:
    s = A.robustness_summary(A.load("e4_robustness", mode))
    rows, labels, headers = [], [], []  # one row per version, plus a header row per group
    for group, variants in ROBUSTNESS_GROUPS:
        if group:
            headers.append(len(rows))
            rows.append(None)
            labels.append(group)
        for variant, label in variants.items():
            rows.append(variant)
            labels.append(label)
    y = np.array([i for i, r in enumerate(rows) if r is not None])
    variants = [r for r in rows if r is not None]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.6), sharey=True)
    for ax in axes:
        for i in y[::2]:
            ax.axhspan(i - 0.5, i + 0.5, color="#f2f2f2", lw=0, zorder=0)
    panels = ((axes[0], "need_p10", ("random", "national", "low_ec")), (axes[1], "d_need_p10", ("national", "low_ec")))
    for ax, col, mixes in panels:
        for k, mix in enumerate(mixes):
            sub = s[s["mixing"] == mix].set_index("variant").loc[variants]
            offset = (k - (len(mixes) - 1) / 2) * 0.25
            ax.errorbar(sub[col] * MONTHS, y + offset, xerr=sub[f"{col}_ci"] * MONTHS, fmt="o", ms=3.5, capsize=0,
                        lw=1, color=MIX_COLORS[mix], label=MIX_LABELS[mix], zorder=3)
            ax.axvline(sub.loc["Baseline", col] * MONTHS, color=MIX_COLORS[mix], lw=0.7, ls=":", zorder=2)
        ax.set_xlabel("Months per year, 10th percentile")
    axes[0].set_title("(a) Time in need", loc="left")
    axes[1].set_title("(b) Time added by segregation", loc="left")
    axes[1].set_xlim(left=0)
    axes[0].set_yticks(range(len(rows)), labels)
    axes[0].tick_params(axis="y", length=0)
    for i in headers:
        axes[0].get_yticklabels()[i].set_fontweight("bold")
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=1.5)
    _save(fig, "fig_robustness", out_dir)


def fig_oat(mode: str, out_dir: Path, col: str = "need_p10") -> None:
    s = A.oat_summary(A.load("e5a_oat", mode))
    names = list(FACTOR_ORDER)
    ncol = 5
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.8, 1.9 * nrow), sharey=True)
    for ax, f in zip(axes.flat, names):
        sub = s[s["factor"] == f]
        for mix in sub["mixing"].unique():
            if col == "gain_poor" and mix == "random":
                continue
            m = sub[sub["mixing"] == mix].sort_values("value")
            _band(ax, _factor_display(f, m["value"]), m[col], m[f"{col}_ci"], MIX_COLORS.get(mix, "black"),
                  MIX_LABELS.get(mix, r"$\theta$ swept"), k=MONTHS)
        ax.axvline(_factor_display(f, FACTORS[f][3]), color=GREY, lw=0.5, ls=":")
        ax.set_title(FACTOR_LABELS[f], fontsize=7.5)
        ax.tick_params(labelsize=6.5)
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    handles, labels = axes.flat[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(h_pad=0.8, w_pad=0.4, rect=(0.03, 0, 1, 1))
    fig.supylabel(OUTPUT_LABELS[col] + (" (months per year)" if col == "gain_poor" else ""), fontsize=8, x=0.005)
    _save(fig, f"fig_oat_{col}", out_dir)


def fig_pairs(mode: str, out_dir: Path, col: str = "gain_poor") -> None:
    s = A.pairs_summary(A.load("e5b_pairs", mode))
    n = len(PAIRS_DISPLAY)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.6, 2.3 * nrow))
    vmax = np.nanmax(np.abs(s[col])) * MONTHS
    kw = dict(cmap="RdBu_r", vmin=-vmax, vmax=vmax) if col == "gain_poor" else dict(cmap="magma_r")
    for ax, (fx, fy) in zip(axes.flat, PAIRS_DISPLAY):
        sub = s[s["pair"] == f"{fx}|{fy}"].pivot(index="y", columns="x", values=col) * MONTHS
        x0, x1 = _factor_display(fx, [sub.columns.min(), sub.columns.max()])
        y0, y1 = _factor_display(fy, [sub.index.min(), sub.index.max()])
        im = ax.imshow(sub.to_numpy(), origin="lower", aspect="auto", extent=(x0, x1, y0, y1), **kw)
        ax.set_xlabel(FACTOR_LABELS[fx], fontsize=7)
        ax.set_ylabel(FACTOR_LABELS[fy], fontsize=7)
        ax.plot(_factor_display(fx, FACTORS[fx][3]), _factor_display(fy, FACTORS[fy][3]), marker="x", color="black",
                ms=5)
        ax.tick_params(labelsize=6)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.colorbar(im, ax=axes, shrink=0.7, label=OUTPUT_LABELS[col] + " (months per year)")
    _save(fig, f"fig_pairs_{col}", out_dir)


def fig_morris(mode: str, out_dir: Path) -> None:
    idx = A.morris_indices(A.load("e5c_morris", mode), list(FACTORS))
    outs = ("gain_poor", "total_added", "friend_share")
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8))
    for ax, out in zip(axes.flat, outs):
        sub = idx[idx["output"] == out].sort_values("mu_star", ascending=False).reset_index(drop=True)
        ax.scatter(sub["mu_star"], sub["sigma"], color="black", s=10)
        lim = max(sub["mu_star"].max(), sub["sigma"].max()) * 1.25
        top = sub.head(3).sort_values("sigma", ascending=False)
        for dy, (_, r) in zip((7, 0, -7), top.iterrows()):
            label = FACTOR_LABELS[r["factor"]].replace("frequency gradient", "frequency\ngradient")
            if out == "gain_poor" and r["factor"] == "theta":
                dy = 12
            if out == "total_added":
                dy = {"shock_gradient": 12, "capacity_gradient": -5, "theta": -16}.get(r["factor"], dy)
            ax.annotate(label, (r["mu_star"], r["sigma"]), fontsize=6.5,
                        xytext=(5, dy), textcoords="offset points", va="center")
        ax.plot([0, lim], [0, lim], color=GREY, lw=0.5, ls=":")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel(r"$\mu^*$")
        ax.set_ylabel(r"$\sigma$")
        ax.set_title(OUTPUT_LABELS[out], fontsize=8)
    fig.tight_layout()
    _save(fig, "fig_morris", out_dir)


def _sobol_bars(ax, sub, x, rotation, fontsize):
    for k, (col, lab, c) in enumerate((("S1", "first order", "#999999"), ("ST", "total", "black"))):
        err = np.vstack([sub[col] - sub[f"{col}_lo"], sub[f"{col}_hi"] - sub[col]]).clip(0)
        ax.bar(x + (k - 0.5) * 0.36, sub[col], width=0.34, yerr=err, color=c, label=lab, capsize=1.0,
               error_kw={"lw": 0.6})
    ax.set_xticks(x, [FACTOR_LABELS[f] for f in FACTOR_ORDER], rotation=rotation, ha="right", fontsize=fontsize)
    ax.axhline(0, color="black", lw=0.5)


def fig_sobol(mode: str, out_dir: Path) -> None:
    idx = A.sobol_indices(A.load("e5d_sobol", mode), list(FACTORS))
    factors = list(FACTOR_ORDER)
    x = np.arange(len(factors))
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8), sharey=True)
    for ax, out in zip(axes, ("gain_poor", "total_added", "friend_share")):
        _sobol_bars(ax, idx[idx["output"] == out].set_index("factor").loc[factors], x, 55, 6)
        ax.set_title(OUTPUT_LABELS[out], fontsize=7)
    axes[0].set_ylabel("Sobol index")
    axes[0].legend(frameon=False, fontsize=6.5)
    _save(fig, "fig_sobol", out_dir)

    # main text: (a) indices for the time added at the 10th percentile, (b) the random combinations
    fig = plt.figure(figsize=(7.4, 3.2), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, wspace=0.03)
    left, right = fig.subfigures(1, 2, width_ratios=[52, 48], wspace=0.02)
    ax, bx = left.subplots(), right.subplots()
    _sobol_bars(ax, idx[idx["output"] == "gain_poor"].set_index("factor").loc[factors], x, 45, 7)
    ax.set_ylabel("Sobol index")
    ax.legend(frameon=False, fontsize=7)
    c = A.conclusion_frame(A.load("e5e_conclusions", mode), MONTHS)
    sc = bx.scatter(c["theta"], c["gain"], c=c["gradient"], cmap="viridis", s=6, alpha=0.8, lw=0)
    bx.axhline(0, color="black", lw=0.5)
    bx.axvline(1.0, color=GREY, lw=0.7, ls="--")
    bx.set_xticks(range(1, 7))
    bx.set_xlabel("Segregation $\\theta$ (1 = national)")
    bx.set_ylabel("Months per year added by\nsegregation, 10th percentile", fontsize=8)
    cb = right.colorbar(sc, ax=bx, pad=0.02)
    cb.set_label("\\$400 gradient (1 = SHED)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    left.suptitle("(a) Sobol indices", fontsize=9)
    right.suptitle(f"(b) {len(c):,} random combinations", fontsize=9)
    _save(fig, "fig_sobol_gain", out_dir)


def fig_conclusion_tests(mode: str, out_dir: Path) -> None:
    c = A.conclusion_frame(A.load("e5e_conclusions", mode), MONTHS)
    panels = (
        (c["gain"] - c["cost"], "(a) Gain at the 10th pct.\nminus loss at the 90th pct."),
        (c["total"], "(b) Time added by segregation,\nwhole population"),
        (c["ties_d1"], "(c) Extra reduction, first decile:\nties 1–10 minus random ties"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), layout="constrained")
    for ax, (y, title) in zip(axes, panels):
        sc = ax.scatter(c["expense_frequency_gradient"], y, c=c["gradient"], cmap="viridis", s=5, alpha=0.8, lw=0,
                        vmin=0, vmax=2)
        ax.axhline(0, color="black", lw=0.5)
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel("Expense frequency gradient", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("Months per year", fontsize=8)
    cb = fig.colorbar(sc, ax=axes, pad=0.01)
    cb.set_label("\\$400 gradient (1 = SHED)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    _save(fig, "fig_conclusion_tests", out_dir)


def fig_simulation_checks(mode: str, out_dir: Path) -> None:
    conv = A.load("e5f_convergence", mode)
    run = A.load("e5h_runlength", mode)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    ax = axes[0]
    sizes = np.array([5, 10, 20, 30, 50, 75, 100, 150, 200])
    rng = np.random.default_rng(1)
    for mix, sub in conv.groupby("mixing"):
        g = sub["need_p10"].to_numpy() * MONTHS
        half = [np.mean([A.Z95 * np.std(rng.choice(g, n, replace=False), ddof=1) / np.sqrt(n) for _ in range(50)])
                for n in sizes if n <= g.size]
        ax.plot(sizes[: len(half)], half, marker="o", ms=3, color=MIX_COLORS[mix], label=MIX_LABELS[mix])
    ax.axvline(50, color=GREY, lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("Number of networks")
    ax.set_ylabel("95% CI half-width of months per year\nin need at the 10th percentile", fontsize=7.5)
    ax.legend(frameon=False, fontsize=6.5)
    ax.set_title("(a) Number of networks")
    ax = axes[1]
    s = A.summarise(run, ["mixing", "warmup", "measured"], ["need_p10"])
    run_colors = (BLUE, GREEN, PURPLE)
    for k, ((w, m), sub) in enumerate(s.groupby(["warmup", "measured"])):
        sub = sub.set_index("mixing").loc[["random", "national", "low_ec"]]
        ax.errorbar(np.arange(3) + (k - 1) * 0.2, sub["need_p10"] * MONTHS, yerr=sub["need_p10_ci"] * MONTHS, fmt="o",
                    ms=3, capsize=2, color=run_colors[k], label=f"{w} + {m} months")
    ax.set_xticks(np.arange(3), [MIX_LABELS[m].split(" (")[0].replace(" scenario", "\nscenario")
                                 for m in ("random", "national", "low_ec")], fontsize=7)
    ax.set_ylabel("Months per year in need,\n10th percentile", fontsize=7.5)
    ax.legend(frameon=False, fontsize=6.5, title="warm-up + measured", title_fontsize=6.5)
    ax.set_title("(b) Run length")
    fig.tight_layout(w_pad=1.5)
    _save(fig, "fig_simulation_checks", out_dir)


def fig_calibration_convergence(mode: str, out_dir: Path) -> None:
    residuals, stop = A.calibration_residuals(mode)
    iterations = np.arange(residuals.shape[1])
    tolerance = A.CAL_TOLERANCE_PP
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax in axes:
        ax.axhspan(-tolerance, tolerance, color="black", alpha=0.06, lw=0)
        ax.axhline(0, color=GREY, lw=0.7, ls="--")
        ax.set_xlabel(r"Calibration iteration, $k$")
        ax.set_ylabel("Deviation from target\n(percentage points)", fontsize=8)
    for y, color, marker, label in zip(residuals, [BLUE, ORANGE], ["o", "s"],
                                      [r"In need ($N-N^*$)", r"Lending ($L-L^*$)"]):
        axes[0].plot(iterations, y, color=color, marker=marker, ms=3, lw=1.4, label=label)
        axes[1].plot(iterations[stop:], y[stop:], color=color, marker=marker, ms=3, lw=1.4)
    axes[0].axvline(stop, color=GREY, lw=0.7, ls=":")
    axes[0].set_xticks(iterations)
    axes[0].set_ylim(-0.23, 0.68)
    axes[0].set_title("(a) Calibration residuals")
    axes[0].legend(frameon=False, fontsize=7)
    axes[1].set_xticks(iterations[stop:])
    near = residuals[:, stop:]
    padding = max(float(np.ptp(near)) * 0.15, 0.005)
    axes[1].set_ylim(float(near.min()) - padding, float(near.max()) + padding)
    axes[1].set_title("(b) Calibration residuals near convergence", fontsize=8)
    fig.tight_layout(w_pad=1.5)
    _save(fig, "fig_calibration_convergence", out_dir)


def fig_bootstrap(mode: str, out_dir: Path) -> None:
    b = A.bootstrap_summary(A.load("e6_bootstrap", mode))
    panels = (("need_p10_today", "Months per year in need,\n10th percentile, national pattern"),
              ("gain_today", "Months per year added by segregation,\n10th percentile, national pattern"),
              ("gain_low_ec", "Months per year added by segregation,\n10th percentile, low-EC county scenario"))
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6))
    for ax, (col, lab) in zip(axes, panels):
        ax.hist(b[col] * MONTHS, bins=25, color=GREY, alpha=0.85)
        lo, hi = np.percentile(b[col] * MONTHS, [2.5, 97.5])
        ax.axvline(lo, color="black", lw=0.7, ls=":")
        ax.axvline(hi, color="black", lw=0.7, ls=":")
        ax.set_xlabel(lab, fontsize=7.5)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    axes[0].set_ylabel("Survey resamples")
    fig.tight_layout(w_pad=1.2)
    _save(fig, "fig_bootstrap", out_dir)


def make_all(mode: str, out_dir: Path) -> None:
    fig_data(out_dir)
    fig_check(mode, out_dir)
    fig_income(mode, out_dir)
    fig_sweep(mode, out_dir)
    fig_meanfield(mode, out_dir)
    fig_flows(mode, out_dir)
    fig_families(mode, out_dir)
    fig_county(mode, out_dir)
    fig_interventions(mode, out_dir)
    fig_robustness(mode, out_dir)
    fig_oat(mode, out_dir, "need_p10")
    fig_oat(mode, out_dir, "gain_poor")
    fig_pairs(mode, out_dir, "gain_poor")
    fig_morris(mode, out_dir)
    fig_sobol(mode, out_dir)
    fig_conclusion_tests(mode, out_dir)
    fig_simulation_checks(mode, out_dir)
    fig_calibration_convergence(mode, out_dir)
    fig_bootstrap(mode, out_dir)
