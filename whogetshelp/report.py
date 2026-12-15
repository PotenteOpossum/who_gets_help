"""Numbers quoted in the paper, written as LaTeX macros.

Shares are printed as percentages, differences of shares as percentage points,
and shares of months in need as months (or days) per year.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as A
from . import mixing
from .calibration import CAL_SEEDS, MAIN_CAL_SEEDS, calibration_info
from .config import COUNTY_DATA, logistic_curve, scf_calibration, shed_calibration, shed_curve
from .experiments import (BUDGETS, CHETTY_DEGREE_RATIO, CONCL_BUDGET, CONCL_THETA_RANGE, EMPIRICAL_THETAS,
                          FACTOR_ORDER, FACTORS, baseline, robustness_variants, sweep_thetas, theta_low_ec)

Q = {10: "Pten", 50: "Pfifty", 90: "Pninety"}
BUDGET_COMPARE = 0.04  # largest budget at which rewiring is feasible under the national pattern
STABLE_BOUND = 0.001   # residual (percentage points) below which the calibration is called stable


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}\\%"


def num(x: float, d: int = 2) -> str:
    s = f"{x:.{d}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return s.replace("-", "\\ensuremath{-}")


def pts(x: float, d: int = 1) -> str:
    return num(100 * x, d)


def months(x: float, d: int = 1) -> str:
    return num(12 * x, d)


def days(x: float, d: int = 0) -> str:
    return num(365 * x, d)


def big(n: float) -> str:
    return f"{int(round(n)):,}".replace(",", "{,}")


def _row(s: pd.DataFrame, **match) -> pd.Series:
    mask = np.ones(len(s), bool)
    for k, v in match.items():
        mask &= np.isclose(s[k].astype(float), v) if isinstance(v, float) else (s[k] == v)
    rows = s[mask]
    if len(rows) != 1:
        raise KeyError(f"{match} matched {len(rows)} rows")
    return rows.iloc[0]


def factor_label(name: str) -> str:
    return {"theta": "segregation $\\theta$", "need_target": "the SHED share in need",
            "shock_gradient": "the expense frequency gradient", "capacity_level": "the \\$400 level",
            "capacity_gradient": "the \\$400 gradient", "give_target": "the SCF lending share",
            "attachment_m": "the mean number of friends",
            "degree_ratio": "the ratio of mean degree in the tenth decile to that in the first",
            "lend_cooldown": "the lender pause"}[name]


def factor_short(name: str) -> str:
    return {"theta": "Segregation $\\theta$", "need_target": "SHED share in need (target)",
            "shock_gradient": "Expense frequency gradient",
            "capacity_level": "\\$400 level (multiplier of SHED curve)",
            "capacity_gradient": "\\$400 gradient", "give_target": "SCF lending share (target)",
            "attachment_m": "Mean number of friends", "degree_ratio": "Mean number of friends (decile 10 / decile 1)",
            "lend_cooldown": "Lender pause (months)"}[name]


def data_macros() -> dict[str, str]:
    m = {}
    shed = shed_calibration()["samples"]
    young, adults = shed["age_25_44"], shed["all_adults"]
    m.update({
        "ShedN": big(young["n_respondents"]), "ShedNAll": big(adults["n_respondents"]),
        "ShareCoverCash": pct(adults["share"]["capacity"], 0), "ShareCoverCashYoung": pct(young["share"]["capacity"], 0),
        "ShareBehindYoung": pct(young["share"]["need"], 1),
        "ShedFitErrCap": pts(young["fit_max_abs_error_brackets"]["capacity"]),
        "ShedFitErrNeed": pts(young["fit_max_abs_error_brackets"]["need"]),
    })
    for q, t in Q.items():
        m[f"ShedMonths{t}"] = months(float(shed_curve("need", q)))
        m[f"Cap{t}"] = pct(float(shed_curve("capacity", q)), 0)
        m[f"Need{t}"] = pct(float(shed_curve("need", q)), 0)

    scf = scf_calibration()
    amount = dict(zip(scf["amount_grid"], scf["amount_geomean"]))
    m.update({"ScfN": big(scf["n_families"]), "ScfGive": pct(scf["share_gave"]), "ScfGivers": big(scf["n_givers"]),
              "ScfFitErr": pts(scf["fit_max_abs_error_deciles"]),
              "ScfAmountPten": big(amount[10]), "ScfAmountPninety": big(amount[90]),
              "ScfGiveTopHi": pct(scf["deciles"][-1]["hi"], 0)})
    for q, t in Q.items():
        m[f"ScfGive{t}"] = pct(float(logistic_curve(scf["gave_coef"], q)), 0)

    county = pd.read_csv(COUNTY_DATA).dropna(subset=["ec_county"])
    m.update({
        "NCounties": big(len(county)), "ECcountyMedian": num(county["ec_county"].median()),
        "ECcountyPfive": num(county["ec_county"].quantile(0.05)), "NationalECraw": num(mixing.national_ec()),
        "ECmodelNational": num(mixing.ec_of_theta(1.0)), "ThetaLowEC": num(theta_low_ec()),
        "DegreeRatioChetty": num(CHETTY_DEGREE_RATIO),
        "ThetaMin": num(min(EMPIRICAL_THETAS), 0), "ThetaMax": num(max(EMPIRICAL_THETAS), 0),
        "NEmpiricalThetas": str(len(sweep_thetas())),
        "FriendPctPtenNational": num(mixing.mean_friend_percentile(1.0, 10), 0),
        "FriendPctPninetyNational": num(mixing.mean_friend_percentile(1.0, 90), 0),
    })
    return m


def parameter_macros() -> dict[str, str]:
    p0 = baseline()
    cal = calibration_info(p0, MAIN_CAL_SEEDS)
    return {
        "ParN": big(p0.n_nodes), "ParM": str(p0.attachment_m), "ParWarmup": str(p0.warmup),
        "ParT": str(p0.iterations), "ParYears": str(p0.iterations // 12), "Willingness": pct(p0.willingness),
        "CalNets": str(len(MAIN_CAL_SEEDS)), "SACalNets": str(len(CAL_SEEDS)),
        "CalGive": pct(cal["simulated_give"]), "CalNeed": pct(cal["simulated_need"]), "CalErr": pts(cal["error"], 2),
        "ShockRate": pct(cal["shock_mean"], 1),
        "MonthsPtenNoLend": months(A.no_lend_need(p0)[0]),
    }


def calibration_diagnostic_macros(mode: str) -> dict[str, str]:
    residuals, stop = A.calibration_residuals(mode)
    stable = next(k for k in range(residuals.shape[1]) if np.all(np.abs(residuals[:, k:]) < STABLE_BOUND))
    return {"CalDiagEvaluations": str(residuals.shape[1]), "CalDiagStop": str(stop),
            "CalDiagStable": str(stable), "CalDiagResidualBound": f"{STABLE_BOUND:.3f}"}


def sweep_macros(mode: str) -> dict[str, str]:
    m = {}
    tl = theta_low_ec()
    nolend10 = A.no_lend_need(baseline())[0]
    sweep = A.load("e1_sweep", mode)
    emp = sweep[sweep["family"] == "empirical"]
    s = A.summarise(sweep, ["family", "theta"])
    random = _row(s, family="empirical", theta=0.0)
    help_random = nolend10 - random["need_p10"]
    m["NNetworksSweep"] = str(int(s["networks"].min()))
    m["NetMeanDegree"] = num(sweep["net_mean_degree"].mean())
    m["NetMaxDegree"] = str(int(round(sweep["net_max_degree"].mean())))
    m["NDisconnectedSweep"] = str(int((sweep["net_components"] > 1).sum()))

    for tag, theta in (("Random", 0.0), ("National", 1.0), ("LowEC", tl)):
        r = _row(s, family="empirical", theta=theta)
        m[f"MonthsPten{tag}"] = months(r["need_p10"])
        m[f"HelpPten{tag}"] = months(nolend10 - r["need_p10"], 2)
        m[f"FriendSharePten{tag}"] = pct(r["friend_share_p10"], 0)
        m[f"LoanChancePten{tag}"] = pct(r["loan_chance_p10"])
        m[f"LoanChancePninety{tag}"] = pct(r["loan_chance_p90"])
        m[f"EC{tag}"] = num(r["net_ec"])
        m[f"Transitivity{tag}"] = num(r["net_transitivity"], 3)
        m[f"ExposureRatio{tag}"] = num(r["exposure_p10"] / r["exposure_p90"])
        if tag == "Random":
            continue
        m[f"MFMonthsPten{tag}"] = months(r["mf_need_p10"])
        d = A.paired(emp[np.isin(emp["theta"].round(6), [0.0, round(theta, 6)])], ["theta"], {"theta": 0.0},
                     ["need_p10", "need_p90", "need_all"])
        d = d[np.isclose(d["theta"], theta)]
        gain, _ = A.mean_ci(d["d_need_p10"])
        cost, _ = A.mean_ci(-d["d_need_p90"])
        total, _ = A.mean_ci(d["d_need_all"])
        m[f"GainPoorMonths{tag}"] = months(gain, 2)
        m[f"CostRichDays{tag}"] = days(cost, 1)
        m[f"TotalAddedDays{tag}"] = days(total, 1)
        m[f"HelpLost{tag}"] = pct(gain / help_random, 0)

    national = _row(s, family="empirical", theta=1.0)
    m["MonthsPfiftyNational"] = months(national["need_p50"])
    m["MonthsPninetyNational"] = months(national["need_p90"])
    m["DurationPtenNational"] = num(national["duration_p10"], 1)
    m["DurationPninetyNational"] = num(national["duration_p90"], 1)
    m["FriendShareAllNational"] = pct(national["friend_share_all"])
    gap = emp.groupby("theta")[["need_p10", "mf_need_p10"]].mean().diff(axis=1).abs().max().max()
    m["MFErrMaxMonths"] = months(float(gap), 2)

    fl = A.load("e1_sweep", mode, "flow")
    for tag, theta in (("Random", 0.0), ("National", 1.0), ("LowEC", tl)):
        m[f"BottomFromTopHalf{tag}"] = pct(A.flows(fl, theta)[0, 5:].sum(), 0)

    # need at the 10th percentile under the uniform pattern, at the segregation of the low-EC county
    sx = A.summarise(sweep.assign(exposure_ratio=sweep["exposure_p10"] / sweep["exposure_p90"]), ["family", "theta"],
                     ["exposure_ratio", "net_coleman", "net_ec", "need_p10"])
    low = _row(sx, family="empirical", theta=tl)
    uniform = sx[sx["family"] == "uniform"]
    for key, xcol in (("Coleman", "net_coleman"), ("EC", "net_ec"), ("Exposure", "exposure_ratio")):
        u = uniform.sort_values(xcol)
        m[f"MonthsPtenUniformAtLowEC{key}"] = months(np.interp(low[xcol], u[xcol], u["need_p10"]))
    m["ColemanLowEC"] = num(_row(s, family="empirical", theta=tl)["net_coleman"])

    # model against the surveys
    scf = pd.DataFrame(scf_calibration()["deciles"])
    cols = [f"lends_d{d}" for d in range(1, 11)]
    lend_national = A.at_theta(sweep, 1.0)[cols].mean().to_numpy()
    lend_random = A.at_theta(sweep, 0.0)[cols].mean().to_numpy()
    inside = int(((lend_national >= scf["lo"].to_numpy()) & (lend_national <= scf["hi"].to_numpy())).sum())
    m["LendInsideNational"] = "all ten" if inside == 10 else f"{inside} of the ten"
    m["LendTopRandom"] = pct(lend_random[-1], 0)
    need = A.curves(A.at_theta(A.load("e1_sweep", mode, "curve"), 1.0), ["theta"], "need_months", "months")
    need = need[(need["percentile"] >= 5) & (need["percentile"] <= 95)]
    m["ModelShedMaxGap"] = months(float(np.max(np.abs(need["value"] - shed_curve("need", need["percentile"])))))
    lpl = A.loans_per_lender(mode)
    m["LoansPerLenderMin"], m["LoansPerLenderMax"] = num(lpl.min(), 1), num(lpl.max(), 1)

    # counties
    county = A.county_predictions(sweep)
    w = county["weight"].to_numpy()
    m["CountyAddedShare"] = pct(w[county["pred_gain_poor"].to_numpy() > 0].sum() / w.sum(), 0)
    m["CountyClippedShare"] = pct(county["clipped"].mean())
    populated = county[county["weight"] > 0]
    above = populated[populated["pred_gain_poor"] > 0]
    m["CountyAboveRandomShare"] = pct(len(above) / len(populated), 0)
    m["CountyAboveRandomMedianMonths"] = months(
        A.weighted_quantile(above["pred_gain_poor"].to_numpy(), above["weight"].to_numpy(), 0.5), 2)
    divisions = A.division_summary(county)
    m["CountyDivisionGapMonths"] = months(divisions["need_median"].iloc[-1] - divisions["need_median"].iloc[0], 2)
    m["CountyDivisionShare"] = pct(A.division_share(county), 0)
    return m


def mechanism_macros(mode: str) -> dict[str, str]:
    m = {}
    mech = A.summarise(A.load("e2_mechanisms", mode), ["capacity_profile", "shock_profile", "mixing"])
    m["NNetworksMech"] = str(int(mech["networks"].min()))
    for cp, ct in (("shed", "CapShed"), ("equal", "CapEq")):
        for sp, st in (("shed", "ShockShed"), ("equal", "ShockEq")):
            r0 = _row(mech, capacity_profile=cp, shock_profile=sp, mixing="random")
            for mix, xt in (("national", "National"), ("low_ec", "LowEC")):
                r = _row(mech, capacity_profile=cp, shock_profile=sp, mixing=mix)
                m[f"Mech{ct}{st}{xt}GainMonths"] = months(r["need_p10"] - r0["need_p10"], 2)
            m[f"Mech{ct}{st}NationalPtenMonths"] = months(
                _row(mech, capacity_profile=cp, shock_profile=sp, mixing="national")["need_p10"])
    return m


def intervention_macros(mode: str) -> dict[str, str]:
    m = {}
    p0 = baseline()
    runs = A.load("e3_interventions", mode)
    eff = A.intervention_effects(runs)
    m["NNetworksInterv"] = str(int(eff["networks"].min()))
    m["BudgetMax"], m["BudgetMin"] = pct(max(BUDGETS), 0), pct(min(BUDGETS), 0)
    m["BudgetCompare"] = pct(BUDGET_COMPARE, 0)

    # new friends per person at the largest budget (decile 1 has a tenth of the population)
    added = runs[(runs["strategy"] == "extreme_ties") & (runs["budget"] == max(BUDGETS))]["net_intervention_edges"].mean()
    m["IntFriendsExtreme"] = str(int(round(added / (p0.n_nodes / 10.0))))
    m["IntFriendsPoor"] = str(int(round(2 * added / (p0.n_nodes / 10.0))))
    m["IntFriendsRandom"] = str(int(round(2 * added / p0.n_nodes)))

    # time in need without lending, averaged over decile 1
    q = (np.arange(100_000) + 0.5) / 1000.0
    q = q[q < 10.0]
    s, c = p0.shock_of(q), p0.capacity_of(q)
    nolend_d1 = float(np.mean(s * (1 - c) / (c + s * (1 - c))))
    national = runs[runs["mixing"] == "national"]
    help_d1 = nolend_d1 - national[national["strategy"] == "none"]["need_d1"].mean()

    def effect(strategy: str, budget: float = max(BUDGETS)) -> pd.Series:
        return _row(eff, mixing="national", strategy=strategy, budget=budget)

    for strategy, tag in (("random_ties", "Random"), ("extreme_ties", "Extreme"), ("poor_ties", "Poor")):
        m[f"Int{tag}NationalDecOneHelpGain"] = pct(-effect(strategy)["d_need_d1"] / help_d1, 0)
    for strategy, tag in (("extreme_ties", "Extreme"), ("extreme_rewire", "Rewire")):
        m[f"Int{tag}NationalDecOneMonthsCompare"] = months(-effect(strategy, BUDGET_COMPARE)["d_need_d1"], 2)
    m["IntExtremeNationalDecOneMonths"] = months(-effect("extreme_ties")["d_need_d1"], 2)
    m["IntExtremeNationalDecTenDays"] = days(-effect("extreme_ties")["d_need_d10"], 1)
    m["IntRichNationalDecTenDays"] = days(-effect("rich_ties")["d_need_d10"], 1)
    m["IntRewireNationalDecTenDaysAdded"] = days(effect("extreme_rewire")["d_need_d10"], 1)
    rewired = national[(national["strategy"] == "extreme_rewire") & (national["budget"] == max(BUDGETS))]
    m["RewireLimitNational"] = pct((rewired["net_intervention_edges"] / rewired["net_n_edges"]).mean(), 0)
    return m


def robustness_macros(mode: str) -> dict[str, str]:
    m = {}
    raw = A.load("e4_robustness", mode)
    rob = A.robustness_summary(raw)
    variants = robustness_variants()
    both = (("national", "National"), ("low_ec", "LowEC"))
    m["NNetworksRobust"] = str(int(rob["networks"].min()))
    m["NVariants"] = str(len(variants) - 1)
    for variant, tag, mixes in (("Baseline", "Baseline", both), ("Erdos-Renyi (no hubs)", "ER", both),
                                ("Holme-Kim (clustered)", "HolmeKim", both), ("Ask 3 friends", "AskThree", both[:1])):
        for mix, mt in mixes:
            m[f"Rob{tag}Gain{mt}Months"] = months(_row(rob, variant=variant, mixing=mix)["d_need_p10"], 2)
    for variant, tag in (("Ask 3 friends", "AskThree"), ("Mean degree 20", "Dense")):
        m[f"Rob{tag}Willingness"] = pct(raw[raw["variant"] == variant]["willingness"].iloc[0])
    for mix, mt in both:
        gain = rob[rob["mixing"] == mix]["d_need_p10"]
        m[f"RobustGainMin{mt}Months"] = months(gain.min(), 2)
        m[f"RobustGainMax{mt}Months"] = months(gain.max(), 2)
    low = rob[rob["mixing"] == "low_ec"]
    up = [(r["d_need_p10"] - r["d_need_p10_ci"]) > 0 for _, r in low.iterrows()]
    m["RobustAlwaysUp"] = "all" if all(up) else f"{sum(up)} of {len(up)}"
    m["RobBaseMeanDegree"] = str(2 * baseline().attachment_m)
    m["RobDenseMeanDegree"] = str(2 * variants["Mean degree 20"]["attachment_m"])
    m["RobLargeN"] = big(variants["N = 4000"]["n_nodes"])
    m["TransitivityHolmeKim"] = num(raw[raw["variant"] == "Holme-Kim (clustered)"]["net_transitivity"].mean(), 2)
    m["CorrDegreeRatio"] = num(raw[raw["variant"] == "Richer people have more friends"]
                               ["net_degree_ratio_top_bottom"].mean())
    return m


def sensitivity_macros(mode: str) -> dict[str, str]:
    m = {"NFactors": str(len(FACTORS))}

    oat_meta, pairs_meta = A.meta("e5a_oat", mode), A.meta("e5b_pairs", mode)
    m["OATLevels"], m["OATNets"] = str(oat_meta["levels"]), str(oat_meta["n_networks"])
    m["PairLevels"], m["PairNets"] = str(pairs_meta["levels"]), str(pairs_meta["n_networks"])
    oat = A.oat_summary(A.load("e5a_oat", mode))
    o = oat[(oat["factor"] != "theta") & (oat["mixing"] == "low_ec")]
    o = o[~((o["factor"] == "capacity_gradient") & np.isclose(o["value"], 0.0))]
    m["OATGainUp"] = pct(float((o["gain_poor"] > 0).mean()), 0)
    m["OATSettings"] = str(len(o))
    m["OATGainMinMonths"], m["OATGainMaxMonths"] = months(o["gain_poor"].min(), 2), months(o["gain_poor"].max(), 2)

    mor_raw = A.load("e5c_morris", mode)
    mor = A.morris_indices(mor_raw, list(FACTORS))
    mor_meta = A.meta("e5c_morris", mode)
    m["MorrisR"], m["MorrisLevels"] = str(mor_meta["r"]), str(mor_meta["levels"])
    m["MorrisNets"], m["MorrisPoints"] = str(mor_meta["n_networks"]), big(mor_raw["point"].nunique())
    top = mor[mor["output"] == "gain_poor"].sort_values("mu_star", ascending=False).head(3)
    for word, factor in zip(("One", "Two", "Three"), top["factor"]):
        m[f"MorrisGainTop{word}"] = factor_label(factor)

    sob_raw = A.load("e5d_sobol", mode)
    sob = A.sobol_indices(sob_raw, list(FACTORS))
    sob_meta = A.meta("e5d_sobol", mode)
    m["SobolN"], m["SobolNets"] = str(sob_meta["n"]), str(sob_meta["n_networks"])
    m["SobolPoints"], m["SobolRuns"] = big(sob_raw["row"].nunique()), big(len(sob_raw))
    m["SAInfeasible"] = pct(1 - pd.concat([mor_raw["cal_feasible"], sob_raw["cal_feasible"]]).astype(float).mean(), 1)
    gain = sob[sob["output"] == "gain_poor"].sort_values("ST", ascending=False)
    m["SobolGainTopFactor"], m["SobolGainTopST"] = factor_label(gain.iloc[0]["factor"]), num(gain.iloc[0]["ST"])
    m["SobolGainSecondFactor"], m["SobolGainSecondST"] = factor_label(gain.iloc[1]["factor"]), num(gain.iloc[1]["ST"])
    m["SobolGainSumSone"] = num(gain["S1"].sum())

    # random combinations of the inputs: share of combinations in which each conclusion holds
    c = A.conclusion_frame(A.load("e5e_conclusions", mode))
    graded = c["gradient"] > A.GRADED_CUT
    tests = (c["gain"] > 0, c["gain"] > c["cost"], c["total"] > 0, c["ties_d1"] > 0)
    m["ConclN"], m["ConclGraded"] = big(len(c)), big(graded.sum())
    m["ConclNets"] = str(A.meta("e5e_conclusions", mode)["n_networks"])
    m["ConclPoorHurt"] = pct(tests[0][graded].mean(), 0)
    m["ConclPoorHurtAll"] = pct(tests[0].mean(), 0)
    m["ConclGainExceedsCost"] = pct(tests[1][graded].mean(), 0)
    m["ConclGainExceedsCostAll"] = pct(tests[1].mean(), 0)
    m["ConclTotalHigher"] = pct(tests[2][graded].mean(), 0)
    m["ConclTotalHigherAll"] = pct(tests[2].mean(), 0)
    m["ConclExtremeBeatsDecOne"] = pct(tests[3].mean(), 0)
    shock = c["expense_frequency_gradient"]
    # Use all combinations for each test. In Appendix C, condition only on that test failing.
    restricted = graded & (shock >= 0)
    m["ConclRestrictedN"] = big(restricted.sum())
    m["ConclHoldNonNeg"] = pct(pd.concat(tests, axis=1).all(axis=1)[restricted].mean(), 0)
    fail = [(shock[~ok] < -0.5).mean() for ok in tests if (~ok).any()]
    m["ConclFailNegMin"] = pct(min(fail), 0) if fail else "N/A"
    m["ConclFailNegMax"] = pct(max(fail), 0) if fail else "N/A"
    m["ConclGradedCut"] = num(A.GRADED_CUT)
    m["ConclThetaMin"], m["ConclThetaMax"] = (f"{v:g}" for v in CONCL_THETA_RANGE)
    m["ConclBudget"] = pct(CONCL_BUDGET, 0)

    noise = A.noise_share(A.load("e5g_noise", mode))
    noise_meta = A.meta("e5g_noise", mode)
    m["NoisePoints"], m["NoiseNets"] = str(noise_meta["n_points"]), str(noise_meta["n_networks"])
    for out, tag in (("need_p10", "Need"), ("gain_poor", "Gain"), ("cost_rich", "Cost"), ("total_added", "Total")):
        m[f"Noise{tag}"] = pct(noise[out], 0)

    conv = A.load("e5f_convergence", mode)
    m["ConvNets"] = str(int(conv.groupby("mixing")["network_seed"].nunique().min()))
    run = A.summarise(A.load("e5h_runlength", mode), ["mixing", "warmup", "measured"], ["need_p10"])
    m["RunLengthMaxDiffMonths"] = months(float(run.groupby("mixing")["need_p10"].agg(lambda x: x.max() - x.min()).max()), 2)
    return m


def bootstrap_macros(mode: str) -> dict[str, str]:
    m = {}
    p0 = baseline()
    raw = A.load("e6_bootstrap", mode)
    boot = A.bootstrap_summary(raw).set_index("boot")
    m["NBoot"] = str(len(boot))
    m["NNetworksBoot"] = str(int(raw.groupby("boot")["network_seed"].nunique().min()))
    for col, tag in (("gain_today", "Today"), ("gain_low_ec", "LowEC")):
        lo, hi = np.percentile(boot[col], [2.5, 97.5])
        m[f"BootGain{tag}LoMonths"], m[f"BootGain{tag}HiMonths"] = months(lo, 2), months(hi, 2)

    # help from friends at the 10th percentile under random mixing, for each resample
    level = raw.groupby("boot")["shock_level"].first()
    nolend = pd.Series({d["boot"]: A.no_lend_need(p0.with_(capacity_coef=tuple(d["capacity_coef"]),
                                                           shock_coef=tuple(d["need_coef"]),
                                                           shock_level=float(level[d["boot"]])), (10,))[0]
                        for d in A.meta("e6_bootstrap", mode)["draws"]})
    help_random = nolend.reindex(boot.index) - (boot["need_p10_today"] - boot["gain_today"])
    for col, tag in (("gain_today", "Today"), ("gain_low_ec", "LowEC")):
        lo, hi = np.percentile(boot[col] / help_random, [2.5, 97.5])
        m[f"BootHelpLost{tag}Lo"], m[f"BootHelpLost{tag}Hi"] = pct(lo, 0), pct(hi, 0)
    return m


def collect(mode: str = "full") -> dict[str, str]:
    m = {}
    for part in (data_macros(), parameter_macros(), sweep_macros(mode), mechanism_macros(mode),
                 intervention_macros(mode), robustness_macros(mode), sensitivity_macros(mode),
                 bootstrap_macros(mode)):
        m.update(part)
    return m


def factor_table() -> str:
    lines = ["\\begin{tabular}{@{}l l l@{}}", "\\toprule", "Input & Range & Baseline \\\\", "\\midrule"]
    for name in FACTOR_ORDER:
        lo, hi, integer, base = FACTORS[name]
        if name == "attachment_m":  # shown as the mean number of friends, 2m
            lo, hi, base = 2 * lo, 2 * hi, 2 * base
        if name in ("give_target", "need_target"):
            fmt = lambda v: f"{v:.3f}".rstrip("0").rstrip(".")  # noqa: E731
        elif integer:
            fmt = lambda v: f"{v:.0f}"  # noqa: E731
        else:
            fmt = lambda v: f"{v:g}"  # noqa: E731
        lines.append(f"{factor_short(name)} & [{fmt(lo)}, {fmt(hi)}] & {fmt(base)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def _macro_file(macros: dict[str, str]) -> str:
    lines = ["% Generated by make_figures.py; do not edit by hand.", ""]
    for k, v in sorted(macros.items()):
        if not k.isalpha():
            raise ValueError(f"macro name {k!r} must contain letters only")
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    return "\n".join(lines) + "\n"


def write(mode: str, out_dir: Path) -> dict[str, str]:
    macros = collect(mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.tex").write_text(_macro_file(macros))
    (out_dir / "calibration_diagnostic.tex").write_text(_macro_file(calibration_diagnostic_macros(mode)))
    (out_dir / "factor_table.tex").write_text(factor_table())
    return macros
