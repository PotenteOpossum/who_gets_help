"""The monthly simulation (see the ODD description in the paper)."""

from __future__ import annotations

import numpy as np

from . import rng
from .config import MONTHS_PER_YEAR, N_CLASSES, ModelParams
from .network import Network


def simulate(net: Network, params: ModelParams, seed: int) -> dict:
    if not params.calibrated:
        raise ValueError("parameters not calibrated: use calibration.calibrated(params)")
    n = net.n
    W, T = params.warmup, params.iterations
    shock_p = params.shock_of(net.percentile)
    cap_p = params.capacity_of(net.percentile)
    alpha = params.willingness
    all_nodes = np.arange(n)

    needy = np.zeros(n, dtype=bool)
    last_lent = np.full(n, -10 ** 9)
    counts = {k: np.zeros(n) for k in ("need_months", "asking_months", "spells", "loans", "self_pays", "lent",
                                       "problems")}
    years = T // MONTHS_PER_YEAR
    lent_in_year = np.zeros((n, max(years, 1)), dtype=bool)
    flow = np.zeros((N_CLASSES, N_CLASSES))  # lender decile x borrower decile

    src = np.repeat(all_nodes, np.diff(net.indptr))
    dst = net.indices
    classes = net.classes

    for t in range(1, W + T + 1):
        measure = t > W
        # 1. money
        cash = rng.uniform(seed, t, rng.AVAILABILITY, all_nodes) < cap_p
        # 2. unexpected expenses
        problem = ~needy & (rng.uniform(seed, t, rng.ONSET, all_nodes) < shock_p)
        # 3. paying oneself
        due = needy | problem
        self_pay = due & cash
        new_spell = problem & ~cash
        needy = due & ~cash
        spare = cash & ~self_pay
        if params.lend_cooldown:
            spare &= (t - last_lent) > params.lend_cooldown

        # 4. asking friends
        asking = needy.copy()
        offers_ok = rng.uniform(seed, t, rng.OFFER, src, dst) < alpha
        if params.ask_k:
            ask_u = rng.uniform(seed, t, rng.ASK, src, dst)
        pick_u = rng.uniform(seed, t, rng.PICK, all_nodes)
        loans: list[tuple[int, int]] = []  # (borrower, lender)
        if params.processing == "sequential":
            used = np.zeros(n, dtype=bool)
            requesters = np.flatnonzero(needy)
            order = rng.uniform(seed, t, rng.ORDER, requesters)
            for r in requesters[np.argsort(order)]:
                lo, hi = net.indptr[r], net.indptr[r + 1]
                nb = dst[lo:hi]
                ok = spare[nb] & ~used[nb] & offers_ok[lo:hi]
                if params.ask_k and hi - lo > params.ask_k:
                    asked = np.zeros(hi - lo, dtype=bool)
                    asked[np.argsort(ask_u[lo:hi])[:params.ask_k]] = True
                    ok &= asked
                if not ok.any():
                    continue
                cand = np.flatnonzero(ok)
                h = nb[cand[min(int(pick_u[r] * cand.size), cand.size - 1)]]
                used[h] = True
                loans.append((r, h))
        elif params.processing == "simultaneous":
            if params.ask_k:
                raise NotImplementedError("ask_k requires sequential processing")
            ok = needy[src] & spare[dst] & offers_ok
            slots = np.flatnonzero(ok)
            if slots.size:
                req = src[slots]
                n_offers = np.bincount(req, minlength=n)
                first = np.searchsorted(req, all_nodes)
                by_lender: dict[int, list[int]] = {}
                for r in np.flatnonzero(n_offers):
                    k = min(int(pick_u[r] * n_offers[r]), n_offers[r] - 1)
                    by_lender.setdefault(int(dst[slots[first[r] + k]]), []).append(int(r))
                lenders = np.array(sorted(by_lender))
                hp = rng.uniform(seed, t, rng.HELPER_PICK, lenders)
                for h, u in zip(lenders, hp):
                    reqs = sorted(by_lender[int(h)])
                    loans.append((reqs[min(int(u * len(reqs)), len(reqs) - 1)], int(h)))
        else:
            raise ValueError(f"unknown processing {params.processing!r}")
        for r, h in loans:
            needy[r] = False
            last_lent[h] = t

        # 5. recording
        if measure:
            counts["problems"] += problem
            counts["spells"] += new_spell
            counts["self_pays"] += self_pay
            counts["asking_months"] += asking
            counts["need_months"] += needy
            year = min((t - W - 1) // MONTHS_PER_YEAR, lent_in_year.shape[1] - 1)
            for r, h in loans:
                counts["loans"][r] += 1
                counts["lent"][h] += 1
                lent_in_year[h, year] = True
                flow[classes[h], classes[r]] += 1
    return {"per_person": counts, "lent_in_year": lent_in_year, "flow": flow, "rounds": T}
