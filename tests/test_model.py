"""Unit tests. Run from the repository root with: python -m unittest discover -s tests -v"""

from __future__ import annotations

import unittest

import numpy as np

from whogetshelp import interventions, meanfield, mixing, outcomes
from whogetshelp.calibration import calibrate
from whogetshelp.config import BASELINE, N_CLASSES, percentile_grid, profile, shed_curve
from whogetshelp.model import simulate
from whogetshelp.network import build_network, describe
from whogetshelp.rng import uniform

S10 = np.full(N_CLASSES, 1.0 / N_CLASSES)
P = BASELINE.with_(willingness=0.03, shock_level=1.3, warmup=24, iterations=60)


def need_by_person(net, out):
    return out["per_person"]["need_months"] / out["rounds"]


class MixingTests(unittest.TestCase):
    def test_empirical_family_endpoints(self):
        rand = mixing.mixing_matrix("empirical", 0.0, S10)
        np.testing.assert_allclose(rand, np.outer(S10, S10), atol=1e-9)
        self.assertAlmostEqual(mixing.ec_median(rand), 1.0, places=6)
        emp = mixing.mixing_matrix("empirical", 1.0, S10)
        np.testing.assert_allclose(emp, emp.T, atol=1e-12)
        np.testing.assert_allclose(emp.sum(axis=1), S10, atol=1e-10)

    def test_model_ec_matches_percentile_ec(self):
        for theta in (1.0, 3.0):
            self.assertAlmostEqual(mixing.ec_median(mixing.mixing_matrix("empirical", theta, S10)),
                                   mixing.ec_of_theta(theta), places=6)

    def test_ec_decreases_with_theta(self):
        ecs = [mixing.ec_median(mixing.mixing_matrix("empirical", t, S10)) for t in (-1, 0, 1, 2, 4, 8)]
        self.assertTrue(all(a > b for a, b in zip(ecs, ecs[1:])))

    def test_uniform_family_is_coleman(self):
        for theta in (0.0, 0.3, 0.8, 1.0):
            self.assertAlmostEqual(mixing.coleman_index(mixing.mixing_matrix("uniform", theta, S10)), theta, places=9)

    def test_county_mapping_anchored_at_national(self):
        self.assertAlmostEqual(mixing.theta_for_county_ec(mixing.national_ec()), 1.0, places=4)


class NetworkTests(unittest.TestCase):
    def test_rewiring_preserves_degrees_and_hits_target(self):
        base = build_network(P.with_(theta=0.0), 3)
        for theta in (1.0, 4.0):
            net = build_network(P.with_(theta=theta), 3)
            np.testing.assert_array_equal(net.degree, base.degree)
            np.testing.assert_array_equal(net.percentile, base.percentile)
            d = describe(net, with_structure=False)
            self.assertLess(abs(d["ec"] - d["target_ec"]), 0.02)
            self.assertLess(d["mixing_distance_share"], 0.01)

    def test_percentiles_and_deciles(self):
        net = build_network(P, 0)
        np.testing.assert_allclose(np.sort(net.percentile), percentile_grid(net.n))
        self.assertEqual(np.bincount(net.classes).tolist(), [net.n // N_CLASSES] * N_CLASSES)

    def test_simple_graph(self):
        net = build_network(P.with_(theta=4.0), 1)
        self.assertTrue(np.all(net.edges[:, 0] < net.edges[:, 1]))
        self.assertEqual(len({tuple(e) for e in net.edges.tolist()}), net.n_edges)

    def test_balanced_labels_equalise_degree(self):
        d = describe(build_network(P, 0), with_structure=False)
        self.assertLess(abs(d["degree_ratio_top_bottom"] - 1.0), 0.15)


class CurveTests(unittest.TestCase):
    def test_shed_directions(self):
        q = np.array([10, 50, 90])
        self.assertTrue(np.all(np.diff(shed_curve("capacity", q)) > 0))
        self.assertTrue(np.all(np.diff(shed_curve("need", q)) < 0))

    def test_profile_is_shed_curve_at_baseline(self):
        q = percentile_grid(1000)
        np.testing.assert_allclose(profile("need", q), shed_curve("need", q))
        np.testing.assert_allclose(P.capacity_of(q), shed_curve("capacity", q))

    def test_problem_chance_same_for_all_at_baseline(self):
        s = P.shock_of(percentile_grid(1000))
        np.testing.assert_allclose(s, 1.3 * shed_curve("need", percentile_grid(10_000)).mean())
        with self.assertRaises(ValueError):
            BASELINE.shock_of(percentile_grid(10))

    def test_profile_gradient_and_level(self):
        q = percentile_grid(1000)
        flat = profile("capacity", q, gradient=0.0)
        np.testing.assert_allclose(flat, flat[0])
        self.assertAlmostEqual(flat.mean(), shed_curve("capacity", percentile_grid(10_000)).mean(), places=4)
        half = profile("need", q, level=0.5)
        np.testing.assert_allclose(half, 0.5 * shed_curve("need", q))


class SimulationTests(unittest.TestCase):
    def test_crn_draws_are_deterministic(self):
        a = uniform(5, 3, 2, np.arange(10))
        np.testing.assert_array_equal(a, uniform(5, 3, 2, np.arange(10)))
        self.assertTrue(np.all((a >= 0) & (a < 1)))

    def test_reproducible(self):
        net = build_network(P, 0)
        a, b = simulate(net, P, 42), simulate(net, P, 42)
        for k in a["per_person"]:
            np.testing.assert_array_equal(a["per_person"][k], b["per_person"][k])

    def test_accounting(self):
        net = build_network(P, 0)
        out = simulate(net, P, 7)
        c = out["per_person"]
        self.assertEqual(c["loans"].sum(), c["lent"].sum())
        self.assertEqual(out["flow"].sum(), c["loans"].sum())
        # each person covers at most one expense per month, with a loan or their own money
        self.assertTrue(np.all(c["loans"] + c["self_pays"] <= c["problems"] + out["rounds"]))

    def test_no_loans_without_willingness(self):
        p = P.with_(willingness=0.0)
        out = simulate(build_network(p, 0), p, 1)
        self.assertEqual(out["per_person"]["loans"].sum(), 0)

    def test_one_loan_per_lender_per_month(self):
        p = P.with_(willingness=1.0, warmup=0, iterations=1)
        out = simulate(build_network(p, 0), p, 1)
        self.assertTrue(np.all(out["per_person"]["lent"] <= 1))

    def test_nobody_in_need_if_everyone_has_money(self):
        p = P.with_(capacity_gradient=0.0, capacity_level=10.0)  # capped at 1
        out = simulate(build_network(p, 0), p, 1)
        self.assertEqual(out["per_person"]["need_months"].sum(), 0)

    def test_equal_outcomes_without_gradients_under_random_mixing(self):
        p = P.with_(theta=0.0, capacity_gradient=0.0, shock_gradient=0.0, iterations=120)
        need = []
        for s in range(6):
            net = build_network(p, s)
            need.append(outcomes.summary(net, simulate(net, p, s + 100), p))
        lo, hi = np.mean([r["need_p10"] for r in need]), np.mean([r["need_p90"] for r in need])
        self.assertLess(abs(lo - hi), 0.02)

    def test_meanfield_matches_simulation(self):
        p = P.with_(theta=2.0, iterations=240)
        sim, mf = [], []
        for seed in range(4):
            net = build_network(p, seed)
            sim.append(need_by_person(net, simulate(net, p, seed + 7)).mean())
            mf.append(meanfield.stationary(net, p)["need"].mean())
        self.assertLess(abs(np.mean(sim) - np.mean(mf)), 0.01)

    def test_exposure_invariant_to_mixing(self):
        totals = []
        for theta in (0.0, 1.0, 4.0):
            net = build_network(P.with_(theta=theta), 2)
            totals.append(float(np.sum(meanfield.exposure(net, P) * net.degree) / net.degree.sum()))
        np.testing.assert_allclose(totals, totals[0], rtol=1e-12)

    def test_smoothing(self):
        q = np.linspace(0, 100, 1001)
        np.testing.assert_allclose(outcomes.smooth(q, 2 * np.ones_like(q), np.ones_like(q)), 2.0)


class CalibrationTests(unittest.TestCase):
    def test_hits_shed_and_scf_targets(self):
        res = calibrate(BASELINE, seeds=(900_000, 900_001, 900_002))
        self.assertLess(abs(res["simulated_give"] - BASELINE.target_give), 0.005)
        self.assertLess(abs(res["simulated_need"] - BASELINE.target_need), 0.005)
        self.assertTrue(0 < res["willingness"] < 1 and res["feasible"])


class InterventionTests(unittest.TestCase):
    def setUp(self):
        self.net = build_network(P, 0)

    def _new_ties(self, new):
        old = set(map(tuple, self.net.edges.tolist()))
        return [e for e in map(tuple, new.edges.tolist()) if e not in old]

    def test_new_ties_join_the_right_deciles(self):
        top = N_CLASSES - 1
        expected = {"extreme_ties": {0, top}, "poor_ties": {0}, "rich_ties": {top}}
        c = self.net.classes
        for strategy, deciles in expected.items():
            new = interventions.apply(self.net, strategy, 0.05, 0)
            self.assertEqual(new.n_edges - self.net.n_edges, round(0.05 * self.net.n_edges))
            extra = self._new_ties(new)
            self.assertTrue(all({c[u], c[v]} == deciles for u, v in extra), strategy)

    def test_rewire_preserves_degree_and_links_deciles(self):
        new = interventions.apply(self.net, "extreme_rewire", 0.02, 0)
        np.testing.assert_array_equal(new.degree, self.net.degree)
        c = self.net.classes
        extra = self._new_ties(new)
        self.assertEqual(len(extra), new.info["intervention_edges"])
        self.assertTrue(len(extra) > 0)
        self.assertTrue(all({c[u], c[v]} == {0, N_CLASSES - 1} for u, v in extra))


if __name__ == "__main__":
    unittest.main()
