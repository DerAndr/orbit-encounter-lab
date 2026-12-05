"""Tests for paired impact-transition reporting and analytic two-interval coverage benchmarks."""
import sys
import unittest
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hardware"))

import analytic_coverage  # noqa: E402
import paired_transitions  # noqa: E402


class PairedTransitionsTests(unittest.TestCase):
    def test_archived_apophis_fixture(self):
        report = paired_transitions.load_archived_report(verify_fixture=True)
        self.assertEqual(report["n"], 1536)
        self.assertEqual(report["before_hits"]["count"], 598)
        self.assertEqual(report["after_hits"]["count"], 597)
        self.assertEqual(report["miss_to_hit"]["count"], 0)
        self.assertEqual(report["hit_to_miss"]["count"], 1)
        self.assertIsNotNone(report["miss_to_hit"]["one_sided_upper_95"])
        self.assertGreater(report["miss_to_hit"]["one_sided_upper_95"], 0.0)

        changed = report["hit_to_miss"]["changed_rows"]
        self.assertEqual(len(changed), 1)
        self.assertEqual(changed[0]["row"], 485)
        self.assertTrue(isclose(changed[0]["weight"], 0.00000706837460744, rel_tol=1e-11))
        self.assertTrue(isclose(report["hit_to_miss"]["mass"], 4.601806385052e-9, rel_tol=1e-9))
        self.assertTrue(
            isclose(
                report["net_change"]["delta_mass"],
                -report["hit_to_miss"]["mass"],
                rel_tol=1e-12,
            )
        )

        # Verify CPU and GPU give identical transition statistics on the archived grids.
        gpu_report = paired_transitions.load_archived_report(backend="gpu", verify_fixture=True)
        self.assertEqual(gpu_report["hit_to_miss"]["changed_rows"][0]["row"], 485)
        self.assertTrue(
            isclose(gpu_report["hit_to_miss"]["mass"], report["hit_to_miss"]["mass"], rel_tol=1e-15)
        )

    def test_zero_turnover_bounds_and_identities(self):
        flags = [True, False, True, False]
        weights = [0.2, 1.5, 0.4, 2.0]
        res = paired_transitions.compute_paired_transitions(flags, flags, weights, max_weight=10.0)
        self.assertEqual(res["turnover"]["count"], 0)
        self.assertEqual(res["net_change"]["delta_mass"], 0.0)
        self.assertIsNone(res["net_change"]["paired_standard_error"])
        lo, hi = res["net_change"]["bounded_interval_95"]
        self.assertLess(lo, 0.0)
        self.assertGreater(hi, 0.0)
        self.assertTrue(isclose(-lo, hi, rel_tol=1e-15))


class AnalyticCoverageTests(unittest.TestCase):
    def test_analytic_probabilities_and_rounding(self):
        info = analytic_coverage.analytic_masses()
        self.assertTrue(isclose(info["total_exact"], 0.000066544895, abs_tol=5e-13))
        self.assertTrue(isclose(info["total_exact"], 2.0 * info["branch_exact"], rel_tol=1e-15))
        self.assertGreater(info["rounded_0p01_total_exact"], info["total_exact"])
        self.assertTrue(
            isclose(
                info["rounding_net_delta_exact"],
                info["rounding_miss_to_hit_exact"],
                rel_tol=1e-12,
            )
        )

    def test_mc_vs_is_coverage_and_hidden_branch_diagnostic(self):
        res = analytic_coverage.run_benchmark(n=32768, repeats=64, seed=20360413)
        exact = res["analytic"]["total_exact"]
        mc = res["methods"]["direct_mc"]
        known_is = res["methods"]["known_two_branch_is"]
        omitted_is = res["methods"]["omitted_negative_branch_is"]
        blind_is = res["methods"]["blind_discovery_then_is"]

        # Known two-branch IS must sharply reduce RMSE relative to Direct MC and maintain ~95% coverage.
        self.assertLess(known_is["rmse"], mc["rmse"] / 15.0)
        self.assertGreaterEqual(known_is["coverage_95"]["empirical_coverage"], 0.88)
        self.assertGreaterEqual(mc["coverage_95"]["empirical_coverage"], 0.88)
        self.assertTrue(isclose(known_is["mean_estimate"], exact, rel_tol=0.02))

        # Omitting the negative branch demonstrates severe naive Student-t undercoverage
        # whenever the 10% prior fails to land in [-3.95, -3.80].
        self.assertLess(omitted_is["coverage_95"]["empirical_coverage"], 0.35)

        # Blind discovery finds both branches and restores low-RMSE calibrated coverage.
        self.assertEqual(
            blind_is["discovery_diagnostics"]["both_branches_found_repeats"],
            64,
        )
        self.assertLess(blind_is["rmse"], mc["rmse"] / 15.0)
        self.assertGreaterEqual(blind_is["coverage_95"]["empirical_coverage"], 0.88)


if __name__ == "__main__":
    unittest.main()
