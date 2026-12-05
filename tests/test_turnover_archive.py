"""Public regression test for docs/data/turnover-studies.json (standard library only).

The archive condenses the single-force, held-out-object, multi-fidelity, GRSS/ASSIST and CAD
studies. The test recomputes the headline identities from the stored aggregates, so a reader can
check them without the local laboratory that produced the per-clone data.
"""
import json
import unittest
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs" / "data" / "turnover-studies.json"
FORBIDDEN = (":\\", "/Users/", "/home/", "/mnt/", "file://")


class TurnoverArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = ARCHIVE.read_bytes()
        cls.doc = json.loads(cls.raw)

    def test_file_is_clean_and_versioned(self):
        text = self.raw.decode("utf-8")
        for token in FORBIDDEN:
            self.assertNotIn(token, text)
        self.assertEqual(self.doc["schema_version"], 1)
        self.assertEqual(self.doc["event_radius_km"], 6378.1363)
        self.assertEqual(len(self.doc["kernels_sha256"]["de441"]), 64)
        self.assertEqual(len(self.doc["source_result_sha256"]), 9)

    def test_geometric_turnover_law_is_recomputed_from_aggregates(self):
        law = self.doc["turnover_law"]
        rows = law["rows"]
        self.assertEqual(len(rows), 20)
        self.assertEqual({row["object"] for row in rows}, {"Apophis 2009", "2013 GM3", "2026 OS"})
        worst = 0.0
        for row in rows:
            ratio = abs(row["shift_a0_m"]) / row["width_a0_m"]
            self.assertTrue(isclose(ratio, row["ratio_R"], rel_tol=1e-9))
            predicted = min(1.0, ratio)
            self.assertTrue(isclose(predicted, row["predicted_min1R"], rel_tol=1e-12, abs_tol=1e-15))
            self.assertLessEqual(0.0, row["loss_fraction"])
            self.assertLessEqual(row["loss_fraction"], 1.0 + 1e-12)
            worst = max(worst, abs(row["loss_fraction"] - predicted))
        self.assertTrue(isclose(worst, law["max_deviation"], rel_tol=1e-9))
        self.assertLess(worst, 0.005)

    def test_mass_balance_identities_in_every_step(self):
        for key in ("apophis_2009", "gm3_2013", "os2026"):
            for step in self.doc[key]["steps"]:
                with self.subTest(study=key, step=step["id"]):
                    gained, lost = step["gained_mass"], step["lost_mass"]
                    self.assertTrue(isclose(step["turnover_mass"], gained + lost, rel_tol=1e-9, abs_tol=1e-18))
                    self.assertTrue(isclose(step["net_delta_mass"], gained - lost, rel_tol=1e-6, abs_tol=1e-14))
        for step in self.doc["apophis_2009"]["steps"]:
            self.assertTrue(isclose(step["after_mass"] - step["before_mass"],
                                    step["gained_mass"] - step["lost_mass"], rel_tol=1e-9, abs_tol=1e-18))

    def test_archive_counts_are_consistent(self):
        for key in ("apophis_2009", "gm3_2013", "os2026"):
            for step in self.doc[key]["steps"]:
                counts = step["archive_counts"]
                self.assertEqual(set(counts), {"loss", "gain", "shared", "neither"})
                self.assertTrue(all(isinstance(v, int) and v >= 0 for v in counts.values()))
        gm3 = {s["id"]: s for s in self.doc["gm3_2013"]["steps"]}["solar_to_gravity_mission"]
        self.assertEqual(gm3["archive_counts"], {"loss": 166, "gain": 147, "shared": 25, "neither": 686})
        self.assertEqual(sum(gm3["archive_counts"].values()), self.doc["gm3_2013"]["ensemble_n"])
        sx55 = self.doc["sx55_2022"]
        self.assertEqual(sx55["counts"]["loss"] + sx55["counts"]["gain"], 0)
        self.assertEqual(sum(sx55["counts"].values()), sx55["n"])

    def test_geometry_of_the_four_objects(self):
        apophis = self.doc["apophis_2009"]
        self.assertTrue(isclose(apophis["keyhole_width_a0_m"], 4.117, abs_tol=0.005))
        self.assertTrue(isclose(self.doc["gm3_2013"]["steps"][0]["width_a0_m"], 97.5, abs_tol=0.05))
        self.assertGreater(self.doc["os2026"]["steps"][0]["width_a0_m"], 2.5e5)
        flyby = self.doc["gm3_2013"]["flyby_2026_at_keyhole"]
        self.assertTrue(isclose(flyby["mean_re"], flyby["mean_km"] / self.doc["event_radius_km"], rel_tol=1e-9))
        self.assertTrue(isclose(flyby["mean_re"], 7.71, abs_tol=0.01))

    def test_multifidelity_beats_direct_sampling(self):
        mf = self.doc["multifidelity"]
        for key in ("gravity_mission", "active_mission"):
            s1 = next(v for k, v in mf[key].items() if k.startswith("S1"))
            s5 = next(v for k, v in mf[key].items() if k.startswith("S5"))
            self.assertGreater(s5["speedup_vs_S1"], 1.0)
            self.assertTrue(isclose(s1["total_seconds"] / s5["total_seconds"], s5["speedup_vs_S1"], rel_tol=1e-9))
            self.assertTrue(isclose(s5["ess_per_second"] / s1["ess_per_second"],
                                    s5["ess_per_sec_ratio_vs_S1"], rel_tol=1e-9))
            self.assertGreater(s5["ess_per_sec_ratio_vs_S1"], 1.0)
        self.assertEqual(mf["active_mission"]["S3_broad3x_solar"]["hits"], 0)
        self.assertEqual(mf["verified"]["gravity_mission"]["missed_tail_hits"], 0)
        self.assertEqual(mf["verified"]["active_mission"]["strict_flips"], "0/64")
        self.assertTrue(all(0.93 < c < 0.97 for c in mf["verified"]["offline_1024_s5_coverages"].values()))

    def test_analytic_coverage_and_discovery_summaries(self):
        cov = self.doc["analytic_coverage"]
        self.assertTrue(isclose(cov["analytic"]["total_exact"], 6.6544895e-5, rel_tol=1e-7))
        methods = cov["methods"]
        self.assertGreater(methods["direct_mc"]["rmse"], 100 * methods["known_two_branch_is"]["rmse"])
        self.assertLess(methods["omitted_negative_branch_is"]["coverage_95"], 0.25 * methods["omitted_negative_branch_is"]["repeats"])
        found = self.doc["blind_discovery"]
        self.assertGreater(found["apophis_2009"]["confirmed_anchors"], 0)
        self.assertEqual(found["apophis_2009"]["uniform_hits"], 0)
        self.assertEqual(found["gm3_2013"]["baseline_hits"], 0)
        self.assertEqual(found["os2026"]["multistart_hits"], 0)

    def test_code_cross_checks_keep_their_bounds(self):
        grss = self.doc["grss_vs_assist"]
        self.assertEqual(grss["diag_force_checks"], "15/15 exact 0.0")
        self.assertLess(grss["eros_max_dr_cad_m"], 0.11)
        self.assertTrue(all(v <= 0.2 for v in grss["apophis_pre2029_1e12_max_dr_m"].values()))
        self.assertLess(grss["post2029_dt0_001_max_dr_m"], 1.21)
        self.assertGreater(grss["post2029_dt0_1_min_dr_m"], 1000.0)
        self.assertTrue(3.9 < grss["pre2029_assist_mjd_spread_km"] < 4.2)
        cad = self.doc["cad_vs_mission_spk"]
        self.assertEqual(cad["solitary_physical_explainers"], 0)
        self.assertGreater(cad["wcos8_M_minus_CAD_vs_H_minus_M"], 0.99)


if __name__ == "__main__":
    unittest.main()
