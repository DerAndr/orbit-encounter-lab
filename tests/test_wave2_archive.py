"""Public regression test for docs/data/wave2-studies.json (standard library only).

The archive condenses five second-wave studies: joint orbit determination, non-Gaussian short arcs,
the 2029 spin-orbit flyby of Apophis, the audited Bernstein surrogate and the split-clock CUDA
screen. The test recomputes the headline identities and ratios from the stored aggregates, so they
can be checked without the local laboratory that produced the per-clone and per-phase data.
"""
import json
import unittest
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs" / "data" / "wave2-studies.json"
FORBIDDEN = (":\\", "/Users/", "/home/", "/mnt/", "file://")


class Wave2ArchiveTests(unittest.TestCase):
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
        self.assertEqual(len(self.doc["source_result_sha256"]), 5)
        self.assertEqual(len(self.doc["ades_input_sha256"]), 3)
        for digest in (*self.doc["source_result_sha256"].values(), *self.doc["kernels_sha256"].values()):
            self.assertEqual(len(digest), 64)

    def test_joint_od_absorption_is_recomputed(self):
        d1 = self.doc["w2_d1_joint_od"]
        self.assertEqual(len(d1["regimes"]), 4)
        newton = []
        for regime in d1["regimes"]:
            for fit in regime["fits"].values():
                self.assertGreater(fit["min_eig_cov"], 0.0)
                self.assertLessEqual(fit["max_asym_cov"], 1e-15)
            for tr in regime["transitions"]:
                residual = tr["offset_b_refit_m"] - tr["offset_a_m"]
                self.assertTrue(isclose(residual, tr["delta_a0_refit_residual_m"], rel_tol=1e-9, abs_tol=1e-9))
                kappa = 1.0 - abs(residual) / abs(tr["delta_a0_frozen_m"])
                self.assertTrue(isclose(kappa, tr["kappa_od"], rel_tol=1e-9, abs_tol=1e-9))
                for key in ("frozen", "refit"):
                    p = tr[key]
                    self.assertEqual(sum(p["counts"].values()), p["n"])
                    self.assertTrue(isclose(p["turnover_F"], p["gain_a"] + p["loss_b"], rel_tol=1e-12, abs_tol=1e-22))
                    self.assertTrue(isclose(p["net_delta"], p["gain_a"] - p["loss_b"], rel_tol=1e-12, abs_tol=1e-22))
                    self.assertTrue(isclose(p["P_after"] - p["P_before"], p["net_delta"], rel_tol=1e-9, abs_tol=1e-20))
                if tr["id"] == "newtonian_to_solar":
                    newton.append(tr["kappa_od"])
        self.assertLess(abs(newton[0]), 0.05)
        self.assertLess(abs(newton[1]), 0.05)
        self.assertTrue(0.25 < newton[2] < 0.5)
        self.assertGreater(newton[3], 0.9)
        last = d1["regimes"][3]["transitions"]
        self.assertLess(next(t for t in last if t["id"] == "gravity_mission_to_active_mission")["kappa_od"], -0.35)
        for real in d1["real_ades"].values():
            self.assertLess(real["z_diff_a0_sigma"], 0.5)

    def test_short_arc_identities(self):
        d2 = self.doc["w2_d2_short_arc"]
        self.assertLess(d2["step1"]["inv_jacobian_rel_err"], 1e-8)
        for key in ("horizon_consistent", "real_ades"):
            dec = d2["case2"][key]
            self.assertEqual(dec["identity_error"], 0.0)
            self.assertTrue(isclose(dec["P_exact_gravity_mission"] - dec["P_gauss_solar"], dec["delta_p_total"], abs_tol=1e-18))
            self.assertTrue(isclose(dec["delta_p_posterior"] + dec["delta_p_dynamics"], dec["delta_p_total"], abs_tol=1e-18))
            f = dec["factor_posterior"]
            self.assertTrue(isclose(f["P_before"], f["shared_c"] + f["loss_b"], rel_tol=1e-12))
            self.assertTrue(isclose(f["P_after"], f["shared_c"] + f["gain_a"], rel_tol=1e-12))
            self.assertTrue(isclose(f["turnover_F"], f["gain_a"] + f["loss_b"], rel_tol=1e-12))
            self.assertTrue(isclose(f["net_delta"], f["gain_a"] - f["loss_b"], rel_tol=1e-12))
            self.assertEqual(dec["factor_dynamics_turnover_F"], 0.0)
        c2 = d2["case2"]
        self.assertEqual(c2["sampling"]["paired_dynamics_disagreements"], 0)
        self.assertGreater(c2["manifold_departure"]["exact_chi2_at_keplerian_z_kh"], 1e5)
        cal = d2["case1"]["is_calibration"]
        self.assertTrue(0.90 <= cal["empirical_95ci_coverage_exact_vs_p_exact_ref"] <= 0.98)
        rec = d2["case1"]["parameter_recovery"]
        self.assertLess(rec["e"]["exact_rmse"], rec["e"]["gauss_rmse"])
        self.assertLess(rec["rdot"]["exact_rmse"], rec["rdot"]["gauss_rmse"])

    def test_spin_orbit_flyby(self):
        d3 = self.doc["w2_d3_spin_yarkovsky"]
        tf = d3["torque_free"]
        self.assertTrue(tf["passed"])
        for key in ("max_quat_norm_error",):
            self.assertLess(tf[key], 1e-14)
        for key in ("rel_err_T_rot", "rel_err_L_norm", "rel_err_L_vec"):
            self.assertLess(tf[key], 1e-12)
        self.assertTrue(isclose(d3["flyby_2029"]["d_min_re"], d3["flyby_2029"]["d_min_km"] / self.doc["event_radius_km"], rel_tol=1e-9))
        self.assertEqual(len(d3["variants"]), 6)
        for v in d3["variants"].values():
            self.assertEqual(v["n_phases"], 128)
            self.assertLess(v["max_quat_norm_error"], 1e-14)
            # Long-axis-mode phases exist exactly when the final energy exceeds the separatrix I3/I2.
            self.assertEqual(v["lam_count"] > 0, v["E_star_post"][1] > v["separatrix_I3_over_I2"])
        runs = sorted(d3["de441_2036"]["runs"], key=lambda r: r["A2_post"])
        dist = [r["d_2036_km"] for r in runs]
        self.assertTrue(all(a > b for a, b in zip(dist, dist[1:])))
        self.assertTrue(d3["de441_2036"]["strict_monotonic_in_A2"])
        nominal = d3["de441_2036"]["nominal_dispersion"]["full_range_km"]
        self.assertTrue(6.5 < nominal < 8.0)
        self.assertTrue(45.0 < d3["de442s"]["dispersion_2051_km"] < 60.0)
        kh = d3["keyhole_2036"]
        self.assertTrue(isclose(kh["post_jump_span_over_w"], kh["post_jump_span_m"] / kh["width_a0_m"], rel_tol=1e-9))
        self.assertTrue(isclose(kh["pre_equiv_span_over_w"], kh["pre_equiv_span_m"] / kh["width_a0_m"], rel_tol=1e-9))
        self.assertLess(kh["post_jump_span_m"], 0.005)
        self.assertGreater(kh["pre_equiv_span_m"], 350.0)

    def test_bernstein_audit(self):
        d4 = self.doc["w2_d4_bernstein_audit"]
        ut = d4["unit_test"]
        self.assertTrue(ut["passed"])
        self.assertEqual(ut["test_2d_enclosure_max_violation"], 0.0)
        self.assertEqual(ut["test_6d_enclosure_max_violation"], 0.0)
        for regime in d4["offline"]["regimes"]:
            rate = regime["coverage_95_normal"]["rate"]
            self.assertTrue(0.93 <= rate <= 0.97)
            self.assertTrue(isclose(rate, regime["coverage_95_normal"]["covered"] / regime["coverage_95_normal"]["repeats"], rel_tol=1e-12))
        live = d4["live"]
        ev = live["evaluations"]
        self.assertEqual(ev["total_de441_calls"], ev["fit_total_calls"] + ev["audit_classify_calls"])
        st = live["stats"]
        self.assertEqual(st["n_certified_total"], st["n_certified_hit"] + st["n_certified_miss"])
        self.assertEqual(st["n_boundary"], st["n"] - st["n_certified_total"])
        self.assertEqual(st["certified_audit_discrepancies"], 0)
        self.assertEqual(live["oracle"]["all_512_certified_false_certifications"], 0)
        self.assertEqual(live["var_audit_component"], 0.0)
        ss = d4["same_session"]
        self.assertTrue(isclose(ss["S1_2w_de441_calls"] / ss["S6_2w_de441_calls"], ss["de441_call_reduction_vs_S1"], rel_tol=1e-9))
        self.assertTrue(isclose(ss["S6_2w_ess_per_s_surrogate_plus_audit"] / ss["S1_2w_ess_per_s"], ss["ess_per_s_gain_vs_S1_surrogate_plus_audit"], rel_tol=1e-9))
        self.assertGreater(ss["de441_call_reduction_vs_S1"], 8.0)
        self.assertGreater(ss["ess_per_s_gain_vs_S1_surrogate_plus_audit"], 3.5)

    def test_split_clock_cuda(self):
        d5 = self.doc["w2_d5_cuda_s5"]
        for case in d5["clock_drift"]:
            self.assertEqual(case["cpu_split_time_err_ns"], case["gpu_split_time_err_ns"])
            self.assertLess(case["gpu_split_time_err_ns"], 0.05)
            self.assertGreater(case["gpu_single_double_err_ns"], 1e8)
        self.assertEqual(d5["clock_drift"][-1]["gpu_split_time_err_ns"], 0.0)
        for key, ens in d5["ensembles"].items():
            ver = ens["verification"]
            self.assertEqual(ver["s1_cpu_vs_gpu_flips"], 0)
            self.assertEqual(ver["s5_cpu_vs_gpu_flips"], 0)
            self.assertEqual(ver["s1_max_d36_diff_km"], 0.0)
            self.assertEqual(ens["outside_core_oracle_hits"], 0)
            self.assertEqual(ens["n"], int(key))
            for m in ens["methods"].values():
                self.assertTrue(isclose(m["ess_hits"] / m["wall_seconds"], m["ess_per_s"], rel_tol=1e-9))
                self.assertTrue(isclose(m["wall_seconds"] * (m["relative_se"] / 0.01) ** 2, m["time_to_1pct_se_seconds"], rel_tol=1e-9))
        m = d5["ensembles"]["16384"]["methods"]
        self.assertGreater(m["GPU-S1"]["wall_seconds"] / m["GPU-S5"]["wall_seconds"], 1.5)
        self.assertGreater(m["CPU-S1"]["wall_seconds"] / m["GPU-S5"]["wall_seconds"], 8.0)
        self.assertLess(m["GPU-S5"]["high_evals"], m["GPU-S1"]["high_evals"])


if __name__ == "__main__":
    unittest.main()
