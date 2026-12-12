"""Acceptance checks for the separately versioned two-way Wave 2 archive."""
import json
import hashlib
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs" / "data" / "wave2-studies-two-way.json"
HISTORICAL = ROOT / "docs" / "data" / "wave2-studies.json"
EXPECTED_ARCHIVE_SHA256 = "19dab1bf0489166860e7b4480b2d8b007a1ad05acee8ceed8de808ad813ca2ae"
EXPECTED_HISTORICAL_SHA256 = "ec0b899eb7068c7544888a397b64f5a2fbad525416341287d233eb281683c03f"
EXPECTED_D1_SHA256 = "07c84640f0dedffd17aebd6fb191e658db9b112e7ca6be3aa5e1ec52a54430ca"
EXPECTED_REGIMES = {
    "A_1d_2026_OS", "B_12d_2013_GM3", "C_180d_Apophis", "D_1500d_radar_Apophis"
}


class TwoWayWave2ArchiveTests(unittest.TestCase):
    def test_candidate_archive_has_explicit_model_identity_and_limits(self):
        self.assertEqual(hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(), EXPECTED_ARCHIVE_SHA256)
        self.assertEqual(hashlib.sha256(HISTORICAL.read_bytes()).hexdigest(), EXPECTED_HISTORICAL_SHA256)
        archive = json.loads(ARCHIVE.read_text(encoding="utf-8"))
        historical = json.loads(HISTORICAL.read_text(encoding="utf-8"))
        self.assertEqual(archive["schema_version"], 2)
        self.assertEqual(archive["archived"], "2026-12-12")
        identity = archive["radar_identity"]
        self.assertEqual(identity["model"], "two-way-geometric")
        self.assertEqual(identity["generation_model"], "two-way")
        self.assertEqual(identity["prediction_model"], "two-way")
        self.assertTrue(identity["version"])
        self.assertEqual(len(identity["solver_sha256"]), 64)
        self.assertEqual(identity["source_d1_sha256"], EXPECTED_D1_SHA256)
        self.assertEqual(archive["source_result_sha256"]["w2_d1_result.json"], EXPECTED_D1_SHA256)
        for key in ("w2_d2_result.json", "w2_d3_result.json", "w2_d4_result.json", "w2_d5_result.json"):
            self.assertEqual(archive["source_result_sha256"][key], historical["source_result_sha256"][key])
        for key in ("notation", "event_radius_km", "kernels_sha256", "ades_input_sha256",
                    "w2_d2_short_arc", "w2_d3_spin_yarkovsky", "w2_d4_bernstein_audit", "w2_d5_cuda_s5"):
            self.assertEqual(archive[key], historical[key])
        self.assertEqual(identity["calibration_status"],
                         "not calibrated against real radar delay or Doppler observations")
        self.assertIn(identity["fit_convergence"]["status"], {"independently_reviewed", "review_required"})
        self.assertEqual(identity["fit_convergence"]["real_ades_fit_status"],
                         "not recorded in source result; no convergence claim")
        summary = archive["w2_d1_joint_od"]
        self.assertEqual(summary["n_draws_per_transition"], 256)
        self.assertEqual({row["id"] for row in summary["regimes"]}, EXPECTED_REGIMES)
        self.assertEqual(identity["fit_convergence"]["fit_count"], 14)
        for regime in summary["regimes"]:
            for fit in regime["fits"].values():
                self.assertIs(fit["review_required"], identity["review_status"] != "validated")
                self.assertTrue(fit["optimizer_termination_reason"])
                self.assertIn("optimizer_converged", fit)
        if identity["review_status"] == "review_required":
            self.assertEqual(identity["fit_convergence"]["status"], "review_required")
            self.assertEqual(len(identity["fit_convergence"]["review_required_fits"]), 14)
            self.assertEqual(identity["independent_review_sha256"], None)
            self.assertEqual(identity["artifact_status"], "provisional; numerical review required")
            self.assertTrue(all("Independent stationarity clearance is pending" in fit["review_reason"]
                                for fit in identity["fit_convergence"]["fits"]))
            optimizer_count = identity["fit_convergence"]["optimizer_converged_count"]
            self.assertEqual(identity["artifact_status"], "provisional; numerical review required"
                             if optimizer_count < 14 else "complete candidate; independent review required")
        else:
            self.assertEqual(identity["review_status"], "validated")
            self.assertEqual(identity["fit_convergence"]["status"], "independently_reviewed")
            self.assertEqual(identity["fit_convergence"]["review_required_fits"], [])
            self.assertEqual(len(identity["independent_review_sha256"]), 64)
            self.assertEqual(identity["artifact_status"], "validated archive")


if __name__ == "__main__":
    unittest.main()
