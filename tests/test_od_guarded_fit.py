import unittest
from unittest.mock import patch

import numpy as np

from studies.wave2.od import joint_od_turnover as od


class GuardedStationarityTest(unittest.TestCase):
    def setUp(self):
        self.matrix = np.zeros((8, 6), dtype=float)
        self.matrix[:6, :] = np.eye(6)
        self.matrix[6, 0] = 0.5
        self.matrix[7, 1] = -0.25
        self.factor = np.eye(6)
        self.state = np.zeros(6)
        self.observations = [{"kind": "synthetic"}]

    def evaluate(self, offset, short_arc=True):
        residual = self.matrix @ self.state - offset

        def fake_predict(_ref, _epoch, trial_state, _obs_specs, radar_model=None):
            return self.matrix @ trial_state

        def fake_residual(prediction, _obs_specs):
            return prediction - offset

        with patch.object(od, "predict_observations", side_effect=fake_predict), \
                patch.object(od, "compute_residuals", side_effect=fake_residual):
            return od._fit_stationarity_diagnostics(
                object(), 0.0, self.state, self.observations, residual,
                self.matrix, self.factor, "proxy", short_arc)

    def test_small_residual_passes_all_scales(self):
        result = self.evaluate(self.matrix @ np.full(6, 1e-9))
        self.assertTrue(result["passed"])
        self.assertEqual(result["rank"], 6)
        self.assertEqual([probe["h_q"] for probe in result["probes"]], [0.02, 0.01])
        self.assertTrue(all(probe["rank"] == 6 for probe in result["probes"]))
        self.assertTrue(all(probe["undamped_step_norm"] <= 1e-7 for probe in result["probes"]))

    def test_large_residual_remains_unresolved(self):
        result = self.evaluate(self.matrix @ np.full(6, 1e-3))
        self.assertFalse(result["passed"])
        self.assertGreater(result["cartesian_projection"], 1e-4)

    def test_d_style_cartesian_gate_does_not_apply_short_arc_step_gate(self):
        result = self.evaluate(self.matrix @ np.full(6, 2e-6), short_arc=False)
        self.assertTrue(result["passed"])
        self.assertTrue(all(probe["undamped_step_norm"] > 1e-7 for probe in result["probes"]))

    def test_guarded_step_requires_strict_finite_objective_decrease_and_motion(self):
        start = np.zeros(6)
        moved = np.ones(6)
        self.assertEqual(od._guarded_objective_accept(5.0, 4.0, start, moved), (True, None))
        self.assertEqual(od._guarded_objective_accept(5.0, 5.0, start, moved),
                         (False, "no_strict_objective_decrease"))
        self.assertEqual(od._guarded_objective_accept(5.0, float("nan"), start, moved),
                         (False, "nonfinite_objective"))
        self.assertEqual(od._guarded_objective_accept(5.0, 4.0, start, start),
                         (False, "unchanged_state"))


if __name__ == "__main__":
    unittest.main()
