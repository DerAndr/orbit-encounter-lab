"""Lightweight model-routing and replay-identity checks for W2-D1."""
import ast
import math
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from studies.wave2.od import joint_od_turnover as study


class DummyEphemeris:
    CLIGHT = 299792.458
    jd_ref = 2451545.0

    def get_particle(self, _name, _time):
        return np.zeros(6, dtype=float)


class DummyReference:
    ephem = DummyEphemeris()


class RadarModelRoutingTests(unittest.TestCase):
    def test_explicit_replay_regeneration_and_mixed_model_rules(self):
        legacy = {"regimes": {"C": {"replay_inputs": {}}, "D": {"replay_inputs": {}}}}
        self.assertEqual(study.resolve_radar_generation_model("proxy", None, legacy), ("proxy", "proxy"))
        with self.assertRaises(ValueError):
            study.resolve_radar_generation_model("two-way", None, legacy)
        self.assertEqual(study.resolve_radar_generation_model("two-way", "two-way", legacy),
                         ("two-way", "proxy"))
        self.assertEqual(study.resolve_radar_generation_model("proxy", "two-way", legacy),
                         ("two-way", "proxy"))
        mixed = {"regimes": {
            "C": {"model_identity": {"radar_generation_model": "proxy"}, "replay_inputs": {}},
            "D": {"model_identity": {"radar_generation_model": "two-way"}, "replay_inputs": {}},
        }}
        with self.assertRaises(ValueError):
            study.resolve_radar_generation_model("proxy", None, mixed)

    def test_predictor_selects_two_way_only_when_requested(self):
        observation = {"kind": "radar", "stn": "251", "jd_tdb": 2452000.5,
                       "jd_utc": 2452000.5, "r_site": np.zeros(3), "v_site": np.zeros(3),
                       "sig1": 0.05, "sig2": 1e-6}
        receive_state = np.array([[1.0, 0, 0, 0, 0, 0]], dtype=float)
        solution = SimpleNamespace(range_km=123.0, range_rate_km_s=-4.5)
        with patch.object(study, "integrate_bidir", return_value=receive_state), \
             patch.object(study, "state", side_effect=lambda value: value), \
             patch.object(study, "_solve_observation_radar", return_value=solution) as solve:
            proxy = study.predict_observations(DummyReference(), 2452000.5, receive_state[0], [observation])
            self.assertEqual(solve.call_count, 0)
            diagnostics = {}
            two_way = study.predict_observations(DummyReference(), 2452000.5, receive_state[0],
                                                 [observation], radar_model="two-way",
                                                 radar_solutions=diagnostics)
            self.assertEqual(solve.call_count, 1)
            self.assertNotEqual(proxy[0], (solution.range_km, solution.range_rate_km_s))
            self.assertEqual(two_way, [(solution.range_km, solution.range_rate_km_s)])
            self.assertIs(diagnostics[0], solution)
            self.assertEqual(solve.call_args.kwargs["trajectory_epoch_jd"], 2452000.5)
            np.testing.assert_array_equal(solve.call_args.kwargs["trajectory_initial_state"], receive_state[0])

    def test_all_synthetic_fit_and_jacobian_calls_forward_the_model(self):
        source = Path(study.__file__).read_text(encoding="utf-8-sig")
        tree = ast.parse(source)
        functions = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
        for function_name in ("fit_wls", "compute_jacobian", "inject_synthetic_noise", "run_regime"):
            self.assertIn(function_name, functions)
        for function_name in ("fit_wls", "compute_jacobian"):
            node = functions[function_name]
            for call in ast.walk(node):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in {
                    "predict_observations", "compute_jacobian"
                }:
                    self.assertIn("radar_model", {kw.arg for kw in call.keywords},
                                  f"{function_name} has an implicit radar model call")
        run = functions["run_regime"]
        route_calls = [call for call in ast.walk(run) if isinstance(call, ast.Call)
                       and isinstance(call.func, ast.Name) and call.func.id in {"fit_wls", "inject_synthetic_noise"}]
        self.assertGreaterEqual(len(route_calls), 2)
        for call in route_calls:
            self.assertIn("radar_model", {kw.arg for kw in call.keywords})


    def test_sub_ulp_event_remainder_is_applied_to_position(self):
        anchor = 2000.0
        offset_s = 8.0
        offset_days = offset_s / 86400.0
        sample, remainder = study._compensated_event_time(anchor, offset_days)
        self.assertNotEqual(remainder, 0.0)
        self.assertAlmostEqual(math.fsum((sample, -anchor, remainder)) * 86400.0,
                               offset_s, delta=1.0e-9)
        state_at_anchor = np.array([1.0, -0.5, 0.25, 0.02, -0.01, 0.005])
        state_at_sample = state_at_anchor.copy()
        state_at_sample[:3] += state_at_sample[3:] * (sample - anchor)
        corrected = study._correct_state_position(state_at_sample, remainder)
        expected = state_at_anchor[:3] + state_at_anchor[3:] * offset_days
        np.testing.assert_allclose(corrected[:3], expected, rtol=0.0, atol=2.0e-16)

    def test_candidate_cli_defaults_and_local_output_safety(self):
        source = Path(study.__file__).read_text(encoding="utf-8-sig")
        tree = ast.parse(source)
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"]
        options = {node.args[0].value: {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords
                                  if kw.arg in {"default", "required"}}
                   for node in calls if node.args and isinstance(node.args[0], ast.Constant)}
        self.assertEqual(options["--radar-model"]["default"], "two-way")
        self.assertIs(options["--output"]["required"], True)
    def test_receive_utc_label_must_match_corrected_tdb_mapping(self):
        receive_tdb = 2458000.5
        receive_utc = study.tdb_to_utc_jd(receive_tdb)
        with patch.object(study, "load_obscodes", return_value={"251": (0.0, 1.0, 0.0)}):
            with self.assertRaisesRegex(ValueError, "receive UTC label"):
                study._solve_observation_radar(
                    DummyReference(), receive_tdb, np.zeros(6),
                    {"stn": "251", "jd_utc": receive_utc + 10.0 / 86400.0})

    def test_radar_trial_crossing_utc_leap_mapping_is_rejected(self):
        boundary, before, after = study._LEAP_SECOND_TRANSITIONS[-1]
        gap_start = study._utc_to_tdb_jd_with_offset(boundary, before)
        gap_end = study._utc_to_tdb_jd_with_offset(boundary, after)
        receive_tdb = gap_start - 0.1 / 86400.0
        receive_utc = study.tdb_to_utc_jd(receive_tdb)
        crossing_offset_s = (gap_end - receive_tdb) * 86400.0 + 0.1

        class Extra:
            def integrate_or_interpolate(self, _time):
                return None

        class Simulation:
            particles = [None]

        class Reference(DummyReference):
            def setup(self, _time, _initial_state):
                return Simulation(), Extra()

        def solver_stub(_receive_s, _target_provider, station_provider, _c, **_kwargs):
            station_provider(crossing_offset_s)
            return None

        observation = {"stn": "251", "jd_utc": receive_utc}
        with patch.object(study, "load_obscodes", return_value={"251": (0.0, 1.0, 0.0)}), \
             patch.object(study, "state", side_effect=lambda value: value), \
             patch.object(study, "solve_two_way_radar", side_effect=solver_stub):
            with self.assertRaisesRegex(ValueError, "crosses an unsupported UTC leap-second mapping"):
                study._solve_observation_radar(Reference(), receive_tdb, np.zeros(6), observation)

    def test_generation_and_truth_solution_records_are_wired_to_capture(self):
        source = Path(study.__file__).read_text(encoding="utf-8-sig")
        self.assertIn('"radar_generation_solutions":observation_capture.get("radar_solutions", {})', source)
        self.assertIn('"radar_solutions":{str(i):radar_solution_record(s)', source)
        self.assertIn('"two_way_solver_sha256"', source)
    def test_synthetic_builder_rejects_missing_radar_station(self):
        with self.assertRaisesRegex(ValueError, "Missing required radar station"):
            study.make_synthetic_apophis_obs(
                epoch_jd=2455000.5, arc_days=0.0, n_nights=0, obs_per_night=0,
                sig_arcsec=0.2, obscodes={}, radar_offsets_days=[0.0])


if __name__ == "__main__":
    unittest.main()
