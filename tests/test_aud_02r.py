"""Lightweight replay-format, noise, and density-weight regressions."""
import hashlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from studies.wave2.od import joint_od_turnover as runner


class ReplayArrayTests(unittest.TestCase):
    def test_scalar_and_negative_zero_round_trip(self):
        record = runner._array_record("scalar.test", -0.0, "<f8")
        restored = runner._read_array_record("scalar.test", record, "<f8")
        self.assertEqual(restored.shape, ())
        self.assertLess(math.copysign(1.0, float(restored)), 0.0)
        self.assertEqual(record["sha256"], runner._array_digest("scalar.test", np.asarray(-0.0), "<f8"))

    def test_file_digest_is_checked_before_json_parse(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "replay.json"
            path.write_bytes(b"not-json")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                runner.load_replay(path, "0" * 64)
            valid = {"schema":runner.REPLAY_SCHEMA}
            path.write_text(json.dumps(valid), encoding="utf-8")
            replay, digest = runner.load_replay(path, hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(replay, valid)
            self.assertEqual(len(digest), 64)


class ReplayInputTests(unittest.TestCase):
    def setUp(self):
        self.obs = [
            {"kind":"optical", "stn":"568", "jd_tdb":2455000.5,
             "sig1":1e-6, "sig2":2e-6, "r_site":[0.0, 0.0, 0.0], "v_site":[0.0, 0.0, 0.0]},
            {"kind":"radar", "stn":"251", "jd_tdb":2455001.5,
             "sig1":0.05, "sig2":1e-6, "r_site":[0.0, 0.0, 0.0], "v_site":[0.0, 0.0, 0.0]},
        ]
        self.truth = np.arange(6, dtype=np.float64)
        self.sheets = [
            {"center_z0":0.0, "width_z0":0.5, "tangent_g_perp":np.zeros(5).tolist(),
             "quad_c_perp":np.zeros(5).tolist()}
            for _ in range(3)
        ]
        self.z_draws = np.asarray([[i * 0.01, j * 0.01, 0.0, 0.0, 0.0, 0.0]
                                   for i, j in enumerate(range(6))], dtype=np.float64)
        self.mix_meta = {"sig_perp":0.40, "comp_weights":[0.10, 0.30, 0.30, 0.30]}
        self.weights = runner.defensive_mixture_weights(self.sheets, self.z_draws, 0.40,
                                                        self.mix_meta["comp_weights"])

    def _six_transition_records(self, draw_seed=1000):
        records = {}
        transitions = []
        for index in range(6):
            before, after = f"model_{index}_a", f"model_{index}_b"
            key = f"{before}_to_{after}"
            transitions.append((before, after))
            records[key] = runner._transition_replay_record(
                "C_test", index, key, [before, after], draw_seed + 100 * index,
                self.sheets, self.z_draws, self.weights, self.mix_meta)
        return records, transitions

    def test_six_ordered_proposals_validate_and_replay(self):
        records, transitions = self._six_transition_records()
        for index, (before, after) in enumerate(transitions):
            key = f"{before}_to_{after}"
            parsed = runner._read_replay_transition(
                records[key], f"regime.C_test.transition.{key}", 6, index, key,
                [before, after], 1000 + 100 * index)
            np.testing.assert_array_equal(parsed["z_draws"], self.z_draws)
            np.testing.assert_array_equal(parsed["weights"], self.weights)
            self.assertLessEqual(parsed["relative_weight_error"], 1e-10)

    def test_wrong_seed_or_changed_transition_content_rejected(self):
        records, transitions = self._six_transition_records(draw_seed=30261203)
        key = f"{transitions[0][0]}_to_{transitions[0][1]}"
        with self.assertRaisesRegex(ValueError, "metadata mismatch"):
            runner._read_replay_transition(records[key], f"regime.C_test.transition.{key}",
                                           6, 0, key, list(transitions[0]), 999)
        altered = json.loads(json.dumps(records[key]))
        altered["z_draws"]["values"][0][0] += 1e-6
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            runner._read_replay_transition(altered, f"regime.C_test.transition.{key}",
                                           6, 0, key, list(transitions[0]), 30261203)

    def test_noise_capture_replays_exact_observation_values(self):
        clean = [(1.0, 0.25), (2.0, -0.5)]
        capture = {}
        with patch.object(runner, "predict_observations", return_value=clean):
            captured = runner.inject_synthetic_noise(object(), 2455000.0, self.truth,
                                                     self.obs, 43342, capture=capture)
        replay_capture = {}
        with patch.object(runner, "predict_observations", return_value=clean):
            replayed = runner.inject_synthetic_noise(
                object(), 2455000.0, self.truth, self.obs, 43342,
                noise_values=np.asarray(capture["noise_innovations"], dtype=np.float64),
                capture=replay_capture)
        self.assertEqual([[o["val1"], o["val2"]] for o in captured],
                         [[o["val1"], o["val2"]] for o in replayed])
        self.assertEqual(capture["noise_innovations"], replay_capture["noise_innovations"])

    def test_regime_schedule_and_noise_validate_before_fit(self):
        records, transitions = self._six_transition_records(draw_seed=30261203)
        replay_input = runner._regime_replay_input(
            "C_test", 2455000.5, self.truth, self.obs, 20261203, 30261203,
            6, np.zeros((2, 2), dtype=np.float64))
        replay_input["transition_order"] = list(records)
        replay_input["transitions"] = records
        noise, parsed = runner._validate_replay_regime(
            replay_input, "C_test", 2455000.5, self.truth, self.obs, 20261203,
            30261203, 6, transitions)
        self.assertEqual(noise.shape, (2, 2))
        self.assertEqual(list(parsed), list(records))
        changed_schedule = [dict(item) for item in self.obs]
        changed_schedule[0]["jd_tdb"] += 1.0
        with self.assertRaisesRegex(ValueError, "schedule digest mismatch"):
            runner._validate_replay_regime(
                replay_input, "C_test", 2455000.5, self.truth, changed_schedule,
                20261203, 30261203, 6, transitions)


class CommandLinePreflightTests(unittest.TestCase):
    def test_replay_path_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            replay_path = Path(directory) / "replay.json"
            replay_path.write_bytes(b"immutable replay input")
            before = replay_path.read_bytes()
            digest = hashlib.sha256(before).hexdigest()
            common = ["--n", "2", "--workers", "1", "--source-revision", "a" * 40,
                      "--replay", str(replay_path), "--replay-sha256", digest]
            for output, capture in ((replay_path, Path(directory) / "capture.json"),
                                    (Path(directory) / "output.json", replay_path)):
                argv = ["joint_od_turnover", *common, "--output", str(output), "--capture", str(capture)]
                with patch("sys.argv", argv), self.assertRaises(SystemExit):
                    runner.main()
                self.assertEqual(replay_path.read_bytes(), before)

    def test_small_draw_count_and_zero_workers_rejected_before_io(self):
        with tempfile.TemporaryDirectory() as directory:
            output = str(Path(directory) / "output.json")
            for extra in (("--n", "1"), ("--workers", "0")):
                argv = ["joint_od_turnover", "--output", output, *extra]
                with patch("sys.argv", argv), self.assertRaises(SystemExit):
                    runner.main()


if __name__ == "__main__":
    unittest.main()
