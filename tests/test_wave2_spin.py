import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
RUNNER = [sys.executable, "-m", "studies.wave2.spin.yarkovsky"]


class SpinReproductionTest(unittest.TestCase):
    def test_torque_free_conservation_with_empty_asset_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "conservation.json"
            environment = dict(os.environ, ORBIT_LAB_CACHE=str(Path(temp) / "unused"))
            result = subprocess.run(
                [*RUNNER, "--offline-only", "--output", str(output)],
                cwd=ROOT, env=environment, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            metrics = json.loads(output.read_text(encoding="utf-8"))["torque_free_self_check"]
            self.assertFalse((Path(temp) / "unused").exists())

        self.assertTrue(metrics["passed"])
        self.assertEqual(metrics["duration_days"], 4.0)
        self.assertEqual(metrics["inertia_ratios"], [0.61, 0.96, 1.0])
        self.assertLess(metrics["max_quat_norm_error"], 1e-14)
        for key in ("rel_err_T_rot", "rel_err_L_norm", "rel_err_L_vec"):
            self.assertLess(metrics[key], 1e-12)
