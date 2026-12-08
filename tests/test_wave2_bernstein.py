import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class Wave2BernsteinTests(unittest.TestCase):
    def test_enclosure_can_be_recomputed_from_the_checkout(self):
        archive = json.loads((ROOT / "docs/data/wave2-studies.json").read_bytes())
        expected = archive["w2_d4_bernstein_audit"]["unit_test"]
        with tempfile.TemporaryDirectory() as work:
            output = Path(work) / "enclosure.json"
            run = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "studies.wave2.audit",
                    "--enclosure-only",
                    "--output",
                    str(output),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            actual = json.loads(output.read_bytes())["unit_test_bernstein_enclosure"]
        self.assertTrue(actual["passed"])
        for dimensions in (2, 6):
            prefix = f"test_{dimensions}d_"
            self.assertEqual(actual[prefix + "shape"], expected[prefix + "shape"])
            self.assertEqual(actual[prefix + "subboxes"], expected[prefix + "subboxes"])
            self.assertLess(actual[prefix + "basis_max_error"], 1e-12)
            self.assertLess(actual[prefix + "enclosure_max_violation"], 1e-12)
            self.assertAlmostEqual(
                actual[prefix + "root_span"], expected[prefix + "root_span"], places=10
            )
