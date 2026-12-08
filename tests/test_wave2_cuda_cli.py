import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CUDA = ROOT / "studies" / "wave2" / "cuda"


class CudaStudyCliTest(unittest.TestCase):
    def test_build_and_run_help_outside_checkout_without_cuda(self):
        for script, flags in (
            ("build.py", ("--arch", "--output")),
            ("benchmark.py", ("--dll", "--ephemeris", "--output", "--check-archive")),
        ):
            with self.subTest(script=script), tempfile.TemporaryDirectory() as workdir:
                run = subprocess.run(
                    [sys.executable, str(CUDA / script), "--help"],
                    cwd=workdir, capture_output=True, text=True,
                )
                self.assertEqual(run.returncode, 0, run.stderr)
                for flag in flags:
                    self.assertIn(flag, run.stdout)


if __name__ == "__main__":
    unittest.main()
