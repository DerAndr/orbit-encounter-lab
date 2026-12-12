"""Guard the boundary between validation diagnostics and population experiments."""
import contextlib
import io
import sys
import unittest
from unittest.mock import patch

from studies.wave2.od import joint_od_turnover as study


class GuardedValidationTests(unittest.TestCase):
    def test_guarded_results_cannot_be_used_in_full_run(self):
        message = io.StringIO()
        with patch.object(sys, "argv", ["od", "--guarded-fit", "--output", "unused.json"]), \
                contextlib.redirect_stderr(message), self.assertRaises(SystemExit) as error:
            study.main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("--guarded-fit requires --validation-only", message.getvalue())

    def test_validation_mode_forwards_guard_without_starting_calibration(self):
        for guarded in (False, True):
            argv = ["od", "--validation-only", "--output", "unused.json"]
            if guarded:
                argv.append("--guarded-fit")
            with self.subTest(guarded=guarded), patch.object(sys, "argv", argv), \
                    patch.object(study, "verify_fixtures"), patch.object(study, "require_assets"), \
                    patch.object(study, "load_obscodes", return_value={}), \
                    patch.object(study, "validate_real_ades", return_value={}) as validate, \
                    patch.object(study, "save_json") as save, patch.object(study, "read_calibration") as calibration:
                study.main()
                validate.assert_called_once_with({}, guarded=guarded)
                self.assertEqual(save.call_args.args[1], {"real_ades_validation": {}})
                calibration.assert_not_called()
