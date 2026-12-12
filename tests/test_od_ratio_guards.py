import math
import json
import unittest

from studies.wave2.od import joint_od_turnover as study


class AbsorptionRatioGuardTests(unittest.TestCase):
    def test_both_ratio_denominators_reject_zero_and_nonfinite(self):
        for quantity in ("semimajor-axis", "keyhole-center"):
            for frozen in (0.0, -0.0, math.nan, math.inf, -math.inf):
                with self.subTest(quantity=quantity, frozen=frozen):
                    value, reason = study._absorption_ratio(2.5, frozen, quantity)
                    self.assertIsNone(value)
                    self.assertEqual(reason, f"frozen {quantity} shift is zero or non-finite")
                    self.assertEqual(study._format_absorption_ratio(value), "undefined")
                    name = "kappa_od" if quantity == "semimajor-axis" else "kappa_od_z0"
                    fields = study._absorption_ratio_json_fields(name, value, reason)
                    self.assertIsNone(fields[name])
                    self.assertEqual(fields[f"{name}_reason"], reason)
                    self.assertEqual(fields[f"{name}_unavailable_reason"], reason)

    def test_finite_controls_keep_original_operation_and_format(self):
        controls = ((2.5, -5.0), (-3.0, 7.0), (0.0, 4.0))
        for refit, frozen in controls:
            with self.subTest(refit=refit, frozen=frozen):
                expected = 1.0 - abs(refit) / abs(frozen)
                value, reason = study._absorption_ratio(refit, frozen, "semimajor-axis")
                self.assertEqual(value, expected)
                self.assertIsNone(reason)
                self.assertEqual(study._format_absorption_ratio(value), f"{expected:+.4f}")
                fields = study._absorption_ratio_json_fields("kappa_od", value, reason)
                self.assertEqual(fields, {"kappa_od": float(expected)})

    def test_nonfinite_ratio_results_are_null_with_reason(self):
        cases = ((math.nan, 1.0), (math.inf, 1.0), (1.0, math.ulp(0.0)))
        for refit, frozen in cases:
            with self.subTest(refit=refit, frozen=frozen):
                value, reason = study._absorption_ratio(refit, frozen, "semimajor-axis")
                self.assertIsNone(value)
                self.assertEqual(reason, "absorption ratio is non-finite")
                fields = study._absorption_ratio_json_fields("kappa_od", value, reason)
                self.assertIsNone(fields["kappa_od"])
                self.assertEqual(fields["kappa_od_reason"], reason)

    def test_overflowed_finite_ratio_is_strict_json_null_with_reason(self):
        value, reason = study._absorption_ratio(1.0, math.ulp(0.0), "semimajor-axis")
        record = {
            "delta_a0_frozen_m": math.ulp(0.0),
            "delta_a0_refit_residual_m": 1.0,
            **study._absorption_ratio_json_fields("kappa_od", value, reason),
        }
        study.verify_finite(record)
        decoded = json.loads(json.dumps(record, allow_nan=False))
        self.assertIsNone(decoded["kappa_od"])
        self.assertEqual(decoded["kappa_od_reason"], "absorption ratio is non-finite")

    def test_zero_denominator_transition_record_passes_strict_json(self):
        ratio, reason = study._absorption_ratio(2.0, 0.0, "semimajor-axis")
        transition = {
            "delta_a0_frozen_m": 0.0,
            **study._absorption_ratio_json_fields("kappa_od", ratio, reason),
        }
        study.verify_finite(transition)
        decoded = json.loads(json.dumps(transition, allow_nan=False))
        self.assertEqual(decoded["delta_a0_frozen_m"], 0.0)
        self.assertIsNone(decoded["kappa_od"])
        self.assertEqual(decoded["kappa_od_reason"], reason)
        self.assertEqual(decoded["kappa_od_unavailable_reason"], reason)

    def test_nonfinite_denominator_ratio_is_null_but_raw_payload_fails_closed(self):
        ratio, reason = study._absorption_ratio(2.0, math.nan, "semimajor-axis")
        self.assertIsNone(ratio)
        self.assertEqual(reason, "frozen semimajor-axis shift is zero or non-finite")
        with self.assertRaisesRegex(ValueError, "Non-finite float at root.delta_a0_frozen_m"):
            study.verify_finite({
                "delta_a0_frozen_m": math.nan,
                **study._absorption_ratio_json_fields("kappa_od", ratio, reason),
            })


if __name__ == "__main__":
    unittest.main()
