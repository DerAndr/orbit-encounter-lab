import math
import unittest
from unittest.mock import patch

import numpy as np

from studies.wave2.od import joint_od_turnover as study


class TdbUtcConversionTests(unittest.TestCase):
    def test_round_trip_on_both_sides_of_leap_transitions(self):
        for boundary, before, after in study._LEAP_SECOND_TRANSITIONS[:2]:
            for offset, expected in ((-2.0, before), (2.0, after)):
                utc = boundary + offset / 86400.0
                tdb = study.utc_to_tdb_jd(utc)
                recovered = study.tdb_to_utc_jd(tdb)
                self.assertEqual(study.leap_seconds_tai_minus_utc(recovered), expected)
                self.assertLessEqual(abs(study.utc_to_tdb_jd(recovered) - tdb), math.ulp(tdb))

    def test_leap_second_gaps_are_rejected_including_start(self):
        for boundary, before, after in study._LEAP_SECOND_TRANSITIONS[:2]:
            gap_start = study._utc_to_tdb_jd_with_offset(boundary, before)
            gap_end = study._utc_to_tdb_jd_with_offset(boundary, after)
            for tdb in (gap_start, (gap_start + gap_end) / 2.0):
                with self.assertRaises(study.UnrepresentableUtcLeapSecondError):
                    study.tdb_to_utc_jd(tdb)
            recovered = study.tdb_to_utc_jd(gap_end)
            self.assertEqual(recovered, boundary)
            self.assertEqual(study.leap_seconds_tai_minus_utc(recovered), after)

    def test_forward_values_preserve_original_operation_order(self):
        for utc in (2453736.5 - 2 / 86400, 2453736.5 + 2 / 86400,
                    2454832.5 - 2 / 86400, 2454832.5 + 2 / 86400):
            offset = study.leap_seconds_tai_minus_utc(utc)
            tt = utc + (offset + 32.184) / 86400.0
            g = math.radians(357.5277233 + 0.9856002831 * (tt - 2451545.0))
            old_value = tt + (0.001657 * math.sin(g) + 0.000014 * math.sin(2.0 * g)) / 86400.0
            self.assertEqual(study.utc_to_tdb_jd(utc), old_value)

    def test_synthetic_optical_and_radar_use_inverse(self):
        obscodes = {code: (0.0, 1.0, 0.0) for code in ("568", "691", "703", "G96", "F51", "E12", "251", "253")}
        with patch.object(study, "station_gcrs_state", return_value=(np.zeros(3), np.zeros(3))):
            for boundary, before, after in study._LEAP_SECOND_TRANSITIONS[:2]:
                for delta, expected in ((-2.0, before), (2.0, after)):
                    desired = study.utc_to_tdb_jd(boundary + delta / 86400.0)
                    epoch = desired + 15.0 / 1440.0
                    rows = study.make_synthetic_apophis_obs(
                        epoch, 0.0, 1, 1, 0.2, obscodes, [-15.0 / 1440.0]
                    )
                    for kind in ("optical", "radar"):
                        row = next(item for item in rows if item["kind"] == kind)
                        self.assertEqual(study.leap_seconds_tai_minus_utc(row["jd_utc"]), expected)
                        self.assertLessEqual(abs(study.utc_to_tdb_jd(row["jd_utc"]) - row["jd_tdb"]), math.ulp(row["jd_tdb"]))


if __name__ == "__main__":
    unittest.main()
