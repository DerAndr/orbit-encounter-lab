import json
from pathlib import Path
import unittest

from orbit_encounter_lab.everhart27_run import compare_minima


def _event(seconds):
    return {
        "time_tdb": {"epoch_jd": 2451545.0, "offset_days": seconds / 86400.0},
        "minimum_km": 40000.0 + seconds,
    }


class UniqueEventMatchingTests(unittest.TestCase):
    def test_isolated_pair_and_original_unmatched_indices(self):
        result = compare_minima([_event(0), _event(10)],
                                [_event(.25), _event(40)])
        self.assertEqual([(m["scan_index"], m["isolation_index"])
                          for m in result["matched_minima"]], [(0, 0)])
        self.assertAlmostEqual(result["matched_minima"][0]["isolation_minus_scan_s"], .25)
        self.assertEqual(result["unmatched_scan_indices"], [1])
        self.assertEqual(result["unmatched_isolation_indices"], [1])

    def test_two_nearby_pairs_keep_their_indices(self):
        result = compare_minima([_event(0), _event(10)],
                                [_event(.2), _event(10.3)])
        self.assertEqual([(m["scan_index"], m["isolation_index"])
                          for m in result["matched_minima"]], [(0, 0), (1, 1)])
        self.assertEqual(result["unmatched_scan_indices"], [])
        self.assertEqual(result["unmatched_isolation_indices"], [])

    def test_ambiguous_nearby_pairs_remain_unmatched(self):
        result = compare_minima([_event(0), _event(.60)],
                                [_event(.01), _event(.61)])
        self.assertEqual(result["matched_minima"], [])
        self.assertEqual(result["unmatched_scan_indices"], [0, 1])
        self.assertEqual(result["unmatched_isolation_indices"], [0, 1])

    def test_tied_counterparts_are_not_arbitrarily_selected(self):
        result = compare_minima([_event(0), _event(2)], [_event(1)])
        self.assertEqual(result["matched_minima"], [])
        self.assertEqual(result["unmatched_scan_indices"], [0, 1])
        self.assertEqual(result["unmatched_isolation_indices"], [0])

    def test_window_is_inclusive_and_rejects_values_beyond_both_sides(self):
        for delta in (-1.0, -.999999, .999999, 1.0):
            with self.subTest(delta=delta):
                result = compare_minima([_event(0)], [_event(delta)])
                self.assertEqual(len(result["matched_minima"]), 1)
                self.assertEqual(result["matched_minima"][0]["scan_index"], 0)
                self.assertEqual(result["matched_minima"][0]["isolation_index"], 0)
        for delta in (-1.000001, 1.000001):
            with self.subTest(delta=delta):
                result = compare_minima([_event(0)], [_event(delta)])
                self.assertEqual(result["matched_minima"], [])
                self.assertEqual(result["unmatched_scan_indices"], [0])
                self.assertEqual(result["unmatched_isolation_indices"], [0])

    def test_archived_eros_events_keep_all_five_nominal_matches(self):
        archive = Path(__file__).resolve().parents[1] / "docs" / "data" / "everhart27_isolation_eros.json"
        data = json.loads(archive.read_text(encoding="utf-8"))
        comparison = data["runs"][0]["event_locator_comparison"]
        result = compare_minima(comparison["scan"]["minima"],
                                comparison["isolation"]["minima"])
        expected = [(i, i) for i in range(5)]
        self.assertEqual([(m["scan_index"], m["isolation_index"])
                          for m in result["matched_minima"]], expected)
        self.assertEqual(result["unmatched_scan_indices"], [])
        self.assertEqual(result["unmatched_isolation_indices"], [])


if __name__ == "__main__":
    unittest.main()
