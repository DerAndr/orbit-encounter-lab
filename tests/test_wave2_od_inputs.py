import json
from pathlib import Path
import unittest

from studies.wave2.od.inputs import DATA, verify_fixtures


ROOT = Path(__file__).resolve().parents[1]


class OrbitDeterminationInputTests(unittest.TestCase):
    def test_frozen_ades_inputs_match_published_source_digests(self):
        manifest = verify_fixtures()
        archive = json.loads((ROOT / "docs/data/wave2-studies.json").read_text(encoding="utf-8"))
        for name, count in (("2026_OS_ades.json", 12), ("2013_GM3_ades.json", 63)):
            self.assertEqual(manifest[name], archive["ades_input_sha256"][name])
            records = json.loads((DATA / name).read_text(encoding="utf-8"))[0]["ADES_DF"]
            self.assertEqual(len(records), count)
            self.assertTrue(all(record["Obstype"] == "optical" for record in records))
