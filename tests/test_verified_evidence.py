import copy
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from k_netflix_originals import load_top10_file, process_top10
from verify_portfolio_evidence import apply_evidence

ROOT = Path(__file__).resolve().parents[1]


class VerificationEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.master = load_top10_file(ROOT / "portfolio_integration/data/master_review.csv")
        self.countries = pd.DataFrame({"country_iso2": ["JP", "FR", "RU"]})
        self.evidence = json.loads((ROOT / "portfolio_integration/evidence/official_verification_2026-09-06.json").read_text(encoding="utf-8"))

    def test_preserve_original_and_withhold_unreviewed_countries(self):
        before = self.master.copy(deep=True)
        master, aliases, availability = apply_evidence(self.master, self.countries, self.evidence)
        pd.testing.assert_frame_equal(self.master, before)
        self.assertEqual(len(aliases), 5)
        self.assertEqual(len(availability), 10)
        self.assertNotIn("RU", set(availability.country_iso2))
        self.assertFalse(master.availability_scope.eq("global").any())

    def test_no_promotion_of_current_titles(self):
        self.assertEqual(len(self.evidence["current_local_titles"]), 15)
        self.assertTrue(all(not row["historical_launch_verified"] for row in self.evidence["current_local_titles"]))

    def test_identity_and_conflict_fail_closed(self):
        wrong = copy.deepcopy(self.evidence)
        wrong["works"][0]["title"] = "Different series"
        with self.assertRaisesRegex(ValueError, "identity conflict"):
            apply_evidence(self.master, self.countries, wrong)
        changed = self.master.astype(object)
        changed.loc[changed.work_id.eq("tmdb-99966-s1"), "netflix_release_date"] = "2022-01-01"
        with self.assertRaisesRegex(ValueError, "Existing review conflict"):
            apply_evidence(changed, self.countries, self.evidence)

    def test_duplicate_evidence_rejected(self):
        wrong = copy.deepcopy(self.evidence)
        wrong["works"].append(wrong["works"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            apply_evidence(self.master, self.countries, wrong)

    def test_json_table_contract_and_country_na_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "rows.json"
            path.write_text('[{"country_iso2":"NA","value":null}]', encoding="utf-8")
            frame = load_top10_file(path)
            self.assertEqual(frame.country_iso2.iloc[0], "NA")
            self.assertTrue(pd.isna(frame.value.iloc[0]))
            path.write_text('{"not":"row array"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "array"):
                load_top10_file(path)

    def test_nonentry_requires_coverage_and_availability(self):
        master, aliases, availability = apply_evidence(self.master, self.countries, self.evidence)
        chart = pd.DataFrame([{"country_iso2": cc, "week": "2022-01-30", "category": "TV",
                               "show_title": "All of Us Are Dead" if cc == "JP" and rank == 1 else f"Other {rank}",
                               "season_title": "All of Us Are Dead: Season 1" if cc == "JP" and rank == 1 else "",
                               "weekly_rank": rank}
                              for cc in ("JP", "FR", "RU") for rank in range(1, 11)])
        panel = process_top10(chart, master, aliases=aliases, countries=self.countries, availability=availability)
        one = panel[panel.work_id.eq("tmdb-99966-s1")].set_index("country_iso2")
        self.assertEqual(one.loc["JP", "first_week_top10"], 1)
        self.assertEqual(one.loc["FR", "first_week_top10"], 0)
        self.assertTrue(pd.isna(one.loc["RU", "first_week_top10"]))


if __name__ == "__main__":
    unittest.main()
