import hashlib
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from build_cultural_distance import DIMS, build, load_hofstede, norm_name
from integrate_portfolio import analyze, load_legacy, migrate_legacy, prepare, proposed_season
from k_netflix_originals import load_top10_file
from test_k_netflix import chart

ROOT = Path(__file__).resolve().parents[1]


def hof_fixture():
    data = pd.DataFrame([
        {"country": "South Korea", "estim": 0, **dict(zip(DIMS, [40, 50, 60, 70, 80, 90]))},
        {"country": "U.S.A.", "estim": 0, **dict(zip(DIMS, [10, 20, 30, 40, 50, 60]))},
        {"country": "France", "estim": 1, **dict(zip(DIMS, [50, 60, 70, 80, 90, 100]))},
    ])
    data["_key"] = data.country.map(norm_name)
    return data


def legacy_fixture():
    return pd.DataFrame([
        dict(tmdb_id=1, country_iso2="US", country_name="United States", show_title="Alpha",
             season_title="Alpha: Season 1", week="2022-01-09", weekly_rank=1,
             tmdb_english_title="Alpha", tmdb_ko_name="알파", tmdb_release_date="2022-01-07",
             tmdb_genres="Drama", original_based="Original", tmdb_local_title="Alpha",
             tmdb_local_title_source="trans_country", title_similarity_score=.8),
        dict(tmdb_id=2, country_iso2="US", country_name="United States", show_title="Beta",
             season_title="Beta: Season 1", week="2022-01-16", weekly_rank=1,
             tmdb_english_title="Beta", tmdb_ko_name="베타", tmdb_release_date="2022-01-07",
             tmdb_genres="Drama", original_based="Adaptation", tmdb_local_title="Beta",
             tmdb_local_title_source="show_title", title_similarity_score=.7),
    ])


def create_source(root):
    root.mkdir()
    raw = pd.DataFrame(chart() + chart(country="KR", hit="Other", season="Other"))
    raw["country_name"] = raw.country_iso2.map({"US": "United States", "KR": "South Korea"})
    # Regression fixture for the previous .xlsx-name/CSV-content bug.
    raw.to_csv(root / "2026-01-07_global_weekly.xlsx", index=False)
    legacy_fixture().to_csv(root / "k_originals_full.csv", index=False)
    hof_fixture().drop(columns="_key").to_csv(root / "Hofstedes Dimensions Data.csv", index=False)


class CultureIntegrationTests(unittest.TestCase):
    def test_formula_uses_entire_hofstede_reference_not_analysis_subset(self):
        hof = hof_fixture()
        countries = pd.DataFrame({"country_iso2": ["KR", "US"], "country_name": ["South Korea", "United States"]})
        result = build(hof, countries).set_index("country_iso2")
        variance = hof[DIMS].var(ddof=1)
        expected = ((hof.loc[1, DIMS].astype(float) - hof.loc[0, DIMS].astype(float))**2 / variance).mean()
        self.assertAlmostEqual(result.loc["US", "cd_kogut_singh"], expected)
        self.assertEqual(result.loc["KR", "cd_kogut_singh"], 0)
        subset = build(hof, countries.iloc[[1]])
        self.assertAlmostEqual(subset.iloc[0].cd_kogut_singh, expected)
        self.assertTrue(subset.cd_z.isna().all())

    def test_proxy_policy_explicit_and_flags_preserved(self):
        countries = pd.DataFrame({"country_iso2": ["GP"], "country_name": ["Guadeloupe"]})
        excluded = build(hof_fixture(), countries)
        self.assertEqual(excluded.iloc[0].hof_match, "territory_proxy_excluded")
        self.assertTrue(pd.isna(excluded.iloc[0].cd_kogut_singh))
        included = build(hof_fixture(), countries, allow_territory_proxy=True)
        self.assertEqual(included.iloc[0].hof_match, "territory_proxy")
        self.assertEqual(included.iloc[0].hof_estim, 1)
        self.assertTrue(pd.notna(included.iloc[0].cd_kogut_singh))

    def test_missing_dimension_does_not_silently_average_five(self):
        hof = hof_fixture()
        hof.loc[1, "pdi"] = np.nan
        countries = pd.DataFrame({"country_iso2": ["US"], "country_name": ["United States"]})
        result = build(hof, countries)
        self.assertTrue(result.cd_kogut_singh.isna().all())
        self.assertEqual(result.iloc[0].hof_match, "incomplete_dims")
        hof.loc[0, "pdi"] = np.nan
        with self.assertRaises(ValueError):
            build(hof, countries)

    def test_duplicate_countries_and_zero_variance_rejected(self):
        hof = hof_fixture()
        countries = pd.DataFrame({"country_iso2": ["US", "US"], "country_name": ["United States"] * 2})
        with self.assertRaises(ValueError):
            build(hof, countries)
        hof["pdi"] = 1
        with self.assertRaises(ValueError):
            build(hof, countries.iloc[:1])

    def test_xlsx_under_csv_name_and_csv_under_xlsx_name(self):
        with tempfile.TemporaryDirectory() as directory:
            wrong_csv = Path(directory) / "renamed.csv"
            shutil.copyfile(ROOT / "examples/k_netflix/demo_panel.xlsx", wrong_csv)
            self.assertEqual(len(load_top10_file(wrong_csv)), 9)
            wrong_xlsx = Path(directory) / "renamed.xlsx"
            pd.DataFrame({"country_iso2": ["NA", "ID"]}).to_csv(wrong_xlsx, index=False)
            self.assertEqual(load_top10_file(wrong_xlsx).country_iso2.tolist(), ["NA", "ID"])


class PortfolioMigrationTests(unittest.TestCase):
    def test_snapshots_not_counted_as_additional_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            legacy = legacy_fixture()
            legacy.to_csv(source / "k_originals_full.csv", index=False)
            legacy.to_csv(source / "smoke_test.csv", index=False)
            all_rows, primary = load_legacy(source)
            self.assertEqual(len(all_rows), 4)
            self.assertEqual(len(primary), 2)
            self.assertIn("smoke_test.csv", primary.iloc[0].all_source_files)

    def test_legacy_flags_scores_and_dates_not_promoted_to_verified_truth(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            legacy_fixture().to_csv(source / "k_originals_full.csv", index=False)
            all_rows, primary = load_legacy(source)
            master, _, _, titles, issues, _, _ = migrate_legacy(all_rows, primary)
            self.assertTrue(master.is_netflix_original.isna().all())
            self.assertTrue(master.netflix_release_date.eq("").all())
            self.assertTrue(master.chart_mapping_verified.eq(0).all())
            self.assertNotIn("title_similarity_score", master)
            self.assertEqual(titles.work_id.tolist(), ["tmdb-1-s1"])
            self.assertTrue(titles.verified.eq(0).all())
            self.assertEqual(issues.iloc[0].reason, "fallback_or_missing_title")

    def test_conflicting_country_titles_are_audited(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            legacy = legacy_fixture()
            legacy.to_csv(source / "k_originals_full.csv", index=False)
            legacy.loc[0, "tmdb_local_title"] = "Another Alpha"
            legacy.to_csv(source / "smoke_test.csv", index=False)
            all_rows, primary = load_legacy(source)
            _, _, _, titles, issues, _, _ = migrate_legacy(all_rows, primary)
            self.assertTrue(titles.empty)
            self.assertIn("conflicting_country_titles", issues.reason.tolist())

    def test_nonstandard_season_labels_require_review(self):
        self.assertEqual(proposed_season("A", "A: Season 2")[0], 2)
        self.assertEqual(proposed_season("A", "A: Limited Series")[0], 1)
        self.assertTrue(pd.isna(proposed_season("A", "A: Class 2")[0]))
        self.assertTrue(pd.isna(proposed_season("A", "A: Part 1")[0]))

    def test_prepare_actual_flow_and_originals_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "source", Path(directory) / "integrated"
            create_source(source)
            before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()}
            report = prepare(source, output)
            self.assertEqual(report["candidate_series"], 2)
            self.assertEqual(report["review_panel_rows"], 4)
            self.assertEqual(report["verified_eligible_series"], 0)
            review = load_top10_file(output / "review/review_panel.csv")
            self.assertTrue(review.first_week_top10.eq("").all())
            self.assertEqual(before, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()})
            with self.assertRaises(FileExistsError):
                prepare(source, output)
            with self.assertRaisesRegex(ValueError, "검증된 연구 대상"):
                analyze(output, skip_similarity=True)

    def test_analyze_after_review_filters_excluded_work_titles(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "source", Path(directory) / "integrated"
            create_source(source)
            prepare(source, output)
            master_path = output / "data/master_review.csv"
            master = load_top10_file(master_path)
            mask = master.tmdb_id.eq(1)
            for column, value in {
                "is_netflix_original": 1, "is_korean_drama": 1,
                "netflix_release_date": "2022-01-07", "eligibility_source": "fixture:verified",
                "release_date_source": "fixture:verified", "availability_scope": "global",
                "chart_mapping_verified": 1, "chart_mapping_source": "fixture:verified",
            }.items():
                master[column] = master[column].astype(object)
                master.loc[mask, column] = value
            master.to_csv(master_path, index=False)
            # Extra title for excluded Beta must not break the subset analysis.
            titles = load_top10_file(output / "data/local_titles_review.csv")
            titles.loc[len(titles)] = ["tmdb-2-s1", "US", "Beta", 0, "fixture"]
            titles.to_csv(output / "data/local_titles_review.csv", index=False)
            self.assertEqual(analyze(output, skip_similarity=True), 0)
            result = load_top10_file(output / "results/research_panel.csv")
            self.assertEqual(len(result), 2)
            self.assertEqual(set(result.work_id), {"tmdb-1-s1"})
            self.assertEqual(result.first_week_top10.sum(), 1)
            metadata = json.loads((output / "results/research_panel.metadata.json").read_text(encoding="utf-8"))
            self.assertTrue(Path(metadata["input_paths"]["local_titles"]).exists())

    @unittest.skipUnless(shutil.which("Rscript"), "Rscript is not installed/on PATH")
    def test_r_script_parses(self):
        path = str(ROOT / "h2_cultural_distance.R").replace("\\", "/")
        completed = subprocess.run(["Rscript", "-e", f"parse(file='{path}')"], capture_output=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
