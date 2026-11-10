import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from k_netflix_originals import (
    MASTER_REQUIRED, add_presence_columns, build_panel, load_top10_file,
    match_charts, merge_controls, normalize, prepare_charts, prepare_master,
    process_top10, week_ending, write_outputs,
)
from k_netflix_enrichment import (
    ResearchAPI, add_gpt_semantic_similarity, add_semantic_similarity,
    collect_master, collect_naver_evidence, enrich_with_local_titles,
)
from k_netflix_model import fit_mixed_logit


ROOT = Path(__file__).resolve().parents[1]


def work(work_id="a", tmdb_id=1, title="Alpha", release="2022-01-07", **extra):
    row = dict(
        work_id=work_id, tmdb_id=tmdb_id, season_number=1,
        tmdb_english_title=title, tmdb_ko_name="한국 " + title,
        netflix_release_date=release, is_netflix_original=1, is_korean_drama=1,
        eligibility_source="fixture:eligibility", release_date_source="fixture:release",
        availability_scope="global", chart_mapping_verified=1,
        chart_mapping_source="fixture:reviewed_titles",
    )
    row.update(extra)
    return row


def chart(country="US", week="2022-01-09", hit="Alpha", season="Alpha: Season 1", complete=True):
    return [dict(country_iso2=country, week=week, category="TV", weekly_rank=i,
                 show_title=hit if i == 1 else f"Other {i}",
                 season_title=season if i == 1 else f"Other {i}: Season 1")
            for i in range(1, 11 if complete else 4)]


class PanelTests(unittest.TestCase):
    def test_population_includes_never_charted_work_and_all_chart_countries(self):
        master = pd.DataFrame([work(), work("b", 2, "Beta")])
        raw = pd.DataFrame(chart() + chart("JP", hit="Other", season="Other: Season 1")
                           + chart("ID") + chart("KR"))
        result = process_top10(raw, master).set_index(["work_id", "country_iso2"])
        self.assertEqual(len(result), 8)
        self.assertEqual(result.loc[("a", "US"), "first_week_top10"], 1)
        self.assertEqual(result.loc[("a", "JP"), "first_week_top10"], 0)
        self.assertEqual(result.loc[("b", "US"), "first_week_top10"], 0)
        self.assertEqual(result.loc[("b", "JP"), "first_week_top10"], 0)
        wide = add_presence_columns(result.reset_index())
        self.assertIn("ID", wide.columns)
        self.assertIn("KR", wide.columns)

    def test_later_entry_does_not_become_first_week_success(self):
        raw = pd.DataFrame(chart(hit="Other", season="Other") +
                           chart(week="2022-01-16"))
        result = process_top10(raw, pd.DataFrame([work()])).iloc[0]
        self.assertEqual(result.first_week_top10, 0)
        self.assertEqual(result.ever_top10_observed, 1)
        self.assertEqual(result.first_observed_top10_week, pd.Timestamp("2022-01-16"))

    def test_missing_and_partial_charts_preserve_na_but_positive_is_observable(self):
        raw = pd.DataFrame(chart(complete=False) + chart("JP", hit="Other", season="Other", complete=False))
        countries = pd.DataFrame({"country_iso2": ["US", "JP", "BR"]})
        panel = process_top10(raw, pd.DataFrame([work()]), countries=countries).set_index("country_iso2")
        self.assertEqual(panel.loc["US", "first_week_top10"], 1)
        self.assertTrue(pd.isna(panel.loc["JP", "first_week_top10"]))
        self.assertTrue(pd.isna(panel.loc["BR", "first_week_top10"]))
        self.assertTrue(pd.isna(add_presence_columns(panel.reset_index()).iloc[0]["JP"]))

    def test_year_end_release_uses_next_year_chart(self):
        raw = pd.DataFrame(chart(week="2026-01-04"))
        panel = process_top10(raw, pd.DataFrame([work(release="2025-12-31")]))
        self.assertEqual(panel.iloc[0].first_week_top10, 1)
        self.assertEqual(panel.iloc[0].exposure_days, 5)
        self.assertEqual(panel.iloc[0].release_year, 2025)

    def test_week_boundary_monday_sunday(self):
        d = pd.Series(pd.to_datetime(["2025-12-29", "2026-01-04", "2026-01-05"]))
        self.assertEqual(week_ending(d).dt.strftime("%Y-%m-%d").tolist(),
                         ["2026-01-04", "2026-01-04", "2026-01-11"])

    def test_local_release_override_and_not_available(self):
        raw = pd.DataFrame(chart() + chart("JP", week="2022-01-16"))
        avail = pd.DataFrame([
            dict(work_id="a", country_iso2="US", available=0, country_release_date="", source="fixture:no"),
            dict(work_id="a", country_iso2="JP", available=1, country_release_date="2022-01-14", source="fixture:yes"),
        ])
        panel = process_top10(raw, pd.DataFrame([work()]), availability=avail).set_index("country_iso2")
        self.assertTrue(pd.isna(panel.loc["US", "first_week_top10"]))
        self.assertEqual(panel.loc["JP", "first_week_top10"], 1)
        self.assertEqual(panel.loc["JP", "first_week"], pd.Timestamp("2022-01-16"))

    def test_unknown_availability_and_mapping_never_fabricate_zero(self):
        raw = pd.DataFrame(chart(hit="Other", season="Other"))
        master = pd.DataFrame([work(availability_scope="country"),
                               work("b", 2, "Beta", chart_mapping_verified=0)])
        panel = process_top10(raw, master)
        self.assertTrue(panel.first_week_top10.isna().all())
        self.assertEqual(set(panel.outcome_status), {"availability_unknown", "title_mapping_unverified"})

    def test_unverified_and_out_of_cohort_master_are_audited(self):
        raw = pd.DataFrame([work(), work("b", 2, "Beta", is_netflix_original=""),
                            work("c", 3, "Gamma", release="2021-01-01"),
                            work("d", 4, "Delta", eligibility_source=""),
                            work("e", 5, "Epsilon", is_korean_drama=0)])
        included, audit = prepare_master(raw)
        self.assertEqual(included.work_id.tolist(), ["a"])
        self.assertEqual(audit.sample_eligible.sum(), 1)
        self.assertIn("release_outside_cohort", audit.iloc[2].exclusion_reason)

    def test_invalid_dates_and_duplicate_master_fail(self):
        for rows in ([work(release="2022-99-99")], [work(), work()]):
            with self.assertRaises(ValueError):
                prepare_master(pd.DataFrame(rows))

    def test_chart_validation_global_movies_and_duplicate_ranks(self):
        raw = pd.DataFrame(chart())
        with self.assertRaises(ValueError):
            prepare_charts(raw.drop(columns="country_iso2"))
        bad = raw.copy()
        bad["week"] = "2022-01-10"
        with self.assertRaises(ValueError):
            prepare_charts(bad)
        bad = raw.copy()
        bad.loc[1, "weekly_rank"] = 1
        with self.assertRaises(ValueError):
            prepare_charts(bad)
        movies = raw.copy()
        movies["category"] = "Films"
        clean, _ = prepare_charts(pd.concat([raw, movies]))
        self.assertEqual(len(clean), 10)

    def test_chart_duplicates_dont_fake_completeness(self):
        raw = pd.DataFrame(chart(complete=False))
        clean, coverage = prepare_charts(pd.concat([raw, raw, raw, raw]))
        self.assertEqual(len(clean), 3)
        self.assertFalse(coverage.iloc[0].chart_complete)

    def test_seasons_are_not_collapsed(self):
        master = pd.DataFrame([work(), work("a2", 1, season_number=2)])
        raw, _ = prepare_charts(pd.DataFrame(chart(season="Alpha: Season 2")))
        matched, _ = match_charts(raw, master)
        self.assertEqual(matched.work_id.tolist(), ["a2"])

    def test_ambiguous_matching_cannot_create_false_zero(self):
        panel = process_top10(pd.DataFrame(chart()), pd.DataFrame([work(), work("b", 2)]))
        self.assertTrue(panel.first_week_top10.isna().all())
        self.assertEqual(set(panel.outcome_status), {"ambiguous_title_match"})

    def test_verified_availability_requires_date_and_source(self):
        avail = pd.DataFrame([dict(work_id="a", country_iso2="US", available=1,
                                   country_release_date="", source="fixture")])
        with self.assertRaises(ValueError):
            process_top10(pd.DataFrame(chart()), pd.DataFrame([work()]), availability=avail)

    def test_season_collection_includes_new_season_of_older_series(self):
        api = Mock()
        api.tmdb.side_effect = [
            {"results": [{"id": 1}], "total_pages": 1},
            {"original_language": "ko", "origin_country": ["KR"], "name": "Alpha",
             "original_name": "알파", "first_air_date": "2020-01-01",
             "seasons": [{"season_number": 1, "air_date": "2020-01-01"},
                         {"season_number": 2, "air_date": "2023-01-01"}]},
        ]
        result = collect_master(api, unit="season")
        self.assertEqual(result.season_number.tolist(), [2])
        self.assertNotIn("first_air_date.gte", api.tmdb.call_args_list[0].kwargs)

    def test_title_alias_and_ambiguity_are_explicit(self):
        raw, _ = prepare_charts(pd.DataFrame(chart(hit="Different", season="Limited Series")))
        aliases = pd.DataFrame([dict(work_id="a", show_title="Different",
                                     season_title="Limited Series", source="fixture")])
        matched, _ = match_charts(raw, pd.DataFrame([work()]), aliases)
        self.assertEqual(matched.work_id.tolist(), ["a"])
        raw, _ = prepare_charts(pd.DataFrame(chart()))
        matched, audit = match_charts(raw, pd.DataFrame([work(), work("b", 2)]))
        self.assertTrue(matched.empty)
        self.assertIn("ambiguous", audit.match_status.tolist())

    def test_inputs_not_mutated_and_unicode_survives(self):
        raw, master = pd.DataFrame(chart()), pd.DataFrame([work()])
        expected = raw.copy(deep=True)
        process_top10(raw, master)
        pd.testing.assert_frame_equal(raw, expected)
        self.assertEqual(normalize(" 오징어 게임! "), "오징어게임")
        self.assertEqual(normalize(None), "")

    def test_namibia_csv_country_not_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "countries.csv"
            pd.DataFrame({"country_iso2": ["NA", "ID"]}).to_csv(path, index=False)
            self.assertEqual(load_top10_file(path).country_iso2.tolist(), ["NA", "ID"])


class EnrichmentTests(unittest.TestCase):
    def setUp(self):
        self.panel = process_top10(pd.DataFrame(chart()), pd.DataFrame([work()]))

    def test_missing_titles_not_replaced_by_english(self):
        result = enrich_with_local_titles(self.panel)
        self.assertTrue(result.tmdb_local_title.isna().all())
        result = add_semantic_similarity(result)
        self.assertTrue(result.title_similarity_score.isna().all())

    def test_tmdb_language_name_is_not_title_and_conflicts_stay_missing(self):
        api = Mock()
        api.tmdb.side_effect = [
            {"results": []},
            {"translations": [{"iso_3166_1": "US", "name": "English", "data": {"name": ""}}]},
        ]
        self.assertTrue(enrich_with_local_titles(self.panel, api).tmdb_local_title.isna().all())
        api.tmdb.side_effect = [
            {"results": [{"iso_3166_1": "US", "title": "One"}]},
            {"translations": [{"iso_3166_1": "US", "data": {"name": "Two"}}]},
        ]
        result = enrich_with_local_titles(self.panel, api)
        self.assertEqual(result.iloc[0].local_title_status, "ambiguous_tmdb_titles")

    def test_verified_local_title_overrides_candidate(self):
        api = Mock()
        api.tmdb.side_effect = [{"results": []}, {"translations": [
            {"iso_3166_1": "US", "data": {"name": "Candidate"}}]}]
        titles = pd.DataFrame([dict(work_id="a", country_iso2="US", local_title="Verified",
                                    verified=1, source="fixture:netflix")])
        result = enrich_with_local_titles(self.panel, api, titles).iloc[0]
        self.assertEqual(result.tmdb_local_title, "Verified")
        self.assertEqual(result.local_title_verified, 1)

    def test_similarity_deduplicates_and_preserves_missing(self):
        df = pd.DataFrame({"tmdb_ko_name": ["K", "K", "K", ""],
                           "tmdb_local_title": ["L", "L", None, "L"]})
        model = Mock()
        model.encode.return_value = np.array([[1., 0.], [0., 1.]])
        result = add_semantic_similarity(df, model=model)
        self.assertEqual(model.encode.call_args.args[0], ["K", "L"])
        self.assertEqual(result.title_similarity_score.iloc[:2].tolist(), [0, 0])
        self.assertTrue(result.title_similarity_score.iloc[2:].isna().all())

    def test_gpt_missing_key_failure_and_duplicate_cache(self):
        df = pd.DataFrame({"tmdb_ko_name": ["K", "K"], "tmdb_local_title": ["L", "L"]})
        with tempfile.TemporaryDirectory() as directory:
            api = ResearchAPI(directory)
            with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
                self.assertTrue(add_gpt_semantic_similarity(df, api).gpt_semantic_similarity.isna().all())
            client = Mock()
            client.responses.create.return_value = SimpleNamespace(
                status="completed", output_text='{"score":0.8,"reasoning":"test"}')
            scored = add_gpt_semantic_similarity(df, api, client=client)
            self.assertEqual(scored.gpt_semantic_similarity.tolist(), [.8, .8])
            self.assertEqual(client.responses.create.call_count, 1)
            add_gpt_semantic_similarity(df, api, client=client)
            self.assertEqual(client.responses.create.call_count, 1)
            client.responses.create.side_effect = RuntimeError("mock failure")
            failed = add_gpt_semantic_similarity(df, api, model_name="other", client=client)
            self.assertTrue(failed.gpt_semantic_similarity.isna().all())
            self.assertEqual(set(failed.gpt_status), {"failed"})

    def test_out_of_range_gpt_is_missing_not_clipped(self):
        df = pd.DataFrame({"tmdb_ko_name": ["K"], "tmdb_local_title": ["L"]})
        with tempfile.TemporaryDirectory() as directory:
            client = Mock()
            client.responses.create.return_value = SimpleNamespace(
                status="completed", output_text='{"score":4,"reasoning":"test"}')
            result = add_gpt_semantic_similarity(df, ResearchAPI(directory), client=client)
            self.assertTrue(pd.isna(result.iloc[0].gpt_semantic_similarity))

    def test_controls_no_postrelease_leakage(self):
        controls = pd.DataFrame([dict(country_iso2="US", year=2022, netflix_users=100,
            netflix_users_source="fixture", netflix_users_as_of="2022-12-31",
            cultural_distance=.3, cultural_distance_source="fixture",
            cultural_distance_as_of="2021-12-31", cultural_distance_method="fixture:theory")])
        result = merge_controls(self.panel, controls, "country").iloc[0]
        self.assertTrue(pd.isna(result.netflix_users))
        self.assertEqual(result.netflix_users_reported, 100)
        self.assertEqual(result.cultural_distance, .3)
        controls["year"] = 2023
        result = merge_controls(self.panel, controls, "country").iloc[0]
        self.assertTrue(pd.isna(result.cultural_distance))

    def test_http_retry_cache_and_no_secret_in_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Mock()
            session.get.side_effect = [
                SimpleNamespace(status_code=429, headers={"Retry-After": "0"}),
                SimpleNamespace(status_code=200, json=lambda: {"results": []}),
            ]
            api = ResearchAPI(directory, session=session)
            with patch("k_netflix_enrichment.time.sleep"):
                api.get("https://example.test/api", {"page": 1}, auth_params={"api_key": "secret-test"})
            api.get("https://example.test/api", {"page": 1}, auth_params={"api_key": "secret-test"})
            self.assertEqual(session.get.call_count, 2)
            for path in Path(directory).iterdir():
                self.assertNotIn("secret-test", path.read_text())
            session.get.side_effect = None
            session.get.return_value = SimpleNamespace(status_code=401)
            with self.assertRaises(RuntimeError):
                api.get("https://example.test/unauthorized")

    def test_discovery_is_candidate_not_confirmed_original(self):
        api = Mock()
        api.tmdb.side_effect = [
            {"results": [{"id": 1}], "total_pages": 1},
            {"original_language": "ko", "origin_country": ["KR"], "name": "Alpha",
             "original_name": "알파", "first_air_date": "2022-01-07", "genres": [],
             "seasons": [{"season_number": 1, "air_date": "2022-01-07"}]},
        ]
        candidates = collect_master(api)
        self.assertEqual(candidates.iloc[0].verification_status, "needs_review")
        self.assertEqual(candidates.iloc[0].netflix_release_date, "")
        eligible, _ = prepare_master(candidates)
        self.assertTrue(eligible.empty)

    def test_discovery_failure_does_not_return_partial_sample(self):
        api = Mock()
        api.tmdb.side_effect = [
            {"results": [{"id": 1}], "total_pages": 2},
            {"original_language": "ko", "origin_country": ["KR"], "name": "Alpha",
             "first_air_date": "2022-01-07"},
            RuntimeError("page two failed"),
        ]
        with self.assertRaises(RuntimeError):
            collect_master(api)

    def test_naver_stores_evidence_without_verifying(self):
        api = Mock()
        api.get.return_value = {"items": [{"title": "<b>Article</b>", "description": "A &amp; B",
                                          "originallink": "https://example.test/article"}]}
        with patch.dict(os.environ, {"NAVER_CLIENT_ID": "id", "NAVER_CLIENT_SECRET": "secret"}):
            evidence = collect_naver_evidence(self.panel, api)
        self.assertEqual(evidence.iloc[0].title, "Article")
        self.assertEqual(evidence.iloc[0].verification_status, "needs_review")
        self.assertEqual(evidence.iloc[0].description, "A & B")


class ModelAndCLITests(unittest.TestCase):
    def test_mixed_model_fits_crossed_effects_and_interaction(self):
        rng = np.random.default_rng(42)
        rows = []
        distances = rng.uniform(0, 3, 8)
        for c in range(8):
            for w in range(16):
                rows.append(dict(work_id=str(w), tmdb_id=w + 1, country_iso2=f"C{c}",
                                 release_year=2022, local_title_verified=1,
                                 first_week_top10=int(rng.random() < .5),
                                 title_similarity_score=rng.uniform(-.2, 1),
                                 cultural_distance=distances[c]))
        panel = pd.DataFrame(rows)
        tables, metadata = fit_mixed_logit(panel, [])
        self.assertEqual(metadata["model_status"], "converged")
        self.assertEqual(set(tables["model_variance"]["group"]), {"country", "work"})
        self.assertIn("title_similarity_score_z:cultural_distance_z",
                      tables["model_fixed_effects"].term.tolist())
        self.assertEqual(metadata["model_rows"], 128)

    def test_model_rejects_single_class(self):
        panel = pd.DataFrame([dict(work_id="a", tmdb_id=1, country_iso2="US", release_year=2022,
                                   local_title_verified=1, first_week_top10=1,
                                   title_similarity_score=.8, cultural_distance=.3)])
        with self.assertRaisesRegex(ValueError, "0.*1"):
            fit_mixed_logit(panel, [])

    def test_real_xlsx_and_csv_outputs_preserve_missing(self):
        df = pd.DataFrame({"work_id": ["a", "b"], "first_week_top10": pd.array([0, pd.NA], dtype="Int64")})
        with tempfile.TemporaryDirectory() as directory:
            xlsx = Path(directory) / "panel.xlsx"
            write_outputs(df, {"audit": df}, xlsx, {"rows": 2})
            self.assertEqual(xlsx.read_bytes()[:2], b"PK")
            actual = pd.read_excel(xlsx)
            self.assertEqual(actual.iloc[0].first_week_top10, 0)
            self.assertTrue(pd.isna(actual.iloc[1].first_week_top10))
            with pd.ExcelFile(xlsx) as workbook:
                self.assertEqual(workbook.sheet_names, ["panel", "audit"])
            csv = Path(directory) / "panel.csv"
            write_outputs(df, {"audit": df}, csv, {"rows": 2})
            self.assertTrue((Path(directory) / "panel_audit.csv").exists())
            self.assertEqual(json.loads(csv.with_suffix(".metadata.json").read_text())["rows"], 2)

    def test_cli_offline_without_api_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            pd.DataFrame([work(), work("b", 2, "Beta")]).to_csv(directory / "master.csv", index=False)
            pd.DataFrame(chart() + chart("JP", hit="Other", season="Other")).to_csv(
                directory / "charts.csv", index=False)
            env = {k: v for k, v in os.environ.items()
                   if k not in ("TMDB_API_KEY", "OPENAI_API_KEY", "NAVER_CLIENT_ID", "NAVER_CLIENT_SECRET")}
            completed = subprocess.run([
                sys.executable, str(ROOT / "k_netflix_originals.py"),
                "--master", str(directory / "master.csv"), "--input", str(directory / "charts.csv"),
                "--output", str(directory / "panel.xlsx"), "--skip-similarity",
            ], env=env, capture_output=True)
            self.assertEqual(completed.returncode, 0, completed.stderr.decode(errors="replace"))
            panel = pd.read_excel(directory / "panel.xlsx")
            self.assertEqual(len(panel), 4)
            self.assertEqual(panel.first_week_top10.sum(), 1)
            self.assertTrue(panel.title_similarity_score.isna().all())

    def test_cli_missing_input_returns_nonzero(self):
        completed = subprocess.run([sys.executable, str(ROOT / "k_netflix_originals.py")],
                                   capture_output=True)
        self.assertNotEqual(completed.returncode, 0)


if __name__ == "__main__":
    unittest.main()
