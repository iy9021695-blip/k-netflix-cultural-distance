"""기존 포트폴리오를 새 연구 파이프라인의 입력·출처·검토 자료로 통합한다.

prepare는 읽기 가능한 원자료로 새 출력 폴더를 만든다. 기존 검토 파일은 덮어쓰지 않는다.
analyze는 검토된 입력으로 k_netflix_originals.py를 실행한다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from build_cultural_distance import build, load_hofstede
from k_netflix_originals import (
    MASTER_REQUIRED, country_codes, load_top10_file, prepare_charts, prepare_master,
    require_columns, text_value, unique_rows, write_table,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT.parent / "포트폴리오"
DEFAULT_OUTPUT = ROOT / "portfolio_integration"
LEGACY_FILES = [
    "k_originals_full.csv", "k_originals_final_with_korean_title.csv",
    "smoke_gpt.csv", "smoke_luna.csv", "smoke_test.csv",
]
logger = logging.getLogger(__name__)


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def source_inventory(source):
    records = []
    roles = {
        "2026-01-07_global_weekly.xlsx": "weekly_chart_source",
        "Hofstedes Dimensions Data.csv": "cultural_dimensions_source",
        "cultural_distance_by_country.csv": "legacy_distance_validation",
        "k_netflix_originals.py": "legacy_collector_reference",
        "build_cultural_distance.py": "legacy_distance_method_reference",
        "h2_cultural_distance.R": "legacy_top5_model_reference",
    }
    for path in sorted(source.iterdir()):
        if not path.is_file():
            continue
        role = roles.get(path.name, "legacy_snapshot" if path.name in LEGACY_FILES else "reference_document")
        item = dict(file=path.name, path=str(path.resolve()), role=role, bytes=path.stat().st_size)
        if getattr(path.stat(), "st_file_attributes", 0) & 0x400000:
            item.update(status="onedrive_online_only", sha256=None)
        else:
            try:
                item.update(status="available", sha256=digest(path))
            except OSError as exc:
                item.update(status="unreadable", sha256=None, error=type(exc).__name__)
        records.append(item)
    return records


def load_legacy(source):
    frames = []
    for priority, name in enumerate(LEGACY_FILES):
        path = source / name
        if not path.exists():
            continue
        frame = load_top10_file(path)
        require_columns(frame, ["tmdb_id", "country_iso2", "show_title", "season_title",
                                "tmdb_english_title", "tmdb_ko_name", "tmdb_release_date"], name)
        frame = frame.copy()
        frame["tmdb_id"] = pd.to_numeric(frame.tmdb_id, errors="raise").astype("Int64")
        frame["country_iso2"] = country_codes(frame.country_iso2)
        frame["source_file"] = name
        frame["source_path"] = str(path.resolve())
        frame["source_row"] = np.arange(2, len(frame) + 2)
        frame["_priority"] = priority
        frames.append(frame)
    if not frames:
        raise ValueError("포트폴리오에 기존 수집 결과 CSV가 없습니다.")
    all_rows = pd.concat(frames, ignore_index=True).sort_values(["_priority", "source_row"])
    # smoke 파일은 보완/차이 검토용. 같은 관측을 새 표본처럼 추가하지 않는다.
    keys = ["tmdb_id", "country_iso2", "show_title", "season_title", "week"]
    require_columns(all_rows, keys, "기존 결과")
    primary = all_rows.drop_duplicates(keys).copy()
    provenance = all_rows.groupby(keys, as_index=False).agg(
        all_source_files=("source_file", lambda s: "; ".join(dict.fromkeys(s))))
    primary = primary.merge(provenance, on=keys, how="left", validate="one_to_one")
    return all_rows, primary.drop(columns="_priority")


def proposed_season(show_title, season_title):
    label = text_value(season_title)
    if not label or label == text_value(show_title):
        return 1, "unlabelled_first_season_candidate"
    match = re.search(r"\bSeason\s+(\d+)\b", label, re.I)
    if match:
        return int(match.group(1)), "season_label_candidate"
    if re.search(r"\bLimited Series\b", label, re.I):
        return 1, "limited_series_candidate"
    # Class/Part/New Blood가 TMDB 시즌 번호와 같다는 가정은 하지 않는다.
    return pd.NA, "nonstandard_label_requires_review"


def migrate_legacy(all_rows, primary):
    masters, conflicts = [], []
    for tmdb_id, group in all_rows.groupby("tmdb_id", sort=True):
        row = dict.fromkeys(MASTER_REQUIRED, "")
        row.update(work_id=f"tmdb-{int(tmdb_id)}-s1", tmdb_id=int(tmdb_id), season_number=1,
                   is_netflix_original=pd.NA, is_korean_drama=pd.NA,
                   chart_mapping_verified=0, verification_status="needs_review",
                   sample_completeness="legacy_chart_hits_only",
                   legacy_source_files="; ".join(dict.fromkeys(group.source_file)))
        for column in ["tmdb_english_title", "tmdb_ko_name", "tmdb_release_date", "tmdb_genres", "original_based"]:
            if column not in group:
                continue
            values = list(dict.fromkeys(group[column].map(text_value)))
            values = [v for v in values if v]
            destination = "legacy_original_based" if column == "original_based" else column
            row[destination] = values[0] if values else ""
            if len(values) > 1:
                conflicts.append(dict(tmdb_id=tmdb_id, field=column,
                                      candidates=json.dumps(values, ensure_ascii=False),
                                      status="review_conflicting_metadata"))
                if column == "tmdb_release_date":
                    row[destination] = ""
        row["candidate_source"] = f"https://www.themoviedb.org/tv/{int(tmdb_id)}"
        row["tmdb_release_date_note"] = "series air date candidate, not verified Netflix release date"
        masters.append(row)
    master = pd.DataFrame(masters)
    unique_rows(master, ["work_id"], "이관 마스터")
    labels = primary[["tmdb_id", "show_title", "season_title"]].drop_duplicates().copy()
    proposed = [proposed_season(r.show_title, r.season_title) for r in labels.itertuples()]
    labels["proposed_season_number"] = pd.array([v[0] for v in proposed], dtype="Int64")
    labels["mapping_status"] = [v[1] for v in proposed]
    labels["work_id"] = [
        f"tmdb-{int(r.tmdb_id)}-s{int(r.proposed_season_number)}"
        if pd.notna(r.proposed_season_number) else ""
        for r in labels.itertuples()
    ]
    known_first = labels.loc[labels.proposed_season_number.eq(1).fillna(False)].copy()
    aliases = known_first[["work_id", "show_title", "season_title"]].drop_duplicates()
    aliases["source"] = "legacy CSV title spelling; manual mapping review required"
    aliases["verified"] = 0

    # 첫 시즌으로 대응 가능한 관측만 s1 검토 패널에 붙인다.
    mapped = primary.merge(known_first[["tmdb_id", "show_title", "season_title", "work_id"]],
                           on=["tmdb_id", "show_title", "season_title"], how="inner",
                           validate="many_to_one")
    observations = mapped.groupby(["work_id", "country_iso2"], as_index=False).agg(
        legacy_first_observed_top10_week=("week", "min"))
    title_rows, title_audit = [], []
    every_mapped = all_rows.merge(
        known_first[["tmdb_id", "show_title", "season_title", "work_id"]],
        on=["tmdb_id", "show_title", "season_title"], how="inner", validate="many_to_one")
    require_columns(every_mapped, ["tmdb_local_title", "tmdb_local_title_source"], "기존 현지 제목")
    # score 자체가 아니라 실제 국가별 제목 후보만 이관한다.
    for keys, group in every_mapped.groupby(["work_id", "country_iso2"], sort=True):
        eligible = group.loc[group.tmdb_local_title_source.isin(["trans_country", "alt_country"])]
        titles = sorted({text_value(v) for v in eligible.tmdb_local_title if text_value(v)})
        if len(titles) == 1:
            first = eligible.loc[eligible.tmdb_local_title.map(text_value).eq(titles[0])].iloc[0]
            title_rows.append(dict(work_id=keys[0], country_iso2=keys[1],
                                   local_title=titles[0], verified=0,
                                   source=f"{first.source_path}#row={int(first.source_row)}"))
        else:
            title_audit.append(dict(work_id=keys[0], country_iso2=keys[1],
                                    reason="conflicting_country_titles" if titles else "fallback_or_missing_title",
                                    candidates=json.dumps(titles, ensure_ascii=False)))
    local_titles = pd.DataFrame(title_rows, columns=["work_id", "country_iso2", "local_title", "verified", "source"])
    title_issues = pd.DataFrame(title_audit, columns=["work_id", "country_iso2", "reason", "candidates"])
    metadata_issues = pd.DataFrame(conflicts, columns=["tmdb_id", "field", "candidates", "status"])
    return master, labels, aliases, local_titles, title_issues, metadata_issues, observations


def compare_snapshots(all_rows):
    keys = ["tmdb_id", "country_iso2", "show_title", "season_title", "week"]
    rows = []
    fields = [c for c in ["tmdb_local_title", "tmdb_local_title_source", "title_similarity_score",
                         "translation_type_score", "original_based"] if c in all_rows]
    for values, group in all_rows.groupby(keys, sort=False):
        if group.source_file.nunique() < 2:
            continue
        for field in fields:
            candidates = group[field].map(text_value)
            if candidates[candidates.ne("")].nunique() > 1:
                rows.append({**dict(zip(keys, values)), "field": field,
                             "values_by_source": json.dumps(dict(zip(group.source_file, candidates)), ensure_ascii=False)})
    return pd.DataFrame(rows, columns=keys + ["field", "values_by_source"])


def country_control_template(distances, year_start, year_end, source):
    rows = []
    for year in range(year_start, year_end + 1):
        for item in distances.to_dict("records"):
            rows.append(dict(
                country_iso2=item["country_iso2"], year=year,
                netflix_users=pd.NA, netflix_users_source="", netflix_users_as_of="",
                cultural_distance=item["cd_kogut_singh"],
                cultural_distance_source=str(source.resolve()),
                cultural_distance_as_of="", cultural_distance_method=item["cultural_distance_method"],
                hof_match=item["hof_match"], hof_estim=item["hof_estim"],
                review_note="verify dimension data reference date; supply country Netflix users",
            ))
    return pd.DataFrame(rows)


def work_control_template(master):
    result = master[["work_id"]].copy()
    for metric in ["is_series", "actor_recognition", "director_recognition"]:
        result[metric] = pd.NA
        result[metric + "_source"] = ""
        result[metric + "_as_of"] = ""
    return result


def prepare(source, output, year_start=2022, year_end=2025, allow_territory_proxy=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    if not source.is_dir():
        raise ValueError(f"포트폴리오 폴더가 없습니다: {source}")
    if year_start > year_end:
        raise ValueError("시작 연도는 종료 연도 이하여야 합니다.")
    if output.exists():
        raise FileExistsError(f"검토 내용 보존을 위해 기존 폴더에 재생성하지 않습니다: {output}")
    if output == source or source in output.parents:
        raise ValueError("생성물은 원본 포트폴리오 밖의 별도 폴더에 저장하세요.")
    output.parent.mkdir(parents=True, exist_ok=True)
    inventory = source_inventory(source)
    logger.info("국가별 원본 차트를 읽습니다 (대용량 Excel).")
    raw = load_top10_file(source / "2026-01-07_global_weekly.xlsx")
    charts, coverage = prepare_charts(raw)
    require_columns(raw, ["country_name"], "국가 차트")
    names = raw.loc[raw.category.eq("TV"), ["country_iso2", "country_name", "week"]].copy()
    names["country_iso2"] = country_codes(names.country_iso2)
    countries = names.sort_values("week").drop_duplicates("country_iso2", keep="last")[
        ["country_iso2", "country_name"]].sort_values("country_iso2")
    unique_rows(countries, ["country_iso2"], "원본 국가 목록")
    charts = charts.merge(countries, on="country_iso2", validate="many_to_one")
    all_rows, primary = load_legacy(source)
    master, labels, aliases, titles, title_issues, conflicts, observations = migrate_legacy(all_rows, primary)
    _, master_audit = prepare_master(master, year_start, year_end)
    logger.info("기존 %d관측 → %d개 작품 후보, %d개 국가.", len(primary), len(master), len(countries))
    hof = load_hofstede(source / "Hofstedes Dimensions Data.csv")
    distances = build(hof, countries, allow_territory_proxy)
    # 기존 결과를 같은 proxy 정책으로 재현해서 계산 이관 자체를 검증한다.
    reference_reproduction = build(hof, countries, allow_territory_proxy=True)
    comparison = pd.DataFrame()
    old_path = source / "cultural_distance_by_country.csv"
    if old_path.exists():
        old = load_top10_file(old_path)
        unique_rows(old, ["country_iso2"], "기존 문화적 거리")
        comparison = old[["country_iso2", "cd_kogut_singh"]].merge(
            reference_reproduction[["country_iso2", "cd_kogut_singh"]],
            on="country_iso2", how="outer", suffixes=("_legacy", "_recomputed"), validate="one_to_one")
        for name in ["cd_kogut_singh_legacy", "cd_kogut_singh_recomputed"]:
            comparison[name] = pd.to_numeric(comparison[name], errors="coerce")
        comparison["absolute_difference"] = (comparison.cd_kogut_singh_legacy -
                                              comparison.cd_kogut_singh_recomputed).abs()
        comparable = comparison.absolute_difference.dropna()
        if (comparable > 1e-10).any():
            raise ValueError("기존 문화적 거리와 재계산 결과가 다릅니다. 분산/매칭 기준을 검토하세요.")
    review = master.merge(countries, how="cross").merge(
        distances[["country_iso2", "cd_kogut_singh", "hof_match", "hof_estim"]],
        on="country_iso2", validate="many_to_one").merge(
            observations, on=["work_id", "country_iso2"], how="left", validate="one_to_one")
    review["first_week_top10"] = pd.array([pd.NA] * len(review), dtype="Int64")
    review["outcome_status"] = "awaiting_master_release_and_availability_review"
    review["sample_eligible"] = False
    report = {
        "integration_status": "prepared_for_review", "source_root": str(source),
        "output_root": str(output), "year_start": year_start, "year_end": year_end,
        "sample_unit": "series_first_season",
        "raw_chart_rows": len(raw), "tv_chart_rows": len(charts), "countries": len(countries),
        "source_snapshot_rows": len(all_rows), "deduplicated_legacy_observations": len(primary),
        "candidate_series": len(master), "season_labels": len(labels),
        "unresolved_season_labels": int(labels.proposed_season_number.isna().sum()),
        "review_panel_rows": len(review), "verified_eligible_series": int(master_audit.sample_eligible.sum()),
        "country_title_candidates": len(titles), "title_review_issues": len(title_issues),
        "culture_matched_countries": int(distances.cd_kogut_singh.notna().sum()),
        "culture_match_statuses": distances.hof_match.value_counts().to_dict(),
        "culture_reference_comparison_count": int(comparison.absolute_difference.notna().sum()) if len(comparison) else 0,
        "culture_max_difference": float(comparison.absolute_difference.max()) if len(comparison) else None,
        "culture_calculation": distances.attrs,
        "chart_week_min": str(charts.week.min()), "chart_week_max": str(charts.week.max()),
        "unavailable_files": [v["file"] for v in inventory if v["status"] != "available"],
        "rscript_available": shutil.which("Rscript") is not None,
        "remaining_inputs": ["Original/drama eligibility and Netflix release evidence",
                             "complete master including titles absent from legacy chart hits",
                             "country availability", "local title verification",
                             "country Netflix users", "Hofstede measurement reference date",
                             "series/franchise and pre-release actor/director recognition"],
    }
    with tempfile.TemporaryDirectory(prefix=".portfolio-prepare-", dir=output.parent) as temporary:
        stage = Path(temporary) / "prepared"
        stage.mkdir()
        datasets = {
            "data/charts_tv.csv": charts, "data/countries.csv": countries,
            "data/master_review.csv": master, "data/aliases_review.csv": aliases,
            "data/local_titles_review.csv": titles,
            "data/country_controls_review.csv": country_control_template(
                distances, year_start, year_end, source / "Hofstedes Dimensions Data.csv"),
            "data/work_controls_review.csv": work_control_template(master),
            "data/availability_review.csv": pd.DataFrame(columns=[
                "work_id", "country_iso2", "available", "country_release_date", "source"]),
            "data/cultural_distance_by_country.csv": distances,
            "data/legacy_observations.csv": primary,
            "review/review_panel.csv": review, "review/master_audit.csv": master_audit,
            "review/season_inventory.csv": labels, "review/title_issues.csv": title_issues,
            "review/metadata_conflicts.csv": conflicts,
            "review/snapshot_differences.csv": compare_snapshots(all_rows),
            "review/chart_coverage.csv": coverage,
            "review/cultural_distance_comparison.csv": comparison,
        }
        for name, frame in datasets.items():
            write_table(frame, stage / name)
        (stage / "source_manifest.json").write_text(
            json.dumps(inventory, ensure_ascii=False, indent=2), encoding="utf-8")
        (stage / "integration_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        config = {
            "source_root": str(source), "year_start": year_start, "year_end": year_end,
            "input": "data/charts_tv.csv", "master": "data/master_review.csv",
            "aliases": "data/aliases_review.csv", "countries": "data/countries.csv",
            "local_titles": "data/local_titles_review.csv",
            "country_controls": "data/country_controls_review.csv",
            "work_controls": "data/work_controls_review.csv",
            "availability": "data/availability_review.csv",
            "output": "results/research_panel.csv",
        }
        (stage / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        (stage / "README.md").write_text(
            "# 포트폴리오 통합 자료\n\n"
            f"원본: {source}\n\n"
            f"국가별 TV 차트 {len(charts):,}행, {len(countries)}개국, "
            f"기존 작품 {len(master)}개의 후보를 연결했습니다.\n\n"
            f"review/review_panel.csv는 {len(review):,}행의 검토 표이며 연구 결과가 아닙니다. "
            "첫 주차 종속변수는 자격·공개일·제공 여부 검토 전이므로 결측입니다.\n\n"
            "data/*_review.csv를 검토·보완한 뒤 프로젝트 루트에서 다음을 실행하세요:\n\n"
            f"    python integrate_portfolio.py analyze --output \"{output}\"\n\n"
            "세부 입력 정의와 원본 보고서/R 분석의 변경점은 ../README_portfolio.md와 "
            "../README_k_netflix.md를 참고하세요. 원본 파일은 source_manifest.json에 출처와 해시로 연결했습니다.\n",
            encoding="utf-8")
        stage.rename(output)
    return report


def analyze(output, skip_similarity=False, fit_model=False):
    output = Path(output).resolve()
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    master = load_top10_file(output / config["master"])
    eligible, audit = prepare_master(master, config["year_start"], config["year_end"])
    if eligible.empty:
        reasons = audit.exclusion_reason.value_counts().to_dict()
        raise ValueError(f"검증된 연구 대상이 없습니다. data/master_review.csv를 보완하세요. 제외 사유: {reasons}")
    command = [sys.executable, str(ROOT / "k_netflix_originals.py")]
    # 검토에서 제외한 작품/국가의 제목 행이 남아도 원본 검토 파일은 변경하지 않는다.
    countries = load_top10_file(output / config["countries"])
    country_set, work_set = set(countries.country_iso2), set(eligible.work_id)
    # 필터링된 입력도 보존해서 최종 metadata의 경로/해시를 나중에 확인할 수 있다.
    snapshot = (output / config["output"]).parent / "input_snapshots" / uuid.uuid4().hex[:12]
    for key in ["input", "master", "aliases", "countries", "local_titles", "country_controls",
                "work_controls", "availability"]:
        path = output / config[key]
        if key in ("local_titles", "availability"):
            frame = load_top10_file(path)
            if frame.empty:
                continue
            frame = frame.loc[frame.work_id.isin(work_set) & frame.country_iso2.isin(country_set)]
            if frame.empty:
                continue
            snapshot_path = snapshot / path.name
            write_table(frame, snapshot_path)
            path = snapshot_path
        command.extend(["--" + key.replace("_", "-"), str(path)])
    command.extend(["--year-start", str(config["year_start"]), "--year-end", str(config["year_end"]),
                    "--output", str(output / config["output"])])
    if skip_similarity:
        command.append("--skip-similarity")
    if fit_model:
        command.append("--fit-model")
    return subprocess.run(command, cwd=ROOT, check=False).returncode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "analyze", "status"], nargs="?", default="status")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--year-start", type=int, default=2022)
    parser.add_argument("--year-end", type=int, default=2025)
    parser.add_argument("--allow-territory-proxy", action="store_true")
    parser.add_argument("--skip-similarity", action="store_true")
    parser.add_argument("--fit-model", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if args.action == "prepare":
        report = prepare(args.source, args.output, args.year_start, args.year_end,
                         args.allow_territory_proxy)
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    elif args.action == "analyze":
        return analyze(args.output, args.skip_similarity, args.fit_model)
    else:
        path = args.output / "integration_report.json"
        if not path.exists():
            parser.error("통합 결과가 없습니다. prepare를 먼저 실행하세요.")
        print(path.read_text(encoding="utf-8"))
        config = json.loads((args.output / "config.json").read_text(encoding="utf-8"))
        included, _ = prepare_master(load_top10_file(args.output / config["master"]),
                                    config["year_start"], config["year_end"])
        print(f"현재 검토 파일의 검증 완료 작품: {len(included)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
