"""한국 Netflix Original 드라마의 국가 × 작품(선택적으로 시즌) 연구 패널.

API 수집은 후보/근거 수집이며 사실 검증을 대신하지 않는다.
사용법과 입력 계약: README_k_netflix.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
KEYS = ["work_id", "country_iso2"]
MASTER_REQUIRED = [
    "work_id", "tmdb_id", "season_number", "tmdb_english_title", "tmdb_ko_name",
    "netflix_release_date", "is_netflix_original", "is_korean_drama",
    "eligibility_source", "release_date_source", "availability_scope",
    "chart_mapping_verified", "chart_mapping_source",
]
COUNTRY_METRICS = ["netflix_users", "cultural_distance"]
WORK_METRICS = ["is_series", "actor_recognition", "director_recognition"]


def text_value(value) -> str:
    return "" if pd.isna(value) else str(value).strip()


def normalize(value) -> str:
    """NFKC/대소문자/구두점 정리. 한글 등 비영문 문자도 보존한다."""
    return "".join(c for c in unicodedata.normalize("NFKC", text_value(value)).casefold()
                   if c.isalnum())


def require_columns(df, columns, label):
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"{label}: 필수 컬럼 누락: {', '.join(missing)}")


def unique_rows(df, keys, label):
    if df[keys].isna().any().any() or df.duplicated(keys).any():
        raise ValueError(f"{label}: 키 {keys}는 결측/중복이 없어야 합니다.")


def country_codes(series):
    result = series.astype("string").str.strip().str.upper()
    if not result.str.fullmatch(r"[A-Z]{2}").fillna(False).all():
        raise ValueError("국가는 두 글자 country_iso2가 필요합니다. global 자료는 사용할 수 없습니다.")
    return result


def binary(series, label):
    result = pd.to_numeric(series.replace({"": pd.NA}), errors="raise")
    if not result.dropna().isin([0, 1]).all():
        raise ValueError(f"{label}: 0, 1 또는 결측만 허용합니다.")
    return result.astype("Int64")


def dates(series, label, allow_missing=True):
    result = pd.to_datetime(series.replace({"": pd.NA}), errors="coerce", format="mixed")
    invalid = series.map(text_value).ne("") & result.isna()
    if invalid.any() or (not allow_missing and result.isna().any()):
        raise ValueError(f"{label}: 유효한 날짜(YYYY-MM-DD)가 필요합니다.")
    if isinstance(result.dtype, pd.DatetimeTZDtype):
        raise ValueError(f"{label}: 시간대 없는 달력 날짜를 사용하세요.")
    return result.dt.normalize()


def load_top10_file(input_path):
    path = Path(input_path)
    if path.suffix.lower() == ".json":
        records = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
            raise ValueError("JSON table must be an array of row objects.")
        return pd.DataFrame.from_records(records)
    # 포트폴리오의 Hofstede 파일은 .csv라는 이름의 실제 XLSX다.
    if zipfile.is_zipfile(path):
        return pd.read_excel(path, engine="openpyxl", keep_default_na=False)
    if path.suffix.lower() in (".csv", ".tsv"):
        # NA(나미비아)를 pandas의 기본 결측 문자열로 읽지 않는다.
        return pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",",
                           keep_default_na=False)
    if path.suffix.lower() in (".xlsx", ".xls"):
        with path.open("rb") as stream:
            signature = stream.read(8)
        if signature.startswith(bytes.fromhex("D0CF11E0")):
            return pd.read_excel(path, keep_default_na=False)
        # 이전 스크립트가 CSV를 .xlsx 확장자로 저장한 파일도 명시적으로 복구한다.
        logger.warning("%s의 실제 내용이 Excel이 아니므로 CSV로 읽습니다.", path.name)
        return pd.read_csv(path, keep_default_na=False)
    raise ValueError("입력 형식은 .csv, .tsv, .xlsx, .xls, .json입니다.")


def week_ending(d):
    """공개일을 포함하는 월요일~일요일 주의 일요일."""
    return d + pd.to_timedelta((6 - d.dt.dayofweek) % 7, unit="D")


def prepare_master(raw, year_start=2022, year_end=2025):
    if year_start > year_end:
        raise ValueError("시작 연도가 종료 연도보다 큽니다.")
    require_columns(raw, MASTER_REQUIRED, "작품 마스터")
    df = raw.copy()
    df["work_id"] = df.work_id.map(text_value)
    if df.work_id.eq("").any():
        raise ValueError("작품 마스터: work_id가 비어 있습니다.")
    unique_rows(df, ["work_id"], "작품 마스터")
    df["tmdb_id"] = pd.to_numeric(df.tmdb_id, errors="raise").astype("Int64")
    df["season_number"] = pd.to_numeric(df.season_number, errors="raise").astype("Int64")
    if (df.tmdb_id.isna().any() or df.season_number.isna().any()
            or df.tmdb_id.le(0).any() or df.season_number.le(0).any()):
        raise ValueError("tmdb_id와 season_number는 양의 정수여야 합니다.")
    unique_rows(df, ["tmdb_id", "season_number"], "작품/시즌")
    df["netflix_release_date"] = dates(df.netflix_release_date, "공개일")
    for name in ("is_netflix_original", "is_korean_drama", "chart_mapping_verified"):
        df[name] = binary(df[name], name)
    for name in ("availability_scope", "eligibility_source", "release_date_source",
                 "chart_mapping_source"):
        df[name] = df[name].map(text_value)
    if not df.availability_scope.isin(["", "global", "country"]).all():
        raise ValueError("availability_scope는 global, country 또는 결측입니다.")
    reasons = []
    for row in df.to_dict("records"):
        issues = []
        for name in ("is_netflix_original", "is_korean_drama"):
            if pd.isna(row[name]) or row[name] != 1:
                issues.append(f"{name}_not_verified")
        if not row["eligibility_source"]:
            issues.append("missing_eligibility_source")
        release = row["netflix_release_date"]
        if pd.isna(release):
            issues.append("missing_release_date")
        elif not year_start <= release.year <= year_end:
            issues.append("release_outside_cohort")
        if not row["release_date_source"]:
            issues.append("missing_release_source")
        reasons.append(";".join(issues))
    df["exclusion_reason"] = reasons
    df["sample_eligible"] = df.exclusion_reason.eq("")
    eligible = df.loc[df.sample_eligible].copy().drop(columns="exclusion_reason")
    return eligible.reset_index(drop=True), df


def prepare_charts(raw):
    require_columns(raw, ["country_iso2", "week", "category", "show_title", "weekly_rank"],
                    "국가별 원본 Top10 (global 파일은 불가)")
    df = raw.copy()
    df["category"] = df.category.map(text_value).str.upper()
    # 국가 차트 TV만 허용. 글로벌 TV (English)/(Non-English)를 합쳐 사용하지 않는다.
    df = df.loc[df.category.eq("TV")].copy()
    if df.empty:
        raise ValueError("국가별 category=TV 차트가 없습니다.")
    df["country_iso2"] = country_codes(df.country_iso2)
    df["week"] = dates(df.week, "차트 week", allow_missing=False)
    if df.week.dt.dayofweek.ne(6).any():
        raise ValueError("week는 차트 종료일(일요일)이어야 합니다.")
    df["weekly_rank"] = pd.to_numeric(df.weekly_rank, errors="raise")
    if not df.weekly_rank.isin(range(1, 11)).all():
        raise ValueError("weekly_rank는 1~10 정수여야 합니다.")
    df["show_title"] = df.show_title.map(text_value)
    if df.show_title.eq("").any():
        raise ValueError("show_title이 비어 있습니다.")
    if "season_title" not in df:
        df["season_title"] = ""
    df["season_title"] = df.season_title.map(text_value)
    df = df[["country_iso2", "week", "category", "show_title",
             "season_title", "weekly_rank"]].drop_duplicates()
    unique_rows(df, ["country_iso2", "week", "weekly_rank"], "차트 순위")
    unique_rows(df, ["country_iso2", "week", "show_title", "season_title"], "차트 작품")
    coverage = df.groupby(["country_iso2", "week"], as_index=False).agg(
        chart_rows=("weekly_rank", "size"))
    coverage["chart_complete"] = coverage.chart_rows.eq(10)
    return df.reset_index(drop=True), coverage


def match_charts(charts, master, aliases=None):
    """시즌 번호를 보존하는 정확 매칭. 모호한 제목은 자동 선택하지 않는다.

    aliases: work_id, show_title, season_title, source. 빈 season_title도 정확한 키다.
    """
    index = {}
    series = {}
    seasons = {}
    def register(key, work):
        if key[0]:
            index.setdefault(key, set()).add(work)

    for row in master.to_dict("records"):
        work = row["work_id"]
        number = int(row["season_number"])
        for field in ("tmdb_english_title", "tmdb_ko_name"):
            title = normalize(row[field])
            if not title:
                continue
            series.setdefault(title, set()).add(work)
            seasons[(title, number)] = seasons.get((title, number), set()) | {work}
            # 넷플릭스 원자료에 쓰이는 전체 시즌명은 aliases로 보완 가능.
            for season in (f"{row[field]}: Season {number}", f"Season {number}"):
                register((title, normalize(season)), work)
    if aliases is not None:
        require_columns(aliases, ["work_id", "show_title", "season_title", "source"], "제목 별칭")
        known = set(master.work_id)
        for row in aliases.to_dict("records"):
            work = text_value(row["work_id"])
            if work not in known:
                raise ValueError(f"별칭에 마스터에 없는 work_id: {work}")
            if not text_value(row["source"]) or not normalize(row["show_title"]):
                raise ValueError("별칭에는 show_title과 source가 필요합니다.")
            register((normalize(row["show_title"]), normalize(row["season_title"])), work)
    mapped = charts.copy()
    works, statuses, candidates_audit = [], [], []
    for row in mapped.to_dict("records"):
        title, season = normalize(row["show_title"]), normalize(row["season_title"])
        possible = index.get((title, season), set())
        if not possible and (not season or season == title):
            # 시즌 표기가 생략된 제목은 단일 시즌 1만 자동 대응.
            candidates = series.get(title, set())
            if len(candidates) == 1:
                possible = candidates & seasons.get((title, 1), set())
        if len(possible) == 1:
            works.append(next(iter(possible)))
            statuses.append("matched")
        else:
            works.append(pd.NA)
            statuses.append("ambiguous" if len(possible) > 1 else "unmatched")
        candidates_audit.append(json.dumps(sorted(possible), ensure_ascii=False))
    mapped["work_id"] = pd.array(works, dtype="string")
    mapped["match_status"] = statuses
    mapped["candidate_work_ids"] = candidates_audit
    audit = mapped.loc[mapped.match_status.ne("matched")].copy()
    return mapped.loc[mapped.match_status.eq("matched")].copy(), audit


def build_panel(charts, master, coverage, countries=None, availability=None, match_audit=None):
    """전체 마스터×국가. 차트 관측 누락과 비공개는 0으로 바꾸지 않는다."""
    if countries is None:
        countries = pd.DataFrame({"country_iso2": sorted(coverage.country_iso2.unique())})
    require_columns(countries, ["country_iso2"], "국가 목록")
    countries = countries[["country_iso2"]].copy()
    countries["country_iso2"] = country_codes(countries.country_iso2)
    unique_rows(countries, ["country_iso2"], "국가 목록")
    if countries.empty:
        raise ValueError("국가 목록이 비어 있습니다.")
    if master.empty:
        raise ValueError("검증된 연구 대상이 없습니다. 마스터의 자격·공개일·출처를 검토하세요.")
    panel = master.merge(countries, how="cross")
    panel["country_release_date"] = panel.netflix_release_date
    global_release = panel.availability_scope.eq("global")
    panel["available"] = pd.array(np.where(global_release, 1, pd.NA), dtype="Int64")
    panel["availability_source"] = panel.release_date_source.where(global_release, "")
    panel["country_release_date"] = panel.country_release_date.where(global_release)
    if availability is not None:
        require_columns(availability, KEYS + ["available", "country_release_date", "source"],
                        "국가별 공개 정보")
        avail = availability.copy()
        avail["work_id"] = avail.work_id.map(text_value)
        avail["country_iso2"] = country_codes(avail.country_iso2)
        unique_rows(avail, KEYS, "국가별 공개 정보")
        if not set(avail.work_id).issubset(set(master.work_id)):
            raise ValueError("국가별 공개 정보에 대상 마스터에 없는 work_id가 있습니다.")
        avail["available"] = binary(avail.available, "available")
        avail["country_release_date"] = dates(avail.country_release_date, "국가별 공개일")
        if avail.source.map(text_value).eq("").any():
            raise ValueError("국가별 공개 정보에는 source가 필요합니다.")
        if (avail.available.eq(1) & avail.country_release_date.isna()).any():
            raise ValueError("available=1이면 국가별 공개일이 필요합니다.")
        avail = avail[KEYS + ["available", "country_release_date", "source"]]
        avail["_override"] = True
        panel = panel.merge(avail, on=KEYS, how="left", suffixes=("", "_override"),
                            validate="one_to_one")
        mask = panel["_override"].eq(True)
        panel.loc[mask, "available"] = panel.loc[mask, "available_override"]
        panel.loc[mask, "country_release_date"] = panel.loc[mask, "country_release_date_override"]
        panel.loc[mask, "availability_source"] = panel.loc[mask, "source"]
        panel = panel.drop(columns=["_override", "available_override",
                                    "country_release_date_override", "source"])
    panel["first_week"] = week_ending(panel.country_release_date)
    panel["release_year"] = panel.country_release_date.dt.year.astype("Int64")
    panel["exposure_days"] = (panel.first_week - panel.country_release_date).dt.days + 1
    panel = panel.merge(coverage.rename(columns={"week": "first_week"}),
                        on=["country_iso2", "first_week"], how="left", validate="many_to_one")
    panel["chart_complete"] = panel.chart_complete.eq(True)
    first = charts.groupby(KEYS + ["week"], as_index=False).agg(
        first_week_rank=("weekly_rank", "min")).rename(columns={"week": "first_week"})
    panel = panel.merge(first, on=KEYS + ["first_week"], how="left", validate="one_to_one")
    ambiguous_keys = set()
    if match_audit is not None:
        for row in match_audit.loc[match_audit.match_status.eq("ambiguous")].to_dict("records"):
            for work_id in json.loads(row["candidate_work_ids"]):
                ambiguous_keys.add((work_id, row["country_iso2"], row["week"]))
    panel["title_match_ambiguous"] = [
        (row.work_id, row.country_iso2, row.first_week) in ambiguous_keys
        for row in panel.itertuples()
    ]
    # 이 보조값은 '공급된 차트 범위 내'의 최초 관측일이며 종속변수가 아니다.
    entries = charts.groupby(KEYS, as_index=False).agg(
        first_observed_top10_week=("week", "min"))
    panel = panel.merge(entries, on=KEYS, how="left", validate="one_to_one")
    panel["ever_top10_observed"] = panel.first_observed_top10_week.notna().astype("Int64")
    outcome, status = [], []
    for row in panel.to_dict("records"):
        if pd.isna(row["available"]):
            outcome.append(pd.NA); status.append("availability_unknown")
        elif row["available"] != 1:
            outcome.append(pd.NA); status.append("not_available")
        elif pd.isna(row["first_week"]):
            outcome.append(pd.NA); status.append("release_unknown")
        elif pd.notna(row["first_week_rank"]):
            outcome.append(1); status.append("observed_entry")
        elif not row["chart_complete"]:
            outcome.append(pd.NA); status.append("chart_incomplete_or_missing")
        elif row["title_match_ambiguous"]:
            outcome.append(pd.NA); status.append("ambiguous_title_match")
        elif (pd.isna(row["chart_mapping_verified"]) or row["chart_mapping_verified"] != 1
              or not text_value(row["chart_mapping_source"])):
            outcome.append(pd.NA); status.append("title_mapping_unverified")
        else:
            outcome.append(0); status.append("observed_nonentry")
    panel["first_week_top10"] = pd.array(outcome, dtype="Int64")
    panel["outcome_status"] = status
    return panel.sort_values(KEYS).reset_index(drop=True)


def process_top10(df_raw, df_k_master, year_start=2022, year_end=2025, *,
                  aliases=None, countries=None, availability=None):
    """기존 함수명 호환: 이제 첫 진입 행 대신 전체 첫 주차 패널을 반환한다."""
    master, master_audit = prepare_master(df_k_master, year_start, year_end)
    charts, coverage = prepare_charts(df_raw)
    matched, audit = match_charts(charts, master_audit, aliases)
    matched = matched.loc[matched.work_id.isin(master.work_id)].copy()
    return build_panel(matched, master, coverage, countries, availability, audit)


def merge_controls(panel, controls, level):
    """측정 기준일과 근거를 보존하고 공개 후 측정값은 분석값에서 제외한다."""
    result = panel.copy()
    metrics = COUNTRY_METRICS if level == "country" else WORK_METRICS
    keys = ["country_iso2", "year"] if level == "country" else ["work_id"]
    if controls is None:
        for metric in metrics:
            result[metric] = np.nan
            result[metric + "_status"] = "missing"
        return result
    required = keys + [col for m in metrics for col in (m, m + "_source", m + "_as_of")]
    if level == "country":
        required.append("cultural_distance_method")
    require_columns(controls, required, level + " 통제변수")
    provenance = [c for c in ("hof_match", "hof_estim")
                  if level == "country" and c in controls and c not in result]
    frame = controls[required + provenance].copy()
    if level == "country":
        frame["country_iso2"] = country_codes(frame.country_iso2)
        frame["year"] = pd.to_numeric(frame.year, errors="raise").astype("Int64")
        frame = frame.rename(columns={"year": "release_year"})
        keys = ["country_iso2", "release_year"]
    else:
        frame["work_id"] = frame.work_id.map(text_value)
    unique_rows(frame, keys, level + " 통제변수")
    for metric in metrics:
        frame[metric] = pd.to_numeric(frame[metric].replace({"": pd.NA}), errors="raise")
        if (~np.isfinite(frame[metric].dropna().astype(float))).any():
            raise ValueError(f"{metric}: 유한한 숫자가 필요합니다.")
        if (frame[metric].dropna() < 0).any():
            raise ValueError(f"{metric}: 음수는 허용하지 않습니다.")
        if metric == "is_series":
            frame[metric] = binary(frame[metric], metric)
        frame[metric + "_as_of"] = dates(frame[metric + "_as_of"], metric + "_as_of")
    result = result.merge(frame, on=keys, how="left", validate="many_to_one")
    for metric in metrics:
        valid = (result[metric].notna() & result[metric + "_source"].map(text_value).ne("")
                 & result[metric + "_as_of"].notna()
                 & result[metric + "_as_of"].le(result.country_release_date))
        if metric == "cultural_distance":
            valid &= result.cultural_distance_method.map(text_value).ne("")
        result[metric + "_reported"] = result[metric]
        result[metric + "_status"] = np.where(valid, "valid", "missing_source_or_postrelease")
        result[metric] = result[metric].where(valid)
    return result


def add_presence_columns(df):
    """결측을 유지하는 wide 첫 주차 지표. ID(인도네시아)도 정상 국가다."""
    require_columns(df, KEYS + ["first_week_top10"], "패널")
    unique_rows(df, KEYS, "패널")
    wide = df.pivot(index="work_id", columns="country_iso2", values="first_week_top10")
    collisions = set(wide.columns) & set(df.columns)
    if collisions:
        raise ValueError(f"국가 코드와 기존 컬럼 충돌: {collisions}")
    return df.merge(wide.reset_index(), on="work_id", how="left", validate="many_to_one")


def write_table(df, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".xlsx":
        df.to_excel(output, index=False)
    elif output.suffix.lower() in (".csv", ".tsv"):
        df.to_csv(output, index=False, encoding="utf-8-sig",
                  sep="\t" if output.suffix.lower() == ".tsv" else ",")
    else:
        raise ValueError("출력 확장자는 .csv, .tsv, .xlsx 중 하나여야 합니다.")


def save_presence_matrices(df, long_output_path, wide_output_path):
    unique_rows(df, KEYS, "패널")
    write_table(df[KEYS + ["first_week_top10"]], long_output_path)
    write_table(df.pivot(index="work_id", columns="country_iso2",
                        values="first_week_top10").reset_index(), wide_output_path)


def write_outputs(panel, tables, output, metadata):
    output = Path(output)
    if output.suffix.lower() not in (".csv", ".tsv", ".xlsx"):
        raise ValueError("출력 확장자는 .csv, .tsv, .xlsx 중 하나여야 합니다.")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".xlsx":
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            panel.to_excel(writer, sheet_name="panel", index=False)
            for name, df in tables.items():
                df.to_excel(writer, sheet_name=name[:31], index=False)
    else:
        write_table(panel, output)
        for name, df in tables.items():
            write_table(df, output.with_name(output.stem + "_" + name + ".csv"))
    output.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "-i", help="국가별 원본 TV/Films 주간 차트")
    parser.add_argument("--master", help="출처와 검증 상태를 포함한 작품 목록")
    parser.add_argument("--output", "-o", default="k_originals_panel.xlsx")
    parser.add_argument("--year-start", type=int, default=2022)
    parser.add_argument("--year-end", type=int, default=2025)
    parser.add_argument("--collect-master", action="store_true", help="TMDB 후보 마스터 수집")
    parser.add_argument("--unit", choices=["series", "season"], default="series",
                        help="후보 수집 단위. series=기간 내 최초 공개, season=시즌 공개")
    parser.add_argument("--aliases", help="검토한 차트 제목/시즌 별칭")
    parser.add_argument("--countries", help="선택적 국가 목록. 기본: 원자료에 등장한 모든 국가")
    parser.add_argument("--availability", help="국가별 공개일/제공 여부/근거")
    parser.add_argument("--country-controls", help="국가×연도 이용자 수/문화적 거리/측정일/근거")
    parser.add_argument("--work-controls", help="작품별 시리즈 여부/배우·감독 인지도/측정일/근거")
    parser.add_argument("--local-titles", help="work_id,country_iso2,local_title,verified,source")
    parser.add_argument("--enrich-tmdb", action="store_true", help="TMDB 국가별 현지 제목 후보 수집")
    parser.add_argument("--naver-evidence", action="store_true", help="네이버 뉴스 검증 근거 수집")
    parser.add_argument("--skip-similarity", action="store_true", help="임베딩 다운로드/계산 생략")
    parser.add_argument("--embedding-model", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    parser.add_argument("--embedding-revision", help="재현성을 위한 Hugging Face commit SHA")
    parser.add_argument("--gpt-assist", action="store_true", help="선택적 GPT 의미 유사도 보조 점수")
    parser.add_argument("--gpt-model", default="gpt-4o-mini")
    parser.add_argument("--cache-dir", default=".cache/k_netflix")
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--fit-model", action="store_true", help="국가·작품 랜덤절편 베이지안 로짓")
    parser.add_argument("--model-controls", nargs="*", default=[
        "log_netflix_users", "is_series", "actor_recognition", "director_recognition",
        "exposure_days"], help="모형 통제변수. 생략 시 기본 통제변수 모두 사용")
    return parser


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.year_start > args.year_end:
        parser.error("--year-start는 --year-end 이하여야 합니다.")
    if args.collect_master and args.master:
        parser.error("--collect-master와 --master는 함께 사용할 수 없습니다.")
    if not args.collect_master and (not args.master or not args.input):
        parser.error("패널 생성에는 --master와 --input이 필요합니다. 먼저 --collect-master로 후보를 수집할 수 있습니다.")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    from k_netflix_enrichment import (
        ResearchAPI, collect_master, collect_naver_evidence, enrich_with_local_titles,
        add_semantic_similarity, add_gpt_semantic_similarity,
    )
    api = ResearchAPI(args.cache_dir, args.refresh_cache)
    def read(path):
        return load_top10_file(path) if path else None
    input_paths = {key: str(Path(value).resolve()) for key, value in vars(args).items()
                   if key in ("input", "master", "aliases", "countries", "availability",
                              "country_controls", "work_controls", "local_titles") and value}
    output_path = Path(args.output).resolve()
    if output_path in [Path(path) for path in input_paths.values()]:
        parser.error("출력 경로는 입력 파일 경로와 달라야 합니다.")
    if args.collect_master:
        candidates = collect_master(api, args.year_start, args.year_end, args.unit)
        tables = {}
        if args.naver_evidence:
            tables["naver_evidence"] = collect_naver_evidence(candidates, api)
        write_outputs(candidates, tables, args.output, {
            "status": "candidates_require_review", "unit": args.unit,
            "year_start": args.year_start, "year_end": args.year_end,
            "sample_completeness": "TMDB candidates, not a certified exhaustive Netflix catalog",
        })
        logger.info("후보 %d개 저장: %s (자격/공개일/차트 제목 검토 필요)", len(candidates), args.output)
        return 0
    master_raw = read(args.master)
    master, master_audit = prepare_master(master_raw, args.year_start, args.year_end)
    charts, coverage = prepare_charts(read(args.input))
    aliases = read(args.aliases)
    # 별칭은 제외작도 포함할 수 있으므로 전체 마스터에서 검사 후 대상작만 사용.
    matched_all, unmatched = match_charts(charts, master_audit, aliases)
    matched = matched_all.loc[matched_all.work_id.isin(master.work_id)].copy()
    panel = build_panel(matched, master, coverage, read(args.countries), read(args.availability), unmatched)
    panel = merge_controls(panel, read(args.country_controls), "country")
    panel = merge_controls(panel, read(args.work_controls), "work")
    panel["log_netflix_users"] = np.log1p(panel.netflix_users.astype(float))
    panel = enrich_with_local_titles(panel, api if args.enrich_tmdb else None, read(args.local_titles))
    panel = add_semantic_similarity(panel, model_name=args.embedding_model,
                                    revision=args.embedding_revision, enabled=not args.skip_similarity)
    if args.gpt_assist:
        panel = add_gpt_semantic_similarity(panel, api, args.gpt_model)
    else:
        panel["gpt_semantic_similarity"] = np.nan
        panel["gpt_status"] = "disabled"
    panel["similarity_x_cultural_distance"] = panel.title_similarity_score * panel.cultural_distance
    tables = {
        "master_audit": master_audit, "chart_coverage": coverage, "unmatched_titles": unmatched,
        "first_week_wide": panel.pivot(index="work_id", columns="country_iso2",
                                      values="first_week_top10").reset_index(),
    }
    if args.naver_evidence:
        tables["naver_evidence"] = collect_naver_evidence(master_audit, api)
    metadata = {
        "created_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "year_start": args.year_start, "year_end": args.year_end,
        "cohort_basis": "verified master Netflix release date",
        "first_week_definition": "release-containing Monday-Sunday, not first chart entry or rolling 7 days",
        "outcome_counts": panel.outcome_status.value_counts().to_dict(),
        "n_works": int(panel.work_id.nunique()), "n_countries": int(panel.country_iso2.nunique()),
        "n_rows": len(panel), "sample_completeness": "depends on reviewed master, not inferred from Top10",
        "embedding_model": args.embedding_model, "embedding_revision": args.embedding_revision,
        "gpt_model": args.gpt_model if args.gpt_assist else None,
        "input_paths": input_paths,
        "input_sha256": {key: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                         for key, path in input_paths.items()},
        "model_status": "not_requested",
    }
    # 모델 실패 시에도 패널과 진단자료를 먼저 보존한다.
    write_outputs(panel, tables, args.output, metadata)
    if args.fit_model:
        from k_netflix_model import fit_mixed_logit
        try:
            model_tables, model_info = fit_mixed_logit(panel, args.model_controls)
            tables.update(model_tables)
            metadata.update(model_info)
        except (ValueError, ImportError, RuntimeError) as exc:
            metadata.update(model_status="failed", model_error=str(exc))
            write_outputs(panel, tables, args.output, metadata)
            raise
        write_outputs(panel, tables, args.output, metadata)
    logger.info("패널 %d행 (%d작품 × %d국가) 저장: %s",
                len(panel), panel.work_id.nunique(), panel.country_iso2.nunique(), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
