import os
import re
import json
import time
import argparse
import requests
import pandas as pd
import torch
import numpy as np
import random
from sentence_transformers import SentenceTransformer, util
import openai
from openai import OpenAI

# ==============================================================================
# Config
# ==============================================================================
# 재현성 보장을 위한 시드 고정
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# TMDB API 키는 환경변수 TMDB_API_KEY 로만 읽습니다.
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "")
BASE_URL = "https://api.themoviedb.org/3"

# OpenAI API 키 설정 (환경변수에서 로드)
# openai>=1.0 부터는 모듈 전역 api_key 대신 클라이언트 인스턴스를 만든다.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

# 단계별 모델.
#  - 번역 직역/의역 점수: 호출 수가 많고(고유 쌍 ≈600) 언어 비교 과제라 경량 모델로 충분
#  - 원작 기반 판별: 호출 수가 적고(작품 수 ≈76) 세계지식이 필요해 상위 모델을 쓴다
TRANSLATION_MODEL = os.getenv("TRANSLATION_MODEL", "gpt-4o-mini")
ORIGINAL_BASED_MODEL = os.getenv("ORIGINAL_BASED_MODEL", "gpt-5.6-luna")


def get_k_netflix_originals_final(year_start: int = 1900, year_end: int = 2100,
                                  limit: int = 0) -> pd.DataFrame:
    """
    TMDB에서 한국 제작 넷플릭스 오리지널 TV 시리즈(영어+한국어 제목+장르)를 수집합니다.
    """
    originals = []
    page = 1
    print(">>> [Step 1] TMDB에서 한국 제작 넷플릭스 오리지널 수집 중 (영어+한글+장르)...")

    while True:
        params = {
            "api_key": TMDB_API_KEY,
            "with_origin_country": "KR",  # 한국 제작
            "with_networks": 213,         # Netflix
            "language": "en-US",          # 영어 제목 요청
            "page": page,
        }

        response = requests.get(f"{BASE_URL}/discover/tv", params=params)
        #일반적인 get함수와 다름 -> requests.get()는 HTTP 요청을 보내고 응답을 받는 함수입니다.
        #원래의 get은 딕셔너리에서 키에 해당하는 값을 가져오는 함수입니다.
        if response.status_code != 200:
            print(f"TMDB 요청 실패 (status_code={response.status_code}) - 수집 중단")
            break

        data = response.json()
        #서버에서 데이터를 보낼때는 문자열로 보내지만, 우리는 그 데이터를 딕셔너리 형태로 사용하기 위해 
        #json() 함수를 사용하여 파싱합니다.
        results = data.get("results", [])
        if not results:
            break

        for item in results:
            # [검증] 원어(Original Language)가 한국어(ko)인 것만 담습니다.
            if item.get("original_language") != "ko":
                continue

            first_air_date = item.get("first_air_date")
            year_ok = True
            if first_air_date:
                try:
                    y = int(first_air_date.split("-")[0])
                    year_ok = (year_start <= y <= year_end)
                except Exception:
                    year_ok = True

            if not year_ok:
                continue

            originals.append(
                {
                    "tmdb_id": item["id"],
                    "tmdb_english_title": item["name"],    # 매칭용: 영어 제목 (The Glory)
                    "tmdb_ko_name": item["original_name"],  # 저장용: 한국어 원제 (더 글로리)
                    "tmdb_release_date": first_air_date,
                }
            )

        total_pages = data.get("total_pages", 1)
        if page >= total_pages:
            break
        page += 1
        time.sleep(0.05)

    df = pd.DataFrame(originals)

    # 스모크 테스트: 장르 수집(작품당 TMDB 1회) 전에 잘라야 호출 수가 실제로 준다.
    if limit and len(df) > limit:
        df = df.head(limit).copy()
        print(f">>> [스모크] 마스터를 {len(df)}개 작품으로 제한합니다")

    # 각 작품의 장르 정보 추가
    print(">>> 각 작품의 장르 정보 수집 중...")
    genres_list = []
    for idx, row in df.iterrows():
        tmdb_id = row["tmdb_id"]
        try:
            resp = requests.get(
                f"{BASE_URL}/tv/{tmdb_id}",
                params={"api_key": TMDB_API_KEY, "language": "en-US"}
            )
            if resp.status_code == 200:
                tv_data = resp.json()
                genres = tv_data.get("genres", [])
                genre_names = ", ".join([g["name"] for g in genres])
                genres_list.append(genre_names)
            else:
                genres_list.append("")
        except Exception as e:
            print(f"  - 장르 수집 오류 (id={tmdb_id}): {e}")
            genres_list.append("")
        
        time.sleep(0.05)
    
    df["tmdb_genres"] = genres_list
    print(f">>> 수집 완료: 총 {len(df)}개의 한국 작품 발견 (장르 포함)")
    return df


def normalize(t: str) -> str:
    """
    영어 제목 매칭이므로 알파벳과 숫자만 남기고 소문자로 통일합니다.
    """
    s = str(t)
    cleaned = re.sub(r"[^a-zA-Z0-9]", "", s).lower()
    return cleaned


def load_top10_file(input_path: str) -> pd.DataFrame:
    """
    넷플릭스 TOP10 원본 파일을 로드합니다. (csv 또는 xlsx 지원)
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"입력 파일이 존재하지 않습니다: {input_path}")

    _, ext = os.path.splitext(input_path)
    ext = ext.lower()
    if ext == ".csv":
        df_raw = pd.read_csv(input_path)
    elif ext in (".xlsx", ".xls"):
        df_raw = pd.read_excel(input_path)
    else:
        raise ValueError("지원하지 않는 파일 형식입니다. csv 또는 xlsx 파일을 사용해 주세요.")

    return df_raw


def process_top10(
    df_raw: pd.DataFrame,
    df_k_master: pd.DataFrame,
    year_start: int,
    year_end: int,
) -> pd.DataFrame:
    """
    넷플릭스 TOP10 원본 데이터와 TMDB 한국 오리지널 마스터를 매칭하여
    시즌별 최초 진입 정보를 추출합니다.
    """
    # 3. 데이터 전처리
    if "week" not in df_raw.columns:
        raise KeyError("입력 데이터에 'week' 컬럼이 없습니다.")

    df_raw["week"] = pd.to_datetime(df_raw["week"], errors="coerce")
    df_raw = df_raw.dropna(subset=["week"])

    # TV 카테고리만 필터링
    if "category" in df_raw.columns:
        df_raw = df_raw[df_raw["category"] == "TV"].copy()

    # 2022~2025년 필터링
    df_filtered = df_raw[
        (df_raw["week"].dt.year >= year_start)
        & (df_raw["week"].dt.year <= year_end)
    ].copy()

    # 분석 대상에서 "한국에서 한국 콘텐츠가 차트인 된 경우"를 제외하기 위해
    # 한국 국가 코드(KR) 행은 제거합니다.
    if "country_iso2" in df_filtered.columns:
        df_filtered = df_filtered[df_filtered["country_iso2"] != "KR"].copy()

    if "show_title" not in df_filtered.columns:
        raise KeyError("입력 데이터에 'show_title' 컬럼이 없습니다.")

    # [중요] presence 컬럼 분리 (나중에 재첨부하기 위함)
    presence_cols_in_input = [
        c for c in df_filtered.columns 
        if len(c) == 2 and c.isupper() and c not in ("ID", "TV", "KR")
    ]
    
    # [수정] 입력 데이터에 이미 TMDB 컬럼이 있을 경우 제거
    # (merge 시 중복을 피하고, 최신 마스터 데이터를 사용하기 위함)
    tmdb_cols_to_drop = [
        "tmdb_id", "tmdb_english_title", "tmdb_ko_name", 
        "tmdb_local_title", "tmdb_local_title_source",
        "tmdb_release_date", "title_similarity_score"
    ]
    # presence 컬럼들(국가 코드 형태)은 보존
    
    cols_to_drop = [col for col in tmdb_cols_to_drop if col in df_filtered.columns]
    if cols_to_drop:
        df_filtered = df_filtered.drop(columns=cols_to_drop)

    # 키 생성 (영어 제목 기준)
    df_k_master = df_k_master.copy()
    df_k_master["match_key"] = df_k_master["tmdb_english_title"].apply(normalize)
    df_k_master = df_k_master[df_k_master["match_key"] != ""].copy()

    df_filtered["match_key"] = df_filtered["show_title"].apply(normalize)
    df_filtered = df_filtered[df_filtered["match_key"] != ""].copy()

    # Inner Join
    df_merged = pd.merge(df_filtered, df_k_master, on="match_key", how="inner")
    
    # [디버그] merge 후 컬럼 확인
    print(f"\n[디버그] merge 후 컬럼들: {list(df_merged.columns)}")

    # 5. 시즌별 최초 진입 추출
    if "season_title" in df_merged.columns:
        df_merged["season_title"] = df_merged["season_title"].fillna(
            df_merged["show_title"]
        )
    else:
        df_merged["season_title"] = df_merged["show_title"]

    # 정렬 및 최초 진입 추출
    sort_cols = []
    if "country_iso2" in df_merged.columns:
        sort_cols.append("country_iso2")
    sort_cols.extend(["tmdb_id", "season_title", "week"])
    df_first_entry = df_merged.sort_values(by=sort_cols)

    subset_cols = []
    if "country_iso2" in df_first_entry.columns:
        subset_cols.append("country_iso2")
    subset_cols.extend(["tmdb_id", "season_title"])
    df_first_entry = df_first_entry.drop_duplicates(
        subset=subset_cols,
        keep="first",
    ).copy()

    # [디버그] drop_duplicates 후 컬럼 확인
    print(f"[디버그] drop_duplicates 후 컬럼들: {list(df_first_entry.columns)}")

    return df_first_entry


def enrich_with_local_titles(df: pd.DataFrame) -> pd.DataFrame:
    """
    [수정됨] TMDB /tv/{id}/translations 엔드포인트를 사용하여
    국가별 현지제목(로컬 타이틀)을 추가합니다.
    (언어 이름이 제목으로 들어가는 버그 수정 완료)
    """
    if "tmdb_id" not in df.columns or "country_iso2" not in df.columns:
        print("tmdb_id 또는 country_iso2 컬럼이 없어 현지제목을 추가할 수 없습니다.")
        df = df.copy()
        df["tmdb_local_title"] = None
        return df

    df = df.copy()

    print(">>> [Step 4] TMDB 대체제목/번역 정보로 국가별 현지제목 수집 중...")

    # 캐시 초기화
    translations_cache = {}
    unique_ids = df["tmdb_id"].unique()

    for tmdb_id in unique_ids:
        alt_by_country = {}
        trans_by_country = {}
        trans_by_lang = {}

        # 1) alternative_titles (국가별 대체제목)
        try:
            resp_alt = requests.get(
                f"{BASE_URL}/tv/{tmdb_id}/alternative_titles",
                params={"api_key": TMDB_API_KEY},
            )
        except Exception as e:
            print(f"  - TMDB alternative_titles 요청 오류 (id={tmdb_id}): {e}")
            resp_alt = None

        if resp_alt is not None and resp_alt.status_code == 200:
            alt_data = resp_alt.json()
            for item in alt_data.get("results", []):
                country = item.get("iso_3166_1")
                title = item.get("title")
                if country and title and country not in alt_by_country:
                    alt_by_country[country] = title

        # 2) translations (국가별/언어별 번역제목)
        try:
            resp = requests.get(
                f"{BASE_URL}/tv/{tmdb_id}/translations",
                params={"api_key": TMDB_API_KEY},
            )
        except Exception as e:
            print(f"  - TMDB translations 요청 오류 (id={tmdb_id}): {e}")
            continue

        if resp.status_code == 200:
            data = resp.json()

            for tr in data.get("translations", []):
                country = tr.get("iso_3166_1")
                lang = tr.get("iso_639_1")
                d = tr.get("data") or {}
                
                # [핵심 수정] tr.get("name") 제거! 
                # 오직 data 안에 있는 name(실제 제목)만 가져옵니다.
                local_name = d.get("name") 
                
                # 제목이 비어있으면(빈 문자열 등) 건너뜁니다.
                if not local_name:
                    continue

                if country and country not in trans_by_country:
                    trans_by_country[country] = local_name
                if lang and lang not in trans_by_lang:
                    trans_by_lang[lang] = local_name

        translations_cache[tmdb_id] = {
            "alt_by_country": alt_by_country,
            "trans_by_country": trans_by_country,
            "trans_by_lang": trans_by_lang,
        }
        time.sleep(0.05)

    # (이하 로직 동일: 캐시에서 매칭하는 부분)
    country_primary_lang = {
        "US": "en", "GB": "en", "CA": "en", "AU": "en", "NZ": "en", "IE": "en",
        "ES": "es", "MX": "es", "AR": "es", "CL": "es", "PE": "es", "CO": "es",
        "BR": "pt", "PT": "pt",
        "FR": "fr", "BE": "fr",
        "DE": "de", "AT": "de", "CH": "de",
        "CN": "zh", "HK": "zh", "MO": "zh", "TW": "zh",
        "KR": "ko", "JP": "ja",
    }

    def choose_local_title(row):
        entry = translations_cache.get(row["tmdb_id"])
        country = row.get("country_iso2")
        title = None
        source = None

        if entry and country:
            alt_by_country = entry.get("alt_by_country", {})
            trans_by_country = entry.get("trans_by_country", {})
            trans_by_lang = entry.get("trans_by_lang", {})

            if country in alt_by_country:
                title = alt_by_country[country]
                source = "alt_country"
            elif country in trans_by_country:
                title = trans_by_country[country]
                source = "trans_country"
            else:
                lang = country_primary_lang.get(country)
                if lang and lang in trans_by_lang:
                    title = trans_by_lang[lang]
                    source = "trans_lang"

        if not title:
            if "show_title" in df.columns and pd.notna(row.get("show_title")):
                title = row["show_title"]
                source = "show_title"
            elif "tmdb_english_title" in df.columns and pd.notna(row.get("tmdb_english_title")):
                title = row["tmdb_english_title"]
                source = "tmdb_english_title"
            elif "tmdb_ko_name" in df.columns and pd.notna(row.get("tmdb_ko_name")):
                title = row["tmdb_ko_name"]
                source = "tmdb_ko_name"
            else:
                title = None
                source = "missing_all"

        return pd.Series({"tmdb_local_title": title, "tmdb_local_title_source": source})

    df[["tmdb_local_title", "tmdb_local_title_source"]] = df.apply(choose_local_title, axis=1)
    return df


def save_presence_matrices(
    df: pd.DataFrame,
    long_output_path: str,
    wide_output_path: str,
) -> None:
    """
    작품(시즌) × 국가 카테시안 곱에 대해
    해당 작품이 그 국가에서 한 번이라도 첫주차 기록이 있으면 1, 없으면 0으로 표시한 결과를 저장합니다.

    - long_output_path: (tmdb_id, season_title, country_iso2, has_entry) 형태
    - wide_output_path: 행=작품(시즌), 열=국가, 값=0/1 인 매트릭스 형태
    """
    required_cols = {"tmdb_id", "country_iso2"}
    if not required_cols.issubset(df.columns):
        print(
            f"tmdb_id / country_iso2 컬럼이 없어 presence 매트릭스를 생성하지 않습니다. (필요 컬럼: {required_cols})"
        )
        return

    df = df.copy()

    # 작품(시즌) 목록
    work_id_cols = ["tmdb_id"]
    label_cols = []
    if "season_title" in df.columns:
        work_id_cols.append("season_title")
    if "tmdb_ko_name" in df.columns:
        label_cols.append("tmdb_ko_name")
    if "tmdb_english_title" in df.columns:
        label_cols.append("tmdb_english_title")

    works = df[work_id_cols + label_cols].drop_duplicates()

    # 국가 목록
    countries = df[["country_iso2"]].drop_duplicates()

    # 카테시안 곱 (작품 × 국가)
    works["_key"] = 1
    countries["_key"] = 1
    cartesian = pd.merge(works, countries, on="_key").drop(columns=["_key"])

    # 실제로 첫주차 기록이 있었던 (tmdb_id, [season_title], country_iso2)
    presence_keys = work_id_cols + ["country_iso2"]
    presence = df[presence_keys].drop_duplicates()
    presence["has_entry"] = 1

    # 카테시안 곱에 join 후, 없으면 0으로 채우기
    result_long = pd.merge(
        cartesian,
        presence,
        on=presence_keys,
        how="left",
    )
    result_long["has_entry"] = result_long["has_entry"].fillna(0).astype(int)

    # wide 매트릭스 (행=작품(시즌), 열=국가, 값=0/1)
    index_cols = work_id_cols + label_cols
    result_wide = (
        result_long.pivot_table(
            index=index_cols,
            columns="country_iso2",
            values="has_entry",
            fill_value=0,
            aggfunc="max",
        )
        .reset_index()
    )

    # 파일 저장
    result_long.to_csv(long_output_path, index=False, encoding="utf-8-sig")
    result_wide.to_csv(wide_output_path, index=False, encoding="utf-8-sig")

    print(f">>> presence(long) 저장: {os.path.abspath(long_output_path)}")
    print(f">>> presence(wide)  저장: {os.path.abspath(wide_output_path)}")


def add_presence_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    기존 메타데이터를 유지한 상태에서,
    각 작품(시즌)에 대해 '어떤 국가에서 한 번이라도 첫주차 기록이 있었는지'를
    0/1 컬럼(국가 코드 이름의 컬럼)으로 추가합니다.

    예: AE, US, BR, JP ... 컬럼이 생기고, 값은 0 또는 1.
    """
    required_cols = {"tmdb_id", "country_iso2"}
    if not required_cols.issubset(df.columns):
        print(
            f"tmdb_id / country_iso2 컬럼이 없어 presence 컬럼을 추가하지 않습니다. (필요 컬럼: {required_cols})"
        )
        return df

    df = df.copy()

    # 작품(시즌) 단위 키
    work_id_cols = ["tmdb_id"]
    if "season_title" in df.columns:
        work_id_cols.append("season_title")

    # 작품(시즌) × 국가 조합에서 존재 여부만 0/1 로 만든 간단한 wide 매트릭스
    presence_keys = work_id_cols + ["country_iso2"]
    presence = df[presence_keys].drop_duplicates()
    presence["has_entry"] = 1

    wide = (
        presence.pivot_table(
            index=work_id_cols,
            columns="country_iso2",
            values="has_entry",
            fill_value=0,
            aggfunc="max",
        )
        .astype(int)
        .reset_index()
    )

    # 원본 df에 merge → 각 행은 자신의 작품(시즌)에 대한 모든 국가 플래그를 추가로 가짐
    df_with_flags = pd.merge(df, wide, on=work_id_cols, how="left")

    return df_with_flags


def add_semantic_similarity(df: pd.DataFrame) -> pd.DataFrame:
    """
    현지 제목(tmdb_local_title)과 한국어 원제(tmdb_ko_name) 간의 
    의미적 유사도를 BERT 모델로 측정하여 컬럼을 추가합니다.
    """
    if "tmdb_local_title" not in df.columns or "tmdb_ko_name" not in df.columns:
        return df

    print("\n>>> [Step 5] BERT(Multilingual-MiniLM)를 이용한 제목 유사도 분석 중...")
    
    # 다국어 지원 모델 (한국어 포함 50+ 언어)
    model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    
    # 중복 계산을 피하기 위해 유니크한 쌍만 추출하여 계산하면 빠르지만, 
    # 구현 편의상 전체 행에 대해 진행합니다.
    local_titles = df["tmdb_local_title"].fillna("").astype(str).tolist()
    ko_titles = df["tmdb_ko_name"].fillna("").astype(str).tolist()

    # 임베딩 생성 및 코사인 유사도 계산
    embeddings_local = model.encode(local_titles, convert_to_tensor=True)
    embeddings_ko = model.encode(ko_titles, convert_to_tensor=True)
    
    # 행별로 1:1 대응하는 코사인 유사도 추출
    cosine_scores = torch.nn.functional.cosine_similarity(embeddings_local, embeddings_ko)
    
    df["title_similarity_score"] = cosine_scores.cpu().numpy()
    return df


def get_literal_vs_free_translation_score(korean_title: str, local_title: str, max_retries: int = 3) -> float:
    """
    GPT API를 사용하여 현지제목과 한국어 원제의 의미 유사도를 평가합니다.
    
    Args:
        korean_title: 한국어 원제
        local_title: 현지 번역 제목
        max_retries: API 호출 실패 시 재시도 횟수
    
    Returns:
        0.0 ~ 1.0 범위의 값. 1에 가까울수록 의미가 유사, 0에 가까울수록 의미가 다름
    """
    if not OPENAI_API_KEY or not korean_title or not local_title:
        return 0.5  # API 키 없거나 제목 없으면 중간값 반환
    
    prompt = f"""당신은 번역 분석 전문가입니다. 
한국어 원제와 현지 번역 제목을 비교하여 두 제목의 의미가 얼마나 유사한지 평가하세요.
직역인지 의역인지는 상관없고, 오직 의미의 유사도만 판단하세요.

평가 기준:
- 1.0: 의미가 거의 동일 (같은 개념/주제를 나타냄)
- 0.8: 의미가 매우 유사 (핵심 의미는 같음)
- 0.5: 의미가 부분적으로 유사 (일부 공통점 있음)
- 0.2: 의미가 거의 다름 (겹치는 의미 거의 없음)
- 0.0: 의미가 완전히 다름 (관계없는 두 제목)

# Few-shot 예제 (의미 유사도 기준):

예제 1 (의미 동일, score: 0.95):
한국어 원제: 더 글로리
현지 번역 제목: The Glory
평가: 두 제목 모두 "영광/찬란함"의 개념을 나타냄. 의미 완전 동일.
{{"score": 0.95, "reasoning": "두 제목이 동일한 의미(영광)를 표현"}}

예제 2 (의미 동일, score: 0.90):
한국어 원제: 오징어 게임
현지 번역 제목: Squid Game
평가: 한국 전래 게임 "오징어 게임"과 영문 제목이 정확히 같은 의미. 의미 동일.
{{"score": 0.90, "reasoning": "같은 게임을 지칭하는 의미 동일한 표현"}}

예제 3 (의미 부분 유사, score: 0.55):
한국어 원제: 휘성 (인명)
현지 번역 제목: Moving (감동)
평가: 원제는 단순 인명, 번역은 감동/움직임의 의미. 공통점 약함.
{{"score": 0.55, "reasoning": "원제는 인명이고 번역은 감정 표현으로 의미가 부분적으로만 관련"}}

예제 4 (의미 유사, score: 0.75):
한국어 원제: 이상한 변호사 우영우 (이상한 변호사)
현지 번역 제목: Extraordinary Attorney Woo (뛰어난 변호사)
평가: 둘 다 "특이한/뛰어난 변호사"를 의미. 표현만 다르고 의미 유사.
{{"score": 0.75, "reasoning": "변호사의 특수성을 나타내는 의미 유사"}}

예제 5 (의미 다름, score: 0.10):
한국어 원제: 킹덤 (왕국/나라)
현지 번역 제목: Restricted Area (제한된 영역)
평가: 원제는 왕국의 의미, 번역은 접근 제한. 의미 거의 다름.
{{"score": 0.10, "reasoning": "원제와 번역이 나타내는 의미가 거의 겹치지 않음"}}

이제 다음 제목 쌍을 의미 유사도로 평가하세요:


한국어 원제: {korean_title}
현지 번역 제목: {local_title}

JSON 형식으로 응답하세요:
{{"score": 0.0~1.0 사이의 숫자, "reasoning": "평가 이유"}}

응답은 JSON만 포함하세요."""

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=TRANSLATION_MODEL,
                messages=[
                    {"role": "system", "content": "You are a translation analysis expert. Always respond with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0,
                max_tokens=200,
                response_format={"type": "json_object"},
            )

            response_text = response.choices[0].message.content.strip()

            # JSON 추출
            result = json.loads(response_text)
            score = float(result.get("score", 0.5))
            score = max(0.0, min(1.0, score))  # 0~1 범위로 클립핑

            return score

        except (json.JSONDecodeError, KeyError, ValueError, TypeError) as e:
            print(f"  [경고] JSON 파싱 오류 (시도 {attempt+1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(1)
        except openai.RateLimitError:
            print(f"  [경고] API Rate Limit (시도 {attempt+1}/{max_retries})")
            time.sleep(2)
        except openai.APIError as e:
            print(f"  [경고] API 오류 (시도 {attempt+1}/{max_retries}): {e}")
            time.sleep(1)
    
    return 0.5  # 모든 재시도 실패 시 중간값 반환


def add_translation_type_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    GPT API를 사용하여 각 제목 번역의 직역/의역 정도를 0~1 스케일로 평가합니다.
    
    0에 가까울수록 의역, 1에 가까울수록 직역
    
    이 함수는 rate limit을 고려하여 일괄 처리합니다.
    """
    if "tmdb_local_title" not in df.columns or "tmdb_ko_name" not in df.columns:
        print("[정보] tmdb_local_title 또는 tmdb_ko_name 컬럼 없음 - translation_type_score 스킵")
        return df
    
    if not OPENAI_API_KEY:
        print("[정보] OPENAI_API_KEY 환경변수 미설정 - translation_type_score 스킵")
        df["translation_type_score"] = 0.5  # 기본값 설정
        return df
    
    print("\n>>> [Step 5-1] GPT API를 이용한 직역/의역 판단 중...")
    
    df = df.copy()
    scores = []
    
    # 유니크한 (korean_title, local_title) 쌍만 분석하여 중복 계산 방지
    unique_pairs = df[["tmdb_ko_name", "tmdb_local_title"]].drop_duplicates().reset_index(drop=True)
    pair_scores = {}
    
    for idx, row in unique_pairs.iterrows():
        korean = str(row["tmdb_ko_name"]).strip()
        local = str(row["tmdb_local_title"]).strip()
        
        # 제목이 동일하거나 비어있으면 0.5 (중간값)
        if korean == local or not korean or not local:
            score = 0.5
        else:
            score = get_literal_vs_free_translation_score(korean, local)
        
        pair_scores[(korean, local)] = score
        print(f"  [{idx+1}/{len(unique_pairs)}] {korean} → {local}: {score:.2f}")
        time.sleep(0.05)  # Rate limit 회피 (429 발생 시 아래 except 에서 2초 백오프)
    
    # 원본 df의 각 행에 대해 스코어 적용
    for idx, row in df.iterrows():
        korean = str(row["tmdb_ko_name"]).strip()
        local = str(row["tmdb_local_title"]).strip()
        score = pair_scores.get((korean, local), 0.5)
        scores.append(score)
    
    df["translation_type_score"] = scores
    print(f">>> translation_type_score 추가 완료")
    return df


def check_original_based(korean_title: str, english_title: str, genres: str, max_retries: int = 3) -> str:
    """
    GPT API를 사용하여 작품이 원작 기반인지 오리지널인지 판단합니다.
    
    Args:
        korean_title: 한국어 원제
        english_title: 영어 제목
        genres: 장르 (쉼표로 구분)
        max_retries: API 호출 실패 시 재시도 횟수
    
    Returns:
        "Original" (오리지널) 또는 "Adaptation" (원작 기반) 또는 "Unknown" (판단 불가)
    """
    if not OPENAI_API_KEY or not korean_title or not english_title:
        return "Unknown"
    
    prompt = f"""당신은 영상 산업 전문가입니다.
주어진 한국 TV 드라마/시리즈가 원작 기반인지 오리지널인지 판단하세요.

작품 정보:
- 한국어 제목: {korean_title}
- 영어 제목: {english_title}
- 장르: {genres}

평가 기준:
- "Adaptation": 웹툰, 웹소설, 소설, 만화, 영화, 해외 드라마 등 기존 작품을 원작으로 제작된 작품
- "Original": 새로 창작된 오리지널 시나리오 기반 작품
- "Unknown": 이 작품 자체를 전혀 모를 때에만 사용

중요:
- 이 작품을 알고 있다면 반드시 Original 또는 Adaptation 중 하나로 판단하세요.
- 확신이 100%가 아니어도 더 가능성이 높은 쪽을 고르세요.
- "Unknown"은 제목을 들어본 적조차 없어 아무 정보가 없을 때만 쓰는 최후의 선택지입니다.
- 드라마 방영과 함께/이후에 나온 웹툰(미디어믹스)은 원작이 아닙니다. 이 경우는 Original 입니다.
- reasoning 에는 판단 근거가 된 원작명과 작가를 적으세요.

# Few-shot 예제:

예제 1 (Original):
한국어 제목: 더 글로리
영어 제목: The Glory
장르: Drama, Crime
판단: 넷플릭스 오리지널 시나리오로 제작된 작품입니다.
{{"result": "Original", "reasoning": "넷플릭스 오리지널 드라마로, 새로운 시나리오 창작"}}

예제 2 (Original):
한국어 제목: 오징어 게임
영어 제목: Squid Game
장르: Drama, Thriller
판단: 새로운 오리지널 시나리오로 제작된 작품입니다.
{{"result": "Original", "reasoning": "완전한 오리지널 창작 시나리오"}}

예제 3 (Adaptation):
한국어 제목: D.P.
영어 제목: D.P.
장르: Drama, War & Politics
판단: 김보통 작가의 웹툰 "D.P 개의 날"을 원작으로 제작되었습니다.
{{"result": "Adaptation", "reasoning": "김보통 웹툰 'D.P 개의 날' 원작"}}

예제 4 (Adaptation):
한국어 제목: 킹덤
영어 제목: Kingdom
장르: Drama, Horror
판단: 웹툰 "킹덤"을 원작으로 제작되었습니다.
{{"result": "Adaptation", "reasoning": "웹툰 기반 작품"}}

예제 5 (Adaptation):
한국어 제목: 유미의 세포들
영어 제목: Yumi's Cells
장르: Romance, Comedy
판단: 웹툰 "유미의 세포들"을 원작으로 제작되었습니다.
{{"result": "Adaptation", "reasoning": "웹툰 원작 개작"}}

이제 다음 작품을 판단하세요:

한국어 제목: {korean_title}
영어 제목: {english_title}
장르: {genres}

JSON 형식으로 응답하세요:
{{"result": "Original" 또는 "Adaptation" 또는 "Unknown", "reasoning": "판단 이유"}}

응답은 JSON만 포함하세요."""

    for attempt in range(max_retries):
        try:
            # 원작 판별은 세계지식 과제라 소형 모델이 약하다.
            # gpt-4o-mini 로는 76작품 중 47개(62%)가 Unknown 이었다.
            # 호출이 작품 수만큼(≈76회)뿐이라 상위 모델을 써도 비용이 미미하다.
            # 주의: gpt-5.x 계열은 max_tokens 를 거부한다(max_completion_tokens 사용),
            #       temperature 도 넘기지 않는다.
            response = client.chat.completions.create(
                model=ORIGINAL_BASED_MODEL,
                messages=[
                    {"role": "system", "content": "You are a film industry expert. Always respond with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                max_completion_tokens=500,
                response_format={"type": "json_object"},
            )

            response_text = response.choices[0].message.content.strip()

            # JSON 추출
            result = json.loads(response_text)
            result_str = str(result.get("result", "Unknown")).strip()

            # 응답 정규화
            if result_str in ("Original", "Adaptation"):
                return result_str
            else:
                return "Unknown"

        except (json.JSONDecodeError, KeyError, ValueError, TypeError) as e:
            print(f"  [경고] JSON 파싱 오류 (시도 {attempt+1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(1)
        except openai.RateLimitError:
            print(f"  [경고] API Rate Limit (시도 {attempt+1}/{max_retries})")
            time.sleep(2)
        except openai.APIError as e:
            print(f"  [경고] API 오류 (시도 {attempt+1}/{max_retries}): {e}")
            time.sleep(1)
    
    return "Unknown"


def add_original_based_info(df: pd.DataFrame) -> pd.DataFrame:
    """
    GPT API를 사용하여 각 작품이 원작 기반인지 오리지널인지 판단합니다.
    """
    if "tmdb_ko_name" not in df.columns or "tmdb_english_title" not in df.columns:
        print("[정보] 필요한 컬럼 없음 - original_based 스킵")
        return df
    
    if not OPENAI_API_KEY:
        print("[정보] OPENAI_API_KEY 환경변수 미설정 - original_based 스킵")
        df["original_based"] = "Unknown"
        return df
    
    print("\n>>> [Step 5-2] GPT API를 이용한 원작 기반 판단 중...")
    
    df = df.copy()
    results = []
    
    # 유니크한 작품 정보만 분석하여 중복 계산 방지
    unique_works = df[["tmdb_ko_name", "tmdb_english_title", "tmdb_genres"]].drop_duplicates().reset_index(drop=True)
    work_results = {}
    
    for idx, row in unique_works.iterrows():
        korean = str(row["tmdb_ko_name"]).strip()
        english = str(row["tmdb_english_title"]).strip()
        genres = str(row["tmdb_genres"]).strip() if pd.notna(row["tmdb_genres"]) else ""
        
        if not korean or not english:
            result = "Unknown"
        else:
            result = check_original_based(korean, english, genres)
        
        work_results[(korean, english, genres)] = result
        print(f"  [{idx+1}/{len(unique_works)}] {korean} ({english}): {result}")
        time.sleep(0.05)  # Rate limit 회피 (429 발생 시 아래 except 에서 2초 백오프)
    
    # 원본 df의 각 행에 대해 결과 적용
    for idx, row in df.iterrows():
        korean = str(row["tmdb_ko_name"]).strip()
        english = str(row["tmdb_english_title"]).strip()
        genres = str(row["tmdb_genres"]).strip() if pd.notna(row["tmdb_genres"]) else ""
        result = work_results.get((korean, english, genres), "Unknown")
        results.append(result)
    
    df["original_based"] = results
    print(f">>> original_based 추가 완료")
    return df


def main():
    parser = argparse.ArgumentParser(
        description="TMDB 한국 넷플릭스 오리지널과 넷플릭스 TOP10 데이터를 매칭하는 스크립트"
    )
    # [수정 1] 입력 파일명 변경 (확장자가 .xlsx라면 .csv를 .xlsx로 바꾸세요)
    parser.add_argument(
        "--input",
        "-i",
        required=False,
        default="2026-01-07_global_weekly.xlsx", 
        help="넷플릭스 TOP10 원본 파일 경로",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="k_originals_final_with_korean_title.csv",
        help="결과를 저장할 csv 파일 경로 (내부적으로 to_csv 로 저장됩니다)",
    )
    parser.add_argument(
        "--year-start",
        type=int,
        default=2022,
        help="분석 시작 연도",
    )
    parser.add_argument(
        "--year-end",
        type=int,
        default=2025,
        help="분석 종료 연도",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="스모크 테스트용. 0보다 크면 TMDB 마스터에서 앞 N개 작품만 처리한다. "
             "GPT 호출 비용 없이 4~6단계를 한 번에 검증할 때 쓴다.",
    )

    args = parser.parse_args()

    print("==============================================")
    print(" TMDB 한국 넷플릭스 오리지널 + TOP10 매칭 실행")
    print("==============================================")
    print(f"- 입력 파일: {args.input}")
    print(f"- 출력 파일: {args.output}")
    if args.limit:
        print(f"- [스모크 모드] 마스터 상위 {args.limit}개 작품만 처리")

    # 1. 마스터 리스트 확보
    df_k_master = get_k_netflix_originals_final(
        year_start=args.year_start,
        year_end=args.year_end,
        limit=args.limit,
    )

    # 2. 원본 데이터 로드
    print("\n>>> [Step 2] 넷플릭스 TOP 10 원본 파일 로드 중...")
    try:
        df_raw = load_top10_file(args.input)
    except FileNotFoundError:
        print(f"\n[오류] '{args.input}' 파일을 찾을 수 없습니다.")
        print("파일이 존재하는지, 이름 뒤에 확장자(.csv 또는 .xlsx)가 정확한지 확인해주세요.")
        return

    # [중요] presence 컬럼 백업 로직 (기존 유지)
    presence_cols_raw = [
        c for c in df_raw.columns 
        if len(c) == 2 and c.isupper() and c not in ("ID", "TV", "KR") # "US" 제거 (미국 데이터 보존)
    ]
    
    if presence_cols_raw:
        df_presence_backup = df_raw[["country_iso2", "show_title", "season_title"] + presence_cols_raw].copy()
        if "season_title" not in df_presence_backup.columns or df_presence_backup["season_title"].isna().all():
            df_presence_backup["season_title"] = df_presence_backup["show_title"]
    else:
        df_presence_backup = None

    # 3. 매칭 및 처리
    print(">>> [Step 3] 매칭 및 최초 진입 주차 계산 중...")
    df_first_entry = process_top10(
        df_raw=df_raw,
        df_k_master=df_k_master,
        year_start=args.year_start,
        year_end=args.year_end,
    )

    # presence 재첨부 로직 (기존 코드 유지)
    if df_presence_backup is not None:
        df_first_entry = df_first_entry.copy()
        for col in presence_cols_raw:
            if col not in df_first_entry.columns:
                df_first_entry[col] = 0
        
        for idx, row in df_first_entry.iterrows():
            country = row.get("country_iso2")
            show = row.get("show_title")
            season = row.get("season_title", show)
            
            mask = (df_presence_backup["country_iso2"] == country) & \
                   (df_presence_backup["show_title"] == show) & \
                   ((df_presence_backup["season_title"] == season) | 
                    (df_presence_backup["season_title"] == show))
            
            if mask.any():
                src_row = df_presence_backup[mask].iloc[0]
                for col in presence_cols_raw:
                    df_first_entry.at[idx, col] = src_row[col]

    # 4. 현지제목 추가
    df_first_entry = enrich_with_local_titles(df_first_entry)

    # 5. 의미적 유사도 추가
    df_first_entry = add_semantic_similarity(df_first_entry)

    # 5-1. 직역/의역 판단 스코어 추가 (GPT API)
    df_first_entry = add_translation_type_score(df_first_entry)

    # 5-2. 원작 기반 여부 판단 추가 (GPT API)
    df_first_entry = add_original_based_info(df_first_entry)

    # 6. presence 플래그 추가
    df_first_entry = add_presence_columns(df_first_entry)

    # [수정 2] 컬럼이 사라지지 않도록 저장 로직 개선
    # (1) 우선순위 컬럼
    priority_cols = [
        "country_iso2", "week", "weekly_rank", "show_title", "season_title",
        "tmdb_local_title", "tmdb_local_title_source", "tmdb_english_title",
        "tmdb_ko_name", "tmdb_genres", "original_based", "title_similarity_score", "translation_type_score", "tmdb_id", "tmdb_release_date",
        
    ]
    final_priority = [c for c in priority_cols if c in df_first_entry.columns]

    # (2) 국가 코드 컬럼 (미국 US 포함, 한국 KR 제외)
    presence_cols = [
        c for c in df_first_entry.columns
        if len(c) == 2 and c.isupper() and c not in ("ID", "TV", "KR") 
    ]
    presence_cols = sorted(list(set(presence_cols)))

    # (3) 나머지 모든 컬럼 (누락 방지)
    existing = set(final_priority + presence_cols)
    remaining = [c for c in df_first_entry.columns if c not in existing]

    # 최종 컬럼 합치기
    final_cols = final_priority + presence_cols + remaining
    
    print(f"\n[디버그] 최종 저장되는 컬럼 수: {len(final_cols)}")

    # 결과 저장
    df_first_entry[final_cols].to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"\n>>> 결과 파일 저장 완료: {os.path.abspath(args.output)}")
    # (옵션) 필요하면 별도의 presence 파일도 만들고 싶을 때 아래 주석을 해제하면 됨.
    # base, ext = os.path.splitext(args.output)
    # long_output = base + "_presence_long.csv"
    # wide_output = base + "_presence_matrix.csv"
    # print("\n>>> 작품(시즌) × 국가 presence 매트릭스 생성 중...")
    # save_presence_matrices(df_first_entry, long_output, wide_output)



if __name__ == "__main__":
    main()

