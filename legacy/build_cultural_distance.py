"""한국 기준 문화적 거리(cultural distance) 변수 생성.

왜 필요한가
-----------
기존 보고서의 국가 그룹(A=비친숙 / B=친숙)은 "국가별 관측 빈도"로 정의되었다.
그런데 종속변수가 Top5 진입 여부이므로, 차트에 자주 오른 나라를 B로 묶은 것은
**원인 변수를 결과로 정의한 순환(circularity)** 이다.
보고서 4.4절도 "실험설계 상 B그룹을 top10 차트인이 많이 된 그룹으로 설정하였기에
다소 당연"이라고 스스로 인정하고 있다.

이 스크립트는 그 자리를 대신할 **외생적(exogenous)** 낯섦 지표를 만든다.
홉스테드 6차원으로 한국과의 문화적 거리를 계산하면, 넷플릭스 성적과
독립적으로 정의되므로 H2를 순환 없이 다시 검정할 수 있다.

산출 변수
---------
cd_kogut_singh   : Kogut & Singh(1988) 지수. 6차원 분산 정규화 제곱거리의 평균.
cd_euclidean     : 표준화 유클리드 거리 (대안 지표, 강건성 확인용).
d_pdi ... d_ivr  : 차원별 부호 있는 차이 (해당국 − 한국). 어느 차원이 끄는지 확인용.
hof_estim        : 홉스테드 추정치 플래그 (0=실측, 1=추정, 2=불명). 민감도 분석용.
hof_match        : exact / alias / territory_proxy — 매칭 방식. 감사 가능하게 남긴다.

사용
----
python build_cultural_distance.py
  --hofstede "Hofstedes Dimensions Data.csv"
  --netflix  "k_originals_final_with_korean_title.csv"
  --output   "cultural_distance_by_country.csv"
"""
from __future__ import annotations

import argparse
import unicodedata

import numpy as np
import pandas as pd

DIMS = ["pdi", "idv", "mas", "uai", "ltowvs", "ivr"]
REFERENCE = "South Korea"

# 넷플릭스 country_name → 홉스테드 country 표기 차이
ALIAS = {
    "United States": "U.S.A.",
    "Czech Republic": "Czech Rep",
    "Dominican Republic": "Dominican Rep",
    "Slovakia": "Slovak Rep",
}

# 프랑스 해외県. 홉스테드에 단독 항목이 없어 본토 프랑스 값을 대리로 쓴다.
# 언어·행정·유통이 프랑스와 동일하므로 방어 가능하지만, 대리값임을 컬럼에 남겨
# 민감도 분석에서 제외할 수 있게 한다.
TERRITORY_PROXY = {
    "Guadeloupe": "France",
    "Martinique": "France",
    "Réunion": "France",
    "New Caledonia": "France",
}


def norm_name(s: str) -> str:
    """비교용 국가명 정규화 (악센트·대소문자·공백·구두점 제거)."""
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return "".join(ch for ch in s.lower() if ch.isalnum())


def load_hofstede(path: str) -> pd.DataFrame:
    """확장자가 .csv 여도 실제로는 xlsx 이므로 내용을 보고 읽는다."""
    with open(path, "rb") as fh:
        magic = fh.read(4)

    if magic[:2] == b"PK":  # zip = xlsx
        df = pd.read_excel(path, engine="openpyxl")
    else:
        df = pd.read_csv(path)

    missing = [c for c in ["country"] + DIMS if c not in df.columns]
    if missing:
        raise KeyError(f"홉스테드 파일에 필요한 컬럼이 없습니다: {missing}")

    for c in DIMS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if "estim" in df.columns:
        df["estim"] = pd.to_numeric(df["estim"], errors="coerce")
    else:
        df["estim"] = np.nan

    df["_key"] = df["country"].map(norm_name)
    return df


def build(hof: pd.DataFrame, countries: pd.DataFrame) -> pd.DataFrame:
    """countries: country_iso2, country_name 두 컬럼."""
    lookup = hof.set_index("_key")

    ref_key = norm_name(REFERENCE)
    if ref_key not in lookup.index:
        raise KeyError(f"기준국 '{REFERENCE}' 가 홉스테드 데이터에 없습니다")
    ref = lookup.loc[ref_key, DIMS].astype("float64")

    # Kogut–Singh 의 분산은 "가용한 전체 국가" 기준으로 잡는다.
    # (분석 표본으로 잡으면 표본이 바뀔 때 지수가 흔들려 비교가 안 된다)
    var = hof[DIMS].var(ddof=1)
    if (var <= 0).any():
        raise ValueError(f"분산이 0 이하인 차원이 있습니다: {var[var <= 0].index.tolist()}")

    rows = []
    for _, r in countries.iterrows():
        name = str(r["country_name"])

        target, how = name, "exact"
        if name in ALIAS:
            target, how = ALIAS[name], "alias"
        elif name in TERRITORY_PROXY:
            target, how = TERRITORY_PROXY[name], "territory_proxy"

        key = norm_name(target)
        rec = {
            "country_iso2": r["country_iso2"],
            "country_name": name,
            "hof_country": None,
            "hof_match": None,
            "hof_estim": np.nan,
            "cd_kogut_singh": np.nan,
            "cd_euclidean": np.nan,
        }
        for d in DIMS:
            rec[f"d_{d}"] = np.nan

        if key in lookup.index:
            row = lookup.loc[key]
            vals = row[DIMS].astype("float64")
            if vals.notna().all():
                diff = vals - ref
                rec["hof_country"] = row["country"]
                rec["hof_match"] = how
                rec["hof_estim"] = row.get("estim", np.nan)
                rec["cd_kogut_singh"] = float((diff.pow(2) / var).mean())
                rec["cd_euclidean"] = float(np.sqrt((diff.pow(2) / var).sum()))
                for d in DIMS:
                    rec[f"d_{d}"] = float(diff[d])
            else:
                rec["hof_match"] = "incomplete_dims"
        else:
            rec["hof_match"] = "unmatched"

        rows.append(rec)

    out = pd.DataFrame(rows)
    # 회귀에 바로 넣을 수 있게 표준화판도 같이 낸다.
    ok = out["cd_kogut_singh"].notna()
    if ok.sum() > 1:
        z = out.loc[ok, "cd_kogut_singh"]
        out.loc[ok, "cd_z"] = (z - z.mean()) / z.std(ddof=1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="한국 기준 홉스테드 문화적 거리 생성")
    ap.add_argument("--hofstede", default="Hofstedes Dimensions Data.csv")
    ap.add_argument("--netflix", default="k_originals_final_with_korean_title.csv")
    ap.add_argument("--output", default="cultural_distance_by_country.csv")
    args = ap.parse_args()

    hof = load_hofstede(args.hofstede)
    print(f">>> 홉스테드 로드: {len(hof)}개국")

    nf = pd.read_csv(args.netflix)
    for c in ("country_iso2", "country_name"):
        if c not in nf.columns:
            raise KeyError(f"넷플릭스 파일에 '{c}' 컬럼이 없습니다")
    countries = (
        nf[["country_iso2", "country_name"]]
        .dropna()
        .drop_duplicates()
        .sort_values("country_iso2")
        .reset_index(drop=True)
    )
    print(f">>> 넷플릭스 국가: {len(countries)}개")

    out = build(hof, countries)

    matched = out["cd_kogut_singh"].notna()
    print(f"\n>>> 매칭 결과: {int(matched.sum())} / {len(out)}")
    print(out["hof_match"].value_counts().to_string())

    unmatched = out.loc[~matched, ["country_iso2", "country_name"]]
    if len(unmatched):
        print(f"\n[미매칭 {len(unmatched)}개국 — 홉스테드에 해당 국가 없음]")
        print("  " + ", ".join(f"{r.country_iso2}({r.country_name})"
                               for r in unmatched.itertuples()))

    if matched.any():
        s = out.loc[matched].sort_values("cd_kogut_singh")
        print("\n[한국과 문화적으로 가까운 5개국]")
        print(s.head(5)[["country_iso2", "hof_country", "cd_kogut_singh"]].to_string(index=False))
        print("\n[한국과 문화적으로 먼 5개국]")
        print(s.tail(5)[["country_iso2", "hof_country", "cd_kogut_singh"]].to_string(index=False))

    out.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"\n>>> 저장 완료: {args.output}")
    print("    회귀에는 country_iso2 로 조인해서 cd_z (표준화) 를 쓰면 된다.")


if __name__ == "__main__":
    main()
