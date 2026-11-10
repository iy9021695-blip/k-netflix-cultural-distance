"""포트폴리오의 홉스테드 6차원 문화적 거리 계산을 통합한 모듈.

원본: 포트폴리오/build_cultural_distance.py.
국가 분산은 전체 홉스테드 파일 기준(ddof=1), 부분 차원 평균은 금지한다.
"""
from __future__ import annotations

import argparse
import json
import unicodedata

import numpy as np
import pandas as pd

from k_netflix_originals import country_codes, load_top10_file, require_columns, unique_rows, write_table

DIMS = ["pdi", "idv", "mas", "uai", "ltowvs", "ivr"]
REFERENCE = "South Korea"
ALIAS = {"United States": "U.S.A.", "Czech Republic": "Czech Rep",
         "Dominican Republic": "Dominican Rep", "Slovakia": "Slovak Rep"}
TERRITORY_PROXY = {"Guadeloupe": "France", "Martinique": "France",
                   "Réunion": "France", "New Caledonia": "France"}
METHOD = "Kogut-Singh-style six-dimension mean((country-KR)^2/variance); variance=entire supplied Hofstede file, per-dimension ddof=1"


def norm_name(value):
    value = unicodedata.normalize("NFKD", str(value))
    return "".join(c for c in value.casefold() if c.isalnum() and not unicodedata.combining(c))


def load_hofstede(path):
    df = load_top10_file(path)
    require_columns(df, ["country"] + DIMS, "Hofstede")
    df = df.copy()
    if df.country.astype(str).str.strip().eq("").any():
        raise ValueError("Hofstede country 이름이 비어 있습니다.")
    for dim in DIMS:
        # 파일에는 #NULL! 등 명시적 결측 표기가 있을 수 있다.
        values = df[dim].replace({"": pd.NA, "#NULL!": pd.NA, "NA": pd.NA, "N/A": pd.NA})
        df[dim] = pd.to_numeric(values, errors="raise")
    df["estim"] = pd.to_numeric(df.get("estim", pd.Series(np.nan, index=df.index)),
                               errors="coerce")
    df["_key"] = df.country.map(norm_name)
    unique_rows(df, ["_key"], "Hofstede 국가명")
    return df


def build(hof, countries, allow_territory_proxy=False):
    require_columns(hof, ["country", "_key"] + DIMS, "Hofstede")
    require_columns(countries, ["country_iso2", "country_name"], "국가 목록")
    unique_rows(hof, ["_key"], "Hofstede 국가명")
    countries = countries[["country_iso2", "country_name"]].copy()
    countries["country_iso2"] = country_codes(countries.country_iso2)
    unique_rows(countries, ["country_iso2"], "문화적 거리 국가 목록")
    lookup = hof.set_index("_key")
    reference_key = norm_name(REFERENCE)
    if reference_key not in lookup.index:
        raise ValueError("Hofstede 파일에 기준국 South Korea가 없습니다.")
    ref = lookup.loc[reference_key, DIMS].astype(float)
    if not np.isfinite(ref).all():
        raise ValueError("한국 기준국의 6개 차원이 모두 필요합니다.")
    variance = hof[DIMS].astype(float).var(ddof=1)
    if not np.isfinite(variance).all() or (variance <= 0).any():
        raise ValueError("모든 차원의 분산은 유한한 양수여야 합니다.")
    rows = []
    for record in countries.to_dict("records"):
        name = record["country_name"]
        target, how = name, "exact"
        if name in ALIAS:
            target, how = ALIAS[name], "alias"
        elif name in TERRITORY_PROXY:
            target, how = TERRITORY_PROXY[name], "territory_proxy"
        row = {
            **record, "hof_country": "", "hof_match": how, "hof_estim": np.nan,
            "cd_kogut_singh": np.nan, "cd_euclidean": np.nan,
            **{f"d_{dim}": np.nan for dim in DIMS},
            "cultural_distance_method": METHOD,
        }
        if how == "territory_proxy" and not allow_territory_proxy:
            row["hof_match"] = "territory_proxy_excluded"
            rows.append(row)
            continue
        key = norm_name(target)
        if key not in lookup.index:
            row["hof_match"] = "unmatched"
        else:
            found = lookup.loc[key]
            row["hof_country"] = found["country"]
            row["hof_estim"] = found.get("estim", np.nan)
            values = found[DIMS].astype(float)
            if not np.isfinite(values).all():
                row["hof_match"] = "incomplete_dims"
            else:
                difference = values - ref
                scaled = difference.pow(2) / variance
                row["cd_kogut_singh"] = float(scaled.mean())
                row["cd_euclidean"] = float(np.sqrt(scaled.sum()))
                for dim in DIMS:
                    row[f"d_{dim}"] = float(difference[dim])
        rows.append(row)
    if not rows:
        raise ValueError("문화적 거리 대상 국가가 없습니다.")
    result = pd.DataFrame(rows)
    values = result.cd_kogut_singh
    deviation = values.std(ddof=1)
    result["cd_z"] = (values - values.mean()) / deviation if pd.notna(deviation) and deviation > 0 else np.nan
    result.attrs["variance"] = variance.to_dict()
    result.attrs["variance_country_counts"] = hof[DIMS].notna().sum().to_dict()
    result.attrs["reference"] = REFERENCE
    result.attrs["allow_territory_proxy"] = allow_territory_proxy
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hofstede", required=True)
    parser.add_argument("--netflix", required=True, help="country_iso2,country_name이 있는 원본/국가 CSV")
    parser.add_argument("--output", default="cultural_distance_by_country.csv")
    parser.add_argument("--allow-territory-proxy", action="store_true")
    args = parser.parse_args()
    raw = load_top10_file(args.netflix)
    countries = raw[["country_iso2", "country_name"]].drop_duplicates()
    result = build(load_hofstede(args.hofstede), countries, args.allow_territory_proxy)
    write_table(result, args.output)
    print(json.dumps({"rows": len(result), "matches": int(result.cd_kogut_singh.notna().sum()),
                      **result.attrs}, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
