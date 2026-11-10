"""Small, explicitly proxy-based exploratory analysis; no mutation of verified inputs."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd

from k_netflix_enrichment import add_semantic_similarity
from k_netflix_model import fit_mixed_logit
from k_netflix_originals import load_top10_file

ROOT = Path(__file__).resolve().parent
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"


def select_sample(panel, policy):
    if policy["original_definition"] != "netflix_commissioned_or_planned_original_only":
        raise ValueError("This analysis requires the user-selected commissioning policy.")
    approvals = policy["strict_reviewed_works"]
    ids = [row["work_id"] for row in approvals]
    if len(ids) != len(set(ids)) or not all(row.get("source") for row in approvals):
        raise ValueError("Duplicate or unsourced commissioning review")
    keep = (panel.work_id.isin(ids) & panel.current_display_verified.eq(True)
            & panel.current_local_title.fillna("").str.strip().ne("")
            & panel.first_week_top10.notna() & panel.cultural_distance_reported.notna())
    data = panel.loc[keep].copy()
    if data.empty or data.duplicated(["work_id", "country_iso2"]).any():
        raise ValueError("No usable sample or duplicate work-country pairs")
    data["historical_local_title_verified_original"] = data.local_title_verified
    data["tmdb_local_title"] = data.current_local_title
    # This flag means current display verified ONLY in this exploratory copy.
    data["local_title_verified"] = 1
    data["title_verification_basis"] = "current_official_catalog_exploratory_proxy_not_historical"
    data["cultural_distance"] = data.cultural_distance_reported.astype(float)
    data["cultural_distance_status"] = "exploratory_fixed_country_proxy_reference_date_unknown"
    data["cohort_policy_status"] = "netflix_commissioning_reviewed_for_exploratory_sample"
    data["commissioning_source"] = data.work_id.map({r["work_id"]: r["source"] for r in approvals})
    data["analysis_stage"] = "exploratory"
    return data


def summarize(frame, group):
    return frame.groupby(group, dropna=False).agg(
        rows=("first_week_top10", "size"), entries=("first_week_top10", "sum"),
        entry_rate=("first_week_top10", "mean"),
        mean_similarity=("title_similarity_score", "mean")).reset_index()


def run(output, panel_path, policy_path):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory; preserving {output}")
    panel_path, policy_path = Path(panel_path).resolve(), Path(policy_path).resolve()
    digests = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (panel_path, policy_path)}
    panel = load_top10_file(panel_path)
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    data = select_sample(panel, policy)
    print(f"Selected {len(data)} rows; loading cached embedding model", flush=True)
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(42)
    snapshot = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True))
    model = SentenceTransformer(str(snapshot), local_files_only=True, device="cpu")
    data = add_semantic_similarity(data, model=model, model_name=MODEL, revision=REVISION)
    if not np.isfinite(data.title_similarity_score).all():
        raise ValueError("Missing/nonfinite similarity; no proxy score imputation allowed")
    models, tables = {}, {}
    for name, year, prior in [("main_no_controls", False, 2), ("year_sensitivity", True, 2),
                              ("prior_sd_1", False, 1), ("prior_sd_4", False, 4)]:
        try:
            result, info = fit_mixed_logit(data, controls=[], include_year=year,
                                           fixed_effect_prior_sd=prior)
            models[name] = info
            tables[name + "_fixed_effects"] = result["model_fixed_effects"]
            tables[name + "_variance"] = result["model_variance"]
        except (ValueError, RuntimeError) as exc:
            models[name] = {"model_status": "failed", "reason": str(exc)}
        print(name, models[name]["model_status"], flush=True)
    if models["main_no_controls"]["model_status"] != "converged":
        raise RuntimeError("Main exploratory model failed; no successful result claimed.")
    by_year = summarize(data, "release_year")
    warnings = [
        "Convenience sample of only five series and three countries; not the 2022–2025 population.",
        "Current country title (observed 2026-09-06) is a proxy, not verified release-period title.",
        "Cultural distance is a fixed-country exploratory proxy with unresolved reference date.",
        "Country Netflix users, franchise, actor/director recognition and exposure controls omitted by user choice.",
        "Only three country groups and five work groups: random-effect variances and interaction are weakly informed.",
        "Release-year cells include all-success/all-failure groups; year-adjusted coefficients can be dominated by priors.",
        "Bayesian VB posterior normal intervals are not frequentist confidence intervals or p-values.",
        "World release announcements are applied to country availability; individual historical catalog snapshots not independently verified.",
        "No causal or final hypothesis conclusions; no inferential power calculation or multiple-testing claim.",
    ]
    report = {"status": "exploratory_models_fitted", "rows": len(data),
              "works": data.work_id.nunique(), "countries": sorted(data.country_iso2.unique()),
              "entries": int(data.first_week_top10.sum()), "nonentries": int(data.first_week_top10.eq(0).sum()),
              "policy": policy, "embedding": {"model": MODEL, "revision": REVISION, "device": "cpu",
                  "network_used": False, "unique_titles": len(set(data.tmdb_ko_name) | set(data.tmdb_local_title))},
              "versions": {name: importlib.metadata.version(name) for name in
                  ("numpy", "pandas", "statsmodels", "sentence-transformers", "torch")},
              "input_sha256": digests, "models": models, "limitations": warnings,
              "method_source": "https://www.statsmodels.org/stable/generated/statsmodels.genmod.bayes_mixed_glm.BinomialBayesMixedGLM.html"}
    for p in (panel_path, policy_path):
        if hashlib.sha256(p.read_bytes()).hexdigest() != digests[str(p)]:
            raise RuntimeError("Input changed during analysis")
    tables.update(sample=data, by_country=summarize(data, "country_iso2"),
                  by_work=summarize(data, "tmdb_ko_name"), by_year=by_year)
    output.mkdir(parents=True)
    for name, frame in tables.items():
        (output / f"{name}.json").write_text(frame.to_json(orient="records", force_ascii=False, indent=2), encoding="utf-8")
    (output / "analysis_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    main = tables["main_no_controls_fixed_effects"]
    lines = ["# 넷플릭스 제작·기획 오리지널 탐색적 분석", "",
             "탐색적 실행은 완료했지만 표본이 매우 작아 가설 채택·기각이나 인과효과를 결론 내릴 수 없다.", "",
             f"표본: {len(data)}건, {data.tmdb_id.nunique()}편 × {data.country_iso2.nunique()}개국. 첫 주 진입 {int(data.first_week_top10.sum())}건, 미진입 {int(data.first_week_top10.eq(0).sum())}건.", "",
             "## 모형", "", "첫 주 Top 10 진입 ~ 제목 유사도 × 문화적 거리 + 국가·작품 랜덤절편.",
             "주모형은 통제변수와 연도효과를 제외한다. 비교 모형에는 연도효과 또는 다른 사전분포를 적용한다.",
             "유사도와 문화적 거리는 분석 표본 내 평균 0, 표준편차 1로 표준화했다.", "",
             "## 주모형 추정치", "", "| 항목 | 로그오즈 계수 | 약 95% 사후구간 |", "| --- | ---: | --- |"]
    labels = {"Intercept": "절편", "title_similarity_score_z": "제목 유사도",
              "cultural_distance_z": "문화적 거리", "title_similarity_score_z:cultural_distance_z": "유사도 × 문화적 거리"}
    for row in main.itertuples():
        lines.append(f"| {labels.get(row.term, row.term)} | {row.posterior_mean_log_odds:.3f} | [{row.approx_95_low:.3f}, {row.approx_95_high:.3f}] |")
    lines += ["", "사후구간은 변분 베이즈 근사이며 p값이나 빈도주의 신뢰구간이 아니다. 주효과는 다른 상호작용 변수가 평균일 때의 관계다.",
              "", "## 설정 변화에 따른 핵심 계수", "", "| 모형 | 유사도 | 문화적 거리 | 상호작용 |", "| --- | ---: | ---: | ---: |"]
    for name in models:
        if models[name]["model_status"] == "converged":
            indexed = tables[name + "_fixed_effects"].set_index("term")
            vals = [indexed.at[t, "posterior_mean_log_odds"] for t in list(labels)[1:]]
            lines.append(f"| {name} | " + " | ".join(f"{x:.3f}" for x in vals) + " |")
    lines += ["", "## 한계", "", "- 5편·3개국의 편의표본이며 전체 모집단을 대표하지 않는다.",
              "- 현재 공식 제목과 시점 미확인 문화적 거리를 탐색적 대리값으로 사용했다. 원래 검증 플래그와 원본 파일은 변경하지 않았다.",
              "- 연도·작품별 결과가 편중되어 있다. 작은 표본의 계수는 사전분포와 연도 설정에 민감할 수 있다.",
              "- 이용자 수·프랜차이즈·배우 및 감독 인지도 등은 통제하지 않았다.",
              "- 불확실성 구간이 0을 포함한다는 사실만으로 효과가 없다고 입증되는 것은 아니다.", "",
              "[전체 설정과 출처](analysis_report.json) · [15건의 입력과 유사도](sample.json)", "",
              "[변분 베이즈 모형 설명](https://www.statsmodels.org/stable/generated/statsmodels.genmod.bayes_mixed_glm.BinomialBayesMixedGLM.html)", ""]
    (output / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel", type=Path, default=ROOT / "portfolio_integration/verification_run_2026-09-06/first_week_panel.json")
    parser.add_argument("--policy", type=Path, default=ROOT / "portfolio_integration/research_policy.json")
    args = parser.parse_args()
    result = run(args.output, args.panel, args.policy)
    print(json.dumps({k: result[k] for k in ("status", "rows", "works", "countries", "entries", "nonentries")}, ensure_ascii=True))
