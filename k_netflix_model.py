"""국가·작품 교차 랜덤절편 로짓, 의미 유사도×문화적 거리 상호작용."""
from __future__ import annotations

import numpy as np
import pandas as pd

ALLOWED_CONTROLS = {
    "log_netflix_users", "is_series", "actor_recognition", "director_recognition",
    "exposure_days",
}


def fit_mixed_logit(panel, controls=None, *, include_year=True, fixed_effect_prior_sd=2):
    from k_netflix_originals import KEYS, require_columns, unique_rows

    if controls is None:
        controls = sorted(ALLOWED_CONTROLS)
    controls = list(dict.fromkeys(controls))
    if not np.isfinite(fixed_effect_prior_sd) or fixed_effect_prior_sd <= 0:
        raise ValueError("Fixed-effect prior SD must be positive and finite.")
    if not set(controls).issubset(ALLOWED_CONTROLS):
        raise ValueError(f"지원하지 않는 모형 통제변수: {set(controls) - ALLOWED_CONTROLS}")
    needed = ["first_week_top10", "title_similarity_score", "cultural_distance"] + controls
    require_columns(panel, KEYS + needed + ["tmdb_id", "local_title_verified", "release_year"], "모형")
    unique_rows(panel, KEYS, "모형 패널")
    data = panel.copy()
    for column in needed:
        data[column] = pd.to_numeric(data[column], errors="raise").astype(float)
    verified = data.local_title_verified.eq(1).fillna(False)
    finite = pd.Series(np.isfinite(data[needed]).all(axis=1), index=data.index)
    data = data.loc[verified & finite].copy()
    if data.empty:
        raise ValueError("모형 적합 가능한 완전 관측값이 없습니다. 현지 제목 검증과 통제변수를 확인하세요.")
    if set(data.first_week_top10.unique()) != {0, 1}:
        raise ValueError("모형에는 종속변수 0과 1이 모두 필요합니다.")
    if data.country_iso2.nunique() < 2 or data.tmdb_id.nunique() < 2:
        raise ValueError("랜덤효과 모형에는 국가와 작품이 각각 2개 이상 필요합니다.")
    data["country_iso2"] = data.country_iso2.astype(str)
    # 시즌 단위에서도 같은 시리즈의 시즌을 같은 작품 랜덤효과로 묶는다.
    data["series_group"] = data.tmdb_id.astype(str)
    data["release_year"] = data.release_year.astype(int)
    transformations, dropped = {}, []
    terms = []
    for column in ["title_similarity_score", "cultural_distance"] + controls:
        values = data[column].astype(float)
        deviation = float(values.std(ddof=0))
        if deviation < 1e-12:
            if column in ("title_similarity_score", "cultural_distance"):
                raise ValueError(f"핵심 변수 {column}의 변이가 없어 상호작용을 추정할 수 없습니다.")
            dropped.append(column)
            continue
        center = float(values.mean())
        transformed = column + "_z"
        data[transformed] = (values - center) / deviation
        transformations[column] = {"mean": center, "sd_population": deviation}
        if column in controls:
            terms.append(transformed)
    formula = "first_week_top10 ~ title_similarity_score_z * cultural_distance_z"
    if terms:
        formula += " + " + " + ".join(terms)
    if include_year and data.release_year.nunique() > 1:
        formula += " + C(release_year)"
    try:
        from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    except ImportError as exc:
        raise ImportError("모형 적합에는 statsmodels가 필요합니다: python -m pip install statsmodels") from exc
    model = BinomialBayesMixedGLM.from_formula(
        formula,
        {"country": "0 + C(country_iso2)", "work": "0 + C(series_group)"},
        data, vcp_p=0.5, fe_p=fixed_effect_prior_sd,
    )
    if len(data) <= model.exog.shape[1] or np.linalg.matrix_rank(model.exog) < model.exog.shape[1]:
        raise ValueError("표본 수 부족 또는 고정효과 설계행렬 공선성: 변수/표본을 검토하세요.")
    random_state = np.random.get_state()
    try:
        np.random.seed(42)
        parameter_count = model.k_fep + model.k_vcp + model.k_vc
        fitted = model.fit_vb(mean=np.zeros(parameter_count), sd=np.full(parameter_count, 0.5),
                              minim_opts={"maxiter": 2000})
    finally:
        np.random.set_state(random_state)
    converged = bool(fitted.optim_retvals.get("success", False))
    if not converged or not np.isfinite(fitted.fe_mean).all():
        raise RuntimeError("랜덤효과 모형이 수렴하지 않았습니다. 패널은 저장되었지만 계수는 확정하지 않습니다.")
    fixed = pd.DataFrame({
        "term": model.fep_names, "posterior_mean_log_odds": fitted.fe_mean,
        "posterior_sd": fitted.fe_sd,
        "approx_95_low": fitted.fe_mean - 1.96 * fitted.fe_sd,
        "approx_95_high": fitted.fe_mean + 1.96 * fitted.fe_sd,
    })
    fixed["odds_ratio_at_posterior_mean"] = np.exp(fixed.posterior_mean_log_odds)
    variance = pd.DataFrame({
        "group": model.vcp_names, "posterior_mean_log_sd": fitted.vcp_mean,
        "posterior_sd_log_sd": fitted.vcp_sd,
        "median_random_intercept_sd": np.exp(fitted.vcp_mean),
    })
    info = {
        "model_status": "converged", "model_formula": formula,
        "model_method": "Bayesian binomial GLMM, mean-field variational Bayes",
        "model_random_effects": "crossed country and TMDB series intercepts",
        "model_rows": len(data), "model_dropped_rows": len(panel) - len(data),
        "model_excluded_unverified_titles": int((~verified).sum()),
        "model_dropped_constant_controls": dropped,
        "model_standardization": transformations,
        "model_prior": {"fixed_effect_sd": fixed_effect_prior_sd, "log_random_sd_prior_sd": 0.5},
        "model_year_effects_requested": include_year,
        "model_interval_note": "Normal approximation to VB posterior, not frequentist confidence intervals",
        "interpretation": "association, not causal effects",
    }
    return {"model_fixed_effects": fixed, "model_variance": variance,
            "model_sample": data}, info
