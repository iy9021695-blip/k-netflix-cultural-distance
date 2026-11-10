# =============================================================================
# H2 재검정 — 순환 정의된 국가그룹을 홉스테드 문화거리로 교체
# =============================================================================
#
# 왜 다시 하는가
# --------------
# 기존 model_H2_H3 의 Country_Code 는 "국가별 관측 빈도"로 A/B 를 나눈 것이다.
# 그런데 종속변수가 is_top5 (Top5 진입 여부)이므로, 차트에 자주 오른 나라를
# B로 묶은 것은 원인 변수를 결과로 정의한 순환(circularity)이다.
# 보고서 4.4절도 "실험설계 상 B그룹을 top10 차트인이 많이 된 그룹으로
# 설정하였기에 다소 당연"이라고 인정하고 있다.
#
# cd_z 는 홉스테드 6차원으로 계산한 한국 기준 Kogut-Singh 문화거리의 표준화값이다.
# 넷플릭스 성적과 무관하게 정의되므로 순환이 없다.
#
# 부수 이득 두 가지
#   (1) 이진 A/B → 연속 변수. 정보 손실이 사라진다.
#   (2) A그룹에 맞춘 다운샘플링이 불필요해져 표본이 늘어난다.
#
# 선행 조건
#   python build_cultural_distance.py   # → cultural_distance_by_country.csv
# =============================================================================

library(dplyr)
library(lme4)
library(performance)
library(pROC)

# ---------------------------------------------------------------------------
# 1. 데이터 로드 및 조인
# ---------------------------------------------------------------------------
# ANALYSIS_PATH 는 기존 R 파이프라인 산출물(Final_Analysis_Data.csv) 또는
# 새 Python 산출물(k_originals_full.csv) 중 실제로 쓰는 쪽을 지정한다.
ANALYSIS_PATH <- "Final_Analysis_Data.csv"
CD_PATH       <- "cultural_distance_by_country.csv"

df <- read.csv(ANALYSIS_PATH, fileEncoding = "UTF-8-BOM", stringsAsFactors = FALSE)
cd <- read.csv(CD_PATH,       fileEncoding = "UTF-8-BOM", stringsAsFactors = FALSE)

# 조인 키 확인. country_iso2 가 없으면 country_name 으로 대체 조인한다.
if ("country_iso2" %in% names(df)) {
  df <- df %>% left_join(cd, by = "country_iso2")
} else if ("country_name" %in% names(df)) {
  df <- df %>% left_join(cd %>% select(-country_iso2), by = "country_name")
} else {
  stop("분석 데이터에 country_iso2 또는 country_name 이 필요합니다")
}

need <- c("is_top5", "Trans_Type_Code", "Genre_Code", "show_title", "cd_z")
miss <- setdiff(need, names(df))
if (length(miss)) stop(paste("필수 컬럼 누락:", paste(miss, collapse = ", ")))

# ---------------------------------------------------------------------------
# 2. 표본 정리 — 무엇이 왜 빠지는지 반드시 세어서 보고한다
# ---------------------------------------------------------------------------
n0 <- nrow(df)
cat(sprintf("원 표본: %d행, 고유 작품 %d개, 고유 국가 %d개\n",
            n0, n_distinct(df$show_title), n_distinct(df$country_iso2)))

# 홉스테드에 없는 20개국(걸프·중미 소국 등)은 cd_z 가 NA 다.
df_model <- df %>% filter(!is.na(cd_z))
cat(sprintf("문화거리 결측 제외 후: %d행 (%d행 손실, %.1f%%), 국가 %d개\n",
            nrow(df_model), n0 - nrow(df_model), 100 * (n0 - nrow(df_model)) / n0,
            n_distinct(df_model$country_iso2)))

if (n_distinct(df_model$show_title) < 30) {
  warning("고유 작품이 30개 미만입니다. 상호작용 검정력이 매우 낮습니다.")
}

# ---------------------------------------------------------------------------
# 3. 통제변수 — 원본에 있는 것만 자동으로 넣는다
# ---------------------------------------------------------------------------
ctrl_all  <- c("Holiday_Code", "Original_Code", "English_Code",
               "Adapted_Code", "Runtime_Scaled")
ctrl      <- intersect(ctrl_all, names(df_model))
cat("투입 통제변수:", paste(ctrl, collapse = ", "), "\n\n")
ctrl_term <- if (length(ctrl)) paste("+", paste(ctrl, collapse = " + ")) else ""

# ---------------------------------------------------------------------------
# 4. 모델 A — 기존 구조에서 Country_Code 만 cd_z 로 교체
# ---------------------------------------------------------------------------
# 기존과 1:1 비교가 가능하도록 랜덤효과는 (1|show_title) 그대로 둔다.
f_A <- as.formula(paste(
  "is_top5 ~ Trans_Type_Code * cd_z + Trans_Type_Code * Genre_Code",
  ctrl_term, "+ (1 | show_title)"
))
model_A <- glmer(f_A, data = df_model, family = binomial,
                 control = glmerControl(optimizer = "bobyqa"))

cat("=========== 모델 A: cd_z 교체 (랜덤효과 = 작품) ===========\n")
print(summary(model_A))

# ---------------------------------------------------------------------------
# 5. 모델 B — 국가 랜덤효과를 추가한 교차 구조
# ---------------------------------------------------------------------------
# 같은 작품이 여러 국가에 반복되는 것만 통제했지, 같은 국가에 여러 작품이
# 반복되는 것은 통제되지 않았다. 교차 랜덤효과가 구조적으로 맞다.
#
# 주의: cd_z 는 국가 수준 상수이므로 (1|country_iso2) 와 분산을 나눠 갖는다.
#       cd_z 주효과의 검정력은 떨어지지만, H2 의 핵심인 상호작용
#       Trans_Type_Code:cd_z 는 국가 '내부'에서 식별되므로 오히려 깨끗해진다.
model_B <- NULL
if ("country_iso2" %in% names(df_model) && n_distinct(df_model$country_iso2) >= 15) {
  f_B <- as.formula(paste(
    "is_top5 ~ Trans_Type_Code * cd_z + Trans_Type_Code * Genre_Code",
    ctrl_term, "+ (1 | show_title) + (1 | country_iso2)"
  ))
  model_B <- tryCatch(
    glmer(f_B, data = df_model, family = binomial,
          control = glmerControl(optimizer = "bobyqa")),
    error = function(e) { message("모델 B 적합 실패: ", conditionMessage(e)); NULL }
  )
  if (!is.null(model_B)) {
    cat("\n=========== 모델 B: 교차 랜덤효과 (작품 + 국가) ===========\n")
    print(summary(model_B))
    cat("\n--- 모델 A vs B 비교 ---\n")
    print(anova(model_A, model_B))
  }
}

# ---------------------------------------------------------------------------
# 6. 진단 — 기존 코드와 동일한 항목
# ---------------------------------------------------------------------------
diagnose <- function(model, label) {
  cat(sprintf("\n=========== 진단: %s ===========\n", label))

  cat("\n[1] 다중공선성 (VIF)\n")
  print(tryCatch(performance::check_collinearity(model),
                 error = function(e) conditionMessage(e)))

  cat("\n[2] 설명력 (Nakagawa R2)\n")
  print(tryCatch(performance::r2_nakagawa(model),
                 error = function(e) conditionMessage(e)))

  cat("\n[3] 과산포\n")
  print(tryCatch(performance::check_overdispersion(model),
                 error = function(e) conditionMessage(e)))

  cat("\n[4] 예측 정확도 (AUC)\n")
  y  <- as.numeric(model@resp$y)
  yh <- fitted(model)
  print(tryCatch(pROC::auc(pROC::roc(y, yh, quiet = TRUE)),
                 error = function(e) conditionMessage(e)))
}
diagnose(model_A, "모델 A")
if (!is.null(model_B)) diagnose(model_B, "모델 B")

# ---------------------------------------------------------------------------
# 7. H2 해석 보조 — 상호작용을 오즈비로 읽는다
# ---------------------------------------------------------------------------
cat("\n=========== H2 해석 ===========\n")
co <- summary(model_A)$coefficients
key <- "Trans_Type_Code:cd_z"
if (key %in% rownames(co)) {
  b <- co[key, "Estimate"]; p <- co[key, "Pr(>|z|)"]
  cat(sprintf("Trans_Type_Code:cd_z  b = %+.3f,  OR = %.3f,  p = %.4f\n", b, exp(b), p))
  cat("해석: cd_z 가 1표준편차 오를 때(= 한국과 문화적으로 더 멀어질 때)\n")
  cat(sprintf("      의역의 Top5 진입 오즈가 직역 대비 %.3f배로 변한다.\n", exp(b)))
  if (p < 0.05) {
    cat(if (b > 0)
      "→ H2 지지: 문화적으로 먼 나라일수록 의역이 유리하다.\n"
    else
      "→ H2 반대 방향으로 유의: 먼 나라일수록 의역이 오히려 불리하다.\n")
  } else {
    cat("→ 유의하지 않음. 다만 기존 순환 정의 하의 결과와는 다른 기준에서의 판정이다.\n")
  }
} else {
  cat("상호작용 항을 찾지 못했습니다. 모델 식을 확인하세요.\n")
}

# ---------------------------------------------------------------------------
# 8. 강건성 — 프랑스 해외현 대리값 4개국 제외 후 재적합
# ---------------------------------------------------------------------------
# GP/MQ/RE/NC 는 홉스테드에 단독 항목이 없어 프랑스 본토 값을 대리로 썼다.
# 심사에서 지적받을 수 있는 지점이므로 빼고도 결론이 유지되는지 확인한다.
if ("hof_match" %in% names(df_model)) {
  df_strict <- df_model %>% filter(hof_match != "territory_proxy")
  if (nrow(df_strict) < nrow(df_model)) {
    cat(sprintf("\n=========== 강건성: 대리값 제외 (%d → %d행) ===========\n",
                nrow(df_model), nrow(df_strict)))
    m_strict <- tryCatch(
      glmer(f_A, data = df_strict, family = binomial,
            control = glmerControl(optimizer = "bobyqa")),
      error = function(e) { message("적합 실패: ", conditionMessage(e)); NULL })
    if (!is.null(m_strict)) {
      cs <- summary(m_strict)$coefficients
      if (key %in% rownames(cs)) {
        cat(sprintf("Trans_Type_Code:cd_z  b = %+.3f,  p = %.4f  (본 모델 b = %+.3f)\n",
                    cs[key, "Estimate"], cs[key, "Pr(>|z|)"], b))
        cat("두 추정치의 부호와 크기가 비슷하면 대리값에 결론이 의존하지 않는다는 뜻이다.\n")
      }
    }
  }
}

cat("\n완료.\n")
