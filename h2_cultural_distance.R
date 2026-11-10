# 통합 H2 분석: 공개 첫 주 Top10 ~ 의미 유사도 * 한국 기준 문화적 거리.
# 기존 포트폴리오의 Top5/직역·의역 이진 가설과 별도의 새 분석이다.
# Rscript h2_cultural_distance.R portfolio_integration/results/research_panel.csv portfolio_integration/results/r_model
# optional third argument: comma-separated controls, or "none".
# Method: lme4 maximum likelihood/Laplace; Python VB 결과와 추정법이 다르다.
# https://lme4.github.io/lme4/reference/glmer.html

run_analysis <- function(input, output, controls = c(
    "log_netflix_users", "is_series", "actor_recognition",
    "director_recognition", "exposure_days")) {
  if (!requireNamespace("lme4", quietly = TRUE)) {
    stop("Install lme4 in R before fitting: install.packages('lme4')")
  }
  allowed <- c("log_netflix_users", "is_series", "actor_recognition",
               "director_recognition", "exposure_days")
  if (length(setdiff(controls, allowed))) stop("Unknown control variable")
  controls <- unique(controls)
  df <- read.csv(input, fileEncoding = "UTF-8-BOM", stringsAsFactors = FALSE,
                 na.strings = "", check.names = FALSE)
  # 'NA' is Namibia's country code, so it is NOT a global missing-value token.
  required <- c("work_id", "tmdb_id", "country_iso2", "release_year",
                "local_title_verified", "first_week_top10", "title_similarity_score",
                "cultural_distance", controls)
  missing <- setdiff(required, names(df))
  if (length(missing)) stop(paste("Missing columns:", paste(missing, collapse = ", ")))
  if (anyDuplicated(df[c("work_id", "country_iso2")])) stop("Duplicate work-country rows")
  numeric_fields <- c("first_week_top10", "title_similarity_score", "cultural_distance", controls)
  for (name in numeric_fields) {
    values <- suppressWarnings(as.numeric(df[[name]]))
    if (any(!is.na(df[[name]]) & is.na(values))) stop(paste("Non-numeric data:", name))
    df[[name]] <- values
  }
  eligible <- !is.na(df$local_title_verified) & df$local_title_verified == 1
  for (name in numeric_fields) eligible <- eligible & is.finite(df[[name]])
  df_model <- df[eligible, , drop = FALSE]
  if (!nrow(df_model)) stop("No complete verified observations; complete the review inputs first")
  if (!setequal(unique(df_model$first_week_top10), c(0, 1))) stop("Both outcome classes 0 and 1 are required")
  if (length(unique(df_model$country_iso2)) < 2 || length(unique(df_model$tmdb_id)) < 2) {
    stop("At least two countries and two works are required")
  }
  df_model$country_iso2 <- factor(df_model$country_iso2)
  df_model$series_group <- factor(df_model$tmdb_id)
  df_model$release_year <- factor(df_model$release_year)
  transformations <- data.frame(variable = character(), mean = numeric(), sd_population = numeric())
  dropped <- character()
  terms <- character()
  for (name in c("title_similarity_score", "cultural_distance", controls)) {
    x <- df_model[[name]]
    deviation <- sqrt(mean((x - mean(x))^2))
    if (deviation < 1e-12) {
      if (name %in% c("title_similarity_score", "cultural_distance")) stop(paste("Constant core variable:", name))
      dropped <- c(dropped, name)
      next
    }
    scaled_name <- paste0(name, "_z")
    df_model[[scaled_name]] <- (x - mean(x)) / deviation
    transformations <- rbind(transformations, data.frame(
      variable = name, mean = mean(x), sd_population = deviation))
    if (name %in% controls) terms <- c(terms, scaled_name)
  }
  fixed <- "first_week_top10 ~ title_similarity_score_z * cultural_distance_z"
  if (length(terms)) fixed <- paste(fixed, "+", paste(terms, collapse = " + "))
  if (nlevels(df_model$release_year) > 1) fixed <- paste(fixed, "+ release_year")
  fixed_formula <- as.formula(fixed)
  design <- model.matrix(fixed_formula, df_model)
  if (nrow(design) <= ncol(design) || qr(design)$rank < ncol(design)) {
    stop("Insufficient rows or collinear fixed-effect design")
  }
  formula <- as.formula(paste(fixed, "+ (1 | series_group) + (1 | country_iso2)"))
  model <- lme4::glmer(
    formula, data = df_model, family = binomial, nAGQ = 1,
    control = lme4::glmerControl(optimizer = "bobyqa",
                               optCtrl = list(maxfun = 200000)))
  messages <- model@optinfo$conv$lme4$messages
  convergence_errors <- messages[!grepl("boundary.*singular", messages)]
  if (length(convergence_errors) || any(model@optinfo$conv$opt != 0)) {
    stop(paste("Model did not converge:", paste(messages, collapse = "; ")))
  }
  singular <- lme4::isSingular(model)
  coefficients <- as.data.frame(summary(model)$coefficients)
  if (!all(is.finite(as.matrix(coefficients)))) stop("Non-finite model estimates")
  coefficients$term <- rownames(coefficients)
  rownames(coefficients) <- NULL
  coefficients$odds_ratio <- exp(coefficients$Estimate)
  coefficients$wald_95_low <- exp(coefficients$Estimate - 1.96 * coefficients[["Std. Error"]])
  coefficients$wald_95_high <- exp(coefficients$Estimate + 1.96 * coefficients[["Std. Error"]])
  dir.create(output, recursive = TRUE, showWarnings = FALSE)
  write.csv(coefficients, file.path(output, "fixed_effects.csv"), row.names = FALSE, fileEncoding = "UTF-8")
  write.csv(as.data.frame(lme4::VarCorr(model)), file.path(output, "random_effects.csv"),
            row.names = FALSE, fileEncoding = "UTF-8")
  write.csv(transformations, file.path(output, "standardization.csv"), row.names = FALSE)
  write.csv(df_model, file.path(output, "model_sample.csv"), row.names = FALSE, na = "")
  saveRDS(model, file.path(output, "model.rds"))
  diagnostics <- c(
    paste("Formula:", deparse(formula)),
    paste("Input rows:", nrow(df), "Fitted rows:", nrow(df_model)),
    paste("Dropped constant controls:", paste(dropped, collapse = ", ")),
    paste("Singular:", singular),
    paste("AIC:", AIC(model), "BIC:", BIC(model)),
    "Intervals: frequentist Wald intervals; estimation: maximum likelihood with Laplace approximation.",
    "A higher similarity score means more similar title meanings, not a literal/free translation class.",
    "The interaction is an association; it does not establish a causal translation effect."
  )
  if (requireNamespace("performance", quietly = TRUE)) {
    diagnostics <- c(diagnostics, capture.output(try(
      performance::check_collinearity(model), silent = TRUE)),
      capture.output(try(performance::r2_nakagawa(model), silent = TRUE)))
  }
  if (requireNamespace("pROC", quietly = TRUE)) {
    auc <- pROC::auc(pROC::roc(df_model$first_week_top10, fitted(model), quiet = TRUE))
    diagnostics <- c(diagnostics, paste("In-sample conditional AUC (NOT held-out prediction):", auc))
  }
  writeLines(diagnostics, file.path(output, "diagnostics.txt"), useBytes = TRUE)
  capture.output(sessionInfo(), file = file.path(output, "sessionInfo.txt"))
  print(coefficients)
  invisible(model)
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) < 2) stop("Usage: Rscript h2_cultural_distance.R input.csv output_dir [controls|none]")
  if (length(args) >= 3) {
    controls <- if (args[3] == "none") character() else strsplit(args[3], ",", fixed = TRUE)[[1]]
    run_analysis(args[1], args[2], controls)
  } else {
    run_analysis(args[1], args[2])
  }
}
