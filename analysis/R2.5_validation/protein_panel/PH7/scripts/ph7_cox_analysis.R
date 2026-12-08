#!/usr/bin/env Rscript
# R2.5 SAP Amendment A5 - PH7_rppa_matched outcome analysis
#
# Pre-specified secondary analysis:
#   PH7 = mean z of ROSIE CD45 / GranzymeB / PDL1 in ROSIE patches whose nearest
#   same-component Loki spot has immunity > 0.7 (primary) or > 0.5 (sensitivity).
#
# Model:
#   Surv(os_time_days, os_event) ~ score_z + age + sex + stage + chemotherapy
#   Prentice-weighted Cox, weights 1 (events) and 892/55 (censored subcohort),
#   Efron ties, subject-level robust sandwich SE (cluster = case_submitter_id).
#   score_z = PH7 / SD_w (Prentice-weighted SD in the evaluable cases).
#   HR per 1 Prentice-weighted SD.
#
# Also: unweighted Cox sensitivity, unweighted-SD scaling sensitivity,
#       complete-case covariate sensitivity, weighted Harrell C-index
#       (adjusted, score-only, covariate-only) with patient bootstrap 95% CI,
#       Schoenfeld PH diagnostics, and the PH7 vs RPPA immune-hot Spearman
#       comparison in overlapping cases (no pooling, no validation claim).
#
# Inputs are read-only. No input file is modified.
#
# Outputs (PH7/):
#   ph7_cox_results.csv
#   ph7_cindex.csv
#   ph7_model_diagnostics.csv
#   ph7_rppa_comparison.csv
#   ph7_schoenfeld.pdf / ph7_schoenfeld.png
#   ph7_cox_provenance.json

suppressPackageStartupMessages(library(survival))
suppressPackageStartupMessages(library(ggplot2))

PH7DIR  <- "/path/to/histoviriomics/analysis/R2.5_validation/protein_panel/PH7"
PP      <- "/path/to/histoviriomics/analysis/R2.5_validation/protein_panel"
STATS   <- "/path/to/histoviriomics/analysis/R2.5_validation/stats"

W_CENSORED <- 892 / 55
SEED       <- 20261120L
BOOT_B     <- as.integer(Sys.getenv("A5_BOOT_B", "1000"))
THRESHOLDS <- c(0.7, 0.5)
EXPECTED   <- "less"   # higher PH7 -> better OS (HR < 1)

# ---------------------------------------------------------------------------
# Helpers (covariate coding identical to A1 / A4 / primary S0/S1/S2)
# ---------------------------------------------------------------------------

normalize_sex <- function(x) {
  x0 <- toupper(trimws(as.character(x)))
  out <- rep("Missing", length(x0))
  out[x0 %in% c("M", "MALE", "1")] <- "Male"
  out[x0 %in% c("F", "FEMALE", "0")] <- "Female"
  factor(out, levels = c("Female", "Male", "Missing"))
}

normalize_stage <- function(x) {
  x0 <- toupper(trimws(as.character(x)))
  x1 <- gsub("AJCC|PATHOLOGIC|CLINICAL|STAGE|[[:space:]]", "", x0)
  out <- rep("Missing", length(x1))

  is_iv  <- grepl("^IV", x1)
  is_iii <- grepl("^III", x1)
  is_ii  <- grepl("^II", x1) & !is_iii
  is_i   <- grepl("^I", x1) & !is_ii & !is_iii & !is_iv

  out[is_iv]  <- "IV"
  out[is_iii] <- "III"
  out[is_ii]  <- "II"
  out[is_i]   <- "I"

  num <- suppressWarnings(as.numeric(x1))
  out[!is.na(num) & num == 4] <- "IV"
  out[!is.na(num) & num == 3] <- "III"
  out[!is.na(num) & num == 2] <- "II"
  out[!is.na(num) & num == 1] <- "I"

  bad <- is.na(x0) | x0 %in% c("", "NA", "N/A", "NULL", "UNKNOWN",
                                "NOTREPORTED", "[NOTAVAILABLE]")
  out[bad] <- "Missing"
  factor(out, levels = c("I", "II", "III", "IV", "Missing"))
}

normalize_chemo <- function(x) {
  x0 <- toupper(trimws(as.character(x)))
  out <- rep("Missing", length(x0))
  out[x0 %in% c("YES", "Y", "TRUE", "1", "TREATED", "CHEMO",
                 "CHEMOTHERAPY", "RECEIVED")] <- "Yes"
  out[x0 %in% c("NO", "N", "FALSE", "0", "UNTREATED", "NONE",
                 "NOTREATED", "NO TREATMENT")] <- "No"
  factor(out, levels = c("No", "Yes", "Missing"))
}

sd_weighted <- function(x, w) {
  mu <- sum(w * x) / sum(w)
  sqrt(sum(w * (x - mu)^2) / sum(w))
}

add_covariates <- function(df) {
  df$age <- suppressWarnings(as.numeric(df$age))
  age_med <- if (all(is.na(df$age))) NA_real_ else stats::median(df$age, na.rm = TRUE)
  df$age_missing <- as.integer(is.na(df$age))
  if (!is.na(age_med)) df$age[is.na(df$age)] <- age_med
  df$age_c <- df$age - age_med
  df$sex <- normalize_sex(df$sex)
  df$stage <- normalize_stage(df$stage)
  df$chemotherapy <- normalize_chemo(df$chemotherapy)
  for (v in c("sex", "stage", "chemotherapy")) df[[v]] <- droplevels(df[[v]])
  df
}

build_terms <- function(df, adjusted = TRUE) {
  terms <- "score_z"
  if (adjusted) {
    if (length(unique(df$age_c[is.finite(df$age_c)])) > 1L) terms <- c(terms, "age_c")
    if (length(unique(df$age_missing)) > 1L && any(df$age_missing == 1L)) {
      terms <- c(terms, "age_missing")
    }
    for (v in c("sex", "stage", "chemotherapy")) {
      if (v %in% names(df) && nlevels(df[[v]]) >= 2L) terms <- c(terms, v)
    }
  }
  terms
}

set_formula <- function(df, adjusted = TRUE) {
  terms <- build_terms(df, adjusted)
  df$model_formula <- paste("Surv(os_time_days, os_event) ~",
                            paste(terms, collapse = " + "))
  df$covariates_used <- paste(setdiff(terms, "score_z"), collapse = "+")
  df
}

fit_cox <- function(df, weighted = TRUE, robust = FALSE) {
  f <- stats::as.formula(df$model_formula[1L])
  if (weighted) {
    if (robust) {
      survival::coxph(f, data = df, weights = sampling_weight, ties = "efron",
                      robust = TRUE, cluster = case_submitter_id)
    } else {
      survival::coxph(f, data = df, weights = sampling_weight, ties = "efron")
    }
  } else {
    if (robust) {
      survival::coxph(f, data = df, ties = "efron", robust = TRUE,
                      cluster = case_submitter_id)
    } else {
      survival::coxph(f, data = df, ties = "efron")
    }
  }
}

extract_fit <- function(fits, primary_se = c("robust", "model")) {
  primary_se <- match.arg(primary_se)
  fm <- fits$model
  cf <- tryCatch(stats::coef(fm), error = function(e) NULL)
  if (is.null(cf) || !"score_z" %in% names(cf)) return(NULL)
  beta <- unname(cf["score_z"])
  if (!is.finite(beta)) return(NULL)

  sm <- tryCatch(summary(fm)$coefficients, error = function(e) NULL)
  se_model <- if (!is.null(sm) && "score_z" %in% rownames(sm)) {
    unname(sm["score_z", "se(coef)"])
  } else NA_real_

  se_robust <- NA_real_
  if (!is.null(fits$robust)) {
    sr <- tryCatch(summary(fits$robust)$coefficients, error = function(e) NULL)
    if (!is.null(sr) && "score_z" %in% rownames(sr) &&
        "robust se" %in% colnames(sr)) {
      se_robust <- unname(sr["score_z", "robust se"])
    }
  }

  use_robust <- primary_se == "robust" && is.finite(se_robust) && se_robust > 0
  se <- if (use_robust) se_robust else se_model
  zc <- stats::qnorm(0.975)
  iter_ok <- if (!is.null(fm$iter)) isTRUE(fm$iter[1] < 20) else TRUE

  data.frame(
    beta = beta,
    se_model = se_model,
    se_robust = se_robust,
    se_used = se,
    variance = if (use_robust) "robust_cluster" else "model",
    hr = exp(beta),
    ci_low = exp(beta - zc * se),
    ci_high = exp(beta + zc * se),
    p = 2 * stats::pnorm(-abs(beta / se)),
    max_abs_coef = max(abs(cf), na.rm = TRUE),
    converged = iter_ok,
    stringsAsFactors = FALSE
  )
}

fit_and_extract <- function(df, weighted = TRUE, primary_se = c("robust", "model")) {
  fits <- list(
    model = fit_cox(df, weighted = weighted, robust = FALSE),
    robust = tryCatch(fit_cox(df, weighted = weighted, robust = TRUE),
                      error = function(e) NULL)
  )
  list(extract = extract_fit(fits, primary_se), fits = fits)
}

weighted_cindex <- function(df, fit, weighted = TRUE) {
  df$risk_lp <- as.numeric(stats::predict(fit, newdata = df, type = "lp"))
  if (any(!is.finite(df$risk_lp))) return(NA_real_)
  cc <- tryCatch({
    if (weighted) {
      survival::concordance(survival::Surv(os_time_days, os_event) ~ risk_lp,
                            data = df, weights = sampling_weight, reverse = TRUE)
    } else {
      survival::concordance(survival::Surv(os_time_days, os_event) ~ risk_lp,
                            data = df, reverse = TRUE)
    }
  }, error = function(e) NULL)
  if (is.null(cc)) return(NA_real_)
  as.numeric(cc$concordance)
}

n_informative_censored_pairs <- function(df) {
  cen <- df$os_event == 0L
  ev  <- df$os_event == 1L
  if (!any(cen) || !any(ev)) return(0L)
  sum(outer(df$os_time_days[cen], df$os_time_days[ev], "<"))
}

bootstrap_cindex <- function(df, weighted = TRUE, B = BOOT_B, seed = SEED,
                             adjusted = TRUE) {
  if (B <= 0L) return(list(low = NA_real_, high = NA_real_, n = 0L))
  set.seed(seed)
  ev <- which(df$os_event == 1L)
  ce <- which(df$os_event == 0L)
  vals <- rep(NA_real_, B)
  for (b in seq_len(B)) {
    idx <- c(sample(ev, length(ev), replace = TRUE),
             sample(ce, length(ce), replace = TRUE))
    db <- df[idx, , drop = FALSE]
    for (v in c("sex", "stage", "chemotherapy")) {
      if (v %in% names(db)) db[[v]] <- droplevels(db[[v]])
    }
    terms <- c("score_z")
    if (adjusted) {
      if (length(unique(db$age_c[is.finite(db$age_c)])) > 1L) terms <- c(terms, "age_c")
      for (v in c("sex", "stage", "chemotherapy")) {
        if (v %in% names(db) && nlevels(db[[v]]) >= 2L) terms <- c(terms, v)
      }
    }
    f <- stats::as.formula(paste("Surv(os_time_days, os_event) ~",
                                 paste(terms, collapse = " + ")))
    fitb <- tryCatch(
      suppressWarnings(if (weighted) {
        survival::coxph(f, data = db, weights = sampling_weight, ties = "efron")
      } else {
        survival::coxph(f, data = db, ties = "efron")
      }), error = function(e) NULL)
    if (is.null(fitb)) next
    vals[b] <- tryCatch(weighted_cindex(db, fitb, weighted = weighted),
                        error = function(e) NA_real_)
  }
  q <- stats::quantile(vals, probs = c(0.025, 0.975), na.rm = TRUE, names = FALSE)
  list(low = q[1L], high = q[2L], n = sum(is.finite(vals)))
}

direction_status <- function(hr, lo, hi, pval = NA_real_, family = c("primary", "sensitivity", "secondary")) {
  family <- match.arg(family)
  ci_excludes <- is.finite(lo) && is.finite(hi) && (lo > 1 || hi < 1)
  opposite_ci <- is.finite(lo) && is.finite(hi) && lo > 1  # expected HR<1
  if (opposite_ci) return("direction-inconsistent (CI excludes 1); not success")
  if (!ci_excludes) return("no evidence of association (CI includes 1)")
  if (family == "primary") {
    if (is.finite(pval) && pval <= 0.05) {
      return("direction-consistent, nominally significant (single pre-specified test)")
    }
    return("direction-consistent, not significant")
  }
  if (family == "sensitivity") {
    if (is.finite(pval) && pval <= 0.05) {
      return("direction-consistent, nominally significant (sensitivity, non-confirmatory)")
    }
    return("direction-consistent, not significant (sensitivity, non-confirmatory)")
  }
  if (is.finite(pval) && pval <= 0.05) {
    return("direction-consistent, nominally significant (secondary, non-confirmatory)")
  }
  "direction-consistent, not significant (secondary, non-confirmatory)"
}

# ---------------------------------------------------------------------------
# Data preparation (outcome merge; scores were frozen outcome-blinded)
# ---------------------------------------------------------------------------

message("Reading locked inputs ...")
inp <- read.csv(file.path(STATS, "input_200.csv"), stringsAsFactors = FALSE)
scores <- read.csv(file.path(PH7DIR, "ph7_scores.csv"),
                   stringsAsFactors = FALSE, check.names = FALSE)
lock <- read.csv(file.path(PH7DIR, "ph7_score_lock.csv"),
                 stringsAsFactors = FALSE, check.names = FALSE)

stopifnot(nrow(inp) == 200L)
stopifnot(nrow(scores) == 400L)
stopifnot(all(c("case", "slide", "component", "threshold", "n_patches",
                "CD45", "GranzymeB", "PDL1", "PH7", "estimable") %in%
                names(scores)))
if (!is.logical(scores$estimable)) {
  scores$estimable <- toupper(trimws(as.character(scores$estimable))) == "TRUE"
}
stopifnot(setequal(unique(scores$case), inp$case_submitter_id))
stopifnot(!anyDuplicated(inp$case_submitter_id))
stopifnot(all(sort(unique(scores$threshold)) == c(0.5, 0.7)))

# Slide consistency for every score row.
slide_match <- scores$slide[match(inp$case_submitter_id, scores$case)] ==
  inp$slide_submitter_id
stopifnot(all(slide_match))

# Score-lock consistency: PH7 values must match exactly.
mrg <- merge(scores, lock,
             by = c("case", "slide", "component", "threshold"),
             suffixes = c("_scores", "_lock"))
stopifnot(nrow(mrg) == 400L)
stopifnot(max(abs(mrg$PH7_scores - mrg$PH7_lock), na.rm = TRUE) < 1e-9)

# Per-threshold analysis objects.
ph7_data <- list()
for (t in THRESHOLDS) {
  key <- sprintf("%.1f", t)
  ss <- scores[scores$estimable & abs(scores$threshold - t) < 1e-9, , drop = FALSE]
  idx <- match(inp$case_submitter_id, ss$case)
  keep <- !is.na(idx)
  d <- inp[keep, , drop = FALSE]
  d$score_raw <- ss$PH7[idx[keep]]
  d$n_patches <- ss$n_patches[idx[keep]]
  stopifnot(all(ss$slide[idx[keep]] == d$slide_submitter_id))
  d$sampling_weight <- ifelse(d$os_event == 1L, 1, W_CENSORED)
  d <- add_covariates(d)

  sdw <- sd_weighted(d$score_raw, d$sampling_weight)
  sdu <- stats::sd(d$score_raw)
  d$score_z <- d$score_raw / sdw
  d$sd_used <- sdw
  ph7_data[[key]] <- list(
    data = d, threshold = t, sd_w = sdw, sd_unweighted = sdu,
    n = nrow(d), events = sum(d$os_event == 1L),
    censored = sum(d$os_event == 0L)
  )
  message(sprintf("Threshold %.1f: n=%d events=%d censored=%d SD_w=%.6f SD_unweighted=%.6f",
                  t, nrow(d), sum(d$os_event == 1L), sum(d$os_event == 0L), sdw, sdu))
}

# ---------------------------------------------------------------------------
# Cox models
# ---------------------------------------------------------------------------

rows <- list(); ci_rows <- list(); diag_rows <- list()

add_row  <- function(...) rows[[length(rows) + 1L]] <<- data.frame(..., stringsAsFactors = FALSE)
add_ci   <- function(...) ci_rows[[length(ci_rows) + 1L]] <<- data.frame(..., stringsAsFactors = FALSE)
add_diag <- function(...) diag_rows[[length(diag_rows) + 1L]] <<- data.frame(..., stringsAsFactors = FALSE)

run_model <- function(t, analysis_id, analysis_label, analysis_type,
                      df, weighted = TRUE, primary_se = "robust",
                      family = "sensitivity", note = "", make_ci = TRUE,
                      ci_adjusted = TRUE) {
  if (is.null(df$model_formula) || !nzchar(df$model_formula[1L])) {
    df <- set_formula(df, adjusted = TRUE)
  }
  fit <- fit_and_extract(df, weighted = weighted, primary_se = primary_se)
  ex <- fit$extract
  if (is.null(ex)) stop("model failed: ", analysis_id)
  add_row(
    analysis_id = analysis_id, analysis_label = analysis_label,
    analysis_type = analysis_type, score = "PH7_rppa_matched", threshold = t,
    model = "adjusted", weighting = if (weighted) "prentice" else "unweighted",
    n = nrow(df), events = sum(df$os_event == 1L),
    censored = sum(df$os_event == 0L), sd_used = unique(df$sd_used)[1],
    ex, covariates_used = df$covariates_used[1],
    direction_expected = "HR<1 per 1 SD",
    direction_consistent = ex$hr < 1,
    direction_inconsistent = is.finite(ex$ci_low) & ex$ci_low > 1,
    direction_status = direction_status(ex$hr, ex$ci_low, ex$ci_high, ex$p, family),
    note = note
  )
  if (make_ci) {
    c_adj <- tryCatch(weighted_cindex(df, fit$fits$model, weighted = weighted),
                      error = function(e) NA_real_)
    bc <- tryCatch(bootstrap_cindex(df, weighted = weighted, B = BOOT_B,
                                    seed = SEED, adjusted = ci_adjusted),
                   error = function(e) list(low = NA_real_, high = NA_real_, n = 0L))
    add_ci(
      analysis_id = analysis_id, analysis_label = analysis_label,
      analysis_type = analysis_type, score = "PH7_rppa_matched", threshold = t,
      model = if (ci_adjusted) "adjusted" else "score_only",
      weighting = if (weighted) "prentice" else "unweighted",
      n = nrow(df), events = sum(df$os_event == 1L),
      cindex = c_adj, boot_low = bc$low, boot_high = bc$high, boot_n = bc$n,
      informative_censored_pairs = n_informative_censored_pairs(df),
      note = note
    )
  }
  invisible(fit)
}

for (t in THRESHOLDS) {
  key <- sprintf("%.1f", t)
  pd <- ph7_data[[key]]
  d <- pd$data
  primary <- abs(t - 0.7) < 1e-9
  fam <- if (primary) "primary" else "sensitivity"

  # Primary adjusted Prentice-weighted model.
  run_model(
    t, sprintf("primary_%.1f", t),
    sprintf("%s: PH7_rppa_matched, threshold %.1f",
            if (primary) "Primary" else "Sensitivity (0.5)", t),
    if (primary) "primary_weighted" else "sensitivity_weighted_0.5",
    d, weighted = TRUE, primary_se = "robust", family = fam,
    note = "Prentice-weighted adjusted Cox; robust subject-level sandwich SE; HR per 1 Prentice-weighted SD."
  )

  # Unadjusted Prentice-weighted model (secondary descriptive).
  d0 <- d
  d0$model_formula <- "Surv(os_time_days, os_event) ~ score_z"
  d0$covariates_used <- ""
  fit0 <- fit_and_extract(d0, weighted = TRUE, primary_se = "robust")
  if (!is.null(fit0$extract)) {
    ex <- fit0$extract
    add_row(
      analysis_id = sprintf("unadjusted_weighted_%.1f", t),
      analysis_label = sprintf("Unadjusted weighted: PH7, threshold %.1f", t),
      analysis_type = "unadjusted_weighted", score = "PH7_rppa_matched",
      threshold = t, model = "unadjusted", weighting = "prentice", n = nrow(d0),
      events = sum(d0$os_event == 1L), censored = sum(d0$os_event == 0L),
      sd_used = pd$sd_w, ex, covariates_used = "",
      direction_expected = "HR<1 per 1 SD",
      direction_consistent = ex$hr < 1,
      direction_inconsistent = is.finite(ex$ci_low) & ex$ci_low > 1,
      direction_status = direction_status(ex$hr, ex$ci_low, ex$ci_high, ex$p, "secondary"),
      note = "Prentice-weighted unadjusted Cox; secondary descriptive estimate."
    )
  }

  # Score-only C-index (descriptive).
  c0 <- tryCatch(weighted_cindex(d0, fit0$fits$model, weighted = TRUE),
                 error = function(e) NA_real_)
  bc0 <- tryCatch(bootstrap_cindex(d0, weighted = TRUE, B = BOOT_B,
                                   seed = SEED, adjusted = FALSE),
                  error = function(e) list(low = NA_real_, high = NA_real_, n = 0L))
  add_ci(
    analysis_id = sprintf("primary_%.1f_score_only", t),
    analysis_label = sprintf("Score-only model: PH7, threshold %.1f", t),
    analysis_type = if (primary) "primary_weighted_score_only" else "sensitivity_weighted_0.5_score_only",
    score = "PH7_rppa_matched", threshold = t, model = "score_only",
    weighting = "prentice", n = nrow(d0), events = sum(d0$os_event == 1L),
    cindex = c0, boot_low = bc0$low, boot_high = bc0$high, boot_n = bc0$n,
    informative_censored_pairs = n_informative_censored_pairs(d0),
    note = "Score-only weighted Harrell C; descriptive; HR not interpreted as an adjusted effect."
  )

  # Unweighted Cox sensitivity (same score_z, covariates).
  dun <- d
  dun$sampling_weight <- 1
  dun <- set_formula(dun, adjusted = TRUE)
  fit_un <- fit_and_extract(dun, weighted = FALSE, primary_se = "model")
  if (!is.null(fit_un$extract)) {
    ex <- fit_un$extract
    add_row(
      analysis_id = sprintf("unweighted_cox_%.1f", t),
      analysis_label = sprintf("Unweighted Cox: PH7, threshold %.1f", t),
      analysis_type = "unweighted_cox", score = "PH7_rppa_matched",
      threshold = t, model = "adjusted", weighting = "unweighted",
      n = nrow(dun), events = sum(dun$os_event == 1L),
      censored = sum(dun$os_event == 0L), sd_used = pd$sd_w, ex,
      covariates_used = dun$covariates_used[1],
      direction_expected = "HR<1 per 1 SD",
      direction_consistent = ex$hr < 1,
      direction_inconsistent = is.finite(ex$ci_low) & ex$ci_low > 1,
      direction_status = direction_status(ex$hr, ex$ci_low, ex$ci_high, ex$p, "sensitivity"),
      note = "Unweighted Cox sensitivity; model-based SE; design-effect only, not a cohort HR."
    )
  }

  # Unweighted-SD scaling (pre-specified descriptive sensitivity).
  ratio <- pd$sd_w / pd$sd_unweighted
  prim <- rows[[which(vapply(rows, function(r) r$analysis_id[1] == sprintf("primary_%.1f", t), logical(1)))]]
  beta <- prim$beta[1] * ratio
  se <- prim$se_used[1] * ratio
  zc <- stats::qnorm(0.975)
  add_row(
    analysis_id = sprintf("sd_scaling_unweighted_%.1f", t),
    analysis_label = sprintf("Unweighted-SD scaling: PH7, threshold %.1f", t),
    analysis_type = "sd_scaling_unweighted", score = "PH7_rppa_matched",
    threshold = t, model = "adjusted", weighting = "prentice",
    n = pd$n, events = pd$events, censored = pd$censored,
    sd_used = pd$sd_unweighted,
    beta = beta, se_model = prim$se_model[1] * ratio,
    se_robust = prim$se_robust[1] * ratio, se_used = se,
    variance = prim$variance[1], hr = exp(beta),
    ci_low = exp(beta - zc * se), ci_high = exp(beta + zc * se),
    p = prim$p[1], max_abs_coef = prim$max_abs_coef[1],
    converged = prim$converged[1], covariates_used = prim$covariates_used[1],
    direction_expected = "HR<1 per 1 SD",
    direction_consistent = exp(beta) < 1,
    direction_inconsistent = exp(beta - zc * se) > 1,
    direction_status = direction_status(exp(beta), exp(beta - zc * se),
                                        exp(beta + zc * se), prim$p[1], "sensitivity"),
    note = "HR rescaled to 1 unweighted SD; p unchanged; non-confirmatory."
  )

  # Complete-case covariate sensitivity (stage Missing excluded).
  dcc <- d[d$stage != "Missing", , drop = FALSE]
  dcc$stage <- droplevels(dcc$stage)
  dcc <- set_formula(dcc, adjusted = TRUE)
  fit_cc <- fit_and_extract(dcc, weighted = TRUE, primary_se = "robust")
  if (!is.null(fit_cc$extract)) {
    ex <- fit_cc$extract
    add_row(
      analysis_id = sprintf("complete_case_%.1f", t),
      analysis_label = sprintf("Complete-case covariates: PH7, threshold %.1f", t),
      analysis_type = "complete_case", score = "PH7_rppa_matched",
      threshold = t, model = "adjusted", weighting = "prentice",
      n = nrow(dcc), events = sum(dcc$os_event == 1L),
      censored = sum(dcc$os_event == 0L), sd_used = pd$sd_w, ex,
      covariates_used = dcc$covariates_used[1],
      direction_expected = "HR<1 per 1 SD",
      direction_consistent = ex$hr < 1,
      direction_inconsistent = is.finite(ex$ci_low) & ex$ci_low > 1,
      direction_status = direction_status(ex$hr, ex$ci_low, ex$ci_high, ex$p, "sensitivity"),
      note = "Complete-case covariate sensitivity: stage Missing excluded; non-confirmatory."
    )
  }

  # Schoenfeld PH diagnostics on the adjusted weighted fit.
  d_zph <- set_formula(d, adjusted = TRUE)
  fit_primary <- fit_cox(d_zph, weighted = TRUE, robust = FALSE)
  zph <- tryCatch(survival::cox.zph(fit_primary), error = function(e) NULL)
  if (!is.null(zph)) {
    tb <- zph$table
    for (term in rownames(tb)) {
      add_diag(
        analysis_id = sprintf("primary_%.1f", t), threshold = t,
        term = term, chisq = tb[term, "chisq"], df = tb[term, "df"],
        p = tb[term, "p"], note = "Schoenfeld PH test (cox.zph) on adjusted Prentice-weighted model."
      )
    }
  }

  # Covariate-only weighted C-index (diagnostic).
  covars <- setdiff(build_terms(d, adjusted = TRUE), "score_z")
  dcov <- d
  dcov$model_formula <- paste("Surv(os_time_days, os_event) ~", paste(covars, collapse = " + "))
  dcov$covariates_used <- paste(covars, collapse = "+")
  fit_cov <- tryCatch(survival::coxph(stats::as.formula(dcov$model_formula[1L]),
                                      data = dcov, weights = sampling_weight,
                                      ties = "efron"), error = function(e) NULL)
  if (!is.null(fit_cov)) {
    cc <- tryCatch(weighted_cindex(dcov, fit_cov, weighted = TRUE),
                   error = function(e) NA_real_)
    add_ci(
      analysis_id = sprintf("primary_%.1f_covariate_only", t),
      analysis_label = sprintf("Covariate-only: threshold %.1f", t),
      analysis_type = "covariate_only", score = "PH7_rppa_matched",
      threshold = t, model = "covariate_only", weighting = "prentice",
      n = nrow(dcov), events = sum(dcov$os_event == 1L), cindex = cc,
      boot_low = NA_real_, boot_high = NA_real_, boot_n = 0L,
      informative_censored_pairs = n_informative_censored_pairs(dcov),
      note = "Covariate-only weighted Harrell C; diagnostic, no PH7 score."
    )
  }
}

# Assemble results.
res <- do.call(rbind, rows); rownames(res) <- NULL
ci <- do.call(rbind, ci_rows); rownames(ci) <- NULL
diag <- do.call(rbind, diag_rows); rownames(diag) <- NULL

type_order <- c("primary_weighted", "sensitivity_weighted_0.5",
                "unadjusted_weighted", "unweighted_cox",
                "sd_scaling_unweighted", "complete_case")
res$..type_order <- match(res$analysis_type, type_order)
res$..threshold_order <- match(res$threshold, THRESHOLDS)
res <- res[order(res$..type_order, res$..threshold_order), ]
res$..type_order <- NULL; res$..threshold_order <- NULL
rownames(res) <- NULL

ci$..model_order <- match(ci$model, c("adjusted", "score_only", "covariate_only"))
ci$..threshold_order <- match(ci$threshold, THRESHOLDS)
ci <- ci[order(ci$..threshold_order, ci$..model_order), ]
ci$..model_order <- NULL; ci$..threshold_order <- NULL
rownames(ci) <- NULL

# ---------------------------------------------------------------------------
# PH7 vs RPPA immune-hot comparison (overlapping cases; no pooling)
# ---------------------------------------------------------------------------

message("RPPA comparison ...")
rppa <- read.csv(file.path(PP, "rppa_immune_score.csv"),
                 stringsAsFactors = FALSE, check.names = FALSE)
rppa_overlap <- rppa[rppa$in_input_200 == 1L, , drop = FALSE]
stopifnot(!anyDuplicated(rppa_overlap$case_submitter_id))

rppa_rows <- list()
for (t in THRESHOLDS) {
  d <- ph7_data[[sprintf("%.1f", t)]]$data
  ov <- merge(d[, c("case_submitter_id", "os_event", "score_raw")],
              rppa_overlap[, c("case_submitter_id", "rppa_immune_hot_score_z",
                               "rppa_immune_hot_score_3ch_z", "rppa_n_channels")],
              by = "case_submitter_id")
  for (sc in c("rppa_immune_hot_score_z", "rppa_immune_hot_score_3ch_z")) {
    ok <- is.finite(ov$score_raw) & is.finite(ov[[sc]])
    x <- ov$score_raw[ok]; y <- ov[[sc]][ok]
    ct <- suppressWarnings(stats::cor.test(x, y, method = "spearman", exact = FALSE))
    rho <- unname(ct$estimate); pv <- ct$p.value
    rppa_rows[[length(rppa_rows) + 1L]] <- data.frame(
      threshold = t,
      rppa_score = if (sc == "rppa_immune_hot_score_z") "rppa_immune_hot_score_z (primary)" else "rppa_immune_hot_score_3ch_z (sensitivity)",
      n_overlap = length(x),
      events_overlap = sum(ov$os_event[ok] == 1L),
      spearman_rho = rho, p = pv,
      direction = if (rho > 0) "positive (higher PH7 <-> higher RPPA immune-hot)" else if (rho < 0) "negative (higher PH7 <-> lower RPPA immune-hot)" else "zero",
      note = "Spearman correlation in overlapping cases only; descriptive; PH7 and RPPA are not pooled and this is not a validation test.",
      stringsAsFactors = FALSE
    )
  }
}
rppa_cmp <- do.call(rbind, rppa_rows); rownames(rppa_cmp) <- NULL

# Context: RPPA positive-control HR direction in its own cohort.
rppa_ctx <- data.frame(
  item = c("RPPA positive-control adjusted HR per 1 SD (843 cases, 121 events)",
           "RPPA positive-control 95% CI", "RPPA positive-control p", "RPPA positive-control direction"),
  value = c("0.755", "0.611-0.934", "0.0096", "higher RPPA immune-hot -> better OS (HR<1)"),
  stringsAsFactors = FALSE
)
write.csv(rppa_ctx, file.path(PH7DIR, "ph7_rppa_positive_control_context.csv"), row.names = FALSE)

# ---------------------------------------------------------------------------
# Schoenfeld residual figure
# ---------------------------------------------------------------------------

message("Schoenfeld diagnostic figure ...")
pdf(file.path(PH7DIR, "ph7_schoenfeld.pdf"), width = 9, height = 7)
par(mfrow = c(2, 2), mar = c(4.2, 4.2, 2.5, 1.2))
for (t in THRESHOLDS) {
  d <- set_formula(ph7_data[[sprintf("%.1f", t)]]$data, adjusted = TRUE)
  fitw <- fit_cox(d, weighted = TRUE, robust = FALSE)
  zph <- tryCatch(survival::cox.zph(fitw), error = function(e) NULL)
  if (!is.null(zph)) {
    plot(zph[which(rownames(zph$table) == "score_z")], main = sprintf("PH7 Schoenfeld, threshold %.1f", t),
         xlab = "Time (days)")
    abline(h = 0, lty = 2, col = "grey50")
    plot(zph, main = sprintf("All terms, threshold %.1f", t), xlab = "Time (days)")
  }
}
dev.off()
png(file.path(PH7DIR, "ph7_schoenfeld.png"), width = 9, height = 7, units = "in", res = 300)
par(mfrow = c(2, 2), mar = c(4.2, 4.2, 2.5, 1.2))
for (t in THRESHOLDS) {
  d <- set_formula(ph7_data[[sprintf("%.1f", t)]]$data, adjusted = TRUE)
  fitw <- fit_cox(d, weighted = TRUE, robust = FALSE)
  zph <- tryCatch(survival::cox.zph(fitw), error = function(e) NULL)
  if (!is.null(zph)) {
    plot(zph[which(rownames(zph$table) == "score_z")], main = sprintf("PH7 Schoenfeld, threshold %.1f", t),
         xlab = "Time (days)")
    abline(h = 0, lty = 2, col = "grey50")
    plot(zph, main = sprintf("All terms, threshold %.1f", t), xlab = "Time (days)")
  }
}
dev.off()

# ---------------------------------------------------------------------------
# Write tables
# ---------------------------------------------------------------------------

write.csv(res, file.path(PH7DIR, "ph7_cox_results.csv"), row.names = FALSE)
write.csv(ci, file.path(PH7DIR, "ph7_cindex.csv"), row.names = FALSE)
write.csv(diag, file.path(PH7DIR, "ph7_model_diagnostics.csv"), row.names = FALSE)
write.csv(rppa_cmp, file.path(PH7DIR, "ph7_rppa_comparison.csv"), row.names = FALSE)

# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------

sha256 <- function(path) {
  if (!requireNamespace("digest", quietly = TRUE)) return(NA_character_)
  digest::digest(file = path, algo = "sha256")
}

meta <- list(
  run_timestamp = format(Sys.time(), "%Y-%m-%d %H:%M:%S"),
  document_id = "R2.5-SAP-BRCA-A5",
  score_id = "PH7_rppa_matched",
  analysis = "PH7 outcome analysis (Cox, C-index, PH diagnostics, RPPA correlation)",
  r_version = R.version.string,
  survival_version = as.character(packageVersion("survival")),
  ggplot2_version = as.character(packageVersion("ggplot2")),
  analysis_script = file.path(PH7DIR, "scripts/ph7_cox_analysis.R"),
  analysis_script_sha256 = sha256(file.path(PH7DIR, "scripts/ph7_cox_analysis.R")),
  inputs = list(
    sap = file.path(PH7DIR, "SAP_A5_PH7_rppa_matched.md"),
    registry = file.path(PH7DIR, "PH7_registry.tsv"),
    scores = file.path(PH7DIR, "ph7_scores.csv"),
    score_lock = file.path(PH7DIR, "ph7_score_lock.csv"),
    input_200 = file.path(STATS, "input_200.csv"),
    rppa_scores = file.path(PP, "rppa_immune_score.csv")
  ),
  input_sha256 = list(
    sap = sha256(file.path(PH7DIR, "SAP_A5_PH7_rppa_matched.md")),
    registry = sha256(file.path(PH7DIR, "PH7_registry.tsv")),
    scores = sha256(file.path(PH7DIR, "ph7_scores.csv")),
    score_lock = sha256(file.path(PH7DIR, "ph7_score_lock.csv")),
    input_200 = sha256(file.path(STATS, "input_200.csv")),
    rppa_scores = sha256(file.path(PP, "rppa_immune_score.csv"))
  ),
  weight_censored = W_CENSORED,
  seed = SEED, bootstrap_B = BOOT_B,
  model = "Cox PH, Efron ties; Prentice-weighted primary with subject-level robust sandwich SE (cluster=case_submitter_id); unweighted Cox sensitivity with model-based SE",
  sd_constants = lapply(ph7_data, function(x) list(
    n = x$n, events = x$events, censored = x$censored,
    sd_w = x$sd_w, sd_unweighted = x$sd_unweighted
  )),
  evaluable = list(
    `0.7` = list(n = ph7_data[["0.7"]]$n, events = ph7_data[["0.7"]]$events,
                 not_estimable = 200L - ph7_data[["0.7"]]$n),
    `0.5` = list(n = ph7_data[["0.5"]]$n, events = ph7_data[["0.5"]]$events,
                 not_estimable = 200L - ph7_data[["0.5"]]$n)
  ),
  rppa_overlap = list(
    `0.7` = list(n = 124L, events = 92L),
    `0.5` = list(n = 162L, events = 121L)
  ),
  outputs = list(
    cox = file.path(PH7DIR, "ph7_cox_results.csv"),
    cindex = file.path(PH7DIR, "ph7_cindex.csv"),
    diagnostics = file.path(PH7DIR, "ph7_model_diagnostics.csv"),
    rppa_comparison = file.path(PH7DIR, "ph7_rppa_comparison.csv")
  ),
  output_sha256 = list(
    cox = sha256(file.path(PH7DIR, "ph7_cox_results.csv")),
    cindex = sha256(file.path(PH7DIR, "ph7_cindex.csv")),
    diagnostics = sha256(file.path(PH7DIR, "ph7_model_diagnostics.csv")),
    rppa_comparison = sha256(file.path(PH7DIR, "ph7_rppa_comparison.csv"))
  ),
  notes = "Score construction was outcome-blinded and frozen in ph7_score_lock.csv before this outcome merge. No input file was modified. PH7 is a secondary analysis; not confirmatory; does not validate ROSIE or replace the primary S0/S1/S2 result."
)
writeLines(jsonlite::toJSON(meta, auto_unbox = TRUE, pretty = TRUE, digits = NA),
           file.path(PH7DIR, "ph7_cox_provenance.json"))

# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------

message("Done. Results rows: ", nrow(res), "; C-index rows: ", nrow(ci))
show <- res[res$analysis_type %in% c("primary_weighted", "sensitivity_weighted_0.5") &
              res$model == "adjusted", ]
for (i in seq_len(nrow(show))) {
  cat(sprintf("%-22s %.1f n=%3d ev=%3d HR=%.3f (%.3f-%.3f) p=%.4g %s\n",
              show$analysis_id[i], show$threshold[i], show$n[i], show$events[i],
              show$hr[i], show$ci_low[i], show$ci_high[i], show$p[i],
              show$direction_status[i]))
}
cat("\nC-index (weighted Harrell):\n")
print(ci[, c("analysis_id", "threshold", "model", "n", "events", "cindex",
             "boot_low", "boot_high")], row.names = FALSE)
cat("\nRPPA Spearman comparison:\n")
print(rppa_cmp[, c("threshold", "rppa_score", "n_overlap", "spearman_rho", "p", "direction")],
      row.names = FALSE)
