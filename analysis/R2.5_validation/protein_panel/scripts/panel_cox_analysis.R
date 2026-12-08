#!/usr/bin/env Rscript
# R2.5 SAP Amendment A4 - compartment-specific ROSIE protein panel Cox analysis
#
# Primary analysis:
#   PH1-PH6, thresholds 0.7 (primary) and 0.5 (sensitivity)
#   Prentice-weighted Cox, weights 1 (events) and 892/55 (censored)
#   covariates age + sex + stage + chemotherapy
#   HR per 1 Prentice-weighted SD of the panel score
#   case-cohort robust (subject-level sandwich) SE as in the primary S0/S1/S2 analysis
#   unweighted Cox sensitivity; weighted Harrell C-index (adjusted and score-only)
#   BH across the six panels within each threshold family
#
# Partial RPPA positive control:
#   unweighted Cox in the full RPPA-evaluable eligible cohort (n=843),
#   adjusted for age, sex, stage and chemotherapy.
#
# Additional pre-specified SAP A4 sensitivities are reported and labelled
# non-confirmatory: S-A4.3 (unweighted-SD scaling), S-A4.4 (Prentice-weighted
# per-channel z-score construction), S-A4.5 (evaluable-subcohort weights),
# S-A4.6 (complete-case covariates).  S-A4.7 (time-varying score) is run only
# where the score Schoenfeld test flags non-proportionality.
#
# Inputs are read-only.  No input file is modified.
#
# Outputs (protein_panel/):
#   panel_cox_results.csv
#   panel_cindex.csv
#   panel_model_diagnostics.csv
#   panel_timevarying.csv
#   panel_forest.pdf / panel_forest.png
#   panel_run_metadata.json

suppressPackageStartupMessages(library(survival))
suppressPackageStartupMessages(library(ggplot2))

PP      <- "/path/to/histoviriomics/analysis/R2.5_validation/protein_panel"
STATS   <- "/path/to/histoviriomics/analysis/R2.5_validation/stats"
TCGA    <- "/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot"
TREATMENTS <- "/path/to/tcga/tcga/meta/treatments_long.tsv"

W_CENSORED <- 892 / 55
SEED       <- 20261120L
BOOT_B     <- as.integer(Sys.getenv("A4_BOOT_B", "1000"))

PANELS <- c("PH1_immune_hot", "PH2_immune_suppressive", "PH3_checkpoint",
            "PH4_stromal", "PH5_epithelial", "PH6_proliferation")
THRESHOLDS <- c(0.7, 0.5)
EXPECTED <- c(
  PH1_immune_hot          = "less",
  PH2_immune_suppressive  = "greater",
  PH3_checkpoint          = "greater",
  PH4_stromal             = "greater",
  PH5_epithelial          = "greater",
  PH6_proliferation       = "greater"
)
PANEL_LABEL <- c(
  PH1_immune_hot         = "PH1 immune-hot",
  PH2_immune_suppressive = "PH2 immune-suppressive",
  PH3_checkpoint         = "PH3 checkpoint",
  PH4_stromal            = "PH4 stromal",
  PH5_epithelial         = "PH5 epithelial",
  PH6_proliferation      = "PH6 proliferation"
)
PANEL_CHANNELS <- list(
  PH1_immune_hot         = c("CD8", "CD45RO", "GranzymeB", "CD3e"),
  PH2_immune_suppressive = c("CD163", "CD68", "CD14", "IDO1"),
  PH3_checkpoint         = c("PD1", "PDL1", "LAG3", "TIGIT", "VISTA"),
  PH4_stromal            = c("Vimentin", "aSMA", "CollagenIV"),
  PH5_epithelial         = c("PanCK", "EpCAM", "ECad", "Keratin8/18"),
  PH6_proliferation      = c("Ki67", "PCNA")
)

# ---------------------------------------------------------------------------
# Helpers (covariate coding identical to A1 / the primary S0/S1/S2 analysis)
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

make_frame <- function(d, score_col, adjusted = TRUE) {
  ok <- is.finite(d[[score_col]]) & is.finite(d$os_time_days) &
    !is.na(d$os_event) & d$os_event %in% c(0L, 1L) &
    is.finite(d$sampling_weight) & d$sampling_weight > 0
  df <- d[ok, , drop = FALSE]
  df$score_z <- as.numeric(df[[score_col]])
  df <- add_covariates(df)
  terms <- build_terms(df, adjusted)
  df$model_formula <- paste("Surv(os_time_days, os_event) ~",
                            paste(terms, collapse = " + "))
  df$covariates_used <- paste(setdiff(terms, "score_z"), collapse = "+")
  attr(df, "terms") <- terms
  df
}

ensure_formula <- function(df, adjusted = TRUE) {
  if (is.null(df$model_formula) || length(df$model_formula) == 0L ||
      !nzchar(df$model_formula[1L])) {
    terms <- build_terms(df, adjusted)
    df$model_formula <- paste("Surv(os_time_days, os_event) ~",
                              paste(terms, collapse = " + "))
    df$covariates_used <- paste(setdiff(terms, "score_z"), collapse = "+")
  }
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

direction_status <- function(expected, hr, lo, hi, pval = NA_real_, q = NA_real_,
                             family = c("primary", "sensitivity", "secondary")) {
  family <- match.arg(family)
  consistent <- if (expected == "less") hr < 1 else hr > 1
  ci_excludes <- is.finite(lo) && is.finite(hi) && (lo > 1 || hi < 1)
  opposite_ci <- is.finite(lo) && is.finite(hi) &&
    ((expected == "less" && lo > 1) || (expected == "greater" && hi < 1))

  if (opposite_ci) return("direction-inconsistent")
  if (!ci_excludes) return("no evidence of association")

  if (family == "primary") {
    if (is.finite(q) && q <= 0.05) return("direction-consistent and BH-significant")
    return("direction-consistent, nominally significant, not BH-significant")
  }
  if (family == "sensitivity") {
    if (is.finite(pval) && pval <= 0.05) {
      return("direction-consistent, nominally significant (sensitivity, non-confirmatory)")
    }
    return("direction-consistent, not significant (sensitivity, non-confirmatory)")
  }
  "direction-consistent, nominally significant (secondary, non-confirmatory)"
}

# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

message("Reading inputs ...")
inp <- read.csv(file.path(STATS, "input_200.csv"), stringsAsFactors = FALSE)
scores <- read.csv(file.path(PP, "patient_protein_panel_scores.csv"),
                   stringsAsFactors = FALSE, check.names = FALSE)
chmed <- read.csv(file.path(PP, "channel_medians.csv"),
                  stringsAsFactors = FALSE, check.names = FALSE)

stopifnot(nrow(inp) == 200L)
stopifnot(nrow(scores) == 200L * length(PANELS) * length(THRESHOLDS))
stopifnot(all(c("case", "slide", "panel", "threshold", "score", "estimable") %in%
                names(scores)))
if (!is.logical(scores$estimable)) {
  scores$estimable <- toupper(trimws(as.character(scores$estimable))) == "TRUE"
}
stopifnot(setequal(unique(scores$case), inp$case_submitter_id))
stopifnot(!anyDuplicated(inp$case_submitter_id))

# Verify slide consistency for every score row.
slide_match <- scores$slide[match(inp$case_submitter_id, scores$case)] ==
  inp$slide_submitter_id
stopifnot(all(slide_match))

# Precompute the per-panel/threshold analysis objects.
panel_data <- list()
for (p in PANELS) {
  for (t in THRESHOLDS) {
    key <- paste(p, t, sep = "@")
    ss <- scores[scores$panel == p & abs(scores$threshold - t) < 1e-9 &
                   scores$estimable, , drop = FALSE]
    idx <- match(inp$case_submitter_id, ss$case)
    keep <- !is.na(idx)
    d <- inp[keep, , drop = FALSE]
    d$score_raw <- ss$score[idx[keep]]
    d$slide_score <- ss$slide[idx[keep]]
    stopifnot(all(d$slide_score == d$slide_submitter_id))
    d$sampling_weight <- ifelse(d$os_event == 1L, 1, W_CENSORED)
    d <- add_covariates(d)
    sdw <- sd_weighted(d$score_raw, d$sampling_weight)
    sdu <- stats::sd(d$score_raw)
    d$score_z <- d$score_raw / sdw
    panel_data[[key]] <- list(
      data = d, panel = p, threshold = t,
      sd_w = sdw, sd_unweighted = sdu,
      n = nrow(d), events = sum(d$os_event == 1L),
      censored = sum(d$os_event == 0L),
      n_censored_evaluable = sum(d$os_event == 0L)
    )
  }
}

# ---------------------------------------------------------------------------
# Model fitting
# ---------------------------------------------------------------------------

message("Fitting primary Prentice-weighted models ...")
rows <- list()
ci_rows <- list()
diag_rows <- list()

add_row <- function(...) {
  rows[[length(rows) + 1L]] <<- data.frame(..., stringsAsFactors = FALSE)
}

add_ci <- function(...) {
  ci_rows[[length(ci_rows) + 1L]] <<- data.frame(..., stringsAsFactors = FALSE)
}

run_panel_model <- function(p, t, analysis_id, analysis_label, analysis_type,
                            df, weighted = TRUE, primary_se = "robust",
                            family = "sensitivity", note = "",
                            include_unadjusted = FALSE) {
  df <- ensure_formula(df, adjusted = TRUE)
  fit <- fit_and_extract(df, weighted = weighted, primary_se = primary_se)
  ex <- fit$extract
  if (is.null(ex)) stop("model failed: ", analysis_id, " ", p, " ", t)

  add_row(
    analysis_id = analysis_id, analysis_label = analysis_label,
    analysis_type = analysis_type, panel = p, threshold = t,
    model = "adjusted", weighting = if (weighted) "prentice" else "unweighted",
    n = nrow(df), events = sum(df$os_event == 1L),
    censored = sum(df$os_event == 0L),
    sd_used = unique(df$sd_used)[1],
    ex,
    covariates_used = df$covariates_used[1],
    note = note
  )

  # Adjusted C-index.
  c_adj <- tryCatch(weighted_cindex(df, fit$fits$model, weighted = weighted),
                    error = function(e) NA_real_)
  bc_adj <- tryCatch(bootstrap_cindex(df, weighted = weighted, B = BOOT_B,
                                      seed = SEED + 1000L * length(ci_rows),
                                      adjusted = TRUE),
                     error = function(e) list(low = NA_real_, high = NA_real_, n = 0L))
  add_ci(
    analysis_id = analysis_id, analysis_label = analysis_label,
    analysis_type = analysis_type, panel = p, threshold = t,
    model = "adjusted", weighting = if (weighted) "prentice" else "unweighted",
    n = nrow(df), events = sum(df$os_event == 1L),
    cindex = c_adj, boot_low = bc_adj$low, boot_high = bc_adj$high,
    boot_n = bc_adj$n,
    informative_censored_pairs = n_informative_censored_pairs(df),
    note = note
  )

  # Score-only model and C-index.
  df0 <- df
  df0$model_formula <- "Surv(os_time_days, os_event) ~ score_z"
  note0 <- "Score-only model (no covariates); descriptive C-index; HR not interpreted as an adjusted effect."
  fit0 <- fit_and_extract(df0, weighted = weighted, primary_se = primary_se)
  if (!is.null(fit0$extract)) {
    add_row(
      analysis_id = paste0(analysis_id, "_score_only"),
      analysis_label = paste0(analysis_label, " (score only)"),
      analysis_type = paste0(analysis_type, "_score_only"), panel = p,
      threshold = t, model = "unadjusted",
      weighting = if (weighted) "prentice" else "unweighted",
      n = nrow(df0), events = sum(df0$os_event == 1L),
      censored = sum(df0$os_event == 0L), sd_used = unique(df0$sd_used)[1],
      fit0$extract, covariates_used = "", note = note0
    )
    c0 <- tryCatch(weighted_cindex(df0, fit0$fits$model, weighted = weighted),
                   error = function(e) NA_real_)
    bc0 <- tryCatch(bootstrap_cindex(df0, weighted = weighted, B = BOOT_B,
                                     seed = SEED + 50000L + length(ci_rows),
                                     adjusted = FALSE),
                    error = function(e) list(low = NA_real_, high = NA_real_, n = 0L))
    add_ci(
      analysis_id = paste0(analysis_id, "_score_only"),
      analysis_label = paste0(analysis_label, " (score only)"),
      analysis_type = paste0(analysis_type, "_score_only"), panel = p,
      threshold = t, model = "score_only",
      weighting = if (weighted) "prentice" else "unweighted",
      n = nrow(df0), events = sum(df0$os_event == 1L), cindex = c0,
      boot_low = bc0$low, boot_high = bc0$high, boot_n = bc0$n,
      informative_censored_pairs = n_informative_censored_pairs(df0),
      note = note0
    )
  }

  # Schoenfeld diagnostics on the adjusted weighted fit.
  if (weighted) {
    zph <- tryCatch(survival::cox.zph(fit$fits$model), error = function(e) NULL)
    if (!is.null(zph)) {
      tb <- zph$table
      for (term in rownames(tb)) {
        diag_rows[[length(diag_rows) + 1L]] <<- data.frame(
          analysis_id = analysis_id, panel = p, threshold = t,
          term = term, chisq = tb[term, "chisq"], df = tb[term, "df"],
          p = tb[term, "p"], max_abs_coef = ex$max_abs_coef,
          converged = ex$converged, stringsAsFactors = FALSE
        )
      }
    }
  }

  invisible(list(fit = fit, cindex = c_adj))
}

# Primary and unadjusted weighted fits, and unweighted sensitivity.
for (t in THRESHOLDS) {
  for (p in PANELS) {
    key <- paste(p, t, sep = "@")
    pd <- panel_data[[key]]
    d <- pd$data
    d$sd_used <- pd$sd_w

    # Primary Prentice-weighted adjusted model.
    run_panel_model(
      p, t,
      analysis_id = sprintf("primary_%.1f", t),
      analysis_label = sprintf("%s: PH%d panel, threshold %.1f",
                               if (abs(t - 0.7) < 1e-9) "Primary" else "Sensitivity (0.5)",
                               as.integer(sub("^PH([0-9]+).*$", "\\1", p)), t),
      analysis_type = if (t == 0.7) "primary_weighted" else "sensitivity_weighted_0.5",
      df = d, weighted = TRUE, primary_se = "robust", family = "primary",
      note = "Prentice-weighted adjusted Cox; robust subject-level sandwich SE; HR per 1 Prentice-weighted SD."
    )

    # Unadjusted Prentice-weighted model (secondary estimate).
    d0 <- d
    d0$model_formula <- "Surv(os_time_days, os_event) ~ score_z"
    fit0 <- fit_and_extract(d0, weighted = TRUE, primary_se = "robust")
    if (!is.null(fit0$extract)) {
      add_row(
        analysis_id = sprintf("unadjusted_weighted_%.1f", t),
        analysis_label = sprintf("Unadjusted weighted: PH%d, threshold %.1f", as.integer(sub("^PH([0-9]+).*$", "\\1", p)), t),
        analysis_type = "unadjusted_weighted", panel = p, threshold = t,
        model = "unadjusted", weighting = "prentice", n = nrow(d0),
        events = sum(d0$os_event == 1L), censored = sum(d0$os_event == 0L),
        sd_used = pd$sd_w, fit0$extract, covariates_used = "",
        note = "Prentice-weighted unadjusted Cox; secondary estimate."
      )
    }

    # Unweighted Cox sensitivity (same score_z and covariates).
    dun <- d
    dun$sampling_weight <- 1
    dun <- ensure_formula(dun, adjusted = TRUE)
    fit_un <- fit_and_extract(dun, weighted = FALSE, primary_se = "model")
    if (!is.null(fit_un$extract)) {
      add_row(
        analysis_id = sprintf("unweighted_cox_%.1f", t),
        analysis_label = sprintf("Unweighted Cox: PH%d, threshold %.1f", as.integer(sub("^PH([0-9]+).*$", "\\1", p)), t),
        analysis_type = "unweighted_cox", panel = p, threshold = t,
        model = "adjusted", weighting = "unweighted", n = nrow(dun),
        events = sum(dun$os_event == 1L), censored = sum(dun$os_event == 0L),
        sd_used = pd$sd_w, fit_un$extract,
        covariates_used = dun$covariates_used[1],
        note = "Unweighted Cox sensitivity; model-based SE; design-effect only, not a cohort HR."
      )
    }
  }
}

# ---------------------------------------------------------------------------
# Pre-specified SAP A4 sensitivities
# ---------------------------------------------------------------------------

message("Fitting pre-specified sensitivities ...")

# S-A4.3: unweighted-SD scaling.  The score_z used the Prentice-weighted SD;
# rescale the log-HR to a 1 unweighted-SD unit.
for (t in THRESHOLDS) {
  for (p in PANELS) {
    key <- paste(p, t, sep = "@")
    pd <- panel_data[[key]]
    prim <- rows[[which(vapply(rows, function(r) r$analysis_id[1] == sprintf("primary_%.1f", t) &&
                                 r$panel[1] == p, logical(1)))]]
    ratio <- pd$sd_w / pd$sd_unweighted
    beta <- prim$beta[1] * ratio
    se <- prim$se_used[1] * ratio
    zc <- stats::qnorm(0.975)
    add_row(
      analysis_id = sprintf("sd_scaling_unweighted_%.1f", t),
      analysis_label = sprintf("S-A4.3 unweighted-SD scaling: PH%d, threshold %.1f", as.integer(sub("^PH([0-9]+).*$", "\\1", p)), t),
      analysis_type = "sd_scaling_unweighted", panel = p, threshold = t,
      model = "adjusted", weighting = "prentice", n = pd$n, events = pd$events,
      censored = pd$censored, sd_used = pd$sd_unweighted,
      beta = beta, se_model = prim$se_model[1] * ratio,
      se_robust = prim$se_robust[1] * ratio, se_used = se,
      variance = prim$variance[1], hr = exp(beta),
      ci_low = exp(beta - zc * se), ci_high = exp(beta + zc * se),
      p = prim$p[1], max_abs_coef = prim$max_abs_coef[1],
      converged = prim$converged[1],
      covariates_used = prim$covariates_used[1],
      note = "S-A4.3: HR rescaled to 1 unweighted SD; p unchanged; non-confirmatory."
    )
  }
}

# S-A4.4: Prentice-weighted per-channel z-score construction.
for (t in THRESHOLDS) {
  for (p in PANELS) {
    key <- paste(p, t, sep = "@")
    pd <- panel_data[[key]]
    d <- pd$data
    chs <- PANEL_CHANNELS[[p]]
    cm <- chmed[chmed$panel == p & abs(chmed$threshold - t) < 1e-9 &
                  chmed$case %in% d$case_submitter_id, , drop = FALSE]
    zmat <- matrix(NA_real_, nrow = nrow(d), ncol = length(chs),
                   dimnames = list(NULL, chs))
    for (j in chs) {
      v <- cm[cm$channel == j, c("case", "median"), drop = FALSE]
      v <- v[match(d$case_submitter_id, v$case), , drop = FALSE]
      x <- suppressWarnings(as.numeric(v$median))
      mu <- sum(d$sampling_weight * x) / sum(d$sampling_weight)
      s <- sqrt(sum(d$sampling_weight * (x - mu)^2) / sum(d$sampling_weight))
      zmat[, j] <- (x - mu) / s
    }
    wz <- rowMeans(zmat)
    sdwz <- sd_weighted(wz, d$sampling_weight)
    d$score_z <- wz / sdwz
    d$sd_used <- sdwz
    d <- ensure_formula(d, adjusted = TRUE)
    fit <- fit_and_extract(d, weighted = TRUE, primary_se = "robust")
    if (!is.null(fit$extract)) {
      add_row(
        analysis_id = sprintf("weighted_z_score_%.1f", t),
        analysis_label = sprintf("S-A4.4 weighted-z score: PH%d, threshold %.1f", as.integer(sub("^PH([0-9]+).*$", "\\1", p)), t),
        analysis_type = "weighted_z_score", panel = p, threshold = t,
        model = "adjusted", weighting = "prentice", n = nrow(d),
        events = sum(d$os_event == 1L), censored = sum(d$os_event == 0L),
        sd_used = sdwz, fit$extract, covariates_used = d$covariates_used[1],
        note = "S-A4.4: per-channel means/SDs recomputed with Prentice weights; descriptive score-construction sensitivity, non-confirmatory."
      )
    }
  }
}

# S-A4.5: evaluable-subcohort censored weight 892 / n_censored_evaluable.
for (t in THRESHOLDS) {
  for (p in PANELS) {
    key <- paste(p, t, sep = "@")
    pd <- panel_data[[key]]
    d <- pd$data
    ncen <- pd$n_censored_evaluable
    if (ncen <= 0L) next
    d$sampling_weight <- ifelse(d$os_event == 1L, 1, 892 / ncen)
    d <- ensure_formula(d, adjusted = TRUE)
    fit <- fit_and_extract(d, weighted = TRUE, primary_se = "robust")
    if (!is.null(fit$extract)) {
      add_row(
        analysis_id = sprintf("evaluable_subcohort_weights_%.1f", t),
        analysis_label = sprintf("S-A4.5 evaluable-subcohort weights: PH%d, threshold %.1f", as.integer(sub("^PH([0-9]+).*$", "\\1", p)), t),
        analysis_type = "evaluable_subcohort_weights", panel = p, threshold = t,
        model = "adjusted", weighting = "prentice", n = nrow(d),
        events = sum(d$os_event == 1L), censored = sum(d$os_event == 0L),
        sd_used = pd$sd_w, fit$extract, covariates_used = d$covariates_used[1],
        note = sprintf("S-A4.5: censored weight 892/%d = %.4f; non-confirmatory.", ncen, 892 / ncen)
      )
    }
  }
}

# S-A4.6: complete-case covariates (stage Missing excluded).
for (t in THRESHOLDS) {
  for (p in PANELS) {
    key <- paste(p, t, sep = "@")
    pd <- panel_data[[key]]
    d <- pd$data
    dcc <- d[d$stage != "Missing", , drop = FALSE]
    dcc$stage <- droplevels(dcc$stage)
    dcc$model_formula <- paste("Surv(os_time_days, os_event) ~",
                               paste(build_terms(dcc, adjusted = TRUE), collapse = " + "))
    dcc$covariates_used <- paste(setdiff(build_terms(dcc, adjusted = TRUE), "score_z"), collapse = "+")
    fit <- fit_and_extract(dcc, weighted = TRUE, primary_se = "robust")
    if (!is.null(fit$extract)) {
      add_row(
        analysis_id = sprintf("complete_case_%.1f", t),
        analysis_label = sprintf("S-A4.6 complete-case covariates: PH%d, threshold %.1f", as.integer(sub("^PH([0-9]+).*$", "\\1", p)), t),
        analysis_type = "complete_case", panel = p, threshold = t,
        model = "adjusted", weighting = "prentice", n = nrow(dcc),
        events = sum(dcc$os_event == 1L), censored = sum(dcc$os_event == 0L),
        sd_used = pd$sd_w, fit$extract, covariates_used = dcc$covariates_used[1],
        note = "S-A4.6: stage Missing excluded (complete-case covariates); non-confirmatory."
      )
    }
  }
}

# ---------------------------------------------------------------------------
# RPPA partial positive control
# ---------------------------------------------------------------------------

message("Fitting RPPA partial positive control ...")

rppa <- read.csv(file.path(PP, "rppa_immune_score.csv"),
                 stringsAsFactors = FALSE, check.names = FALSE)
coh <- read.csv(file.path(TCGA, "cohort_200_all_eligible.csv"),
                stringsAsFactors = FALSE)
stopifnot(nrow(coh) == 1037L, !anyDuplicated(coh$case_submitter_id))

# Chemotherapy, A1 rule, from the locked treatment table.
tr <- read.delim(TREATMENTS, stringsAsFactors = FALSE, quote = "",
                 na.strings = c("", "NA"))
tt <- tolower(trimws(ifelse(is.na(tr$treatment_type), "", tr$treatment_type)))
tc <- tolower(trimws(ifelse(is.na(tr$tx_class), "", tr$tx_class)))
toth <- tolower(trimws(ifelse(is.na(tr$treatment_or_therapy), "",
                              tr$treatment_or_therapy)))
is_chemo <- tt == "chemotherapy" | tc == "chemotherapy"
chemo_yes <- unique(tr$case_submitter_id[is_chemo & !is.na(toth) & toth == "yes"])
chemo_unk <- unique(tr$case_submitter_id[is_chemo & !is.na(toth) &
                                           !(toth %in% c("yes", "no"))])
any_rec <- unique(tr$case_submitter_id)
coh$chemotherapy <- ifelse(coh$case_submitter_id %in% chemo_yes, "Yes",
                            ifelse(coh$case_submitter_id %in% chemo_unk, "Missing",
                                   ifelse(coh$case_submitter_id %in% any_rec,
                                          "No", "Missing")))
coh$age <- as.numeric(coh$age_at_index)
coh$sex <- coh$sex_at_birth
coh$stage <- coh$ajcc_pathologic_stage

# Validate the derived chemotherapy against input_200.
chk <- merge(inp[, c("case_submitter_id", "chemotherapy")],
             coh[, c("case_submitter_id", "chemotherapy")],
             by = "case_submitter_id", suffixes = c("_input", "_derived"))
stopifnot(nrow(chk) == 200L)
stopifnot(all(toupper(trimws(chk$chemotherapy_input)) ==
                toupper(trimws(chk$chemotherapy_derived))))

rppa$age <- coh$age[match(rppa$case_submitter_id, coh$case_submitter_id)]
rppa$sex <- coh$sex[match(rppa$case_submitter_id, coh$case_submitter_id)]
rppa$stage <- coh$stage[match(rppa$case_submitter_id, coh$case_submitter_id)]
rppa$chemotherapy <- coh$chemotherapy[match(rppa$case_submitter_id, coh$case_submitter_id)]
rppa$os_time_days <- coh$os_time_days[match(rppa$case_submitter_id, coh$case_submitter_id)]
rppa$os_event <- coh$os_event[match(rppa$case_submitter_id, coh$case_submitter_id)]
rppa$sampling_weight <- 1
stopifnot(!any(is.na(rppa$os_event)), !any(is.na(rppa$os_time_days)))

run_rppa <- function(dat, score_col, analysis_id, analysis_label,
                     adjusted = TRUE, note = "") {
  dat$score_z <- as.numeric(dat[[score_col]])
  dat <- add_covariates(dat)
  terms <- build_terms(dat, adjusted = adjusted)
  dat$model_formula <- paste("Surv(os_time_days, os_event) ~",
                             paste(terms, collapse = " + "))
  dat$covariates_used <- paste(setdiff(terms, "score_z"), collapse = "+")
  fit <- fit_and_extract(dat, weighted = FALSE, primary_se = "model")
  if (is.null(fit$extract)) stop("RPPA model failed: ", analysis_id)
  add_row(
    analysis_id = analysis_id, analysis_label = analysis_label,
    analysis_type = "rppa_positive_control", panel = "RPPA_immune_hot",
    threshold = NA_real_, model = if (adjusted) "adjusted" else "unadjusted",
    weighting = "unweighted", n = nrow(dat),
    events = sum(dat$os_event == 1L), censored = sum(dat$os_event == 0L),
    sd_used = stats::sd(dat$score_z), fit$extract,
    covariates_used = dat$covariates_used[1], note = note
  )
  c_adj <- tryCatch(weighted_cindex(dat, fit$fits$model, weighted = FALSE),
                    error = function(e) NA_real_)
  bc <- tryCatch(bootstrap_cindex(dat, weighted = FALSE, B = BOOT_B,
                                  seed = SEED + 9000L + nrow(dat),
                                  adjusted = adjusted),
                 error = function(e) list(low = NA_real_, high = NA_real_, n = 0L))
  add_ci(
    analysis_id = analysis_id, analysis_label = analysis_label,
    analysis_type = "rppa_positive_control", panel = "RPPA_immune_hot",
    threshold = NA_real_, model = if (adjusted) "adjusted" else "score_only",
    weighting = "unweighted", n = nrow(dat), events = sum(dat$os_event == 1L),
    cindex = c_adj, boot_low = bc$low, boot_high = bc$high, boot_n = bc$n,
    informative_censored_pairs = n_informative_censored_pairs(dat), note = note
  )
  invisible(fit)
}

run_rppa(rppa, "rppa_immune_hot_score_z",
         "rppa_primary_adjusted",
         "RPPA partial positive control: adjusted (age+sex+stage+chemo), n=843",
         adjusted = TRUE,
         note = "Partial control: mean z of CD45/Granzyme-B/PDL1; unweighted Cox; model-based SE. Sex quasi-separated (9 males, all censored); see sex-omitted sensitivity.")
run_rppa(rppa, "rppa_immune_hot_score_z",
         "rppa_primary_unadjusted",
         "RPPA partial positive control: unadjusted, n=843",
         adjusted = FALSE,
         note = "Partial control: unadjusted unweighted Cox.")
# The no-sex model needs age+stage+chemo; build it explicitly.
rppa_ns <- rppa
rppa_ns$score_z <- rppa_ns$rppa_immune_hot_score_z
rppa_ns <- add_covariates(rppa_ns)
rppa_ns$model_formula <- "Surv(os_time_days, os_event) ~ score_z + age_c + stage + chemotherapy"
rppa_ns$covariates_used <- "age_c+stage+chemotherapy"
fit_ns <- fit_and_extract(rppa_ns, weighted = FALSE, primary_se = "model")
if (!is.null(fit_ns$extract)) {
  add_row(
    analysis_id = "rppa_sensitivity_no_sex",
    analysis_label = "RPPA sensitivity: adjusted without sex, n=843",
    analysis_type = "rppa_positive_control", panel = "RPPA_immune_hot",
    threshold = NA_real_, model = "adjusted", weighting = "unweighted",
    n = nrow(rppa_ns), events = sum(rppa_ns$os_event == 1L),
    censored = sum(rppa_ns$os_event == 0L), sd_used = stats::sd(rppa_ns$score_z),
    fit_ns$extract, covariates_used = rppa_ns$covariates_used[1],
    note = "Post hoc model-stability sensitivity: sex omitted because all 9 males were censored (quasi-separation)."
  )
  c_ns <- tryCatch(weighted_cindex(rppa_ns, fit_ns$fits$model, weighted = FALSE),
                   error = function(e) NA_real_)
  bc_ns <- tryCatch(bootstrap_cindex(rppa_ns, weighted = FALSE, B = BOOT_B,
                                     seed = SEED + 9100L, adjusted = TRUE),
                    error = function(e) list(low = NA_real_, high = NA_real_, n = 0L))
  add_ci(
    analysis_id = "rppa_sensitivity_no_sex",
    analysis_label = "RPPA sensitivity: adjusted without sex, n=843",
    analysis_type = "rppa_positive_control", panel = "RPPA_immune_hot",
    threshold = NA_real_, model = "adjusted", weighting = "unweighted",
    n = nrow(rppa_ns), events = sum(rppa_ns$os_event == 1L), cindex = c_ns,
    boot_low = bc_ns$low, boot_high = bc_ns$high, boot_n = bc_ns$n,
    informative_censored_pairs = n_informative_censored_pairs(rppa_ns),
    note = "Post hoc model-stability sensitivity."
  )
}
# 3-channel complete subset.
rppa3 <- rppa[is.finite(rppa$rppa_immune_hot_score_3ch_z), ]
rppa3ns <- rppa3
rppa3ns$score_z <- rppa3ns$rppa_immune_hot_score_3ch_z
rppa3ns <- add_covariates(rppa3ns)
rppa3ns$model_formula <- "Surv(os_time_days, os_event) ~ score_z + age_c + stage + chemotherapy"
rppa3ns$covariates_used <- "age_c+stage+chemotherapy"
fit3 <- fit_and_extract(rppa3ns, weighted = FALSE, primary_se = "model")
if (!is.null(fit3$extract)) {
  add_row(
    analysis_id = "rppa_3ch_adjusted",
    analysis_label = "RPPA 3-channel complete: adjusted (age+stage+chemo), n=825",
    analysis_type = "rppa_positive_control", panel = "RPPA_immune_hot",
    threshold = NA_real_, model = "adjusted", weighting = "unweighted",
    n = nrow(rppa3ns), events = sum(rppa3ns$os_event == 1L),
    censored = sum(rppa3ns$os_event == 0L), sd_used = stats::sd(rppa3ns$score_z),
    fit3$extract, covariates_used = rppa3ns$covariates_used[1],
    note = "Sensitivity: 3-channel complete cases only (18 legacy PDL1-only cases excluded); sex omitted for quasi-separation."
  )
  c3 <- tryCatch(weighted_cindex(rppa3ns, fit3$fits$model, weighted = FALSE),
                 error = function(e) NA_real_)
  bc3 <- tryCatch(bootstrap_cindex(rppa3ns, weighted = FALSE, B = BOOT_B,
                                   seed = SEED + 9200L, adjusted = TRUE),
                  error = function(e) list(low = NA_real_, high = NA_real_, n = 0L))
  add_ci(
    analysis_id = "rppa_3ch_adjusted",
    analysis_label = "RPPA 3-channel complete: adjusted (age+stage+chemo), n=825",
    analysis_type = "rppa_positive_control", panel = "RPPA_immune_hot",
    threshold = NA_real_, model = "adjusted", weighting = "unweighted",
    n = nrow(rppa3ns), events = sum(rppa3ns$os_event == 1L), cindex = c3,
    boot_low = bc3$low, boot_high = bc3$high, boot_n = bc3$n,
    informative_censored_pairs = n_informative_censored_pairs(rppa3ns),
    note = "Sensitivity: 3-channel complete cases."
  )
}
run_rppa(rppa3, "rppa_immune_hot_score_3ch_z",
         "rppa_3ch_unadjusted",
         "RPPA 3-channel complete: unadjusted, n=825",
         adjusted = FALSE,
         note = "Sensitivity: 3-channel complete cases, unadjusted.")
# 200-case subset descriptive.
rppa200 <- rppa[rppa$in_input_200 == 1L, ]
rppa200ns <- rppa200
rppa200ns$score_z <- rppa200ns$rppa_immune_hot_score_z
rppa200ns <- add_covariates(rppa200ns)
rppa200ns$model_formula <- "Surv(os_time_days, os_event) ~ score_z + age_c + stage + chemotherapy"
rppa200ns$covariates_used <- "age_c+stage+chemotherapy"
fit200 <- fit_and_extract(rppa200ns, weighted = FALSE, primary_se = "model")
if (!is.null(fit200$extract)) {
  add_row(
    analysis_id = "rppa_200_subset",
    analysis_label = "RPPA in the 200-case cohort: adjusted (age+stage+chemo), n=162",
    analysis_type = "rppa_positive_control", panel = "RPPA_immune_hot",
    threshold = NA_real_, model = "adjusted", weighting = "unweighted",
    n = nrow(rppa200ns), events = sum(rppa200ns$os_event == 1L),
    censored = sum(rppa200ns$os_event == 0L), sd_used = stats::sd(rppa200ns$score_z),
    fit200$extract, covariates_used = rppa200ns$covariates_used[1],
    note = "Descriptive only: event-enriched case-cohort subset; unweighted Cox is not a cohort HR."
  )
  c200 <- tryCatch(weighted_cindex(rppa200ns, fit200$fits$model, weighted = FALSE),
                   error = function(e) NA_real_)
  bc200 <- tryCatch(bootstrap_cindex(rppa200ns, weighted = FALSE, B = BOOT_B,
                                     seed = SEED + 9300L, adjusted = TRUE),
                    error = function(e) list(low = NA_real_, high = NA_real_, n = 0L))
  add_ci(
    analysis_id = "rppa_200_subset",
    analysis_label = "RPPA in the 200-case cohort: adjusted (age+stage+chemo), n=162",
    analysis_type = "rppa_positive_control", panel = "RPPA_immune_hot",
    threshold = NA_real_, model = "adjusted", weighting = "unweighted",
    n = nrow(rppa200ns), events = sum(rppa200ns$os_event == 1L), cindex = c200,
    boot_low = bc200$low, boot_high = bc200$high, boot_n = bc200$n,
    informative_censored_pairs = n_informative_censored_pairs(rppa200ns),
    note = "Descriptive only."
  )
}

# ---------------------------------------------------------------------------
# Assemble, BH, and direction classification
# ---------------------------------------------------------------------------

res <- do.call(rbind, rows)
rownames(res) <- NULL
ci <- do.call(rbind, ci_rows)
rownames(ci) <- NULL
diag <- do.call(rbind, diag_rows)
rownames(diag) <- NULL

# Primary BH family: six adjusted Prentice-weighted p-values within each threshold.
res$q_bh <- NA_real_
res$bh_family <- NA_character_
for (t in THRESHOLDS) {
  idx <- which(res$analysis_type %in% c("primary_weighted", "sensitivity_weighted_0.5") &
                 abs(res$threshold - t) < 1e-9 & res$model == "adjusted")
  if (length(idx) == 6L) {
    res$q_bh[idx] <- stats::p.adjust(res$p[idx], method = "BH")
    res$bh_family[idx] <- sprintf("primary_BH_%.1f", t)
  }
}

# Descriptive BH within each sensitivity analysis type and threshold.
for (at in c("unweighted_cox", "sd_scaling_unweighted", "weighted_z_score",
             "evaluable_subcohort_weights", "complete_case")) {
  for (t in THRESHOLDS) {
    idx <- which(res$analysis_type == at & abs(res$threshold - t) < 1e-9 &
                   res$model == "adjusted")
    if (length(idx) == 6L) {
      res$q_bh[idx] <- stats::p.adjust(res$p[idx], method = "BH")
      res$bh_family[idx] <- sprintf("%s_BH_%.1f_desc", at, t)
    }
  }
}

res$direction_expected <- ifelse(res$panel %in% names(EXPECTED),
                                 ifelse(EXPECTED[res$panel] == "less",
                                        "HR<1 per 1 SD", "HR>1 per 1 SD"),
                                 "HR<1 per 1 SD")
res$direction_consistent <- ifelse(res$direction_expected == "HR<1 per 1 SD",
                                   res$hr < 1, res$hr > 1)
res$direction_inconsistent <- ifelse(res$direction_expected == "HR<1 per 1 SD",
                                     is.finite(res$ci_low) & res$ci_low > 1,
                                     is.finite(res$ci_high) & res$ci_high < 1)

res$direction_status <- NA_character_
for (i in seq_len(nrow(res))) {
  fam <- if (res$analysis_type[i] %in% c("primary_weighted", "sensitivity_weighted_0.5")) {
    "primary"
  } else if (res$analysis_type[i] == "unadjusted_weighted") {
    "secondary"
  } else if (res$analysis_type[i] == "rppa_positive_control") {
    "secondary"
  } else {
    "sensitivity"
  }
  res$direction_status[i] <- direction_status(
    expected = if (res$panel[i] %in% names(EXPECTED)) EXPECTED[[res$panel[i]]] else "less",
    hr = res$hr[i], lo = res$ci_low[i], hi = res$ci_high[i],
    pval = res$p[i], q = res$q_bh[i], family = fam
  )
}

# Order rows: primary first, then sensitivities, then RPPA.
type_order <- c("primary_weighted", "sensitivity_weighted_0.5",
                "unadjusted_weighted", "unweighted_cox",
                "sd_scaling_unweighted", "weighted_z_score",
                "evaluable_subcohort_weights", "complete_case",
                "rppa_positive_control")
res$..type_order <- match(res$analysis_type, type_order)
res$..panel_order <- match(res$panel, c(PANELS, "RPPA_immune_hot"))
res$..threshold_order <- ifelse(is.na(res$threshold), 3,
                                match(res$threshold, THRESHOLDS))
res <- res[order(res$..type_order, res$..threshold_order, res$..panel_order), ]
res$..type_order <- NULL
res$..panel_order <- NULL
res$..threshold_order <- NULL
rownames(res) <- NULL

# ---------------------------------------------------------------------------
# S-A4.7 time-varying score where Schoenfeld flags non-proportionality
# ---------------------------------------------------------------------------

message("Time-varying score diagnostics ...")
tv_rows <- list()
if (nrow(diag) > 0L) {
  score_ph <- diag[diag$term == "score_z", , drop = FALSE]
  flagged <- score_ph[is.finite(score_ph$p) & score_ph$p < 0.10, , drop = FALSE]
  if (nrow(flagged) > 0L) {
    for (i in seq_len(nrow(flagged))) {
      p <- flagged$panel[i]
      t <- flagged$threshold[i]
      key <- paste(p, t, sep = "@")
      d <- panel_data[[key]]$data
      covars <- attr(make_frame(d, "score_z", adjusted = TRUE), "terms")
      rhs <- paste(c("score_z", "tt(score_z)",
                     setdiff(covars, "score_z")), collapse = " + ")
      f <- stats::as.formula(paste("Surv(os_time_days, os_event) ~", rhs))
      tv <- tryCatch(
        survival::coxph(f, data = d, weights = sampling_weight, ties = "efron",
                        tt = function(x, t, ...) x * log(t)),
        error = function(e) NULL)
      if (!is.null(tv)) {
        cf <- summary(tv)$coefficients
        if ("tt(score_z)" %in% rownames(cf)) {
          bmain <- cf["score_z", "coef"]
          btt <- cf["tt(score_z)", "coef"]
          sett <- cf["tt(score_z)", "se(coef)"]
          tv_rows[[length(tv_rows) + 1L]] <- data.frame(
            panel = p, threshold = t,
            ph_score_p = flagged$p[i],
            gamma_tt = btt, se_tt = sett,
            p_interaction = 2 * stats::pnorm(-abs(btt / sett)),
            hr_1y = exp(bmain + btt * log(365.25)),
            hr_5y = exp(bmain + btt * log(5 * 365.25)),
            note = "tt(score_z) = score_z * log(days); diagnostic only.",
            stringsAsFactors = FALSE
          )
        }
      }
    }
  }
}
tv <- if (length(tv_rows) > 0L) do.call(rbind, tv_rows) else data.frame()

# ---------------------------------------------------------------------------
# Covariate-only C-index (diagnostic: does the panel add discrimination?)
# ---------------------------------------------------------------------------

cov_rows <- list()
for (t in THRESHOLDS) {
  for (p in PANELS) {
    key <- paste(p, t, sep = "@")
    d <- panel_data[[key]]$data
    terms <- setdiff(build_terms(d, adjusted = TRUE), "score_z")
    if (length(terms) == 0L) next
    d$model_formula <- paste("Surv(os_time_days, os_event) ~",
                             paste(terms, collapse = " + "))
    d$covariates_used <- paste(terms, collapse = "+")
    fit <- tryCatch(survival::coxph(stats::as.formula(d$model_formula[1L]),
                                    data = d, weights = sampling_weight,
                                    ties = "efron"),
                    error = function(e) NULL)
    if (is.null(fit)) next
    cc <- tryCatch(weighted_cindex(d, fit, weighted = TRUE),
                   error = function(e) NA_real_)
    cov_rows[[length(cov_rows) + 1L]] <- data.frame(
      analysis_id = sprintf("primary_%.1f_covariate_only", t),
      panel = p, threshold = t, n = nrow(d),
      events = sum(d$os_event == 1L), cindex = cc,
      covariates_used = d$covariates_used[1],
      note = "Covariate-only weighted Harrell C; diagnostic, no panel score.",
      stringsAsFactors = FALSE
    )
  }
}
cov_ci <- if (length(cov_rows) > 0L) do.call(rbind, cov_rows) else data.frame()

# ---------------------------------------------------------------------------
# Write tables
# ---------------------------------------------------------------------------

message("Writing tables ...")
write.csv(res, file.path(PP, "panel_cox_results.csv"), row.names = FALSE)
write.csv(cov_ci, file.path(PP, "panel_cindex_covariate_only.csv"), row.names = FALSE)
write.csv(ci, file.path(PP, "panel_cindex.csv"), row.names = FALSE)
write.csv(diag, file.path(PP, "panel_model_diagnostics.csv"), row.names = FALSE)
write.csv(tv, file.path(PP, "panel_timevarying.csv"), row.names = FALSE)

# ---------------------------------------------------------------------------
# Forest plot: the 12 primary adjusted Prentice-weighted estimates
# ---------------------------------------------------------------------------

fp <- res[res$analysis_type %in% c("primary_weighted", "sensitivity_weighted_0.5") &
            res$model == "adjusted", , drop = FALSE]
fp$panel_label <- factor(
  sprintf("%s (expected %s)", PANEL_LABEL[fp$panel],
          ifelse(fp$direction_expected == "HR<1 per 1 SD", "HR<1", "HR>1")),
  levels = rev(sprintf("%s (expected %s)", PANEL_LABEL[PANELS],
                       ifelse(EXPECTED[PANELS] == "less", "HR<1", "HR>1"))))
fp$threshold_label <- factor(
  ifelse(abs(fp$threshold - 0.7) < 1e-9,
         "Primary threshold 0.7",
         "Sensitivity threshold 0.5"),
  levels = c("Primary threshold 0.7", "Sensitivity threshold 0.5"))
fp$status <- ifelse(fp$direction_inconsistent, "Direction-inconsistent (CI excludes 1)",
                    ifelse(fp$direction_consistent & fp$ci_low > 1 | fp$direction_consistent & fp$ci_high < 1,
                           "Direction-consistent, CI excludes 1",
                           "No evidence (CI includes 1)"))
# The expression above is simplified below; use explicit direction-aware logic.
fp$status <- "No evidence (CI includes 1)"
fp$status[fp$direction_consistent & fp$ci_low > 1] <- "Direction-consistent, CI excludes 1"
fp$status[fp$direction_consistent & fp$ci_high < 1] <- "Direction-consistent, CI excludes 1"
fp$status[fp$direction_inconsistent] <- "Direction-inconsistent (CI excludes 1)"
fp$status <- factor(fp$status,
                    levels = c("Direction-consistent, CI excludes 1",
                               "No evidence (CI includes 1)",
                               "Direction-inconsistent (CI excludes 1)"))

p_forest <- ggplot(fp, aes(x = hr, y = panel_label)) +
  geom_vline(xintercept = 1, linetype = "dashed", colour = "grey45") +
  geom_pointrange(aes(xmin = ci_low, xmax = ci_high, colour = status),
                  size = 0.45) +
  facet_grid(threshold_label ~ ., scales = "free_y", space = "free_y") +
  scale_x_log10() +
  scale_colour_manual(values = c("Direction-consistent, CI excludes 1" = "#0072B2",
                                 "No evidence (CI includes 1)" = "#666666",
                                 "Direction-inconsistent (CI excludes 1)" = "#D55E00"),
                      drop = FALSE, name = NULL) +
  labs(x = "Hazard ratio per 1 SD (95% CI)", y = NULL,
       title = "A4 compartment-specific protein panel Cox models",
       subtitle = "Prentice-weighted, adjusted for age, sex, stage and chemotherapy\nAll six panels and both thresholds") +
  theme_bw(base_size = 10) +
  theme(strip.text.y = element_text(angle = 0, hjust = 0, size = 9),
        legend.position = "bottom",
        panel.grid.minor = element_blank())

ggsave(file.path(PP, "panel_forest.pdf"), p_forest,
       width = 8.6, height = 6.8, device = cairo_pdf)
ggsave(file.path(PP, "panel_forest.png"), p_forest,
       width = 8.6, height = 6.8, dpi = 300)

# ---------------------------------------------------------------------------
# Run metadata
# ---------------------------------------------------------------------------

sha256 <- function(path) {
  if (!requireNamespace("digest", quietly = TRUE)) return(NA_character_)
  digest::digest(file = path, algo = "sha256")
}
meta <- list(
  run_timestamp = format(Sys.time(), "%Y-%m-%d %H:%M:%S"),
  r_version = R.version.string,
  survival_version = as.character(packageVersion("survival")),
  ggplot2_version = as.character(packageVersion("ggplot2")),
  sap = file.path(PP, "SAP_A4_protein_compartment_panel.md"),
  registry = file.path(PP, "protein_panel_registry.tsv"),
  analysis_script = file.path(PP, "scripts/panel_cox_analysis.R"),
  analysis_script_sha256 = sha256(file.path(PP, "scripts/panel_cox_analysis.R")),
  scores = file.path(PP, "patient_protein_panel_scores.csv"),
  channel_medians = file.path(PP, "channel_medians.csv"),
  rppa_scores = file.path(PP, "rppa_immune_score.csv"),
  input_200 = file.path(STATS, "input_200.csv"),
  treatments = TREATMENTS,
  weight_censored = W_CENSORED,
  seed = SEED, bootstrap_B = BOOT_B,
  model = "Cox PH, Efron ties; Prentice-weighted primary with subject-level robust sandwich SE; unweighted RPPA positive control with model-based SE",
  n_casecohort = nrow(inp),
  events_casecohort = sum(inp$os_event == 1L),
  n_rppa = nrow(rppa),
  events_rppa = sum(rppa$os_event == 1L),
  input_sha256 = list(
    sap = sha256(file.path(PP, "SAP_A4_protein_compartment_panel.md")),
    registry = sha256(file.path(PP, "protein_panel_registry.tsv")),
    scores = sha256(file.path(PP, "patient_protein_panel_scores.csv")),
    channel_medians = sha256(file.path(PP, "channel_medians.csv")),
    rppa_scores = sha256(file.path(PP, "rppa_immune_score.csv")),
    input_200 = sha256(file.path(STATS, "input_200.csv")),
    cohort_all = sha256(file.path(TCGA, "cohort_200_all_eligible.csv")),
    treatments = sha256(TREATMENTS)
  )
)
if (requireNamespace("jsonlite", quietly = TRUE)) {
  writeLines(jsonlite::toJSON(meta, auto_unbox = TRUE, pretty = TRUE, digits = NA),
             file.path(PP, "panel_run_metadata.json"))
} else {
  writeLines(capture.output(str(meta)), file.path(PP, "panel_run_metadata.json"))
}

message("Done. Results rows: ", nrow(res), "; C-index rows: ", nrow(ci))

# Compact console summary of the primary estimates.
show <- res[res$analysis_type %in% c("primary_weighted", "sensitivity_weighted_0.5") &
              res$model == "adjusted", ]
for (i in seq_len(nrow(show))) {
  cat(sprintf("%-24s %.1f n=%3d ev=%3d HR=%.3f (%.3f-%.3f) p=%.4g q=%s %s\n",
              show$panel[i], show$threshold[i], show$n[i], show$events[i],
              show$hr[i], show$ci_low[i], show$ci_high[i], show$p[i],
              ifelse(is.na(show$q_bh[i]), "NA", sprintf("%.4g", show$q_bh[i])),
              show$direction_status[i]))
}
