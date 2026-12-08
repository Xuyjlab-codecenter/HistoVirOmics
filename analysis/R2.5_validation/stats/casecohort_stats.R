#!/usr/bin/env Rscript
# R2.5 case-cohort statistical analysis
#
# Input: patient-level CSV with columns
#   case_submitter_id, os_time_days, os_event, S0, S1, S2,
#   age, sex, stage, chemotherapy, sampling_weight
#
# This script implements:
#   - Prentice case-cohort weights (event = 1; censored = 892/55)
#   - weighted Cox models with model-based and subject-level robust SE
#   - HR per 1 SD for S0/S1/S2 across four pre-specified covariate sets
#   - weighted Harrell C-index with stratified bootstrap CI
#   - IPCW time-dependent AUC at 1/3/5 years
#   - IPCW calibration slope/intercept and Brier score
#   - weighted decision-curve analysis (net benefit)
#   - unweighted Cox sensitivity (design effect only)
#   - S0 alpha = 0.05; S1/S2 BH within each analysis x covariate-set family
#
# No outcome data are bundled or read by this file. All numbers in output
# tables and the text summary are computed from the supplied input.

suppressPackageStartupMessages(library(survival))

WEIGHT_CENSORED_DESIGN <- 892 / 55
DEFAULT_HORIZONS <- c(1, 3, 5)
DEFAULT_DAYS_PER_YEAR <- 365.25

# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

fmt_num <- function(x, digits = 3) {
  if (length(x) != 1L || is.na(x) || !is.finite(x)) return("NA")
  formatC(x, format = "f", digits = digits)
}

fmt_p <- function(p) {
  if (length(p) != 1L || is.na(p) || !is.finite(p)) return("NA")
  format.pval(p, digits = 4, eps = 1e-5)
}

fmt_ci <- function(est, lo, hi, digits = 3) {
  if (length(est) != 1L || is.na(est) || !is.finite(est)) return("NA")
  if (length(lo) != 1L || length(hi) != 1L ||
      is.na(lo) || is.na(hi) || !is.finite(lo) || !is.finite(hi)) {
    return(paste0(fmt_num(est, digits), " (95% CI NA)"))
  }
  paste0(fmt_num(est, digits), " (95% CI ",
         fmt_num(lo, digits), " to ", fmt_num(hi, digits), ")")
}

qci <- function(x, probs = c(0.025, 0.975), min_n = 10L) {
  x <- x[is.finite(x)]
  if (length(x) < min_n) return(c(NA_real_, NA_real_, length(x)))
  q <- as.numeric(stats::quantile(x, probs = probs, na.rm = TRUE, names = FALSE))
  c(q[1L], q[2L], length(x))
}

parse_cli <- function(args) {
  out <- list(
    input = NULL,
    output = NULL,
    bootstrap = 500L,
    seed = 20261117L,
    horizons = "1,3,5",
    days_per_year = DEFAULT_DAYS_PER_YEAR
  )
  i <- 1L
  while (i <= length(args)) {
    a <- args[[i]]
    if (!startsWith(a, "--")) stop("Unknown argument: ", a)
    a <- sub("^--", "", a)
    if (grepl("=", a, fixed = TRUE)) {
      key <- sub("=.*$", "", a)
      val <- sub("^[^=]*=", "", a)
    } else {
      key <- a
      if (i == length(args)) stop("Missing value for --", key)
      i <- i + 1L
      val <- args[[i]]
    }
    out[[key]] <- val
    i <- i + 1L
  }
  out$bootstrap <- as.integer(out$bootstrap)
  out$seed <- as.integer(out$seed)
  out$days_per_year <- as.numeric(out$days_per_year)
  out$horizons <- as.numeric(strsplit(as.character(out$horizons), ",")[[1]])
  if (is.null(out$input) || is.null(out$output)) {
    stop("--input and --output are required")
  }
  if (!is.finite(out$bootstrap) || out$bootstrap < 0L) {
    stop("--bootstrap must be a non-negative integer")
  }
  if (any(!is.finite(out$horizons)) || any(out$horizons <= 0)) {
    stop("--horizons must be positive")
  }
  if (!is.finite(out$days_per_year) || out$days_per_year <= 0) {
    stop("--days-per-year must be positive")
  }
  out
}

# ---------------------------------------------------------------------------
# Data preparation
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
                                "NOTREPORTED", "NOTREPORTED", "[NOTAVAILABLE]")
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

prepare_data <- function(d, weight_censored = WEIGHT_CENSORED_DESIGN) {
  n_input <- nrow(d)

  # Accept common TCGA field names as aliases when the analysis names are absent.
  aliases <- c(age = "age_at_index",
               sex = "sex_at_birth",
               stage = "ajcc_pathologic_stage",
               chemotherapy = "tx_any")
  for (nm in names(aliases)) {
    if (!nm %in% names(d) && aliases[[nm]] %in% names(d)) {
      names(d)[names(d) == aliases[[nm]]] <- nm
    }
  }

  required <- c("case_submitter_id", "os_time_days", "os_event",
                "S0", "S1", "S2", "age", "sex", "stage", "chemotherapy")
  missing_cols <- setdiff(required, names(d))
  if (length(missing_cols) > 0L) {
    stop("Missing required columns: ", paste(missing_cols, collapse = ", "))
  }
  if (!"sampling_weight" %in% names(d)) d$sampling_weight <- NA_real_

  # Missingness is counted before age imputation and before weight filling.
  raw_age <- suppressWarnings(as.numeric(d$age))
  raw_weight <- suppressWarnings(as.numeric(d$sampling_weight))
  raw_event <- suppressWarnings(as.integer(d$os_event))
  missingness <- data.frame(
    variable = c("age", "sex", "stage", "chemotherapy", "S0", "S1", "S2",
                 "os_time_days", "os_event", "sampling_weight"),
    n_missing = c(
      sum(is.na(raw_age)),
      sum(is.na(d$sex) | trimws(as.character(d$sex)) == ""),
      sum(is.na(d$stage) | trimws(as.character(d$stage)) == ""),
      sum(is.na(d$chemotherapy) | trimws(as.character(d$chemotherapy)) == ""),
      sum(is.na(suppressWarnings(as.numeric(d$S0)))),
      sum(is.na(suppressWarnings(as.numeric(d$S1)))),
      sum(is.na(suppressWarnings(as.numeric(d$S2)))),
      sum(is.na(suppressWarnings(as.numeric(d$os_time_days)))),
      sum(is.na(raw_event)),
      sum(is.na(raw_weight))
    ),
    stringsAsFactors = FALSE
  )
  missingness$pct_missing <- if (n_input > 0L) 100 * missingness$n_missing / n_input else NA_real_

  d$case_submitter_id <- trimws(as.character(d$case_submitter_id))
  bad_id <- is.na(d$case_submitter_id) | d$case_submitter_id == ""
  if (any(bad_id)) {
    d$case_submitter_id[bad_id] <- sprintf("case_%04d", which(bad_id))
  }

  d$os_time_days <- suppressWarnings(as.numeric(d$os_time_days))
  d$os_event <- suppressWarnings(as.integer(d$os_event))
  d$sampling_weight <- suppressWarnings(as.numeric(d$sampling_weight))
  for (s in c("S0", "S1", "S2")) d[[s]] <- suppressWarnings(as.numeric(d[[s]]))
  d$age <- suppressWarnings(as.numeric(d$age))

  # If a sampling weight is absent, fill the fixed Prentice design weight.
  fill_w <- is.na(d$sampling_weight)
  d$sampling_weight[fill_w] <- ifelse(d$os_event[fill_w] == 1L,
                                      1, weight_censored)

  essential_ok <- !is.na(d$os_time_days) & !is.na(d$os_event) &
    d$os_event %in% c(0L, 1L) & !is.na(d$sampling_weight) &
    is.finite(d$sampling_weight) & d$sampling_weight > 0 &
    is.finite(d$os_time_days) & d$os_time_days >= 0
  n_excluded <- sum(!essential_ok)
  d <- d[essential_ok, , drop = FALSE]
  if (nrow(d) == 0L) stop("No analysable rows after removing missing time/event/weight")

  d$weight_design <- ifelse(d$os_event == 1L, 1, weight_censored)
  d$weight_abs_diff <- abs(d$sampling_weight - d$weight_design)

  # Age: median imputation plus a missing indicator, as pre-specified.
  age_all_missing <- all(is.na(d$age))
  age_median <- if (age_all_missing) NA_real_ else stats::median(d$age, na.rm = TRUE)
  d$age_missing <- as.integer(is.na(d$age))
  if (!age_all_missing) d$age[is.na(d$age)] <- age_median
  if ("age_missing" %in% names(d) && length(unique(d$age_missing)) < 2L) {
    d$age_missing <- 0L
  }

  d$sex <- normalize_sex(d$sex)
  d$stage <- normalize_stage(d$stage)
  d$chemotherapy <- normalize_chemo(d$chemotherapy)

  list(
    data = d,
    missingness = missingness,
    n_input = n_input,
    n_excluded = n_excluded,
    age_median = age_median,
    age_all_missing = age_all_missing,
    weight_censored = weight_censored
  )
}

build_terms <- function(d, covars) {
  terms <- "score_z"

  if ("age" %in% covars && "age_c" %in% names(d)) {
    if (length(unique(d$age_c[!is.na(d$age_c)])) > 1L) terms <- c(terms, "age_c")
  }
  if ("age_missing" %in% names(d) &&
      length(unique(d$age_missing)) > 1L &&
      any(d$age_missing == 1L, na.rm = TRUE)) {
    terms <- c(terms, "age_missing")
  }

  for (v in intersect(c("sex", "stage", "chemotherapy"), covars)) {
    if (v %in% names(d)) {
      dd <- droplevels(factor(d[[v]]))
      if (nlevels(dd) >= 2L) terms <- c(terms, v)
    }
  }

  unique(terms)
}

prepare_model_frame <- function(d, score, covars) {
  keep <- !is.na(d[[score]]) & !is.na(d$os_time_days) &
    !is.na(d$os_event) & !is.na(d$sampling_weight)
  df <- d[keep, , drop = FALSE]
  if (nrow(df) < 10L) stop("Fewer than 10 analysable rows for score ", score)

  x <- as.numeric(df[[score]])
  sdx <- stats::sd(x)
  if (!is.finite(sdx) || sdx <= 0) stop("Score ", score, " has zero or non-finite SD")
  df$score_z <- (x - mean(x)) / sdx
  df$score_sd_used <- sdx
  df$score_mean_used <- mean(x)

  if ("age" %in% names(df)) {
    if (all(is.na(df$age))) {
      df$age_c <- NA_real_
    } else {
      df$age_c <- df$age - stats::median(df$age, na.rm = TRUE)
    }
  }

  for (v in c("sex", "stage", "chemotherapy")) {
    if (v %in% names(df)) df[[v]] <- droplevels(factor(df[[v]]))
  }

  terms <- build_terms(df, covars)
  df$covariates_used <- paste(setdiff(terms, "score_z"), collapse = "+")
  df$model_formula <- paste("Surv(os_time_days, os_event) ~",
                            paste(terms, collapse = " + "))
  attr(df, "terms") <- terms
  attr(df, "covars") <- covars
  df
}

# ---------------------------------------------------------------------------
# Modelling helpers
# ---------------------------------------------------------------------------

fit_cox <- function(df, weighted = TRUE, robust = FALSE) {
  f <- stats::as.formula(df$model_formula[1L])
  if (weighted) {
    if (robust) {
      survival::coxph(f, data = df, weights = sampling_weight,
                      ties = "efron", robust = TRUE,
                      cluster = case_submitter_id)
    } else {
      survival::coxph(f, data = df, weights = sampling_weight,
                      ties = "efron")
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

extract_hr <- function(fit_model, fit_robust = NULL, score_var = "score_z") {
  zcrit <- stats::qnorm(0.975)
  out <- list(
    beta = NA_real_, hr_per_sd = NA_real_,
    se_model = NA_real_, se_robust = NA_real_, se_primary = NA_real_,
    primary_se_type = "none",
    ci_low = NA_real_, ci_high = NA_real_, p_wald = NA_real_,
    ci_low_model = NA_real_, ci_high_model = NA_real_, p_wald_model = NA_real_,
    ci_low_robust = NA_real_, ci_high_robust = NA_real_, p_wald_robust = NA_real_
  )
  if (is.null(fit_model)) return(out)

  cf <- tryCatch(stats::coef(fit_model), error = function(e) NULL)
  if (is.null(cf) || !score_var %in% names(cf)) return(out)
  beta <- unname(cf[score_var])
  if (!is.finite(beta)) return(out)

  # coxph stores robust variance in $var when weights are present, while
  # summary()$coefficients[,"se(coef)"] is the model-based (naive) SE.
  se_model <- NA_real_
  sm <- tryCatch(summary(fit_model)$coefficients, error = function(e) NULL)
  if (!is.null(sm) && score_var %in% rownames(sm) && "se(coef)" %in% colnames(sm)) {
    se_model <- unname(sm[score_var, "se(coef)"])
  }

  se_robust <- NA_real_
  if (!is.null(fit_robust)) {
    sr <- tryCatch(summary(fit_robust)$coefficients, error = function(e) NULL)
    if (!is.null(sr) && score_var %in% rownames(sr) && "robust se" %in% colnames(sr)) {
      se_robust <- unname(sr[score_var, "robust se"])
    }
  }

  out$beta <- beta
  out$hr_per_sd <- exp(beta)
  out$se_model <- se_model
  out$se_robust <- se_robust

  if (is.finite(se_model) && se_model > 0) {
    out$ci_low_model <- exp(beta - zcrit * se_model)
    out$ci_high_model <- exp(beta + zcrit * se_model)
    out$p_wald_model <- 2 * stats::pnorm(-abs(beta / se_model))
  }
  if (is.finite(se_robust) && se_robust > 0) {
    out$ci_low_robust <- exp(beta - zcrit * se_robust)
    out$ci_high_robust <- exp(beta + zcrit * se_robust)
    out$p_wald_robust <- 2 * stats::pnorm(-abs(beta / se_robust))
  }

  if (is.finite(se_robust) && se_robust > 0) {
    out$se_primary <- se_robust
    out$primary_se_type <- "robust_cluster"
    out$ci_low <- out$ci_low_robust
    out$ci_high <- out$ci_high_robust
    out$p_wald <- out$p_wald_robust
  } else if (is.finite(se_model) && se_model > 0) {
    out$se_primary <- se_model
    out$primary_se_type <- "model"
    out$ci_low <- out$ci_low_model
    out$ci_high <- out$ci_high_model
    out$p_wald <- out$p_wald_model
  }

  out
}

weighted_cindex <- function(df, fit, weighted = TRUE) {
  df$risk_lp <- as.numeric(stats::predict(fit, newdata = df, type = "lp"))
  if (any(!is.finite(df$risk_lp))) return(NA_real_)
  cc <- tryCatch({
    if (weighted) {
      survival::concordance(survival::Surv(os_time_days, os_event) ~ risk_lp,
                            data = df, weights = sampling_weight,
                            reverse = TRUE)
    } else {
      survival::concordance(survival::Surv(os_time_days, os_event) ~ risk_lp,
                            data = df, reverse = TRUE)
    }
  }, error = function(e) NULL)
  if (is.null(cc)) return(NA_real_)
  as.numeric(cc$concordance)
}

stratified_bootstrap_indices <- function(event, B, seed) {
  set.seed(seed)
  ev <- which(event == 1L)
  ce <- which(event == 0L)
  if (length(ev) == 0L) stop("No events available for bootstrap")
  if (B <= 0L) return(list())
  if (length(ce) == 0L) {
    return(replicate(B, sample(ev, length(ev), replace = TRUE), simplify = FALSE))
  }
  replicate(B, c(sample(ev, length(ev), replace = TRUE),
                 sample(ce, length(ce), replace = TRUE)),
            simplify = FALSE)
}

bootstrap_cindex <- function(df, B, seed, weighted = TRUE) {
  if (B <= 0L) return(list(low = NA_real_, high = NA_real_, n = 0L,
                           values = numeric(0)))
  idx <- stratified_bootstrap_indices(df$os_event, B, seed)
  vals <- rep(NA_real_, B)
  for (b in seq_len(B)) {
    db <- df[idx[[b]], , drop = FALSE]
    for (v in c("sex", "stage", "chemotherapy")) {
      if (v %in% names(db)) db[[v]] <- droplevels(db[[v]])
    }
    fitb <- tryCatch(fit_cox(db, weighted = weighted, robust = FALSE),
                     error = function(e) NULL)
    if (is.null(fitb)) next
    vals[b] <- tryCatch(weighted_cindex(db, fitb, weighted = weighted),
                        error = function(e) NA_real_)
  }
  q <- qci(vals)
  list(low = q[1L], high = q[2L], n = as.integer(q[3L]), values = vals)
}

# ---------------------------------------------------------------------------
# IPCW helpers
# ---------------------------------------------------------------------------

ipcw_censoring <- function(df) {
  sf <- tryCatch(
    survival::survfit(survival::Surv(os_time_days, 1 - os_event) ~ 1,
                      data = df, weights = sampling_weight),
    error = function(e) NULL
  )
  if (is.null(sf) || length(sf$time) == 0L) {
    G <- function(t) rep(1, length(t))
    Gm <- function(t) rep(1, length(t))
    return(list(times = numeric(0), surv = numeric(0), G = G, Gminus = Gm))
  }
  times <- as.numeric(sf$time)
  surv <- as.numeric(sf$surv)
  idx_max <- length(surv)
  G <- function(t) {
    i <- findInterval(t, times)
    ifelse(i <= 0L, 1, surv[pmin(i, idx_max)])
  }
  Gm <- function(t) {
    i <- findInterval(t, times, left.open = TRUE)
    ifelse(i <= 0L, 1, surv[pmin(i, idx_max)])
  }
  list(times = times, surv = surv, G = G, Gminus = Gm)
}

ipcw_auc <- function(df, risk, t, Gfun) {
  case <- df$os_event == 1L & df$os_time_days <= t
  ctrl <- df$os_time_days > t
  n_case <- sum(case)
  n_ctrl <- sum(ctrl)
  if (n_case == 0L || n_ctrl == 0L) {
    return(list(auc = NA_real_, n_case = n_case, n_control = n_ctrl,
                weighted_case = NA_real_, weighted_control = NA_real_,
                note = "no cases or controls at horizon"))
  }

  gt <- Gfun$G(t)
  if (!is.finite(gt) || gt <= 0) {
    return(list(auc = NA_real_, n_case = n_case, n_control = n_ctrl,
                weighted_case = NA_real_, weighted_control = NA_real_,
                note = "censoring survival is zero at horizon"))
  }
  gc <- Gfun$Gminus(df$os_time_days[case])
  if (any(!is.finite(gc)) || any(gc <= 0)) {
    return(list(auc = NA_real_, n_case = n_case, n_control = n_ctrl,
                weighted_case = NA_real_, weighted_control = NA_real_,
                note = "censoring survival is zero for a case"))
  }

  r1 <- risk[case]
  r0 <- risk[ctrl]
  if (any(!is.finite(r1)) || any(!is.finite(r0))) {
    return(list(auc = NA_real_, n_case = n_case, n_control = n_ctrl,
                weighted_case = NA_real_, weighted_control = NA_real_,
                note = "non-finite predicted risk"))
  }

  wc <- df$sampling_weight[case] / gc
  w0 <- df$sampling_weight[ctrl] / gt
  num <- sum(outer(r1, r0, function(a, b) (a > b) + 0.5 * (a == b)) *
               outer(wc, w0, "*"))
  den <- sum(wc) * sum(w0)
  list(auc = num / den, n_case = n_case, n_control = n_ctrl,
       weighted_case = sum(wc), weighted_control = sum(w0), note = "")
}

calibration_brier <- function(df, risk, t, Gfun) {
  case <- df$os_event == 1L & df$os_time_days <= t
  ctrl <- df$os_time_days > t
  known <- case | ctrl
  n_case <- sum(case)
  n_ctrl <- sum(ctrl)
  out <- list(
    cal_intercept = NA_real_, cal_intercept_se = NA_real_,
    cal_slope = NA_real_, cal_slope_se = NA_real_,
    brier = NA_real_, n_case = n_case, n_control = n_ctrl,
    weighted_case = NA_real_, weighted_control = NA_real_,
    g_at_t = NA_real_, note = ""
  )
  if (n_case == 0L || n_ctrl == 0L) {
    out$note <- "no cases or controls at horizon"
    return(out)
  }

  gt <- Gfun$G(t)
  if (!is.finite(gt) || gt <= 0) {
    out$note <- "censoring survival is zero at horizon"
    return(out)
  }
  gc <- Gfun$Gminus(df$os_time_days[case])
  if (any(!is.finite(gc)) || any(gc <= 0)) {
    out$note <- "censoring survival is zero for a case"
    return(out)
  }

  w_ipcw <- numeric(nrow(df))
  w_ipcw[case] <- df$sampling_weight[case] / gc
  w_ipcw[ctrl] <- df$sampling_weight[ctrl] / gt
  p <- pmin(pmax(risk, 1e-6), 1 - 1e-6)
  y <- as.integer(case)

  out$weighted_case <- sum(w_ipcw[case])
  out$weighted_control <- sum(w_ipcw[ctrl])
  out$g_at_t <- gt

  # IPCW Brier score (Graf et al.): censored-before-t subjects contribute 0.
  contrib <- numeric(nrow(df))
  contrib[case] <- df$sampling_weight[case] * (1 - p[case])^2 / gc
  contrib[ctrl] <- df$sampling_weight[ctrl] * p[ctrl]^2 / gt
  denom <- sum(df$sampling_weight)
  if (is.finite(denom) && denom > 0) out$brier <- sum(contrib) / denom

  # Calibration: weighted logistic regression of IPCW event status on
  # logit(predicted risk). Slope 1/intercept 0 indicates calibration.
  if (sum(known) >= 10L && length(unique(y[known])) == 2L) {
    cal_df <- data.frame(y = y[known], lp = stats::qlogis(p[known]),
                         w = w_ipcw[known])
    cal_fit <- tryCatch(
      withCallingHandlers(
        stats::glm(y ~ lp, data = cal_df, weights = w,
                   family = stats::quasibinomial()),
        warning = function(w) invokeRestart("muffleWarning")
      ),
      error = function(e) NULL
    )
    if (!is.null(cal_fit)) {
      cf <- tryCatch(stats::coef(cal_fit), error = function(e) NULL)
      vc <- tryCatch(stats::vcov(cal_fit), error = function(e) NULL)
      if (!is.null(cf) && length(cf) == 2L && all(is.finite(cf))) {
        out$cal_intercept <- unname(cf[1L])
        out$cal_slope <- unname(cf[2L])
        if (!is.null(vc) && all(is.finite(vc))) {
          out$cal_intercept_se <- sqrt(vc[1L, 1L])
          out$cal_slope_se <- sqrt(vc[2L, 2L])
        }
      }
    } else {
      out$note <- "calibration glm failed"
    }
  } else {
    out$note <- "calibration glm not estimable (one outcome class or too few subjects)"
  }

  out
}

baseline_surv_at <- function(fit, times) {
  sf <- tryCatch(survival::survfit(fit), error = function(e) NULL)
  if (is.null(sf)) return(rep(NA_real_, length(times)))
  s <- tryCatch(
    summary(sf, times = times, extend = TRUE)$surv,
    error = function(e) NULL
  )
  if (is.null(s)) return(rep(NA_real_, length(times)))
  as.numeric(s)
}

bootstrap_performance <- function(dfm, horizons_days, B, seed) {
  empty <- data.frame(
    b = integer(0), c_index = numeric(0), horizon_days = numeric(0),
    auc = numeric(0), cal_slope = numeric(0), cal_intercept = numeric(0),
    brier = numeric(0)
  )
  if (B <= 0L) return(empty)
  idx <- stratified_bootstrap_indices(dfm$os_event, B, seed)
  rows <- vector("list", B)
  for (b in seq_len(B)) {
    db <- dfm[idx[[b]], , drop = FALSE]
    for (v in c("sex", "stage", "chemotherapy")) {
      if (v %in% names(db)) db[[v]] <- droplevels(db[[v]])
    }
    fitb <- tryCatch(fit_cox(db, weighted = TRUE, robust = FALSE),
                     error = function(e) NULL)
    if (is.null(fitb)) next
    lpb <- tryCatch(as.numeric(stats::predict(fitb, newdata = db, type = "lp")),
                    error = function(e) NULL)
    if (is.null(lpb)) next
    S0b <- baseline_surv_at(fitb, horizons_days)
    Gb <- ipcw_censoring(db)
    cb <- tryCatch(weighted_cindex(db, fitb, weighted = TRUE),
                   error = function(e) NA_real_)

    tmp <- vector("list", length(horizons_days))
    for (j in seq_along(horizons_days)) {
      riskb <- 1 - S0b[j]^exp(lpb)
      ab <- ipcw_auc(db, riskb, horizons_days[j], Gb)
      calb <- calibration_brier(db, riskb, horizons_days[j], Gb)
      tmp[[j]] <- data.frame(
        b = b, c_index = cb, horizon_days = horizons_days[j],
        auc = ab$auc, cal_slope = calb$cal_slope,
        cal_intercept = calb$cal_intercept, brier = calb$brier
      )
    }
    rows[[b]] <- do.call(rbind, tmp)
  }
  rows <- Filter(Negate(is.null), rows)
  if (length(rows) == 0L) return(empty)
  do.call(rbind, rows)
}

performance_table <- function(dfm, score, horizons_days, B, seed) {
  fit <- fit_cox(dfm, weighted = TRUE, robust = FALSE)
  lpb <- as.numeric(stats::predict(fit, newdata = dfm, type = "lp"))
  S0 <- baseline_surv_at(fit, horizons_days)
  Gfun <- ipcw_censoring(dfm)
  cidx <- tryCatch(weighted_cindex(dfm, fit, weighted = TRUE),
                   error = function(e) NA_real_)
  boot <- bootstrap_performance(dfm, horizons_days, B, seed)
  cq <- if (nrow(boot) > 0L) {
    c_by_b <- tapply(boot$c_index, boot$b, function(z) z[1L])
    qci(as.numeric(c_by_b))
  } else {
    c(NA_real_, NA_real_, 0)
  }

  rows <- vector("list", length(horizons_days))
  for (j in seq_along(horizons_days)) {
    t <- horizons_days[j]
    risk <- 1 - S0[j]^exp(lpb)
    a <- ipcw_auc(dfm, risk, t, Gfun)
    cal <- calibration_brier(dfm, risk, t, Gfun)

    bsel <- boot$horizon_days == t
    aq <- qci(boot$auc[bsel])
    sq <- qci(boot$cal_slope[bsel])
    iq <- qci(boot$cal_intercept[bsel])
    bq <- qci(boot$brier[bsel])

    notes <- unique(c(a$note, cal$note))
    notes <- notes[nzchar(notes)]
    rows[[j]] <- data.frame(
      score = score,
      horizon_years = t / DEFAULT_DAYS_PER_YEAR,
      horizon_days = t,
      n_case = a$n_case,
      n_control = a$n_control,
      weighted_case = a$weighted_case,
      weighted_control = a$weighted_control,
      g_at_t = cal$g_at_t,
      auc = a$auc,
      auc_boot_low = aq[1L],
      auc_boot_high = aq[2L],
      auc_boot_n = as.integer(aq[3L]),
      cal_intercept = cal$cal_intercept,
      cal_intercept_se = cal$cal_intercept_se,
      cal_intercept_boot_low = iq[1L],
      cal_intercept_boot_high = iq[2L],
      cal_intercept_boot_n = as.integer(iq[3L]),
      cal_slope = cal$cal_slope,
      cal_slope_se = cal$cal_slope_se,
      cal_slope_boot_low = sq[1L],
      cal_slope_boot_high = sq[2L],
      cal_slope_boot_n = as.integer(sq[3L]),
      brier = cal$brier,
      brier_boot_low = bq[1L],
      brier_boot_high = bq[2L],
      brier_boot_n = as.integer(bq[3L]),
      c_index = cidx,
      c_index_boot_low = cq[1L],
      c_index_boot_high = cq[2L],
      c_index_boot_n = as.integer(cq[3L]),
      note = paste(notes, collapse = "; "),
      stringsAsFactors = FALSE
    )
  }
  do.call(rbind, rows)
}

dca_table <- function(dfm, score, horizons_days, Gfun,
                      thresholds = seq(0.10, 0.50, by = 0.01)) {
  fit <- fit_cox(dfm, weighted = TRUE, robust = FALSE)
  lpb <- as.numeric(stats::predict(fit, newdata = dfm, type = "lp"))
  S0 <- baseline_surv_at(fit, horizons_days)
  denom <- sum(dfm$sampling_weight)
  rows <- list()

  for (j in seq_along(horizons_days)) {
    t <- horizons_days[j]
    risk <- 1 - S0[j]^exp(lpb)
    case <- dfm$os_event == 1L & dfm$os_time_days <= t
    ctrl <- dfm$os_time_days > t
    if (sum(case) == 0L || sum(ctrl) == 0L || !is.finite(denom) || denom <= 0) {
      rows[[length(rows) + 1L]] <- data.frame(
        score = score, horizon_years = t / DEFAULT_DAYS_PER_YEAR,
        horizon_days = t, threshold = thresholds,
        net_benefit = NA_real_, treat_all = NA_real_, treat_none = 0,
        weighted_prevalence = NA_real_, n_treated = NA_integer_,
        n_cases_treated = NA_integer_, n_controls_treated = NA_integer_,
        note = "no cases or controls at horizon"
      )
      next
    }
    gt <- Gfun$G(t)
    gc <- Gfun$Gminus(dfm$os_time_days[case])
    if (!is.finite(gt) || gt <= 0 || any(!is.finite(gc)) || any(gc <= 0)) {
      rows[[length(rows) + 1L]] <- data.frame(
        score = score, horizon_years = t / DEFAULT_DAYS_PER_YEAR,
        horizon_days = t, threshold = thresholds,
        net_benefit = NA_real_, treat_all = NA_real_, treat_none = 0,
        weighted_prevalence = NA_real_, n_treated = NA_integer_,
        n_cases_treated = NA_integer_, n_controls_treated = NA_integer_,
        note = "censoring survival is zero"
      )
      next
    }

    tp_all <- sum(dfm$sampling_weight[case] / gc) / denom
    fp_all <- sum(dfm$sampling_weight[ctrl] / gt) / denom

    for (pt in thresholds) {
      treat <- risk >= pt
      tp <- sum(dfm$sampling_weight[treat & case] /
                  Gfun$Gminus(dfm$os_time_days[treat & case])) / denom
      fp <- sum(dfm$sampling_weight[treat & ctrl] / gt) / denom
      nb <- tp - fp * pt / (1 - pt)
      ta <- tp_all - fp_all * pt / (1 - pt)
      rows[[length(rows) + 1L]] <- data.frame(
        score = score, horizon_years = t / DEFAULT_DAYS_PER_YEAR,
        horizon_days = t, threshold = pt,
        net_benefit = nb, treat_all = ta, treat_none = 0,
        weighted_prevalence = tp_all,
        n_treated = sum(treat),
        n_cases_treated = sum(treat & case),
        n_controls_treated = sum(treat & ctrl),
        note = "",
        stringsAsFactors = FALSE
      )
    }
  }
  do.call(rbind, rows)
}

# ---------------------------------------------------------------------------
# Output tables and text summary
# ---------------------------------------------------------------------------

write_table <- function(x, name, output) {
  utils::write.csv(x, file.path(output, paste0(name, ".csv")),
                   row.names = FALSE, na = "")
  utils::write.table(x, file.path(output, paste0(name, ".tsv")),
                     sep = "\t", row.names = FALSE, quote = FALSE, na = "")
}

build_summary_lines <- function(input, output, cohort, weights_check,
                                missingness, model_defs, model_results,
                                performance, dca, args, elapsed) {
  lines <- c(
    "R2.5 case-cohort statistical analysis",
    paste0("Run timestamp: ", format(Sys.time(), "%Y-%m-%d %H:%M:%S")),
    paste0("Input: ", normalizePath(input, mustWork = FALSE)),
    paste0("Output directory: ", normalizePath(output, mustWork = FALSE)),
    paste0("Elapsed: ", fmt_num(elapsed, 1), " seconds"),
    "",
    "DESIGN AND WEIGHTS",
    paste0("  Input rows: ", cohort$n_input,
           "; analysed: ", cohort$n_analysed,
           "; excluded for missing time/event/weight: ", cohort$n_excluded),
    paste0("  Events: ", cohort$events,
           "; censored: ", cohort$censored,
           "; event fraction: ", fmt_num(cohort$event_fraction, 4)),
    paste0("  Prentice weights used: event=", fmt_num(weights_check$weight_event_median, 6),
           "; censored=", fmt_num(weights_check$weight_censored_median, 6),
           " (design censored weight ", fmt_num(weights_check$design_weight_censored, 6), ")"),
    paste0("  Max |sampling_weight - design weight|: ",
           format(weights_check$max_abs_deviation, scientific = TRUE, digits = 4),
           "; rows outside 1e-4: ", weights_check$n_weight_mismatch),
    paste0("  Median follow-up (days): ", fmt_num(cohort$median_followup, 1),
           " (range ", fmt_num(cohort$min_followup, 1), "-",
           fmt_num(cohort$max_followup, 1), ")"),
    "",
    "PRIMARY HR PER 1 SD (Prentice-weighted Cox)",
    "  Primary inference uses the robust subject-level sandwich SE when estimable; otherwise the model-based SE. Both are reported in model_results.csv."
  )

  hr <- model_results[model_results$analysis == "prentice_weighted", , drop = FALSE]
  hr <- hr[order(match(hr$score, c("S0", "S1", "S2")),
                 match(hr$covariate_set, model_defs$covariate_set)), , drop = FALSE]
  for (i in seq_len(nrow(hr))) {
    r <- hr[i, ]
    lines <- c(lines, paste0(
      "  ", r$score, " | ", r$covariate_set,
      " | HR/SD ", fmt_ci(r$hr_per_sd, r$ci_low, r$ci_high),
      " | p=", fmt_p(r$p_wald),
      " | BH q=", fmt_p(r$p_BH),
      if (isTRUE(r$primary_model)) " | PRIMARY" else ""
    ))
  }

  lines <- c(lines, "", "C-INDEX (weighted Harrell C; bootstrap 95% CI)")
  ci <- model_results[model_results$analysis == "prentice_weighted", , drop = FALSE]
  ci <- ci[order(match(ci$score, c("S0", "S1", "S2")),
                 match(ci$covariate_set, model_defs$covariate_set)), , drop = FALSE]
  for (i in seq_len(nrow(ci))) {
    r <- ci[i, ]
    lines <- c(lines, paste0(
      "  ", r$score, " | ", r$covariate_set,
      " | C=", fmt_ci(r$c_index, r$c_index_boot_low, r$c_index_boot_high),
      " | bootstrap n=", r$c_index_boot_n
    ))
  }

  lines <- c(lines, "", "TIME-DEPENDENT AUC / CALIBRATION / BRIER (IPCW, weighted; exploratory)",
             "  Full covariate set (age+sex+stage+chemotherapy) for each score.")
  if (!is.null(performance) && nrow(performance) > 0L) {
    per <- performance[order(match(performance$score, c("S0", "S1", "S2")),
                             performance$horizon_days), , drop = FALSE]
    for (i in seq_len(nrow(per))) {
      r <- per[i, ]
      lines <- c(lines, paste0(
        "  ", r$score, " | ", fmt_num(r$horizon_years, 1), "y",
        " | AUC=", fmt_ci(r$auc, r$auc_boot_low, r$auc_boot_high),
        " | cal slope=", fmt_ci(r$cal_slope, r$cal_slope_boot_low, r$cal_slope_boot_high),
        " | cal intercept=", fmt_ci(r$cal_intercept, r$cal_intercept_boot_low, r$cal_intercept_boot_high),
        " | Brier=", fmt_ci(r$brier, r$brier_boot_low, r$brier_boot_high)
      ))
    }
  } else {
    lines <- c(lines, "  Not estimable / not produced.")
  }

  lines <- c(lines, "", "DCA (weighted net benefit; exploratory)",
             "  Full covariate set; selected thresholds.")
  if (!is.null(dca) && nrow(dca) > 0L) {
    dsel <- dca[dca$threshold %in% c(0.10, 0.20, 0.30, 0.40, 0.50), , drop = FALSE]
    dsel <- dsel[order(match(dsel$score, c("S0", "S1", "S2")),
                       dsel$horizon_days, dsel$threshold), , drop = FALSE]
    for (i in seq_len(nrow(dsel))) {
      r <- dsel[i, ]
      lines <- c(lines, paste0(
        "  ", r$score, " | ", fmt_num(r$horizon_years, 1), "y",
        " | pt=", fmt_num(r$threshold, 2),
        " | NB=", fmt_num(r$net_benefit, 4),
        " | treat-all=", fmt_num(r$treat_all, 4),
        " | treat-none=0"
      ))
    }
  } else {
    lines <- c(lines, "  Not estimable / not produced.")
  }

  lines <- c(lines, "", "UNWEIGHTED COX SENSITIVITY (design effect only)",
             "  Full covariate set. Design effect = (weighted robust SE / unweighted robust SE)^2.")
  unw <- model_results[model_results$analysis == "unweighted_sensitivity" &
                         model_results$covariate_set == "age+sex+stage+chemotherapy", ,
                       drop = FALSE]
  unw <- unw[order(match(unw$score, c("S0", "S1", "S2"))), , drop = FALSE]
  for (i in seq_len(nrow(unw))) {
    r <- unw[i, ]
    lines <- c(lines, paste0(
      "  ", r$score,
      " | HR/SD ", fmt_ci(r$hr_per_sd, r$ci_low, r$ci_high),
      " | p=", fmt_p(r$p_wald),
      " | design effect=", fmt_num(r$design_effect_var_ratio, 3)
    ))
  }

  lines <- c(
    lines,
    "",
    "MULTIPLICITY",
    "  S0: two-sided alpha = 0.05, no BH adjustment.",
    "  S1/S2: BH adjustment within each analysis x covariate-set family; q values in p_BH.",
    "",
    "NOTES",
    "  - S0/S1/S2 are standardized to mean 0 and SD 1 within the analysed sample; HRs are per 1 sample SD.",
    "  - Weighted Cox uses survival::coxph(..., weights=sampling_weight); model-based and robust (cluster by case_submitter_id) SEs are reported.",
    "  - The robust SE is a subject-level sandwich approximation for case-cohort sampling; it is not a full Barlow/Self finite-subcohort variance estimator.",
    "  - C-index is weighted Harrell C via survival::concordance; bootstrap resamples are stratified by event status.",
    "  - Time-dependent AUC and Brier score use inverse probability of censoring weights (IPCW) with a weighted Kaplan-Meier censoring distribution.",
    "  - Calibration slope/intercept use weighted logistic regression of IPCW event status on logit(predicted risk); this is exploratory.",
    "  - DCA uses weighted IPCW net benefit; exploratory.",
    "  - The unweighted Cox model is a sensitivity analysis only and is not valid for absolute risk or calibration.",
    "  - No outcome data are bundled with this script; all values above are computed from the supplied input."
  )

  lines <- c(lines, "", "MODEL DEFINITIONS")
  for (i in seq_len(nrow(model_defs))) {
    lines <- c(lines, paste0("  ", model_defs$covariate_set[i], ": ",
                             model_defs$covariates[i],
                             if (isTRUE(model_defs$primary[i])) " [PRIMARY]" else ""))
  }

  lines <- c(lines, "", "MISSINGNESS (input rows)")
  for (i in seq_len(nrow(missingness))) {
    lines <- c(lines, paste0("  ", missingness$variable[i], ": ",
                             missingness$n_missing[i], " (",
                             fmt_num(missingness$pct_missing[i], 2), "%)"))
  }

  lines <- c(lines, "", "R SESSION", capture.output(utils::sessionInfo()))
  lines
}

# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

run_analysis <- function(input, output, bootstrap = 500L, seed = 20261117L,
                         horizons = DEFAULT_HORIZONS,
                         days_per_year = DEFAULT_DAYS_PER_YEAR,
                         weight_censored = WEIGHT_CENSORED_DESIGN) {
  start_time <- Sys.time()
  dir.create(output, recursive = TRUE, showWarnings = FALSE)

  raw <- utils::read.csv(input, check.names = FALSE, stringsAsFactors = FALSE,
                         na.strings = c("", "NA", "N/A", "NaN", "null", "NULL"))
  prep <- prepare_data(raw, weight_censored = weight_censored)
  d <- prep$data

  covariate_sets <- list(
    list(name = "unadjusted", covars = character(0)),
    list(name = "age+sex", covars = c("age", "sex")),
    list(name = "age+sex+stage", covars = c("age", "sex", "stage")),
    list(name = "age+sex+stage+chemotherapy",
         covars = c("age", "sex", "stage", "chemotherapy"))
  )
  primary_set <- "age+sex+stage+chemotherapy"
  model_defs <- data.frame(
    covariate_set = vapply(covariate_sets, `[[`, character(1), "name"),
    covariates = vapply(covariate_sets, function(x) {
      if (length(x$covars) == 0L) "none" else paste(x$covars, collapse = "+")
    }, character(1)),
    primary = vapply(covariate_sets, function(x) x$name == primary_set, logical(1)),
    stringsAsFactors = FALSE
  )

  horizons_days <- as.numeric(horizons) * days_per_year
  horizon_years <- as.numeric(horizons)

  model_rows <- list()
  performance_rows <- list()
  dca_rows <- list()
  model_counter <- 0L
  perf_counter <- 0L

  for (analysis in c("prentice_weighted", "unweighted_sensitivity")) {
    weighted <- analysis == "prentice_weighted"
    for (score in c("S0", "S1", "S2")) {
      for (cs in covariate_sets) {
        model_counter <- model_counter + 1L
        dfm <- tryCatch(prepare_model_frame(d, score, cs$covars),
                        error = function(e) e)
        if (inherits(dfm, "error")) {
          model_rows[[model_counter]] <- data.frame(
            analysis = analysis, score = score, covariate_set = cs$name,
            primary_model = weighted && cs$name == primary_set,
            n = NA_integer_, events = NA_integer_, score_sd = NA_real_,
            covariates_used = NA_character_, formula = NA_character_,
            beta = NA_real_, hr_per_sd = NA_real_,
            se_model = NA_real_, se_robust = NA_real_,
            se_primary = NA_real_, primary_se_type = "none",
            ci_low = NA_real_, ci_high = NA_real_, p_wald = NA_real_,
            ci_low_model = NA_real_, ci_high_model = NA_real_,
            p_wald_model = NA_real_,
            ci_low_robust = NA_real_, ci_high_robust = NA_real_,
            p_wald_robust = NA_real_,
            c_index = NA_real_, c_index_boot_low = NA_real_,
            c_index_boot_high = NA_real_, c_index_boot_n = 0L,
            design_effect_var_ratio = NA_real_,
            se_ratio_weighted_vs_unweighted = NA_real_,
            p_BH = NA_real_, alpha_family = NA_character_,
            significant_BH = NA, note = paste("model frame error:", conditionMessage(dfm)),
            stringsAsFactors = FALSE
          )
          next
        }

        fit_model <- tryCatch(fit_cox(dfm, weighted = weighted, robust = FALSE),
                              error = function(e) e)
        fit_robust <- tryCatch(fit_cox(dfm, weighted = weighted, robust = TRUE),
                               error = function(e) e)
        if (inherits(fit_model, "error")) fit_model <- NULL
        if (inherits(fit_robust, "error")) fit_robust <- NULL

        hr <- extract_hr(fit_model, fit_robust)
        cidx <- tryCatch(weighted_cindex(dfm, fit_model, weighted = weighted),
                         error = function(e) NA_real_)
        boot <- if (weighted && bootstrap > 0L && !is.null(fit_model)) {
          tryCatch(bootstrap_cindex(dfm, bootstrap, seed + model_counter * 1000L,
                                    weighted = TRUE),
                   error = function(e) list(low = NA_real_, high = NA_real_,
                                            n = 0L))
        } else {
          list(low = NA_real_, high = NA_real_, n = 0L)
        }

        note <- ""
        if (is.null(fit_model)) note <- paste(note, "model fit failed;", sep = "")
        if (is.null(fit_robust) && weighted) {
          note <- paste(note, "robust fit failed; primary SE used model-based;", sep = "")
        }
        if (!weighted) note <- paste(note, "unweighted sensitivity; bootstrap C-index not run;", sep = "")

        model_rows[[model_counter]] <- data.frame(
          analysis = analysis, score = score, covariate_set = cs$name,
          primary_model = weighted && cs$name == primary_set,
          n = nrow(dfm), events = sum(dfm$os_event == 1L),
          score_sd = dfm$score_sd_used[1L],
          covariates_used = dfm$covariates_used[1L],
          formula = dfm$model_formula[1L],
          beta = hr$beta, hr_per_sd = hr$hr_per_sd,
          se_model = hr$se_model, se_robust = hr$se_robust,
          se_primary = hr$se_primary, primary_se_type = hr$primary_se_type,
          ci_low = hr$ci_low, ci_high = hr$ci_high, p_wald = hr$p_wald,
          ci_low_model = hr$ci_low_model, ci_high_model = hr$ci_high_model,
          p_wald_model = hr$p_wald_model,
          ci_low_robust = hr$ci_low_robust, ci_high_robust = hr$ci_high_robust,
          p_wald_robust = hr$p_wald_robust,
          c_index = cidx,
          c_index_boot_low = boot$low,
          c_index_boot_high = boot$high,
          c_index_boot_n = boot$n,
          design_effect_var_ratio = NA_real_,
          se_ratio_weighted_vs_unweighted = NA_real_,
          p_BH = NA_real_, alpha_family = NA_character_,
          significant_BH = NA, note = trimws(note),
          stringsAsFactors = FALSE
        )

        if (weighted && cs$name == primary_set && !is.null(fit_model)) {
          perf_counter <- perf_counter + 1L
          performance_rows[[perf_counter]] <- tryCatch(
            performance_table(dfm, score, horizons_days, bootstrap,
                              seed + 500000L + perf_counter * 100L),
            error = function(e) NULL
          )
          dca_rows[[perf_counter]] <- tryCatch(
            dca_table(dfm, score, horizons_days, ipcw_censoring(dfm)),
            error = function(e) NULL
          )
        }
      }
    }
  }

  model_results <- do.call(rbind, model_rows)
  rownames(model_results) <- NULL

  # BH: S0 is unadjusted at alpha 0.05; S1/S2 are BH-adjusted within each
  # analysis x covariate-set family. Unweighted sensitivity uses its own family.
  model_results$p_BH <- NA_real_
  model_results$alpha_family <- NA_character_
  for (analysis in unique(model_results$analysis)) {
    for (cs in unique(model_results$covariate_set)) {
      idx <- which(model_results$analysis == analysis &
                     model_results$covariate_set == cs)
      if (length(idx) == 0L) next
      for (i in idx) {
        if (model_results$score[i] == "S0") {
          model_results$p_BH[i] <- model_results$p_wald[i]
          model_results$alpha_family[i] <- "S0: alpha=0.05 (no BH)"
        } else {
          model_results$alpha_family[i] <- paste0(
            "S1/S2: BH within ", analysis, " x ", cs
          )
        }
      }
      s12 <- idx[model_results$score[idx] %in% c("S1", "S2")]
      if (length(s12) > 0L) {
        model_results$p_BH[s12] <- stats::p.adjust(model_results$p_wald[s12],
                                                   method = "BH")
      }
    }
  }
  model_results$significant_BH <- !is.na(model_results$p_BH) &
    model_results$p_BH < 0.05

  # Design effect: compare weighted robust SE with unweighted robust SE.
  for (i in seq_len(nrow(model_results))) {
    if (model_results$analysis[i] == "unweighted_sensitivity") {
      j <- which(model_results$analysis == "prentice_weighted" &
                   model_results$score == model_results$score[i] &
                   model_results$covariate_set == model_results$covariate_set[i])
      if (length(j) == 1L &&
          is.finite(model_results$se_primary[i]) &&
          model_results$se_primary[i] > 0 &&
          is.finite(model_results$se_primary[j]) &&
          model_results$se_primary[j] > 0) {
        ratio <- model_results$se_primary[j] / model_results$se_primary[i]
        model_results$se_ratio_weighted_vs_unweighted[i] <- ratio
        model_results$design_effect_var_ratio[i] <- ratio^2
      }
    }
  }

  performance_rows <- Filter(Negate(is.null), performance_rows)
  performance <- if (length(performance_rows) > 0L) {
    do.call(rbind, performance_rows)
  } else {
    data.frame()
  }
  if (nrow(performance) > 0L) {
    performance$horizon_years <- performance$horizon_days / days_per_year
    performance <- performance[order(match(performance$score, c("S0", "S1", "S2")),
                                     performance$horizon_days), , drop = FALSE]
  }
  dca_rows <- Filter(Negate(is.null), dca_rows)
  dca <- if (length(dca_rows) > 0L) {
    do.call(rbind, dca_rows)
  } else {
    data.frame()
  }
  if (nrow(dca) > 0L) {
    dca$horizon_years <- dca$horizon_days / days_per_year
    dca <- dca[order(match(dca$score, c("S0", "S1", "S2")),
                     dca$horizon_days, dca$threshold), , drop = FALSE]
  }

  cohort <- data.frame(
    n_input = prep$n_input,
    n_analysed = nrow(d),
    n_excluded = prep$n_excluded,
    events = sum(d$os_event == 1L),
    censored = sum(d$os_event == 0L),
    event_fraction = mean(d$os_event == 1L),
    median_followup = stats::median(d$os_time_days),
    min_followup = min(d$os_time_days),
    max_followup = max(d$os_time_days),
    median_age = if (all(is.na(d$age))) NA_real_ else stats::median(d$age, na.rm = TRUE),
    age_median_imputed = prep$age_median,
    n_missing_S0 = sum(is.na(d$S0)),
    n_missing_S1 = sum(is.na(d$S1)),
    n_missing_S2 = sum(is.na(d$S2)),
    stringsAsFactors = FALSE
  )

  weights_check <- data.frame(
    n_event = sum(d$os_event == 1L),
    n_censored = sum(d$os_event == 0L),
    weight_event_median = if (any(d$os_event == 1L)) stats::median(d$sampling_weight[d$os_event == 1L]) else NA_real_,
    weight_event_min = if (any(d$os_event == 1L)) min(d$sampling_weight[d$os_event == 1L]) else NA_real_,
    weight_event_max = if (any(d$os_event == 1L)) max(d$sampling_weight[d$os_event == 1L]) else NA_real_,
    weight_censored_median = if (any(d$os_event == 0L)) stats::median(d$sampling_weight[d$os_event == 0L]) else NA_real_,
    weight_censored_min = if (any(d$os_event == 0L)) min(d$sampling_weight[d$os_event == 0L]) else NA_real_,
    weight_censored_max = if (any(d$os_event == 0L)) max(d$sampling_weight[d$os_event == 0L]) else NA_real_,
    design_weight_censored = weight_censored,
    max_abs_deviation = max(d$weight_abs_diff, na.rm = TRUE),
    n_weight_mismatch = sum(d$weight_abs_diff > 1e-4, na.rm = TRUE),
    stringsAsFactors = FALSE
  )

  write_table(cohort, "cohort_summary", output)
  write_table(weights_check, "weights_check", output)
  write_table(prep$missingness, "missingness", output)
  write_table(model_defs, "model_definitions", output)
  write_table(model_results, "model_results", output)
  if (nrow(performance) > 0L) {
    write_table(performance, "performance_primary", output)
    write_table(performance[, c("score", "horizon_years", "horizon_days",
                                "n_case", "n_control", "auc",
                                "auc_boot_low", "auc_boot_high", "auc_boot_n",
                                "note")], "auc_results", output)
    write_table(performance[, c("score", "horizon_years", "horizon_days",
                                "cal_intercept", "cal_intercept_se",
                                "cal_intercept_boot_low", "cal_intercept_boot_high",
                                "cal_slope", "cal_slope_se",
                                "cal_slope_boot_low", "cal_slope_boot_high",
                                "brier", "brier_boot_low", "brier_boot_high",
                                "note")], "calibration_results", output)
  }
  if (nrow(dca) > 0L) write_table(dca, "dca_results", output)

  elapsed <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
  summary_lines <- build_summary_lines(
    input = input, output = output, cohort = cohort,
    weights_check = weights_check, missingness = prep$missingness,
    model_defs = model_defs, model_results = model_results,
    performance = performance, dca = dca, args = list(
      bootstrap = bootstrap, seed = seed, horizons = horizons,
      days_per_year = days_per_year
    ), elapsed = elapsed
  )
  writeLines(summary_lines, file.path(output, "summary.txt"))

  invisible(list(
    cohort = cohort, weights_check = weights_check,
    missingness = prep$missingness, model_definitions = model_defs,
    model_results = model_results, performance = performance,
    dca = dca, output_dir = normalizePath(output, mustWork = FALSE),
    elapsed_seconds = elapsed
  ))
}

main <- function() {
  args <- parse_cli(commandArgs(trailingOnly = TRUE))
  run_analysis(
    input = args$input,
    output = args$output,
    bootstrap = args$bootstrap,
    seed = args$seed,
    horizons = args$horizons,
    days_per_year = args$days_per_year
  )
}

if (sys.nframe() == 0L) main()
