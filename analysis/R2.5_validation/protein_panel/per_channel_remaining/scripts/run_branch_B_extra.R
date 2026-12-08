#!/usr/bin/env Rscript
# R2.5 SAP Amendment A7 -- branch B completion per-channel Cox screen (threshold 0.7 only)
#
# Assigned channels (registry category B, omitted from the original A_B invocation):
#   Category B (T-cell/APC): CD45, CD39
#
# This script is an exact copy of run_branch_A_B.R with only the channel/category
# list and output filename changed, so the locked A7 model is unchanged.
#
# One separate Prentice-weighted Cox model per channel; NO composite/panel score,
# NO extra threshold, NO BH (the combine step applies BH).
#
# Model (A7 SAP section 5.3):
#   Surv(os_time_days, os_event) ~ score_z + age_c + sex + stage + chemotherapy
#   weights = sampling_weight (1 events, 892/55 censored); Efron ties;
#   robust subject-level sandwich variance clustered by case_submitter_id.
# Unweighted Cox: same score_z and covariates, model-based variance (sensitivity).
# Weighted Harrell C-index (Prentice weights), adjusted model with bootstrap CI.

suppressPackageStartupMessages(library(survival))
options(stringsAsFactors = FALSE)

BASE  <- "/path/to/histoviriomics/analysis/R2.5_validation"
PP    <- file.path(BASE, "protein_panel")
OUT   <- file.path(PP, "per_channel_remaining")
STATS <- file.path(BASE, "stats")

W_CENSORED <- 892 / 55          # exact fraction, as in A7 SAP
BOOT_B     <- as.integer(Sys.getenv("BOOT_B", "1000"))
SEED       <- 20261120L

CATEGORIES <- c("B_T_cell_APC")
CHANNELS   <- c("CD45", "CD39")

# ---------------------------------------------------------------------------
# Helpers: covariate coding identical to A1 / A4 / A6 implementation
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
  out[is_iv] <- "IV"; out[is_iii] <- "III"; out[is_ii] <- "II"; out[is_i] <- "I"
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
  cen <- df$os_event == 0L; ev <- df$os_event == 1L
  if (!any(cen) || !any(ev)) return(0L)
  sum(outer(df$os_time_days[cen], df$os_time_days[ev], "<"))
}

bootstrap_cindex <- function(df, B = BOOT_B, seed = SEED) {
  if (B <= 0L) return(list(low = NA_real_, high = NA_real_, n = 0L))
  set.seed(seed)
  ev <- which(df$os_event == 1L); ce <- which(df$os_event == 0L)
  vals <- rep(NA_real_, B)
  for (b in seq_len(B)) {
    idx <- c(sample(ev, length(ev), replace = TRUE),
             sample(ce, length(ce), replace = TRUE))
    db <- df[idx, , drop = FALSE]
    for (v in c("sex", "stage", "chemotherapy")) {
      if (v %in% names(db)) db[[v]] <- droplevels(db[[v]])
    }
    terms <- build_terms(db, adjusted = TRUE)
    f <- stats::as.formula(paste("Surv(os_time_days, os_event) ~",
                                 paste(terms, collapse = " + ")))
    fitb <- tryCatch(suppressWarnings(
      survival::coxph(f, data = db, weights = sampling_weight, ties = "efron")),
      error = function(e) NULL)
    if (is.null(fitb)) next
    vals[b] <- tryCatch(weighted_cindex(db, fitb, weighted = TRUE),
                        error = function(e) NA_real_)
  }
  q <- stats::quantile(vals, probs = c(0.025, 0.975), na.rm = TRUE, names = FALSE)
  list(low = q[1L], high = q[2L], n = sum(is.finite(vals)))
}

# ---------------------------------------------------------------------------
# Inputs and checks
# ---------------------------------------------------------------------------
message("Reading A7 registry, remaining-channel medians, cohort ...")
registry <- read.delim(file.path(OUT, "remaining_registry.tsv"),
                       check.names = FALSE)
stopifnot(all(c("channel", "category", "compartment",
                "expected_direction", "in_biological_BH") %in% names(registry)))
reg <- registry[registry$channel %in% CHANNELS, , drop = FALSE]
reg <- reg[order(match(reg$category, CATEGORIES),
                 match(reg$channel, CHANNELS)), , drop = FALSE]
stopifnot(nrow(reg) == length(CHANNELS))
stopifnot(setequal(reg$channel, CHANNELS))
stopifnot(all(reg$category %in% CATEGORIES))
stopifnot(all(reg$compartment == "immunity"))

chmed <- read.csv(file.path(OUT, "remaining_channel_medians.csv"),
                  check.names = FALSE)
inp   <- read.csv(file.path(STATS, "input_200.csv"), stringsAsFactors = FALSE)

stopifnot(nrow(inp) == 200L, !anyDuplicated(inp$case_submitter_id))
stopifnot(all(is.finite(inp$os_time_days)), all(inp$os_event %in% c(0L, 1L)))
stopifnot(all(is.finite(inp$sampling_weight)), all(inp$sampling_weight > 0))
# Design weights must be the locked Prentice weights.
stopifnot(max(abs(inp$sampling_weight -
                  ifelse(inp$os_event == 1L, 1, W_CENSORED))) < 1e-12)

stopifnot(all(reg$channel %in% chmed$channel))
stopifnot(setequal(unique(chmed$case), inp$case_submitter_id))
stopifnot(all(chmed$threshold %in% 0.7))
stopifnot(sum(duplicated(paste(chmed$case, chmed$channel))) == 0L)

# ---------------------------------------------------------------------------
# Per-channel analysis (threshold 0.7 only)
# ---------------------------------------------------------------------------
rows <- list()

for (i in seq_len(nrow(reg))) {
  ch     <- reg$channel[i]
  catg   <- reg$category[i]
  cmpt   <- reg$compartment[i]
  expdir <- reg$expected_direction[i]
  exploratory <- identical(expdir, "exploratory")

  d0 <- chmed[chmed$category == catg & chmed$channel == ch, , drop = FALSE]
  stopifnot(nrow(d0) == 200L, !anyDuplicated(d0$case))
  stopifnot(all(d0$compartment == cmpt) || !"compartment" %in% names(d0))

  eval_ok <- d0$estimable %in% c(TRUE, "TRUE") &
             d0$n_patches >= 30 & is.finite(d0$median)
  n_excl_patch <- sum(d0$n_patches < 30)
  n_excl_miss  <- sum(d0$n_patches >= 30 & !is.finite(d0$median))
  excl_ev <- function(sel) {
    cc <- d0$case[sel]
    if (length(cc) == 0L) return(0L)
    sum(inp$os_event[match(cc, inp$case_submitter_id)] == 1L)
  }
  ev_excl_patch <- excl_ev(d0$n_patches < 30)
  ev_excl_miss  <- excl_ev(d0$n_patches >= 30 & !is.finite(d0$median))

  d <- merge(data.frame(case = d0$case[eval_ok], x = d0$median[eval_ok],
                        n_patches = d0$n_patches[eval_ok],
                        stringsAsFactors = FALSE),
             inp, by.x = "case", by.y = "case_submitter_id",
             all.x = FALSE, sort = FALSE)
  stopifnot(nrow(d) == sum(eval_ok), !anyDuplicated(d$case))
  d$case_submitter_id <- d$case

  n_eval <- nrow(d); n_ev <- sum(d$os_event == 1L); n_cen <- n_eval - n_ev
  mu <- mean(d$x); sdd <- stats::sd(d$x)
  z_ok <- is.finite(mu) && is.finite(sdd) && sdd > 0 && n_eval >= 3L

  base <- data.frame(
    branch = "A_B", category = catg, compartment = cmpt,
    channel = ch, threshold = 0.7, threshold_role = "primary",
    expected_direction = expdir,
    n_total_cases = nrow(d0), n = n_eval, events = n_ev, censored = n_cen,
    n_excluded = nrow(d0) - n_eval,
    n_excluded_patches = n_excl_patch, n_excluded_missing_median = n_excl_miss,
    events_excluded_patches = ev_excl_patch,
    events_excluded_missing_median = ev_excl_miss,
    mean_raw = mu, sd_raw = sdd,
    stringsAsFactors = FALSE
  )

  if (!z_ok) {
    rows[[length(rows) + 1L]] <- cbind(
      base,
      data.frame(estimable = FALSE, z_mean = NA_real_, z_sd = NA_real_,
                 beta = NA_real_, se_model = NA_real_, se_robust = NA_real_,
                 se_used = NA_real_, variance = "none",
                 hr = NA_real_, ci_low = NA_real_, ci_high = NA_real_,
                 p = NA_real_, max_abs_coef = NA_real_, converged = FALSE,
                 covariates_used = NA_character_,
                 beta_unweighted = NA_real_, se_unweighted = NA_real_,
                 hr_unweighted = NA_real_, ci_low_unweighted = NA_real_,
                 ci_high_unweighted = NA_real_, p_unweighted = NA_real_,
                 converged_unweighted = FALSE,
                 cindex_weighted = NA_real_, cindex_boot_low = NA_real_,
                 cindex_boot_high = NA_real_, cindex_boot_n = 0L,
                 cindex_weighted_score_only = NA_real_,
                 informative_censored_pairs = NA_integer_,
                 observed_direction = NA_character_,
                 direction_consistent = NA, direction_inconsistent = NA,
                 nominal_significant = NA, unweighted_direction_status = NA_character_,
                 direction_status = "not estimable",
                 not_estimable_reason = if (!is.finite(sdd) || sdd <= 0)
                   "zero or non-finite SD of channel median" else
                   "fewer than 3 evaluable cases",
                 ph_global_p = NA_real_, ph_score_p = NA_real_,
                 note = "Not estimable; reported, not replaced or dropped.",
                 stringsAsFactors = FALSE))
    next
  }

  d$score_z <- (d$x - mu) / sdd
  d <- add_covariates(d)
  terms <- build_terms(d, adjusted = TRUE)
  f <- stats::as.formula(paste("Surv(os_time_days, os_event) ~",
                               paste(terms, collapse = " + ")))
  covariates_used <- paste(setdiff(terms, "score_z"), collapse = "+")

  fit_rob <- tryCatch(survival::coxph(f, data = d, weights = sampling_weight,
                                      ties = "efron", robust = TRUE,
                                      cluster = case_submitter_id),
                      error = function(e) NULL)
  fit_mod <- tryCatch(survival::coxph(f, data = d, weights = sampling_weight,
                                      ties = "efron"),
                      error = function(e) NULL)
  fit_unw <- tryCatch(survival::coxph(f, data = d, ties = "efron"),
                      error = function(e) NULL)

  if (is.null(fit_mod) || is.null(fit_unw) ||
      !"score_z" %in% names(stats::coef(fit_mod))) {
    rows[[length(rows) + 1L]] <- cbind(
      base,
      data.frame(estimable = FALSE, z_mean = 0, z_sd = 1,
                 beta = NA_real_, se_model = NA_real_, se_robust = NA_real_,
                 se_used = NA_real_, variance = "none",
                 hr = NA_real_, ci_low = NA_real_, ci_high = NA_real_,
                 p = NA_real_, max_abs_coef = NA_real_, converged = FALSE,
                 covariates_used = covariates_used,
                 beta_unweighted = NA_real_, se_unweighted = NA_real_,
                 hr_unweighted = NA_real_, ci_low_unweighted = NA_real_,
                 ci_high_unweighted = NA_real_, p_unweighted = NA_real_,
                 converged_unweighted = FALSE,
                 cindex_weighted = NA_real_, cindex_boot_low = NA_real_,
                 cindex_boot_high = NA_real_, cindex_boot_n = 0L,
                 cindex_weighted_score_only = NA_real_,
                 informative_censored_pairs = NA_integer_,
                 observed_direction = NA_character_,
                 direction_consistent = NA, direction_inconsistent = NA,
                 nominal_significant = NA, unweighted_direction_status = NA_character_,
                 direction_status = "not estimable",
                 not_estimable_reason = "Cox model failed to fit",
                 ph_global_p = NA_real_, ph_score_p = NA_real_,
                 note = "Not estimable; reported, not replaced or dropped.",
                 stringsAsFactors = FALSE))
    next
  }

  beta <- unname(stats::coef(fit_mod)["score_z"])
  sm_mod <- summary(fit_mod)$coefficients
  se_model <- unname(sm_mod["score_z", "se(coef)"])

  se_robust <- NA_real_
  if (!is.null(fit_rob)) {
    sr <- tryCatch(summary(fit_rob)$coefficients, error = function(e) NULL)
    if (!is.null(sr) && "score_z" %in% rownames(sr) &&
        "robust se" %in% colnames(sr)) {
      se_robust <- unname(sr["score_z", "robust se"])
    }
  }
  use_robust <- is.finite(se_robust) && se_robust > 0
  se_used <- if (use_robust) se_robust else se_model
  zc <- stats::qnorm(0.975)
  hr <- exp(beta); lo <- exp(beta - zc * se_used); hi <- exp(beta + zc * se_used)
  pval <- 2 * stats::pnorm(-abs(beta / se_used))
  iter_ok <- if (!is.null(fit_mod$iter)) isTRUE(fit_mod$iter[1] < 20) else TRUE
  max_abs_coef <- max(abs(stats::coef(fit_mod)), na.rm = TRUE)

  # Unweighted sensitivity (model-based variance).
  beta_u <- unname(stats::coef(fit_unw)["score_z"])
  se_u <- unname(summary(fit_unw)$coefficients["score_z", "se(coef)"])
  hr_u <- exp(beta_u)
  lo_u <- exp(beta_u - zc * se_u); hi_u <- exp(beta_u + zc * se_u)
  p_u <- 2 * stats::pnorm(-abs(beta_u / se_u))
  iter_ok_u <- if (!is.null(fit_unw$iter)) isTRUE(fit_unw$iter[1] < 20) else TRUE

  # Schoenfeld proportional-hazards tests (descriptive).
  zph <- tryCatch(suppressWarnings(survival::cox.zph(fit_mod, terms = TRUE)),
                  error = function(e) NULL)
  ph_global_p <- NA_real_; ph_score_p <- NA_real_
  if (!is.null(zph) && !is.null(zph$table)) {
    tb <- zph$table
    if ("GLOBAL" %in% rownames(tb)) ph_global_p <- unname(tb["GLOBAL", "p"])
    if ("score_z" %in% rownames(tb)) ph_score_p <- unname(tb["score_z", "p"])
  }

  # Weighted C-index (adjusted model, primary) + bootstrap CI; score-only descriptive.
  c_adj <- tryCatch(weighted_cindex(d, fit_mod, weighted = TRUE),
                    error = function(e) NA_real_)
  bc <- tryCatch(bootstrap_cindex(d, B = BOOT_B, seed = SEED),
                 error = function(e) list(low = NA_real_, high = NA_real_, n = 0L))
  fit_score <- tryCatch(survival::coxph(
    survival::Surv(os_time_days, os_event) ~ score_z, data = d,
    weights = sampling_weight, ties = "efron"), error = function(e) NULL)
  c_score <- if (is.null(fit_score)) NA_real_ else
    tryCatch(weighted_cindex(d, fit_score, weighted = TRUE),
             error = function(e) NA_real_)
  icp <- n_informative_censored_pairs(d)

  # Direction / interpretation (BH is NOT computed in this branch).
  observed_direction <- if (hr < 1) "HR<1" else if (hr > 1) "HR>1" else "HR=1"
  ci_excludes <- (lo > 1 || hi < 1)
  unweighted_ci_excludes <- (lo_u > 1 || hi_u < 1)
  if (exploratory) {
    direction_consistent <- NA
    direction_inconsistent <- NA
    dir_status <- if (ci_excludes)
      "exploratory, nominally significant (hypothesis-generating)" else
      "exploratory, no evidence of association"
    unw_status <- if (unweighted_ci_excludes)
      "exploratory, nominally significant (unweighted)" else
      "exploratory, no evidence of association (unweighted)"
  } else {
    expected_less <- expdir == "HR<1"
    consistent <- if (expected_less) hr < 1 else hr > 1
    opposite_ci <- if (expected_less) (lo > 1) else (hi < 1)
    direction_consistent <- consistent
    direction_inconsistent <- opposite_ci
    dir_status <- if (opposite_ci) {
      "direction-inconsistent"
    } else if (!ci_excludes) {
      "no evidence of association"
    } else {
      "direction-consistent, nominally significant"
    }
    opposite_ci_u <- if (expected_less) (lo_u > 1) else (hi_u < 1)
    unw_status <- if (opposite_ci_u) {
      "unweighted sensitivity direction-inconsistent"
    } else if (!unweighted_ci_excludes) {
      "no evidence of association (unweighted)"
    } else {
      "direction-consistent, nominally significant (unweighted)"
    }
  }

  rows[[length(rows) + 1L]] <- cbind(
    base,
    data.frame(estimable = TRUE, z_mean = mean(d$score_z), z_sd = stats::sd(d$score_z),
               beta = beta, se_model = se_model, se_robust = se_robust,
               se_used = se_used,
               variance = if (use_robust) "robust_cluster" else "model",
               hr = hr, ci_low = lo, ci_high = hi, p = pval,
               max_abs_coef = max_abs_coef, converged = iter_ok,
               converged_unweighted = iter_ok_u,
               covariates_used = covariates_used,
               beta_unweighted = beta_u, se_unweighted = se_u,
               hr_unweighted = hr_u, ci_low_unweighted = lo_u,
               ci_high_unweighted = hi_u, p_unweighted = p_u,
               cindex_weighted = c_adj, cindex_boot_low = bc$low,
               cindex_boot_high = bc$high, cindex_boot_n = bc$n,
               cindex_weighted_score_only = c_score,
               informative_censored_pairs = icp,
               observed_direction = observed_direction,
               direction_consistent = direction_consistent,
               direction_inconsistent = direction_inconsistent,
               nominal_significant = ci_excludes,
               unweighted_direction_status = unw_status,
               direction_status = dir_status,
               not_estimable_reason = NA_character_,
               ph_global_p = ph_global_p, ph_score_p = ph_score_p,
               note = paste("A7 branch A_B per-channel Prentice-weighted adjusted Cox;",
                             "robust cluster (case) SE; HR per 1 SD of the unweighted",
                             "evaluable-set z-score; unweighted Cox and weighted",
                             "C-index descriptive; no BH in branch (deferred).",
                             "Sex term retained: cohort has one male event,",
                             "so the sex coefficient is",
                             "large but finite."),
               stringsAsFactors = FALSE))

  message(sprintf("%-20s %-7s n=%d ev=%d HR=%.3f (%.3f-%.3f) p=%.4g C=%.3f %s",
                  catg, ch, n_eval, n_ev, hr, lo, hi, pval,
                  c_adj, dir_status))
}

res <- do.call(rbind, rows)
res$analysis_id <- sprintf("%s_%s_0.7", res$category, res$channel)
front <- c("analysis_id", "branch", "category", "compartment", "channel",
           "threshold", "threshold_role", "expected_direction", "observed_direction",
           "n_total_cases", "n", "events", "censored", "n_excluded",
           "n_excluded_patches", "n_excluded_missing_median",
           "events_excluded_patches", "events_excluded_missing_median",
           "mean_raw", "sd_raw", "z_mean", "z_sd",
           "beta", "se_model", "se_robust", "se_used", "variance",
           "hr", "ci_low", "ci_high", "p",
           "beta_unweighted", "se_unweighted",
           "hr_unweighted", "ci_low_unweighted", "ci_high_unweighted", "p_unweighted",
           "unweighted_direction_status",
           "cindex_weighted", "cindex_boot_low", "cindex_boot_high",
           "cindex_boot_n", "cindex_weighted_score_only",
           "informative_censored_pairs",
           "ph_global_p", "ph_score_p",
           "direction_consistent", "direction_inconsistent", "nominal_significant",
           "direction_status", "estimable", "not_estimable_reason",
           "max_abs_coef", "converged", "converged_unweighted", "covariates_used",
           "note")
miss_front <- setdiff(front, names(res))
if (length(miss_front) > 0L) {
  message("Missing front columns: ", paste(miss_front, collapse = ", "))
  message("Actual columns: ", paste(names(res), collapse = ", "))
  stop("front column mismatch")
}
res <- res[, c(front, setdiff(names(res), front))]
res <- res[order(match(res$category, CATEGORIES),
                 match(res$channel, CHANNELS)), , drop = FALSE]
rownames(res) <- NULL

outfile <- file.path(OUT, "branch_B_extra.csv")
write.csv(res, outfile, row.names = FALSE, na = "NA")
message("Wrote ", outfile, " (", nrow(res), " rows)")

not_est <- res[!res$estimable | is.na(res$hr), c("category", "channel",
                                                 "threshold", "not_estimable_reason")]
if (nrow(not_est) > 0) {
  message("NOT ESTIMABLE channels:")
  print(not_est)
} else {
  message("All ", nrow(res), " channel models estimable.")
}
