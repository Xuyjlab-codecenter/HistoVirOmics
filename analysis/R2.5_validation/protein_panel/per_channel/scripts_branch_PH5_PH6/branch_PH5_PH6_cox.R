#!/usr/bin/env Rscript
# R2.5 SAP Amendment A6 - per-channel screen, branch PH5 + PH6
#
# Channels: PH5_epithelial (PanCK, EpCAM, ECad, Keratin8/18)
#           PH6_proliferation (Ki67, PCNA)
# Thresholds: 0.7 (primary) and 0.5 (sensitivity)
#
# One separate Prentice-weighted Cox model per channel x threshold:
#   Surv(os_time_days, os_event) ~ score_z + age + sex + stage + chemotherapy
#   weights 1 for events, exact 892/55 for censored subcohort cases
#   robust subject-level sandwich variance, cluster = case_submitter_id
#   HR per 1 SD of the channel median (unweighted mean/SD across evaluable patients)
#
# Secondary: unweighted Cox sensitivity (model-based SE) and weighted Harrell
# C-index for the adjusted model (with stratified bootstrap 95% CI).
#
# No BH, no composite/panel score, no extra thresholds, no outcome-based selection.

suppressPackageStartupMessages(library(survival))

PP        <- "/path/to/histoviriomics/analysis/R2.5_validation/protein_panel"
STATS     <- "/path/to/histoviriomics/analysis/R2.5_validation/stats"
PERCH     <- file.path(PP, "per_channel")
REGISTRY  <- file.path(PERCH, "channel_screen_registry.tsv")
CHMED     <- file.path(PP, "channel_medians.csv")
COHORT    <- file.path(STATS, "input_200.csv")
OUT_CSV   <- file.path(PERCH, "branch_PH5_PH6.csv")

W_CENSORED <- 892 / 55
SEED       <- 20261120L
BOOT_B     <- as.integer(Sys.getenv("BRANCH_BOOT_B", "1000"))
PANELS     <- c("PH5_epithelial", "PH6_proliferation")
THRESHOLDS <- c(0.7, 0.5)
MIN_PATCHES <- 30L

# ---------------------------------------------------------------------------
# Covariate coding identical to A1 / A4 / the primary S0/S1/S2 analysis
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

build_terms <- function(df) {
  terms <- "score_z"
  if (length(unique(df$age_c[is.finite(df$age_c)])) > 1L) terms <- c(terms, "age_c")
  if (length(unique(df$age_missing)) > 1L && any(df$age_missing == 1L)) {
    terms <- c(terms, "age_missing")
  }
  for (v in c("sex", "stage", "chemotherapy")) {
    if (v %in% names(df) && nlevels(df[[v]]) >= 2L) terms <- c(terms, v)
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
  cen <- df$os_event == 0L
  ev  <- df$os_event == 1L
  if (!any(cen) || !any(ev)) return(0L)
  sum(outer(df$os_time_days[cen], df$os_time_days[ev], "<"))
}

bootstrap_cindex <- function(df, weighted = TRUE, B = BOOT_B, seed = SEED) {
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
    terms <- "score_z"
    if (length(unique(db$age_c[is.finite(db$age_c)])) > 1L) terms <- c(terms, "age_c")
    for (v in c("sex", "stage", "chemotherapy")) {
      if (v %in% names(db) && nlevels(db[[v]]) >= 2L) terms <- c(terms, v)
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

direction_fields <- function(expected, hr, lo, hi) {
  consistent <- if (expected == "less") hr < 1 else hr > 1
  ci_excludes <- is.finite(lo) && is.finite(hi) && (lo > 1 || hi < 1)
  opposite_ci <- is.finite(lo) && is.finite(hi) &&
    ((expected == "less" && lo > 1) || (expected == "greater" && hi < 1))
  status <- if (opposite_ci) {
    "direction-inconsistent"
  } else if (!ci_excludes) {
    "no evidence of association"
  } else {
    "direction-consistent, nominally significant"
  }
  list(consistent = consistent, inconsistent = opposite_ci, status = status,
       observed = if (hr > 1) "HR>1" else "HR<1")
}

# ---------------------------------------------------------------------------
# Input verification
# ---------------------------------------------------------------------------
message("Reading registry, channel medians, and cohort ...")
reg <- read.delim(REGISTRY, stringsAsFactors = FALSE, check.names = FALSE)
stopifnot(all(c("channel_id", "panel", "compartment", "expected_direction",
                "enabled", "notes") %in% names(reg)))
reg <- reg[reg$enabled %in% c(TRUE, "true", "TRUE", "True"), , drop = FALSE]
reg <- reg[reg$panel %in% PANELS, , drop = FALSE]
stopifnot(nrow(reg) == 6L)
stopifnot(setequal(reg$channel_id, c("PanCK", "EpCAM", "ECad", "Keratin8/18",
                                     "Ki67", "PCNA")))
stopifnot(all(reg$compartment == "tumor"))
stopifnot(all(reg$expected_direction == "HR>1"))
channel_reg <- split(reg$channel_id, reg$panel)
stopifnot(length(channel_reg[["PH5_epithelial"]]) == 4L)
stopifnot(length(channel_reg[["PH6_proliferation"]]) == 2L)

cm <- read.csv(CHMED, stringsAsFactors = FALSE, check.names = FALSE)
stopifnot(nrow(cm) == 8800L)
stopifnot(all(c("case", "slide", "component", "panel", "compartment",
                "threshold", "channel", "n_patches", "median") %in% names(cm)))
stopifnot(!anyDuplicated(cm[, c("case", "panel", "threshold", "channel")]))
stopifnot(setequal(unique(cm$threshold), c(0.5, 0.7)))
stopifnot(length(unique(cm$case)) == 200L)

cm <- cm[cm$panel %in% PANELS, , drop = FALSE]
stopifnot(nrow(cm) == 2400L)
stopifnot(setequal(unique(cm$channel), c("PanCK", "EpCAM", "ECad", "Keratin8/18",
                                         "Ki67", "PCNA")))
stopifnot(all(cm$compartment == "tumor"))
stopifnot(!anyDuplicated(cm[, c("case", "panel", "threshold", "channel")]))
stopifnot(all(is.na(cm$median) | is.finite(cm$median)))
stopifnot(!any(cm$n_patches > 0 & cm$n_patches < MIN_PATCHES))

patch_n <- aggregate(n_patches ~ case + panel + threshold, data = cm,
                     FUN = function(x) length(unique(x)))
stopifnot(all(patch_n$n_patches == 1L))

coh <- read.csv(COHORT, stringsAsFactors = FALSE)
stopifnot(nrow(coh) == 200L)
stopifnot(!anyDuplicated(coh$case_submitter_id))
stopifnot(setequal(unique(cm$case), coh$case_submitter_id))
stopifnot(all(c("os_time_days", "os_event", "age", "sex", "stage",
                "chemotherapy", "sampling_weight", "slide_submitter_id") %in%
                names(coh)))
stopifnot(sum(coh$os_event == 1L) == 145L)
stopifnot(sum(coh$os_event == 0L) == 55L)

# Slide consistency.
slide_map <- unique(cm[, c("case", "slide")])
stopifnot(!anyDuplicated(slide_map$case))
m <- match(coh$case_submitter_id, slide_map$case)
stopifnot(all(slide_map$slide[m] == coh$slide_submitter_id))

# Design weights must be 1 for events and 892/55 for censored (input rounded
# decimal is replaced by the exact fraction, SAP A6 section 5.3).
stopifnot(all(abs(coh$sampling_weight[coh$os_event == 1L] - 1) < 1e-12))
stopifnot(all(abs(coh$sampling_weight[coh$os_event == 0L] - W_CENSORED) < 5e-6))

# ---------------------------------------------------------------------------
# Model fitting
# ---------------------------------------------------------------------------
rows <- list()

new_row <- function(ch, p, t, n, events, censored, n_excl_patch, n_excl_miss,
                    ev_excl_patch, ev_excl_miss, excl_events, mu, sdv) {
  data.frame(
    analysis_id = sprintf("%s_%s_%.1f", p, ch, t),
    branch = "PH5_PH6",
    panel = p, compartment = "tumor", channel = ch, threshold = t,
    threshold_role = if (abs(t - 0.7) < 1e-9) "primary" else "sensitivity",
    expected_direction = "HR>1",
    observed_direction = NA_character_, direction_observed = NA_character_,
    n_total_cases = 200L,
    n = n, events = events, censored = censored,
    n_excluded = n_excl_patch + n_excl_miss,
    n_excluded_patches = n_excl_patch, n_excluded_lt30 = n_excl_patch,
    n_excluded_missing_median = n_excl_miss,
    events_excluded_patches = ev_excl_patch,
    events_excluded_missing_median = ev_excl_miss,
    excluded_events = excl_events,
    mean_raw = mu, sd_raw = sdv, z_mean = NA_real_, z_sd = NA_real_,
    beta = NA_real_, se_model = NA_real_, se_robust = NA_real_,
    se_used = NA_real_, variance = NA_character_,
    variance_method = "robust subject-level sandwich (cluster = case_submitter_id); coxph approximation, not full Barlow/Self",
    hr = NA_real_, ci_low = NA_real_, ci_high = NA_real_, p = NA_real_,
    beta_unweighted = NA_real_, se_unweighted = NA_real_,
    hr_unweighted = NA_real_, ci_low_unweighted = NA_real_,
    ci_high_unweighted = NA_real_, p_unweighted = NA_real_,
    unweighted_beta = NA_real_, unweighted_se = NA_real_,
    unweighted_hr = NA_real_, unweighted_ci_low = NA_real_,
    unweighted_ci_high = NA_real_, unweighted_p = NA_real_,
    unweighted_direction_status = NA_character_,
    cindex_weighted = NA_real_, cindex_weighted_adjusted = NA_real_,
    cindex_adjusted_weighted = NA_real_,
    cindex_boot_low = NA_real_, cindex_boot_high = NA_real_,
    cindex_boot_n = 0L, informative_censored_pairs = NA_integer_,
    direction_consistent = NA, direction_inconsistent = NA,
    nominal_significant = NA, direction_status = "not estimable",
    estimable = FALSE, not_estimable_reason = NA_character_,
    max_abs_coef = NA_real_, converged = NA, converged_unweighted = NA,
    covariates_used = NA_character_, ph_global_p = NA_real_,
    ph_score_p = NA_real_,
    note = "Primary A6 per-channel Prentice-weighted adjusted Cox; robust cluster (case) SE; HR per 1 SD of the unweighted evaluable-set z-score; unweighted Cox and weighted C-index descriptive; BH deferred to the combine step. Sex term retained: one male event in cohort, sex coefficient large but finite.",
    stringsAsFactors = FALSE)
}

for (t in THRESHOLDS) {
  for (p in PANELS) {
    channels <- channel_reg[[p]]
    for (ch in channels) {
      ss <- cm[cm$panel == p & cm$channel == ch &
                 abs(cm$threshold - t) < 1e-9, , drop = FALSE]
      stopifnot(nrow(ss) == 200L)
      stopifnot(!anyNA(ss$n_patches))

      n_excl_patch <- sum(ss$n_patches < MIN_PATCHES)
      n_excl_miss <- sum(ss$n_patches >= MIN_PATCHES & !is.finite(ss$median))
      ev <- ss$n_patches >= MIN_PATCHES & is.finite(ss$median)
      ss_eval <- ss[ev, , drop = FALSE]
      idx <- match(coh$case_submitter_id, ss_eval$case)
      keep <- !is.na(idx)
      d <- coh[keep, , drop = FALSE]
      d$score_raw <- ss_eval$median[idx[keep]]
      stopifnot(nrow(d) == nrow(ss_eval))
      stopifnot(all(is.finite(d$score_raw)))

      excluded <- coh[!coh$case_submitter_id %in% ss_eval$case, , drop = FALSE]
      excl_events <- sum(excluded$os_event == 1L, na.rm = TRUE)
      patch_bad <- ss$case[ss$n_patches < MIN_PATCHES]
      miss_bad <- ss$case[ss$n_patches >= MIN_PATCHES & !is.finite(ss$median)]
      ev_excl_patch <- sum(coh$os_event[match(patch_bad, coh$case_submitter_id)] == 1L,
                           na.rm = TRUE)
      ev_excl_miss <- sum(coh$os_event[match(miss_bad, coh$case_submitter_id)] == 1L,
                          na.rm = TRUE)

      d <- add_covariates(d)
      mu <- mean(d$score_raw)
      sdv <- stats::sd(d$score_raw)
      row <- new_row(ch, p, t, nrow(d), sum(d$os_event == 1L),
                     sum(d$os_event == 0L), n_excl_patch, n_excl_miss,
                     ev_excl_patch, ev_excl_miss, excl_events, mu, sdv)

      if (!is.finite(mu) || !is.finite(sdv) || sdv <= 0) {
        row$not_estimable_reason <- "zero or non-finite channel SD"
        rows[[length(rows) + 1L]] <- row
        next
      }
      d$score_z <- (d$score_raw - mu) / sdv
      d$sampling_weight <- ifelse(d$os_event == 1L, 1, W_CENSORED)
      row$z_mean <- mean(d$score_z)
      row$z_sd <- stats::sd(d$score_z)

      terms <- build_terms(d)
      f <- stats::as.formula(paste("Surv(os_time_days, os_event) ~",
                                   paste(terms, collapse = " + ")))
      fit_robust <- tryCatch(
        survival::coxph(f, data = d, weights = sampling_weight, ties = "efron",
                        robust = TRUE, cluster = case_submitter_id),
        error = function(e) NULL)
      fit_model <- tryCatch(
        survival::coxph(f, data = d, weights = sampling_weight, ties = "efron"),
        error = function(e) NULL)

      if (is.null(fit_robust) || is.null(fit_model)) {
        row$not_estimable_reason <- "weighted Cox model failed"
        row$converged <- FALSE
        rows[[length(rows) + 1L]] <- row
        next
      }

      sm <- summary(fit_robust)$coefficients
      if (!"score_z" %in% rownames(sm)) {
        stop("score_z absent from model: ", ch, " ", t)
      }
      beta <- unname(sm["score_z", "coef"])
      se_model_r <- if ("se(coef)" %in% colnames(sm)) unname(sm["score_z", "se(coef)"]) else NA_real_
      se_robust <- if ("robust se" %in% colnames(sm)) unname(sm["score_z", "robust se"]) else NA_real_
      use_robust <- is.finite(se_robust) && se_robust > 0
      se_used <- if (use_robust) se_robust else se_model_r
      if (!is.finite(beta) || !is.finite(se_used) || se_used <= 0) {
        stop("bad primary estimate: ", ch, " ", t)
      }
      zc <- stats::qnorm(0.975)
      hr <- exp(beta); lo <- exp(beta - zc * se_used); hi <- exp(beta + zc * se_used)
      pval <- 2 * stats::pnorm(-abs(beta / se_used))
      iter_ok <- if (!is.null(fit_robust$iter)) isTRUE(fit_robust$iter[1] < 20) else TRUE

      row$beta <- beta
      row$se_model <- se_model_r
      row$se_robust <- se_robust
      row$se_used <- se_used
      row$variance <- if (use_robust) "robust_cluster" else "model_fallback"
      row$hr <- hr; row$ci_low <- lo; row$ci_high <- hi; row$p <- pval
      row$max_abs_coef <- max(abs(stats::coef(fit_robust)), na.rm = TRUE)
      row$converged <- iter_ok

      dirf <- direction_fields("greater", hr, lo, hi)
      row$observed_direction <- dirf$observed
      row$direction_observed <- dirf$observed
      row$direction_consistent <- dirf$consistent
      row$direction_inconsistent <- dirf$inconsistent
      row$nominal_significant <- is.finite(pval) && pval <= 0.05
      row$direction_status <- dirf$status
      row$estimable <- TRUE
      row$not_estimable_reason <- NA_character_

      # Unweighted Cox sensitivity (same score_z and covariates).
      fit_un <- tryCatch(
        survival::coxph(f, data = d, ties = "efron"),
        error = function(e) NULL)
      if (is.null(fit_un)) stop("unweighted model failed: ", ch, " ", t)
      smu <- summary(fit_un)$coefficients
      beta_u <- unname(smu["score_z", "coef"])
      se_u <- unname(smu["score_z", "se(coef)"])
      hr_u <- exp(beta_u); lo_u <- exp(beta_u - zc * se_u); hi_u <- exp(beta_u + zc * se_u)
      p_u <- 2 * stats::pnorm(-abs(beta_u / se_u))
      diru <- direction_fields("greater", hr_u, lo_u, hi_u)
      row$beta_unweighted <- beta_u; row$se_unweighted <- se_u
      row$hr_unweighted <- hr_u; row$ci_low_unweighted <- lo_u
      row$ci_high_unweighted <- hi_u; row$p_unweighted <- p_u
      row$unweighted_beta <- beta_u; row$unweighted_se <- se_u
      row$unweighted_hr <- hr_u; row$unweighted_ci_low <- lo_u
      row$unweighted_ci_high <- hi_u; row$unweighted_p <- p_u
      row$unweighted_direction_status <- diru$status
      row$converged_unweighted <- if (!is.null(fit_un$iter)) isTRUE(fit_un$iter[1] < 20) else TRUE
      row$covariates_used <- paste(setdiff(terms, "score_z"), collapse = "+")

      # Schoenfeld PH diagnostics on the adjusted weighted model.
      zph <- tryCatch(survival::cox.zph(fit_model), error = function(e) NULL)
      if (!is.null(zph)) {
        tb <- zph$table
        if ("GLOBAL" %in% rownames(tb)) row$ph_global_p <- unname(tb["GLOBAL", "p"])
        if ("score_z" %in% rownames(tb)) row$ph_score_p <- unname(tb["score_z", "p"])
      }

      # Weighted C-index for the adjusted model + stratified bootstrap CI.
      c_adj <- tryCatch(weighted_cindex(d, fit_model, weighted = TRUE),
                        error = function(e) NA_real_)
      bc <- tryCatch(bootstrap_cindex(d, weighted = TRUE, B = BOOT_B, seed = SEED),
                     error = function(e) list(low = NA_real_, high = NA_real_, n = 0L))
      row$cindex_weighted <- c_adj
      row$cindex_weighted_adjusted <- c_adj
      row$cindex_adjusted_weighted <- c_adj
      row$cindex_boot_low <- bc$low
      row$cindex_boot_high <- bc$high
      row$cindex_boot_n <- bc$n
      row$informative_censored_pairs <- n_informative_censored_pairs(d)

      rows[[length(rows) + 1L]] <- row

      message(sprintf("%s %s t=%.1f n=%d ev=%d HR=%.3f (%.3f-%.3f) p=%.5f C=%.4f",
                      p, ch, t, nrow(d), sum(d$os_event == 1L), hr, lo, hi,
                      pval, c_adj))
    }
  }
}

res <- do.call(rbind, rows)
stopifnot(nrow(res) == 12L)
stopifnot(!anyDuplicated(res[, c("channel", "threshold")]))
stopifnot(all(res$n >= 30L))

ref_cols <- c(
  "analysis_id", "branch", "panel", "compartment", "channel", "threshold",
  "threshold_role", "expected_direction", "observed_direction", "n_total_cases",
  "n", "events", "censored", "n_excluded", "n_excluded_patches",
  "n_excluded_missing_median", "events_excluded_patches",
  "events_excluded_missing_median", "mean_raw", "sd_raw", "z_mean", "z_sd",
  "beta", "se_model", "se_robust", "se_used", "variance", "hr", "ci_low",
  "ci_high", "p", "beta_unweighted", "se_unweighted", "hr_unweighted",
  "ci_low_unweighted", "ci_high_unweighted", "p_unweighted", "cindex_weighted",
  "cindex_boot_low", "cindex_boot_high", "cindex_boot_n",
  "informative_censored_pairs", "ph_global_p", "ph_score_p",
  "direction_consistent", "direction_inconsistent", "nominal_significant",
  "direction_status", "estimable", "not_estimable_reason", "max_abs_coef",
  "converged", "converged_unweighted", "covariates_used", "note"
)
stopifnot(all(ref_cols %in% names(res)))
res <- res[, c(ref_cols, setdiff(names(res), ref_cols)), drop = FALSE]

write.csv(res, OUT_CSV, row.names = FALSE, na = "NA")
message("Wrote ", OUT_CSV, " (", nrow(res), " rows)")

# Console summary of not-estimable channels.
ne <- res[is.na(res$hr) | res$direction_status == "not estimable", , drop = FALSE]
if (nrow(ne) == 0L) {
  message("Not estimable: none")
} else {
  message("Not estimable: ", paste(ne$channel, ne$threshold, sep = "@", collapse = ", "))
}
