#!/usr/bin/env Rscript
# R2.5 SAP Amendment A6 -- branch PH3 + PH4 per-channel Cox screen
#
# Channels:
#   PH3_checkpoint (immunity):   PD1, PDL1, LAG3, TIGIT, VISTA
#   PH4_stromal    (mesenchyme): Vimentin, aSMA, CollagenIV
# Thresholds: 0.7 (primary), 0.5 (sensitivity)
#
# One separate model per channel x threshold:
#   Surv(os_time_days, os_event) ~ score_z + age + sex + stage + chemotherapy
#   Prentice weights: 1 for events, exact 892/55 for censored subcohort cases
#   robust subject-level sandwich variance, cluster = case_submitter_id
#   HR per 1 SD of the channel median (unweighted mean/SD across evaluable patients)
#
# Secondary: unweighted Cox sensitivity (model-based SE) and weighted Harrell
# C-index for the adjusted model (stratified bootstrap 95% CI).
#
# NO composite/panel/protein-set score. NO BH (the combine step applies BH).
# NO extra thresholds. NO outcome-based channel selection.
#
# Inputs are read only. Output: per_channel/branch_PH3_PH4.csv
# Output schema follows branch_PH1_PH2.csv (the reference branch), with
# descriptive Schoenfeld diagnostics appended.

suppressPackageStartupMessages(library(survival))

PP    <- "/path/to/histoviriomics/analysis/R2.5_validation/protein_panel"
STATS <- "/path/to/histoviriomics/analysis/R2.5_validation/stats"
PERCH <- file.path(PP, "per_channel")

W_CENSORED <- 892 / 55
SEED       <- 20261120L
BOOT_B     <- as.integer(Sys.getenv("BRANCH_BOOT_B", "1000"))
OUT_CSV    <- file.path(PERCH, "branch_PH3_PH4.csv")

PANELS     <- c("PH3_checkpoint", "PH4_stromal")
THRESHOLDS <- c(0.7, 0.5)
BRANCH     <- "PH3_PH4"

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
# Inputs
# ---------------------------------------------------------------------------
message("Reading registry, channel medians, cohort ...")
registry <- read.delim(file.path(PERCH, "channel_screen_registry.tsv"),
                       check.names = FALSE, stringsAsFactors = FALSE)
stopifnot(all(c("channel_id", "panel", "compartment", "expected_direction",
                "enabled") %in% names(registry)))
reg <- registry[registry$panel %in% PANELS & registry$enabled %in% c("true", "TRUE"), ]
stopifnot(nrow(reg) == 8L)
stopifnot(setequal(reg$channel_id, c("PD1", "PDL1", "LAG3", "TIGIT", "VISTA",
                                     "Vimentin", "aSMA", "CollagenIV")))

chmed <- read.csv(file.path(PP, "channel_medians.csv"),
                  check.names = FALSE, stringsAsFactors = FALSE)
inp   <- read.csv(file.path(STATS, "input_200.csv"), stringsAsFactors = FALSE)

stopifnot(nrow(inp) == 200L, !anyDuplicated(inp$case_submitter_id))
stopifnot(all(is.finite(inp$os_time_days)), all(inp$os_event %in% c(0L, 1L)))
stopifnot(all(is.finite(inp$sampling_weight)), all(inp$sampling_weight > 0))
stopifnot(max(abs(inp$sampling_weight -
                  ifelse(inp$os_event == 1L, 1, W_CENSORED))) < 1e-12)
stopifnot(all(reg$channel_id %in% chmed$channel))
stopifnot(setequal(unique(chmed$case), inp$case_submitter_id))

# ---------------------------------------------------------------------------
# Per-channel x threshold analysis
# ---------------------------------------------------------------------------
rows <- list()

for (pnl in PANELS) {
  for (i in which(reg$panel == pnl)) {
    ch     <- reg$channel_id[i]
    cmpt   <- reg$compartment[i]
    expdir <- reg$expected_direction[i]

    for (thr in THRESHOLDS) {
      d0 <- chmed[chmed$panel == pnl & chmed$threshold == thr &
                    chmed$channel == ch, , drop = FALSE]
      stopifnot(nrow(d0) == 200L, !anyDuplicated(d0$case))
      stopifnot(all(d0$compartment == cmpt))

      eval_ok <- d0$n_patches >= 30 & is.finite(d0$median)
      n_excl_patch <- sum(d0$n_patches < 30)
      n_excl_miss  <- sum(d0$n_patches >= 30 & !is.finite(d0$median))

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
        analysis_id = sprintf("%s_%s_%.1f", pnl, ch, thr),
        branch = BRANCH, panel = pnl, compartment = cmpt, channel = ch,
        threshold = thr, expected_direction = expdir,
        observed_direction = NA_character_,
        n_total_cases = nrow(d0), n = n_eval, events = n_ev, censored = n_cen,
        n_excluded_patches = n_excl_patch,
        n_excluded_missing_median = n_excl_miss,
        mean_raw = mu, sd_raw = sdd, z_mean = NA_real_, z_sd = NA_real_,
        beta = NA_real_, se_model = NA_real_, se_robust = NA_real_,
        se_used = NA_real_, variance = "none",
        hr = NA_real_, ci_low = NA_real_, ci_high = NA_real_, p = NA_real_,
        beta_unweighted = NA_real_, se_unweighted = NA_real_,
        hr_unweighted = NA_real_, ci_low_unweighted = NA_real_,
        ci_high_unweighted = NA_real_, p_unweighted = NA_real_,
        cindex_weighted = NA_real_, cindex_boot_low = NA_real_,
        cindex_boot_high = NA_real_, cindex_boot_n = 0L,
        informative_censored_pairs = NA_integer_,
        direction_consistent = NA, direction_inconsistent = NA,
        nominal_significant = NA, direction_status = NA_character_,
        estimable = FALSE, not_estimable_reason = NA_character_,
        max_abs_coef = NA_real_, converged = NA, converged_unweighted = NA,
        covariates_used = NA_character_,
        threshold_role = if (abs(thr - 0.7) < 1e-9) "primary" else "sensitivity",
        n_patches_min = if (n_eval > 0) min(d$n_patches) else NA_integer_,
        n_patches_median = if (n_eval > 0) stats::median(d$n_patches) else NA_real_,
        ph_global_p = NA_real_, ph_score_p = NA_real_, note = NA_character_,
        stringsAsFactors = FALSE
      )

      if (!z_ok) {
        base$direction_status <- "not estimable"
        base$not_estimable_reason <-
          if (!is.finite(sdd) || sdd <= 0) "zero or non-finite SD of channel median" else
          "fewer than 3 evaluable cases"
        rows[[length(rows) + 1L]] <- base
        next
      }

      d$score_z <- (d$x - mu) / sdd
      d$sampling_weight <- ifelse(d$os_event == 1L, 1, W_CENSORED)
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

      if (is.null(fit_rob) || is.null(fit_mod) || is.null(fit_unw) ||
          !"score_z" %in% names(stats::coef(fit_mod)) ||
          !is.finite(stats::coef(fit_mod)["score_z"])) {
        base$direction_status <- "not estimable"
        base$not_estimable_reason <- "weighted or unweighted Cox did not converge"
        rows[[length(rows) + 1L]] <- base
        next
      }

      beta <- unname(stats::coef(fit_mod)["score_z"])
      se_model <- unname(summary(fit_mod)$coefficients["score_z", "se(coef)"])
      se_robust <- tryCatch(
        unname(summary(fit_rob)$coefficients["score_z", "robust se"]),
        error = function(e) NA_real_)
      if (!is.finite(se_robust) || se_robust <= 0) se_robust <- NA_real_
      use_robust <- is.finite(se_robust) && se_robust > 0
      se_used <- if (use_robust) se_robust else se_model
      zc <- stats::qnorm(0.975)
      hr <- exp(beta); lo <- exp(beta - zc * se_used); hi <- exp(beta + zc * se_used)
      pval <- 2 * stats::pnorm(-abs(beta / se_used))
      iter_ok <- if (!is.null(fit_mod$iter)) isTRUE(fit_mod$iter[1] < 20) else TRUE
      max_abs_coef <- max(abs(stats::coef(fit_mod)), na.rm = TRUE)

      beta_u <- unname(stats::coef(fit_unw)["score_z"])
      se_u <- unname(summary(fit_unw)$coefficients["score_z", "se(coef)"])
      hr_u <- exp(beta_u)
      lo_u <- exp(beta_u - zc * se_u); hi_u <- exp(beta_u + zc * se_u)
      p_u <- 2 * stats::pnorm(-abs(beta_u / se_u))
      iter_ok_u <- if (!is.null(fit_unw$iter)) isTRUE(fit_unw$iter[1] < 20) else TRUE

      c_adj <- tryCatch(weighted_cindex(d, fit_mod, weighted = TRUE),
                        error = function(e) NA_real_)
      bc <- tryCatch(bootstrap_cindex(d, B = BOOT_B, seed = SEED),
                     error = function(e) list(low = NA_real_, high = NA_real_, n = 0L))
      icp <- n_informative_censored_pairs(d)

      expected_less <- expdir == "HR<1"
      observed_direction <- if (hr < 1) "HR<1" else if (hr > 1) "HR>1" else "HR=1"
      consistent <- if (expected_less) hr < 1 else hr > 1
      ci_excludes <- (lo > 1 || hi < 1)
      opposite_ci <- if (expected_less) (lo > 1) else (hi < 1)
      dir_status <- if (opposite_ci) {
        "direction-inconsistent"
      } else if (!ci_excludes) {
        "no evidence of association"
      } else {
        "direction-consistent, nominally significant"
      }

      base$observed_direction <- observed_direction
      base$z_mean <- mean(d$score_z); base$z_sd <- stats::sd(d$score_z)
      base$beta <- beta; base$se_model <- se_model
      base$se_robust <- se_robust; base$se_used <- se_used
      base$variance <- if (use_robust) "robust_cluster" else "model"
      base$hr <- hr; base$ci_low <- lo; base$ci_high <- hi; base$p <- pval
      base$beta_unweighted <- beta_u; base$se_unweighted <- se_u
      base$hr_unweighted <- hr_u; base$ci_low_unweighted <- lo_u
      base$ci_high_unweighted <- hi_u; base$p_unweighted <- p_u
      base$cindex_weighted <- c_adj
      base$cindex_boot_low <- bc$low; base$cindex_boot_high <- bc$high
      base$cindex_boot_n <- as.integer(bc$n)
      base$informative_censored_pairs <- as.integer(icp)
      base$direction_consistent <- consistent
      base$direction_inconsistent <- opposite_ci
      base$nominal_significant <- ci_excludes
      base$direction_status <- dir_status
      base$estimable <- TRUE
      base$max_abs_coef <- max_abs_coef
      base$converged <- iter_ok; base$converged_unweighted <- iter_ok_u
      base$covariates_used <- covariates_used

      # Descriptive Schoenfeld PH tests (weighted model).
      if (!is.null(fit_mod)) {
        zph <- tryCatch(survival::cox.zph(fit_mod), error = function(e) NULL)
        if (!is.null(zph)) {
          tp <- zph$table
          if ("GLOBAL" %in% rownames(tp)) base$ph_global_p <- unname(tp["GLOBAL", "p"])
          if ("score_z" %in% rownames(tp)) base$ph_score_p <- unname(tp["score_z", "p"])
          if (isTRUE(base$ph_score_p < 0.10)) {
            base$note <- "channel-term Schoenfeld p<0.10; PH diagnostic flagged (descriptive)"
          }
        }
      }
      if (is.na(base$note)) base$note <- "ok"

      rows[[length(rows) + 1L]] <- base
      message(sprintf("%s %-11s thr=%.1f n=%d ev=%d HR=%.3f (%.3f-%.3f) p=%.4g C=%.3f %s",
                      pnl, ch, thr, n_eval, n_ev, hr, lo, hi, pval, c_adj, dir_status))
    }
  }
}

res <- do.call(rbind, rows)
front <- c("analysis_id", "branch", "panel", "compartment", "channel",
           "threshold", "expected_direction", "observed_direction",
           "n_total_cases", "n", "events", "censored",
           "n_excluded_patches", "n_excluded_missing_median",
           "mean_raw", "sd_raw", "z_mean", "z_sd",
           "beta", "se_model", "se_robust", "se_used", "variance",
           "hr", "ci_low", "ci_high", "p",
           "beta_unweighted", "se_unweighted",
           "hr_unweighted", "ci_low_unweighted", "ci_high_unweighted", "p_unweighted",
           "cindex_weighted", "cindex_boot_low", "cindex_boot_high",
           "cindex_boot_n", "informative_censored_pairs",
           "direction_consistent", "direction_inconsistent", "nominal_significant",
           "direction_status", "estimable", "not_estimable_reason",
           "max_abs_coef", "converged", "converged_unweighted",
           "covariates_used")
extra <- c("threshold_role", "n_patches_min", "n_patches_median",
           "ph_global_p", "ph_score_p", "note")
res <- res[, c(front, extra)]
res <- res[order(match(res$panel, PANELS),
                 match(res$channel, reg$channel_id),
                 -res$threshold), , drop = FALSE]
rownames(res) <- NULL

write.csv(res, OUT_CSV, row.names = FALSE, na = "NA")
message("Wrote ", OUT_CSV, " (", nrow(res), " rows)")

not_est <- res[!res$estimable | is.na(res$hr),
               c("panel", "channel", "threshold", "not_estimable_reason")]
if (nrow(not_est) > 0) {
  message("NOT ESTIMABLE channels:")
  print(not_est)
} else {
  message("All ", nrow(res), " channel x threshold models estimable.")
}
