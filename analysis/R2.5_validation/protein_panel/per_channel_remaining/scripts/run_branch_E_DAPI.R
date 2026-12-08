#!/usr/bin/env Rscript
# R2.5 SAP Amendment A7 -- branch E (epithelial/tumour) + technical DAPI
#
# Channels: GATA3, TP63, BCL2, ATM (E_epithelial_tumor); DAPI (technical)
# Threshold: 0.7 only (A7 has no sensitivity threshold).
#
# One separate Prentice-weighted Cox model per channel:
#   Surv(os_time_days, os_event) ~ score_z + age + sex + stage + chemotherapy
#   weights 1 for events, exact 892/55 for censored subcohort cases
#   Efron ties; robust subject-level sandwich variance, cluster = case_submitter_id
#   HR per 1 SD of the unweighted evaluable-set z-score of the channel median.
#
# Descriptive only: unweighted Cox sensitivity (model-based SE) and weighted
# Harrell C-index for the adjusted model (stratified bootstrap 95% CI).
# No BH, no composite/category score, no extra thresholds, no outcome-based
# selection. All five channels are reported regardless of significance.

suppressPackageStartupMessages(library(survival))
options(stringsAsFactors = FALSE)

BASE      <- "/path/to/histoviriomics/analysis/R2.5_validation/protein_panel/per_channel_remaining"
REGISTRY  <- file.path(BASE, "remaining_registry.tsv")
CHMED     <- file.path(BASE, "remaining_channel_medians.csv")
COHORT    <- "/path/to/histoviriomics/analysis/R2.5_validation/stats/input_200.csv"
OUT_CSV   <- file.path(BASE, "branch_E_DAPI.csv")
LOG_FILE  <- file.path(BASE, "branch_E_DAPI_run.log")

W_CENSORED  <- 892 / 55
MIN_PATCHES <- 30L
BOOT_B      <- as.integer(Sys.getenv("BRANCH_BOOT_B", "1000"))
SEED        <- 20261120L
BRANCH      <- "E_DAPI"
CATEGORIES  <- c("E_epithelial_tumor", "technical")
CHANNELS    <- c("GATA3", "TP63", "BCL2", "ATM", "DAPI")

# ---------------------------------------------------------------------------
# Covariate coding identical to A1 / A4 / A6 / the primary S0/S1/S2 analysis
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
    terms <- build_terms(db)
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
  ok <- is.finite(vals)
  if (sum(ok) < 20L) return(list(low = NA_real_, high = NA_real_, n = sum(ok)))
  q <- stats::quantile(vals[ok], probs = c(0.025, 0.975), names = FALSE)
  list(low = q[1L], high = q[2L], n = sum(ok))
}

direction_fields <- function(expected, hr, lo, hi) {
  ci_excludes <- is.finite(lo) && is.finite(hi) && (lo > 1 || hi < 1)
  observed <- if (is.finite(hr) && hr > 1) "HR>1" else if (is.finite(hr) && hr < 1) "HR<1" else "HR=1"
  if (expected == "HR<1") {
    opposite_ci <- ci_excludes && is.finite(lo) && lo > 1
    consistent <- is.finite(hr) && hr < 1
    status <- if (opposite_ci) "direction-inconsistent" else if (!ci_excludes) {
      "no evidence of association"
    } else "direction-consistent, nominally significant"
    interp <- if (opposite_ci) {
      "direction-inconsistent (opposite direction, 95% CI excludes 1)"
    } else if (!ci_excludes) {
      "no evidence of association"
    } else "direction-consistent, nominally significant (not BH-tested in branch)"
    return(list(consistent = consistent, inconsistent = opposite_ci,
                status = status, interpretation = interp, observed = observed,
                ci_excludes = ci_excludes))
  }
  if (expected == "HR>1") {
    opposite_ci <- ci_excludes && is.finite(hi) && hi < 1
    consistent <- is.finite(hr) && hr > 1
    status <- if (opposite_ci) "direction-inconsistent" else if (!ci_excludes) {
      "no evidence of association"
    } else "direction-consistent, nominally significant"
    interp <- if (opposite_ci) {
      "direction-inconsistent (opposite direction, 95% CI excludes 1)"
    } else if (!ci_excludes) {
      "no evidence of association"
    } else "direction-consistent, nominally significant (not BH-tested in branch)"
    return(list(consistent = consistent, inconsistent = opposite_ci,
                status = status, interpretation = interp, observed = observed,
                ci_excludes = ci_excludes))
  }
  is_technical <- grepl("technical", expected, ignore.case = TRUE)
  status <- if (is_technical) "technical, no directional claim" else
    "exploratory, no directional claim"
  interp <- if (is_technical) {
    if (ci_excludes) "technical/QC, nominally significant (no biological interpretation)" else
      "technical/QC, not nominally significant"
  } else {
    if (ci_excludes) "exploratory, nominally significant (hypothesis-generating only; no directional claim)" else
      "exploratory, not nominally significant (no directional claim)"
  }
  list(consistent = NA, inconsistent = NA, status = status,
       interpretation = interp, observed = observed, ci_excludes = ci_excludes)
}

# ---------------------------------------------------------------------------
# Input verification
# ---------------------------------------------------------------------------
log_con <- file(LOG_FILE, open = "wt")
sink(log_con, split = TRUE)
sink(log_con, append = TRUE, type = "message")
on.exit({
  try(sink(type = "message"), silent = TRUE)
  try(sink(), silent = TRUE)
  try(close(log_con), silent = TRUE)
}, add = TRUE)

cat("R2.5 A7 branch E + DAPI\n")
cat("Started:", format(Sys.time(), "%Y-%m-%dT%H:%M:%S%z"), "\n")
cat("R:", R.version.string, " survival:", as.character(packageVersion("survival")), "\n\n")

message("Reading registry, remaining-channel medians, and cohort ...")
reg <- read.delim(REGISTRY, stringsAsFactors = FALSE, check.names = FALSE)
stopifnot(all(c("channel", "category", "compartment", "expected_direction",
                "in_biological_BH", "notes") %in% names(reg)))
stopifnot(nrow(reg) == 28L)
reg <- reg[reg$category %in% CATEGORIES, , drop = FALSE]
stopifnot(nrow(reg) == 5L)
stopifnot(setequal(reg$channel, CHANNELS))
reg <- reg[match(CHANNELS, reg$channel), , drop = FALSE]
stopifnot(all(reg$compartment == "tumor"))
stopifnot(all(reg$category %in% CATEGORIES))
stopifnot(all(reg$expected_direction %in%
                c("HR<1", "HR>1", "exploratory", "not applicable (technical)")))
stopifnot(all(reg$in_biological_BH[reg$category == "E_epithelial_tumor"] %in%
                c("true", "TRUE", "True")))
stopifnot(all(reg$in_biological_BH[reg$category == "technical"] %in%
                c("false", "FALSE", "False")))

cm <- read.csv(CHMED, stringsAsFactors = FALSE, check.names = FALSE)
stopifnot(nrow(cm) == 5600L)
stopifnot(all(c("case", "slide", "component", "category", "channel",
                "n_patches", "median", "estimable") %in% names(cm)))
stopifnot(!anyDuplicated(cm[, c("case", "channel")]))
stopifnot(length(unique(cm$case)) == 200L)
stopifnot(length(unique(cm$channel)) == 28L)
stopifnot(all(cm$category %in% c("A_B_cell_follicular", "B_T_cell_APC",
                                 "C_myeloid_granulocyte", "D_vascular_stromal",
                                 "E_epithelial_tumor", "technical")))
# n_patches must be identical across the channels of a case x category.
patch_n <- aggregate(n_patches ~ case + category, data = cm,
                     FUN = function(x) length(unique(x)))
stopifnot(all(patch_n$n_patches == 1L))
patch_n2 <- aggregate(n_patches ~ case + category, data = cm,
                      FUN = function(x) length(unique(x)))
stopifnot(nrow(patch_n2) == 1200L)

sub <- cm[cm$category %in% CATEGORIES, , drop = FALSE]
stopifnot(nrow(sub) == 1000L)  # 200 cases x 5 channels
stopifnot(setequal(unique(sub$channel), CHANNELS))
stopifnot(all(sub$compartment == "tumor"))
stopifnot(all(is.na(sub$median) | is.finite(sub$median)))
stopifnot(!any(sub$n_patches > 0 & sub$n_patches < MIN_PATCHES))
# estimable must agree with n_patches >= 30 and finite median in this build.
est_flag_all <- toupper(trimws(as.character(sub$estimable))) %in% c("TRUE", "T", "1")
stopifnot(identical(est_flag_all,
                    sub$n_patches >= MIN_PATCHES & is.finite(sub$median)))

coh <- read.csv(COHORT, stringsAsFactors = FALSE)
stopifnot(nrow(coh) == 200L)
stopifnot(!anyDuplicated(coh$case_submitter_id))
stopifnot(setequal(unique(cm$case), coh$case_submitter_id))
stopifnot(all(c("os_time_days", "os_event", "age", "sex", "stage",
                "chemotherapy", "sampling_weight", "slide_submitter_id") %in%
                names(coh)))
stopifnot(all(is.finite(coh$os_time_days)))
stopifnot(all(coh$os_event %in% c(0L, 1L)))
stopifnot(sum(coh$os_event == 1L) == 145L)
stopifnot(sum(coh$os_event == 0L) == 55L)
stopifnot(all(is.finite(coh$sampling_weight)), all(coh$sampling_weight > 0))
stopifnot(all(abs(coh$sampling_weight[coh$os_event == 1L] - 1) < 1e-12))
stopifnot(all(abs(coh$sampling_weight[coh$os_event == 0L] - W_CENSORED) < 5e-6))

# Slide consistency between the median table and the cohort.
slide_map <- unique(cm[, c("case", "slide")])
stopifnot(!anyDuplicated(slide_map$case))
m <- match(coh$case_submitter_id, slide_map$case)
stopifnot(all(slide_map$slide[m] == coh$slide_submitter_id))

cat("\nRegistry rows (reporting order):\n")
print(reg[, c("channel", "category", "compartment", "expected_direction",
              "in_biological_BH")], row.names = FALSE)

# ---------------------------------------------------------------------------
# Model fitting
# ---------------------------------------------------------------------------
rows <- list()

new_row <- function(ch, catg, expected, n_total, n, events, censored,
                    n_excl_patch, n_excl_miss, n_excl_flag,
                    ev_excl_patch, ev_excl_miss, ev_excl_flag, mu, sdv) {
  data.frame(
    analysis_id = sprintf("A7_%s_%s_0.7", catg, ch),
    branch = BRANCH,
    category = catg,
    compartment = "tumor",
    channel = ch,
    threshold = 0.7,
    threshold_role = "primary",
    expected_direction = expected,
    observed_direction = NA_character_,
    n_total_cases = n_total,
    n = n, events = events, censored = censored,
    n_excluded = n_excl_patch + n_excl_miss + n_excl_flag,
    n_excluded_patches = n_excl_patch,
    n_excluded_lt30 = n_excl_patch,
    n_excluded_missing_median = n_excl_miss,
    n_excluded_nonestimable_flag = n_excl_flag,
    events_excluded_patches = ev_excl_patch,
    events_excluded_missing_median = ev_excl_miss,
    events_excluded_nonestimable_flag = ev_excl_flag,
    excluded_events = ev_excl_patch + ev_excl_miss + ev_excl_flag,
    mean_raw = mu, sd_raw = sdv,
    z_mean = NA_real_, z_sd = NA_real_,
    beta = NA_real_, se_model = NA_real_, se_robust = NA_real_,
    se_used = NA_real_, variance = NA_character_,
    variance_method = "robust subject-level sandwich (cluster = case_submitter_id); coxph approximation, not full Barlow/Self",
    hr = NA_real_, ci_low = NA_real_, ci_high = NA_real_, p = NA_real_,
    beta_unweighted = NA_real_, se_unweighted = NA_real_,
    hr_unweighted = NA_real_, ci_low_unweighted = NA_real_,
    ci_high_unweighted = NA_real_, p_unweighted = NA_real_,
    unweighted_direction_status = NA_character_,
    cindex_weighted = NA_real_,
    cindex_boot_low = NA_real_, cindex_boot_high = NA_real_,
    cindex_boot_n = 0L, informative_censored_pairs = NA_integer_,
    ph_global_p = NA_real_, ph_score_p = NA_real_,
    direction_consistent = NA, direction_inconsistent = NA,
    nominal_significant = NA,
    direction_status = "not estimable",
    interpretation = NA_character_,
    estimable = FALSE, not_estimable_reason = NA_character_,
    max_abs_coef = NA_real_, converged = NA, converged_unweighted = NA,
    covariates_used = NA_character_,
    note = paste("A7 per-channel Prentice-weighted adjusted Cox; threshold 0.7 only;",
                 "HR per 1 SD of the unweighted evaluable-set z-score; robust",
                 "subject-level sandwich SE clustered by case_submitter_id;",
                 "unweighted Cox and weighted C-index descriptive; no BH computed",
                 "in this branch; no composite/category score. Sex term retained:",
                 "one male event in cohort, sex coefficient large",
                 "but finite."),
    stringsAsFactors = FALSE)
}

for (i in seq_len(nrow(reg))) {
  ch <- reg$channel[i]
  catg <- reg$category[i]
  expected <- reg$expected_direction[i]

  ss <- sub[sub$channel == ch & sub$category == catg, , drop = FALSE]
  stopifnot(nrow(ss) == 200L, !anyDuplicated(ss$case))
  stopifnot(all(ss$compartment == "tumor"))

  est_flag <- toupper(trimws(as.character(ss$estimable))) %in% c("TRUE", "T", "1")
  n_excl_patch <- sum(ss$n_patches < MIN_PATCHES)
  n_excl_miss <- sum(ss$n_patches >= MIN_PATCHES & !is.finite(ss$median))
  n_excl_flag <- sum(!est_flag & ss$n_patches >= MIN_PATCHES & is.finite(ss$median))
  eval_ok <- est_flag & ss$n_patches >= MIN_PATCHES & is.finite(ss$median)

  ev_excl <- function(sel) {
    cc <- ss$case[sel]
    if (length(cc) == 0L) return(0L)
    sum(coh$os_event[match(cc, coh$case_submitter_id)] == 1L, na.rm = TRUE)
  }
  ev_excl_patch <- ev_excl(ss$n_patches < MIN_PATCHES)
  ev_excl_miss <- ev_excl(ss$n_patches >= MIN_PATCHES & !is.finite(ss$median))
  ev_excl_flag <- ev_excl(!est_flag & ss$n_patches >= MIN_PATCHES & is.finite(ss$median))

  d <- coh[coh$case_submitter_id %in% ss$case[eval_ok], , drop = FALSE]
  d$x <- ss$median[match(d$case_submitter_id, ss$case)]
  stopifnot(nrow(d) == sum(eval_ok), !anyDuplicated(d$case_submitter_id))
  stopifnot(all(is.finite(d$x)))

  n_eval <- nrow(d)
  n_ev <- sum(d$os_event == 1L)
  n_cen <- n_eval - n_ev
  mu <- mean(d$x)
  sdv <- stats::sd(d$x)
  z_ok <- is.finite(mu) && is.finite(sdv) && sdv > 0 && n_eval >= 3L

  row <- new_row(ch, catg, expected, nrow(ss), n_eval, n_ev, n_cen,
                 n_excl_patch, n_excl_miss, n_excl_flag,
                 ev_excl_patch, ev_excl_miss, ev_excl_flag, mu, sdv)

  if (!z_ok) {
    row$not_estimable_reason <- if (!is.finite(sdv) || sdv <= 0)
      "zero or non-finite SD of channel median" else "fewer than 3 evaluable cases"
    row$note <- paste(row$note, "Not estimable; reported, not replaced or dropped.")
    rows[[length(rows) + 1L]] <- row
    message(sprintf("%s %-7s NOT ESTIMABLE: %s", catg, ch, row$not_estimable_reason))
    next
  }

  d$score_z <- (d$x - mu) / sdv
  d$sampling_weight <- ifelse(d$os_event == 1L, 1, W_CENSORED)
  row$z_mean <- mean(d$score_z)
  row$z_sd <- stats::sd(d$score_z)

  d <- add_covariates(d)
  terms <- build_terms(d)
  f <- stats::as.formula(paste("Surv(os_time_days, os_event) ~",
                               paste(terms, collapse = " + ")))

  fit_rob <- tryCatch(
    survival::coxph(f, data = d, weights = sampling_weight, ties = "efron",
                    robust = TRUE, cluster = case_submitter_id),
    error = function(e) NULL)
  fit_mod <- tryCatch(
    survival::coxph(f, data = d, weights = sampling_weight, ties = "efron"),
    error = function(e) NULL)

  if (is.null(fit_mod) || !"score_z" %in% names(stats::coef(fit_mod))) {
    row$not_estimable_reason <- "weighted Cox model failed"
    row$converged <- FALSE
    row$note <- paste(row$note, "Not estimable; reported, not replaced or dropped.")
    rows[[length(rows) + 1L]] <- row
    message(sprintf("%s %-7s NOT ESTIMABLE: weighted Cox model failed", catg, ch))
    next
  }

  sm_mod <- summary(fit_mod)$coefficients
  beta <- unname(sm_mod["score_z", "coef"])
  se_model <- unname(sm_mod["score_z", "se(coef)"])
  se_robust <- NA_real_
  if (!is.null(fit_rob)) {
    sr <- tryCatch(summary(fit_rob)$coefficients, error = function(e) NULL)
    if (!is.null(sr) && "score_z" %in% rownames(sr) && "robust se" %in% colnames(sr)) {
      se_robust <- unname(sr["score_z", "robust se"])
    }
  }
  use_robust <- is.finite(se_robust) && se_robust > 0
  se_used <- if (use_robust) se_robust else se_model
  if (!is.finite(beta) || !is.finite(se_used) || se_used <= 0) {
    row$not_estimable_reason <- "non-finite weighted Cox estimate"
    row$converged <- FALSE
    row$note <- paste(row$note, "Not estimable; reported, not replaced or dropped.")
    rows[[length(rows) + 1L]] <- row
    message(sprintf("%s %-7s NOT ESTIMABLE: non-finite weighted Cox estimate", catg, ch))
    next
  }

  zc <- stats::qnorm(0.975)
  hr <- exp(beta)
  lo <- exp(beta - zc * se_used)
  hi <- exp(beta + zc * se_used)
  pval <- 2 * stats::pnorm(-abs(beta / se_used))
  iter_ok <- if (!is.null(fit_rob$iter)) isTRUE(fit_rob$iter[1] < 20) else TRUE

  row$beta <- beta
  row$se_model <- se_model
  row$se_robust <- se_robust
  row$se_used <- se_used
  row$variance <- if (use_robust) "robust_cluster" else "model_fallback"
  row$hr <- hr; row$ci_low <- lo; row$ci_high <- hi; row$p <- pval
  row$max_abs_coef <- max(abs(stats::coef(fit_rob)), na.rm = TRUE)
  row$converged <- iter_ok

  dirf <- direction_fields(expected, hr, lo, hi)
  row$observed_direction <- dirf$observed
  row$direction_consistent <- dirf$consistent
  row$direction_inconsistent <- dirf$inconsistent
  row$nominal_significant <- is.finite(pval) && pval <= 0.05
  row$direction_status <- dirf$status
  row$interpretation <- dirf$interpretation
  row$estimable <- TRUE
  row$not_estimable_reason <- NA_character_

  # Unweighted Cox sensitivity (same score_z and covariates, model-based SE).
  fit_un <- tryCatch(
    survival::coxph(f, data = d, ties = "efron"),
    error = function(e) NULL)
  if (is.null(fit_un)) stop("unweighted model failed: ", ch)
  smu <- summary(fit_un)$coefficients
  beta_u <- unname(smu["score_z", "coef"])
  se_u <- unname(smu["score_z", "se(coef)"])
  hr_u <- exp(beta_u)
  lo_u <- exp(beta_u - zc * se_u)
  hi_u <- exp(beta_u + zc * se_u)
  p_u <- 2 * stats::pnorm(-abs(beta_u / se_u))
  diru <- direction_fields(expected, hr_u, lo_u, hi_u)
  row$beta_unweighted <- beta_u
  row$se_unweighted <- se_u
  row$hr_unweighted <- hr_u
  row$ci_low_unweighted <- lo_u
  row$ci_high_unweighted <- hi_u
  row$p_unweighted <- p_u
  row$unweighted_direction_status <- diru$status
  row$converged_unweighted <- if (!is.null(fit_un$iter)) isTRUE(fit_un$iter[1] < 20) else TRUE
  row$covariates_used <- paste(setdiff(terms, "score_z"), collapse = "+")

  # Schoenfeld proportional-hazards tests (descriptive only).
  zph <- tryCatch(suppressWarnings(survival::cox.zph(fit_mod, terms = TRUE)),
                  error = function(e) NULL)
  if (!is.null(zph) && !is.null(zph$table)) {
    tb <- zph$table
    if ("GLOBAL" %in% rownames(tb)) row$ph_global_p <- unname(tb["GLOBAL", "p"])
    if ("score_z" %in% rownames(tb)) row$ph_score_p <- unname(tb["score_z", "p"])
  }

  # Weighted Harrell C-index for the adjusted model + stratified bootstrap CI.
  c_adj <- tryCatch(weighted_cindex(d, fit_mod, weighted = TRUE),
                    error = function(e) NA_real_)
  bc <- tryCatch(bootstrap_cindex(d, weighted = TRUE, B = BOOT_B, seed = SEED),
                 error = function(e) list(low = NA_real_, high = NA_real_, n = 0L))
  row$cindex_weighted <- c_adj
  row$cindex_boot_low <- bc$low
  row$cindex_boot_high <- bc$high
  row$cindex_boot_n <- bc$n
  row$informative_censored_pairs <- n_informative_censored_pairs(d)

  rows[[length(rows) + 1L]] <- row

  message(sprintf("%s %-7s n=%d ev=%d HR=%.4f (%.4f-%.4f) p=%.5g C=%.4f [%.4f-%.4f] %s",
                  catg, ch, n_eval, n_ev, hr, lo, hi, pval, c_adj,
                  bc$low, bc$high, dirf$status))
}

res <- do.call(rbind, rows)
stopifnot(nrow(res) == 5L)
stopifnot(!anyDuplicated(res$channel))
stopifnot(all(res$n >= 30L))
stopifnot(all(res$estimable))

# Column order follows the established A6 branch schema, extended with the
# A7 category/interpretation fields and explicit exclusion counters.
front <- c(
  "analysis_id", "branch", "category", "compartment", "channel", "threshold",
  "threshold_role", "expected_direction", "observed_direction",
  "n_total_cases", "n", "events", "censored", "n_excluded",
  "n_excluded_patches", "n_excluded_lt30", "n_excluded_missing_median",
  "n_excluded_nonestimable_flag", "events_excluded_patches",
  "events_excluded_missing_median", "events_excluded_nonestimable_flag",
  "excluded_events", "mean_raw", "sd_raw", "z_mean", "z_sd",
  "beta", "se_model", "se_robust", "se_used", "variance", "variance_method",
  "hr", "ci_low", "ci_high", "p",
  "beta_unweighted", "se_unweighted", "hr_unweighted", "ci_low_unweighted",
  "ci_high_unweighted", "p_unweighted", "unweighted_direction_status",
  "cindex_weighted", "cindex_boot_low", "cindex_boot_high", "cindex_boot_n",
  "informative_censored_pairs", "ph_global_p", "ph_score_p",
  "direction_consistent", "direction_inconsistent", "nominal_significant",
  "direction_status", "interpretation", "estimable", "not_estimable_reason",
  "max_abs_coef", "converged", "converged_unweighted", "covariates_used", "note"
)
stopifnot(all(front %in% names(res)))
res <- res[, c(front, setdiff(names(res), front)), drop = FALSE]
res <- res[match(CHANNELS, res$channel), , drop = FALSE]
rownames(res) <- NULL

write.csv(res, OUT_CSV, row.names = FALSE, na = "NA")
cat("\nWrote ", OUT_CSV, " (", nrow(res), " rows)\n", sep = "")

cat("\nResult summary:\n")
print(res[, c("channel", "category", "n", "events", "hr", "ci_low", "ci_high",
              "p", "cindex_weighted", "direction_status")], row.names = FALSE)

ne <- res[!res$estimable | is.na(res$hr), , drop = FALSE]
if (nrow(ne) == 0L) {
  cat("\nNot-estimable channels: none\n")
} else {
  cat("\nNot-estimable channels:\n")
  print(ne[, c("channel", "not_estimable_reason")], row.names = FALSE)
}

cat("Finished:", format(Sys.time(), "%Y-%m-%dT%H:%M:%S%z"), "\n")
