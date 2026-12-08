#!/usr/bin/env Rscript
# R2.5 SAP Amendment A3 - locked panel Cox analysis (P1/P2/P3)
#
# Bulk positive control : full 1,037 eligible TCGA-BRCA cases, unweighted Cox,
#                         age + sex + stage + chemotherapy, HR per 1 SD.
# Predicted RNA primary  : 200-case case-cohort, Prentice-weighted Cox,
#                         weights 1 (events) and 892/55 (censored), same
#                         covariates, HR per 1 Prentice-weighted SD (SD_w).
# Whole-tissue predicted : pre-specified tissue-unit sensitivity.
#
# All panel definitions, covariates, cohorts, weights and BH families follow
# the locked SAP A3 and the locked registry.  No definition is changed here.
#
# Outputs (signature_panel/):
#   panel_cox_results.csv
#   panel_cindex.csv
#   panel_model_diagnostics.csv
#   panel_timevarying.csv
#   panel_forest.pdf / panel_forest.png
#   panel_run_metadata.json

suppressPackageStartupMessages(library(survival))
suppressPackageStartupMessages(library(ggplot2))

PANEL_DIR <- "/path/to/histoviriomics/analysis/R2.5_validation/signature_panel"
STATS_DIR <- "/path/to/histoviriomics/analysis/R2.5_validation/stats"
TCGA_DIR  <- "/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot"
TREATMENTS <- "/path/to/tcga/tcga/meta/treatments_long.tsv"

source(file.path(STATS_DIR, "casecohort_stats.R"))  # definitions only (main guarded)

W_CENSORED <- 892 / 55          # exact Prentice censored weight
SEED_BASE  <- 20261120L

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

sd_weighted <- function(x, w) {
  mu <- sum(w * x) / sum(w)
  sqrt(sum(w * (x - mu)^2) / sum(w))
}

make_frame <- function(d, score_col, adjusted = TRUE) {
  age   <- suppressWarnings(as.numeric(d$age))
  sex   <- as.character(d$sex)
  stage <- as.character(d$stage)
  chemo <- as.character(d$chemotherapy)
  wt    <- suppressWarnings(as.numeric(d$sampling_weight))
  sc    <- suppressWarnings(as.numeric(d[[score_col]]))
  tt    <- suppressWarnings(as.numeric(d$os_time_days))
  ev    <- suppressWarnings(as.integer(d$os_event))

  ok <- is.finite(sc) & is.finite(tt) & !is.na(ev) & ev %in% c(0L, 1L) &
    is.finite(wt) & wt > 0
  if (!any(ok)) stop("no analysable rows for ", score_col)

  df <- data.frame(
    case_submitter_id = as.character(d$case_submitter_id[ok]),
    os_time_days = tt[ok],
    os_event = ev[ok],
    score_z = sc[ok],
    sampling_weight = wt[ok],
    stringsAsFactors = FALSE
  )

  if (adjusted) {
    a <- age[ok]
    df$age_c <- a - stats::median(a, na.rm = TRUE)
    df$sex <- droplevels(factor(sex[ok], levels = c("Female", "Male", "Missing")))
    df$stage <- droplevels(factor(stage[ok], levels = c("I", "II", "III", "IV", "Missing")))
    df$chemotherapy <- droplevels(factor(chemo[ok], levels = c("No", "Yes", "Missing")))

    terms <- "score_z"
    if (length(unique(df$age_c[is.finite(df$age_c)])) > 1L) terms <- c(terms, "age_c")
    for (v in c("sex", "stage", "chemotherapy")) {
      if (nlevels(df[[v]]) >= 2L) terms <- c(terms, v)
    }
    df$model_formula <- paste("Surv(os_time_days, os_event) ~",
                              paste(terms, collapse = " + "))
    df$covariates_used <- paste(setdiff(terms, "score_z"), collapse = "+")
  } else {
    df$model_formula <- "Surv(os_time_days, os_event) ~ score_z"
    df$covariates_used <- ""
  }
  df
}

fit_pair <- function(df, weighted, robust = TRUE) {
  f <- stats::as.formula(df$model_formula[1L])
  fit_m <- if (weighted) {
    survival::coxph(f, data = df, weights = sampling_weight, ties = "efron")
  } else {
    survival::coxph(f, data = df, ties = "efron")
  }
  fit_r <- NULL
  if (robust) {
    fit_r <- tryCatch({
      if (weighted) {
        survival::coxph(f, data = df, weights = sampling_weight, ties = "efron",
                        robust = TRUE, cluster = case_submitter_id)
      } else {
        survival::coxph(f, data = df, ties = "efron",
                        robust = TRUE, cluster = case_submitter_id)
      }
    }, error = function(e) NULL)
  }
  list(model = fit_m, robust = fit_r)
}

extract_fit <- function(fits, primary_se = c("model", "robust")) {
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

classify_direction <- function(hr, lo, hi, q) {
  if (is.finite(lo) && lo > 1) {
    if (!is.na(q) && q <= 0.05) return("direction-consistent and BH-significant")
    if (is.na(q)) return("direction-consistent, nominally significant (no BH family)")
    return("direction-consistent, nominally significant, not BH-significant")
  }
  if (is.finite(hi) && hi < 1) return("direction-inconsistent")
  "no evidence of association"
}

run_block <- function(analysis_id, analysis_label, panel, df, weighted,
                      primary_se, family, boot_B = 0L, seed = SEED_BASE,
                      sd_used = NA_real_, note = "",
                      include_unadjusted = TRUE) {
  fits_a <- fit_pair(df, weighted, robust = TRUE)
  ex_a <- extract_fit(fits_a, primary_se)
  if (is.null(ex_a)) stop("adjusted fit failed for ", analysis_id, " ", panel)

  res <- data.frame(
    analysis_id = analysis_id,
    analysis_label = analysis_label,
    family = family,
    panel = panel,
    model = "adjusted",
    weighting = if (weighted) "prentice" else "unweighted",
    n = nrow(df),
    events = sum(df$os_event == 1L),
    sd_used = sd_used,
    ex_a,
    covariates_used = df$covariates_used[1],
    note = note,
    stringsAsFactors = FALSE
  )

  ci_rows <- list()
  ci_a <- tryCatch(weighted_cindex(df, fits_a$model, weighted = weighted),
                   error = function(e) NA_real_)
  bc_a <- if (boot_B > 0L) {
    tryCatch(bootstrap_cindex(df, boot_B, seed, weighted = weighted),
             error = function(e) list(low = NA_real_, high = NA_real_, n = 0L))
  } else list(low = NA_real_, high = NA_real_, n = 0L)
  ci_rows[[1]] <- data.frame(
    analysis_id = analysis_id, analysis_label = analysis_label, panel = panel,
    model = "adjusted", weighting = if (weighted) "prentice" else "unweighted",
    n = nrow(df), events = sum(df$os_event == 1L), cindex = ci_a,
    boot_low = bc_a$low, boot_high = bc_a$high, boot_n = bc_a$n,
    note = note, stringsAsFactors = FALSE
  )

  if (include_unadjusted) {
    df_u <- df[, c("case_submitter_id", "os_time_days", "os_event",
                   "score_z", "sampling_weight")]
    df_u$model_formula <- "Surv(os_time_days, os_event) ~ score_z"
    fits_u <- fit_pair(df_u, weighted, robust = TRUE)
    ex_u <- extract_fit(fits_u, primary_se)
    if (!is.null(ex_u)) {
      res <- rbind(res, data.frame(
        analysis_id = analysis_id, analysis_label = analysis_label,
        family = family, panel = panel, model = "unadjusted",
        weighting = if (weighted) "prentice" else "unweighted",
        n = nrow(df_u), events = sum(df_u$os_event == 1L), sd_used = sd_used,
        ex_u, covariates_used = "", note = note, stringsAsFactors = FALSE
      ))
      ci_u <- tryCatch(weighted_cindex(df_u, fits_u$model, weighted = weighted),
                       error = function(e) NA_real_)
      bc_u <- if (boot_B > 0L) {
        tryCatch(bootstrap_cindex(df_u, boot_B, seed + 1L, weighted = weighted),
                 error = function(e) list(low = NA_real_, high = NA_real_, n = 0L))
      } else list(low = NA_real_, high = NA_real_, n = 0L)
      ci_rows[[length(ci_rows) + 1L]] <- data.frame(
        analysis_id = analysis_id, analysis_label = analysis_label,
        panel = panel, model = "unadjusted",
        weighting = if (weighted) "prentice" else "unweighted",
        n = nrow(df_u), events = sum(df_u$os_event == 1L), cindex = ci_u,
        boot_low = bc_u$low, boot_high = bc_u$high, boot_n = bc_u$n,
        note = note, stringsAsFactors = FALSE
      )
    }
  }

  list(results = res, cindex = do.call(rbind, ci_rows),
       fit_adjusted = fits_a$model, frame = df)
}

# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

message("Preparing data ...")

bulk <- read.csv(file.path(PANEL_DIR, "bulk_panel_scores_1037.csv"),
                 stringsAsFactors = FALSE, check.names = FALSE)
coh <- read.csv(file.path(TCGA_DIR, "cohort_200_all_eligible.csv"),
                stringsAsFactors = FALSE)
keep <- c("case_submitter_id", "os_time_days", "os_event", "age_at_index",
          "sex_at_birth", "ajcc_pathologic_stage")
bulk <- merge(bulk, coh[, keep], by = "case_submitter_id", all.x = TRUE,
              sort = FALSE)
bulk <- bulk[order(bulk$cohort_order), ]
stopifnot(nrow(bulk) == 1037L, !any(is.na(bulk$os_event)))

# Chemotherapy, A1 rule, derived from the same locked treatment table used to
# build input_200 (validated 200/200 against input_200$chemotherapy).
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
bulk$chemotherapy <- ifelse(bulk$case_submitter_id %in% chemo_yes, "Yes",
                            ifelse(bulk$case_submitter_id %in% chemo_unk, "Missing",
                                   ifelse(bulk$case_submitter_id %in% any_rec,
                                          "No", "Missing")))
bulk$age <- as.numeric(bulk$age_at_index)
bulk$sex <- droplevels(normalize_sex(bulk$sex_at_birth))
bulk$stage <- droplevels(normalize_stage(bulk$ajcc_pathologic_stage))
bulk$chemotherapy <- droplevels(normalize_chemo(bulk$chemotherapy))
bulk$sampling_weight <- 1

# S-A3.4 bulk P3 restricted to the 179 predicted-panel genes.
b179 <- read.csv(file.path(PANEL_DIR, "bulk_P3_179genes_1037.csv"),
                 stringsAsFactors = FALSE)
bulk$P3_179_z <- b179$P3_179_z[match(bulk$case_submitter_id,
                                     b179$case_submitter_id)]
stopifnot(!any(is.na(bulk$P3_179_z)))

# Predicted RNA: input_200 already carries the locked OS + covariates.
inp <- read.csv(file.path(STATS_DIR, "input_200.csv"), stringsAsFactors = FALSE)
pred <- read.csv(file.path(PANEL_DIR, "predicted_panel_scores_200.csv"),
                 stringsAsFactors = FALSE, check.names = FALSE)
wz <- read.csv(file.path(PANEL_DIR, "panel_scores_weightedz_200.csv"),
               stringsAsFactors = FALSE, check.names = FALSE)
stopifnot(nrow(inp) == 200L, nrow(pred) == 200L, nrow(wz) == 200L)

d <- inp
for (v in c("P1_tumor", "P2_tumor", "P3_tumor", "P1_all", "P2_all", "P3_all",
            "P1_tumor_z", "P2_tumor_z", "P3_tumor_z",
            "sd_reference_P1_tumor", "sd_reference_P2_tumor",
            "sd_reference_P3_tumor", "sd_reference_P1_all",
            "sd_reference_P2_all", "sd_reference_P3_all")) {
  d[[v]] <- pred[[v]][match(d$case_submitter_id, pred$case_submitter_id)]
}
for (v in c("P1_tumor_wz", "P2_tumor_wz", "P3_tumor_wz")) {
  d[[v]] <- wz[[v]][match(d$case_submitter_id, wz$case_submitter_id)]
}
stopifnot(!any(is.na(d$P1_tumor)), !any(is.na(d$P1_tumor_wz)))

d$sampling_weight <- ifelse(d$os_event == 1L, 1, W_CENSORED)
d$age <- as.numeric(d$age)
d$sex <- droplevels(normalize_sex(d$sex))
d$stage <- droplevels(normalize_stage(d$stage))
d$chemotherapy <- droplevels(normalize_chemo(d$chemotherapy))

# Locked predicted scores scaled by the Prentice-weighted SD (SAP A3 5.3/5.5).
sd_const <- list()
for (p in c("P1", "P2", "P3")) {
  for (tissue in c("tumor", "all")) {
    raw <- d[[paste0(p, "_", tissue)]]
    s <- sd_weighted(raw, d$sampling_weight)
    sd_const[[paste0(p, "_", tissue)]] <- s
    d[[paste0(p, "_", tissue, "_sdw")]] <- s
    d[[paste0(p, "_", tissue, "_primz")]] <- raw / s
  }
  raw <- d[[paste0(p, "_tumor_wz")]]
  s <- sd_weighted(raw, d$sampling_weight)
  sd_const[[paste0(p, "_tumor_wz")]] <- s
  d[[paste0(p, "_tumor_wz_z")]] <- raw / s
}

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

message("Fitting locked panel models ...")
all_res <- list()
all_ci <- list()
diag_rows <- list()

add_block <- function(...) {
  out <- run_block(...)
  all_res[[length(all_res) + 1L]] <<- out$results
  all_ci[[length(all_ci) + 1L]] <<- out$cindex
  # Schoenfeld diagnostics for the adjusted model
  fm <- out$fit_adjusted
  zph <- tryCatch(survival::cox.zph(fm), error = function(e) NULL)
  if (!is.null(zph)) {
    tb <- zph$table
    diag_rows[[length(diag_rows) + 1L]] <<- data.frame(
      analysis_id = out$results$analysis_id[1],
      panel = out$results$panel[1],
      term = rownames(tb),
      chisq = tb[, "chisq"], df = tb[, "df"], p = tb[, "p"],
      stringsAsFactors = FALSE)
  }
  invisible(out)
}

# --- Bulk positive control, full 1,037 -------------------------------------
for (p in c("P1", "P2", "P3")) {
  sd_used <- unique(bulk[[paste0("sd_reference_", p)]])[1]
  add_block(
    analysis_id = "bulk_primary",
    analysis_label = "Bulk positive control (n=1,037)",
    panel = p,
    df = make_frame(bulk, paste0(p, "_z"), adjusted = TRUE),
    weighted = FALSE, primary_se = "model", family = "bulk_primary",
    boot_B = 500L, seed = SEED_BASE + 100L + match(p, c("P1", "P2", "P3")),
    sd_used = sd_used,
    note = "Full eligible cohort; unweighted Cox; model-based SE."
  )
}

# --- Bulk S-A3.3: strict 01A only ------------------------------------------
bulk_01a <- bulk[bulk$mapping_rule == "01A_exact", ]
for (p in c("P1", "P2", "P3")) {
  add_block(
    analysis_id = "bulk_01A_only",
    analysis_label = "Sensitivity S-A3.3: bulk strict 01A (n=1,023)",
    panel = p,
    df = make_frame(bulk_01a, paste0(p, "_z"), adjusted = TRUE),
    weighted = FALSE, primary_se = "model", family = NA_character_,
    boot_B = 200L, seed = SEED_BASE + 200L + match(p, c("P1", "P2", "P3")),
    sd_used = unique(bulk[[paste0("sd_reference_", p)]])[1],
    note = "Excludes 14 01B fallback cases; locked 1,037-case score scaling.",
    include_unadjusted = FALSE
  )
}

# --- Bulk S-A3.4: P3 restricted to 179 predicted-panel genes ----------------
add_block(
  analysis_id = "bulk_P3_179genes",
  analysis_label = "Sensitivity S-A3.4: bulk P3, 179 genes (n=1,037)",
  panel = "P3",
  df = make_frame(bulk, "P3_179_z", adjusted = TRUE),
  weighted = FALSE, primary_se = "model", family = NA_character_,
  boot_B = 200L, seed = SEED_BASE + 300L,
  sd_used = stats::sd(b179$P3_179),
  note = "P3 restricted to the 179 genes present in STPath; own SD scaling.",
  include_unadjusted = FALSE
)

# --- Predicted RNA primary (tumor-only, Prentice-weighted) -----------------
for (p in c("P1", "P2", "P3")) {
  add_block(
    analysis_id = "predicted_tumor_primary",
    analysis_label = "Predicted RNA primary: tumor-only (n=200)",
    panel = p,
    df = make_frame(d, paste0(p, "_tumor_primz"), adjusted = TRUE),
    weighted = TRUE, primary_se = "robust", family = "predicted_primary",
    boot_B = 500L, seed = SEED_BASE + 400L + match(p, c("P1", "P2", "P3")),
    sd_used = sd_const[[paste0(p, "_tumor")]],
    note = "Prentice-weighted Cox; robust subject-level sandwich SE (approximation, not Barlow/Self)."
  )
}

# --- Predicted RNA unweighted sensitivity ----------------------------------
for (p in c("P1", "P2", "P3")) {
  add_block(
    analysis_id = "predicted_tumor_unweighted",
    analysis_label = "Sensitivity: predicted tumor-only, unweighted Cox (n=200)",
    panel = p,
    df = make_frame(d, paste0(p, "_tumor_primz"), adjusted = TRUE),
    weighted = FALSE, primary_se = "model",
    family = "predicted_unweighted_sensitivity",
    boot_B = 200L, seed = SEED_BASE + 500L + match(p, c("P1", "P2", "P3")),
    sd_used = sd_const[[paste0(p, "_tumor")]],
    note = "Unweighted Cox on the 200-case event-enriched cohort; design-effect sensitivity only.",
    include_unadjusted = FALSE
  )
}

# --- Predicted RNA whole-tissue sensitivity --------------------------------
for (p in c("P1", "P2", "P3")) {
  add_block(
    analysis_id = "predicted_whole_tissue",
    analysis_label = "Sensitivity S-A3.1: predicted whole tissue (n=200)",
    panel = p,
    df = make_frame(d, paste0(p, "_all_primz"), adjusted = TRUE),
    weighted = TRUE, primary_se = "robust",
    family = "predicted_whole_tissue_sensitivity",
    boot_B = 500L, seed = SEED_BASE + 600L + match(p, c("P1", "P2", "P3")),
    sd_used = sd_const[[paste0(p, "_all")]],
    note = "All retained STPath spots; Prentice-weighted Cox; descriptive sensitivity."
  )
}

# --- S-A3.5: unweighted SD scaling instead of SD_w -------------------------
for (p in c("P1", "P2", "P3")) {
  add_block(
    analysis_id = "predicted_unweighted_SD",
    analysis_label = "Sensitivity S-A3.5: unweighted SD scaling (n=200)",
    panel = p,
    df = make_frame(d, paste0(p, "_tumor_z"), adjusted = TRUE),
    weighted = TRUE, primary_se = "robust", family = NA_character_,
    boot_B = 0L, seed = SEED_BASE + 700L + match(p, c("P1", "P2", "P3")),
    sd_used = unique(d[[paste0("sd_reference_", p, "_tumor")]])[1],
    note = "Locked score divided by unweighted SD; same ranking as primary.",
    include_unadjusted = FALSE
  )
}

# --- S-A3.2: Prentice-weighted per-gene z-score construction ---------------
for (p in c("P1", "P2", "P3")) {
  add_block(
    analysis_id = "predicted_weighted_z",
    analysis_label = "Sensitivity S-A3.2: weighted per-gene z (n=200)",
    panel = p,
    df = make_frame(d, paste0(p, "_tumor_wz_z"), adjusted = TRUE),
    weighted = TRUE, primary_se = "robust",
    family = "predicted_weightedz_sensitivity",
    boot_B = 200L, seed = SEED_BASE + 800L + match(p, c("P1", "P2", "P3")),
    sd_used = sd_const[[paste0(p, "_tumor_wz")]],
    note = "Per-gene mean/SD recomputed with Prentice weights, then mean of gene z.",
    include_unadjusted = FALSE
  )
}

# --- S-A3.6: complete-case covariates --------------------------------------
d_cc <- d[d$stage != "Missing", ]
bulk_cc <- bulk[bulk$stage != "Missing", ]
for (p in c("P1", "P2", "P3")) {
  add_block(
    analysis_id = "predicted_complete_case",
    analysis_label = "Sensitivity S-A3.6: predicted complete-case (n=190)",
    panel = p,
    df = make_frame(d_cc, paste0(p, "_tumor_primz"), adjusted = TRUE),
    weighted = TRUE, primary_se = "robust", family = NA_character_,
    boot_B = 0L, seed = SEED_BASE + 900L + match(p, c("P1", "P2", "P3")),
    sd_used = sd_const[[paste0(p, "_tumor")]],
    note = "Excludes 10 cases with missing/Stage X stage; MI not implemented/locked before outcome.",
    include_unadjusted = FALSE
  )
}
for (p in c("P1", "P2", "P3")) {
  add_block(
    analysis_id = "bulk_complete_case",
    analysis_label = "Sensitivity S-A3.6: bulk complete-case (n=1,015)",
    panel = p,
    df = make_frame(bulk_cc, paste0(p, "_z"), adjusted = TRUE),
    weighted = FALSE, primary_se = "model", family = NA_character_,
    boot_B = 0L, seed = SEED_BASE + 950L + match(p, c("P1", "P2", "P3")),
    sd_used = unique(bulk[[paste0("sd_reference_", p)]])[1],
    note = "Excludes 22 cases with missing/Stage X stage; MI not implemented/locked before outcome.",
    include_unadjusted = FALSE
  )
}

# ---------------------------------------------------------------------------
# Assemble results, BH, direction labels
# ---------------------------------------------------------------------------

res <- do.call(rbind, all_res)
ci <- do.call(rbind, all_ci)
rownames(res) <- NULL
rownames(ci) <- NULL

# Diagnostic only (not a panel effect estimate): C-index of the covariate-only
# model, used in the report to show how much discrimination the panel score
# adds beyond age, sex, stage and chemotherapy.
cov_diag <- list()
for (aid in c("bulk_primary", "predicted_tumor_primary")) {
  if (aid == "bulk_primary") {
    df0 <- make_frame(bulk, "P1_z", adjusted = TRUE)
    weighted0 <- FALSE
    label0 <- "Bulk positive-control cohort"
  } else {
    df0 <- make_frame(d, "P1_tumor_primz", adjusted = TRUE)
    weighted0 <- TRUE
    label0 <- "Predicted tumour-only cohort"
  }
  df0$model_formula <- "Surv(os_time_days, os_event) ~ age_c + sex + stage + chemotherapy"
  fit0 <- fit_pair(df0, weighted0, robust = FALSE)
  cov_diag[[length(cov_diag) + 1L]] <- data.frame(
    analysis_id = aid, analysis_label = label0,
    covariates = "age_c+sex+stage+chemotherapy",
    n = nrow(df0), events = sum(df0$os_event == 1L),
    weighting = if (weighted0) "prentice" else "unweighted",
    cindex = weighted_cindex(df0, fit0$model, weighted = weighted0),
    note = "Diagnostic covariate-only C-index; no panel score in the model.",
    stringsAsFactors = FALSE)
}
cov_diag <- do.call(rbind, cov_diag)
write.csv(cov_diag, file.path(PANEL_DIR, "panel_cindex_covariate_only.csv"),
          row.names = FALSE)

res$q_bh <- NA_real_
for (fam in unique(stats::na.omit(res$family))) {
  idx <- which(res$family == fam & !is.na(res$family) & res$model == "adjusted")
  if (length(idx) > 0L) res$q_bh[idx] <- stats::p.adjust(res$p[idx], method = "BH")
}

res$direction_expected <- "HR>1 per 1 SD"
res$direction_status <- mapply(classify_direction, res$hr, res$ci_low,
                               res$ci_high, res$q_bh)
res$positive_ci_excludes_1 <- is.finite(res$ci_low) & res$ci_low > 1
res$direction_inconsistent <- is.finite(res$ci_high) & res$ci_high < 1

# ---------------------------------------------------------------------------
# S-A3.7: time-varying coefficient for score where PH is violated
# ---------------------------------------------------------------------------

message("PH diagnostics and time-varying sensitivity ...")
diag <- do.call(rbind, diag_rows)
rownames(diag) <- NULL

tv_rows <- list()
primary_blocks <- unique(res[res$analysis_id %in% c("bulk_primary",
                                                    "predicted_tumor_primary"),
                             c("analysis_id", "panel")])
for (i in seq_len(nrow(primary_blocks))) {
  aid <- primary_blocks$analysis_id[i]
  pnl <- primary_blocks$panel[i]
  if (aid == "bulk_primary") {
    df <- make_frame(bulk, paste0(pnl, "_z"), adjusted = TRUE)
    weighted <- FALSE
  } else {
    df <- make_frame(d, paste0(pnl, "_tumor_primz"), adjusted = TRUE)
    weighted <- TRUE
  }
  dsub <- diag[diag$analysis_id == aid & diag$panel == pnl, ]
  p_score <- dsub$p[dsub$term == "score_z"]
  p_global <- dsub$p[dsub$term == "GLOBAL"]
  if (length(p_score) == 0L) p_score <- NA_real_
  if (length(p_global) == 0L) p_global <- NA_real_
  if ((is.finite(p_score) && p_score < 0.05) ||
      (is.finite(p_global) && p_global < 0.05)) {
    covars <- df$covariates_used[1]
    rhs <- paste(c("score_z", "tt(score_z)",
                   if (nzchar(covars)) strsplit(covars, "\\+")[[1]]),
                 collapse = " + ")
    f <- stats::as.formula(paste("Surv(os_time_days, os_event) ~", rhs))
    tv <- tryCatch({
      if (weighted) {
        survival::coxph(f, data = df, weights = sampling_weight, ties = "efron",
                        tt = function(x, t, ...) x * log(t))
      } else {
        survival::coxph(f, data = df, ties = "efron",
                        tt = function(x, t, ...) x * log(t))
      }
    }, error = function(e) NULL)
    if (!is.null(tv)) {
      cf <- summary(tv)$coefficients
      rn <- "tt(score_z)"
      if (rn %in% rownames(cf)) {
        b <- cf[rn, "coef"]
        se <- cf[rn, "se(coef)"]
        bmain <- cf["score_z", "coef"]
        tv_rows[[length(tv_rows) + 1L]] <- data.frame(
          analysis_id = aid, panel = pnl,
          ph_score_p = p_score, ph_global_p = p_global,
          gamma_tt = b, se_tt = se, p_interaction = 2 * pnorm(-abs(b / se)),
          hr_1y = exp(bmain + b * log(365.25)),
          hr_5y = exp(bmain + b * log(5 * 365.25)),
          note = "tt(score_z) = score_z * log(days); interaction test.",
          stringsAsFactors = FALSE)
      }
    }
  }
}
tv <- if (length(tv_rows) > 0L) do.call(rbind, tv_rows) else data.frame()

# ---------------------------------------------------------------------------
# Write tables
# ---------------------------------------------------------------------------

write.csv(res, file.path(PANEL_DIR, "panel_cox_results.csv"), row.names = FALSE)
write.csv(ci, file.path(PANEL_DIR, "panel_cindex.csv"), row.names = FALSE)
write.csv(diag, file.path(PANEL_DIR, "panel_model_diagnostics.csv"),
          row.names = FALSE)
write.csv(tv, file.path(PANEL_DIR, "panel_timevarying.csv"), row.names = FALSE)

# ---------------------------------------------------------------------------
# Forest plot
# ---------------------------------------------------------------------------

fp_ids <- c("bulk_primary", "predicted_tumor_primary",
            "predicted_whole_tissue", "predicted_tumor_unweighted")
fp <- res[res$model == "adjusted" & res$analysis_id %in% fp_ids, ]
fp$analysis_label <- factor(fp$analysis_label,
                            levels = c("Bulk positive control (n=1,037)",
                                       "Predicted RNA primary: tumor-only (n=200)",
                                       "Sensitivity S-A3.1: predicted whole tissue (n=200)",
                                       "Sensitivity: predicted tumor-only, unweighted Cox (n=200)"))
fp$panel <- factor(fp$panel, levels = c("P1", "P2", "P3"))
fp$sig <- ifelse(fp$ci_low > 1, "CI excludes 1 (HR>1)",
                 ifelse(fp$ci_high < 1, "CI excludes 1 (HR<1)",
                        "CI includes 1"))
fp$sig <- factor(fp$sig, levels = c("CI excludes 1 (HR>1)", "CI includes 1",
                                    "CI excludes 1 (HR<1)"))

p_forest <- ggplot(fp, aes(x = hr, y = panel)) +
  geom_vline(xintercept = 1, linetype = "dashed", colour = "grey45") +
  geom_pointrange(aes(xmin = ci_low, xmax = ci_high, colour = sig),
                  size = 0.45) +
  facet_grid(analysis_label ~ ., scales = "free_y", space = "free_y") +
  scale_x_log10() +
  scale_colour_manual(values = c("CI excludes 1 (HR>1)" = "#0072B2",
                                 "CI includes 1" = "#666666",
                                 "CI excludes 1 (HR<1)" = "#D55E00"),
                      drop = FALSE, name = NULL) +
  labs(x = "Hazard ratio per 1 SD (95% CI)", y = NULL,
       title = "Locked P1/P2/P3 panel Cox models",
       subtitle = "Adjusted for age, sex, stage and chemotherapy; all three panels shown") +
  theme_bw(base_size = 10) +
  theme(strip.text.y = element_text(angle = 0, hjust = 0, size = 9),
        legend.position = "bottom",
        panel.grid.minor = element_blank())

ggsave(file.path(PANEL_DIR, "panel_forest.pdf"), p_forest,
       width = 8.2, height = 6.0, device = cairo_pdf)
ggsave(file.path(PANEL_DIR, "panel_forest.png"), p_forest,
       width = 8.2, height = 6.0, dpi = 300)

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
  sap = file.path(PANEL_DIR, "SAP_A3_published_proliferation_panel.md"),
  registry = file.path(PANEL_DIR, "signature_registry_panel.tsv"),
  analysis_script = file.path(PANEL_DIR, "scripts_panel/panel_cox_analysis.R"),
  analysis_script_sha256 = sha256(file.path(PANEL_DIR, "scripts_panel/panel_cox_analysis.R")),
  report_script = file.path(PANEL_DIR, "scripts_panel/make_panel_report.py"),
  report_script_sha256 = sha256(file.path(PANEL_DIR, "scripts_panel/make_panel_report.py")),
  bulk_scores = file.path(PANEL_DIR, "bulk_panel_scores_1037.csv"),
  predicted_scores = file.path(PANEL_DIR, "predicted_panel_scores_200.csv"),
  input_200 = file.path(STATS_DIR, "input_200.csv"),
  weight_censored = W_CENSORED,
  seeds = list(bootstrap_base = SEED_BASE),
  model = "Cox PH, Efron ties; bulk unweighted model-based SE; predicted Prentice-weighted robust subject-level sandwich SE",
  n_bulk = nrow(bulk), events_bulk = sum(bulk$os_event == 1L),
  n_predicted = nrow(d), events_predicted = sum(d$os_event == 1L),
  sd_constants = sd_const,
  input_sha256 = list(
    sap = sha256(file.path(PANEL_DIR, "SAP_A3_published_proliferation_panel.md")),
    registry = sha256(file.path(PANEL_DIR, "signature_registry_panel.tsv")),
    bulk_scores_1037 = sha256(file.path(PANEL_DIR, "bulk_panel_scores_1037.csv")),
    predicted_scores_200 = sha256(file.path(PANEL_DIR, "predicted_panel_scores_200.csv")),
    input_200 = sha256(file.path(STATS_DIR, "input_200.csv")),
    treatments = sha256(TREATMENTS),
    bulk_p3_179 = sha256(file.path(PANEL_DIR, "bulk_P3_179genes_1037.csv")),
    weightedz_scores = sha256(file.path(PANEL_DIR, "panel_scores_weightedz_200.csv"))
  )
)
if (requireNamespace("jsonlite", quietly = TRUE)) {
  writeLines(jsonlite::toJSON(meta, auto_unbox = TRUE, pretty = TRUE,
                              digits = NA),
             file.path(PANEL_DIR, "panel_run_metadata.json"))
} else {
  writeLines(capture.output(str(meta)),
             file.path(PANEL_DIR, "panel_run_metadata.json"))
}

message("Done. Results: ", nrow(res), " rows; C-index: ", nrow(ci), " rows.")

# Print a compact console summary for the run log.
show <- res[res$model == "adjusted" &
              res$analysis_id %in% c("bulk_primary", "predicted_tumor_primary",
                                     "predicted_whole_tissue"), ]
for (i in seq_len(nrow(show))) {
  cat(sprintf("%-34s %s HR=%.3f (%.3f-%.3f) p=%.4g q=%s %s\n",
              show$analysis_id[i], show$panel[i], show$hr[i], show$ci_low[i],
              show$ci_high[i], show$p[i],
              ifelse(is.na(show$q_bh[i]), "NA", sprintf("%.4g", show$q_bh[i])),
              show$direction_status[i]))
}
