#!/usr/bin/env Rscript
# R2.5 SAP Amendment A9 - locked immune-region RNA panel Cox and measurement analysis
#
# Predicted RNA : 200-case TCGA-BRCA case-cohort, Prentice-weighted Cox
#                 (weights 1 for events, 892/55 for censored), adjusted for
#                 age + sex + stage + chemotherapy, HR per 1 SD (135 evaluable
#                 cases, 100 events; VTCN1 and HLA-B absent from the STPath panel).
# Bulk RNA      : 1,037 eligible TCGA-BRCA cases, unweighted Cox, same
#                 covariates, HR per 1 SD (z reference 1,037).
# Measurement   : Spearman predicted vs bulk in the evaluable 200-case overlap.
#
# All definitions follow the locked SAP A9 and immune_rna_registry.tsv.
# No gene selection, no cutoff, no 0.5 threshold, no outcome-driven change.
#
# Outputs (immune_rna_panel/):
#   predicted_immune_cox.csv
#   bulk_immune_cox.csv
#   immune_concordance.csv
#   immune_cox_analysis_metadata.json
#   figures/predicted_immune_cox_forest.pdf / .png
#   figures/bulk_immune_cox_forest.pdf / .png
#   figures/immune_cox_forest_combined.pdf / .png
#   figures/immune_measurement_scatter.pdf / .png

suppressPackageStartupMessages(library(survival))
suppressPackageStartupMessages(library(ggplot2))
suppressPackageStartupMessages(library(jsonlite))

BASE      <- "/path/to/histoviriomics/analysis/R2.5_validation"
PANEL_DIR <- file.path(BASE, "immune_rna_panel")
STATS_DIR <- file.path(BASE, "stats")
TCGA_DIR  <- file.path(BASE, "tcga_pilot")
FIG_DIR   <- file.path(PANEL_DIR, "figures")
TREATMENTS <- "/path/to/tcga/tcga/meta/treatments_long.tsv"

dir.create(FIG_DIR, showWarnings = FALSE, recursive = TRUE)

# Definitions only; main() in casecohort_stats.R is guarded by sys.nframe().
source(file.path(STATS_DIR, "casecohort_stats.R"))

W_CENSORED <- 892 / 55
SEED_A9    <- 20261121L

sha256 <- function(path) {
  out <- system2("sha256sum", args = path, stdout = TRUE, stderr = FALSE)
  if (!length(out)) return(NA_character_)
  strsplit(out[1], "[[:space:]]+")[[1]][1]
}

# ---------------------------------------------------------------------------
# Inputs and expression-lock verification (no outcome columns used below here)
# ---------------------------------------------------------------------------

message("Reading locked inputs ...")

registry <- read.delim(file.path(PANEL_DIR, "immune_rna_registry.tsv"),
                       stringsAsFactors = FALSE, check.names = FALSE)
genes <- registry$gene
stopifnot(nrow(registry) == 36L, length(unique(genes)) == 36L,
          identical(genes[1], "CD274"), identical(genes[36], "PRF1"))

pred_long <- read.csv(file.path(PANEL_DIR, "predicted_immune_rna_200.csv"),
                      stringsAsFactors = FALSE, check.names = FALSE)
bulk1037  <- read.csv(file.path(PANEL_DIR, "bulk_immune_rna_1037.csv"),
                      stringsAsFactors = FALSE, check.names = FALSE)
bulk200   <- read.csv(file.path(PANEL_DIR, "bulk_immune_rna_200.csv"),
                      stringsAsFactors = FALSE, check.names = FALSE)
input200  <- read.csv(file.path(STATS_DIR, "input_200.csv"),
                      stringsAsFactors = FALSE, check.names = FALSE)
cohort1037 <- read.csv(file.path(TCGA_DIR, "cohort_200_all_eligible.csv"),
                       stringsAsFactors = FALSE, check.names = FALSE)
selection <- read.csv(file.path(BASE, "production_200", "leftmost_crops",
                                "leftmost_selection.csv"),
                      stringsAsFactors = FALSE, check.names = FALSE)

stopifnot(nrow(pred_long) == 7200L, nrow(bulk1037) == 1037L,
          nrow(bulk200) == 200L, nrow(input200) == 200L,
          nrow(cohort1037) == 1037L, nrow(selection) == 200L)
stopifnot(all(paste0(genes, "_log2TPM") %in% names(bulk1037)),
          all(paste0(genes, "_z") %in% names(bulk1037)),
          all(paste0(genes, "_log2TPM") %in% names(bulk200)),
          all(paste0(genes, "_z") %in% names(bulk200)))
stopifnot(all(c("case", "slide", "component", "gene", "n_spots", "median",
                "z", "estimable") %in% names(pred_long)))
stopifnot(identical(unique(pred_long$gene), genes))
stopifnot(all(table(pred_long$gene) == 200L))
stopifnot(identical(unique(pred_long$case), selection$case_submitter_id))

# Predicted expression matrix: one row per case (leftmost-selection order),
# one column per registry gene, in registry order.
cases <- selection$case_submitter_id
pred_x   <- matrix(NA_real_, nrow = length(cases), ncol = length(genes),
                   dimnames = list(cases, genes))
pred_z   <- pred_x
pred_nsp <- matrix(NA_integer_, nrow = length(cases), ncol = length(genes),
                   dimnames = list(cases, genes))
for (j in seq_along(genes)) {
  g <- pred_long[pred_long$gene == genes[j], ]
  idx <- match(g$case, cases)
  stopifnot(!anyNA(idx), length(idx) == length(cases))
  est <- g$estimable == "yes"
  pred_x[idx[est], j]   <- suppressWarnings(as.numeric(g$median[est]))
  pred_z[idx[est], j]   <- suppressWarnings(as.numeric(g$z[est]))
  pred_nsp[idx, j]      <- suppressWarnings(as.integer(g$n_spots))
}
pred_estimable <- is.finite(pred_z)

n_per_gene <- colSums(pred_estimable)
stopifnot(all(n_per_gene[!(genes %in% c("VTCN1", "HLA-B"))] == 135L),
          all(n_per_gene[genes %in% c("VTCN1", "HLA-B")] == 0L))

# Verify the locked predicted z-scores (mean 0, SD 1, ddof = 1).
pred_z_check <- do.call(rbind, lapply(genes, function(g) {
  z <- pred_z[pred_estimable[, g], g]
  data.frame(gene = g, n = length(z),
             mean_z = if (length(z)) mean(z) else NA_real_,
             sd_z = if (length(z) > 1L) stats::sd(z) else NA_real_,
             min_z = if (length(z)) min(z) else NA_real_,
             max_z = if (length(z)) max(z) else NA_real_,
             stringsAsFactors = FALSE)
}))
okz <- pred_z_check$n == 135L
stopifnot(max(abs(pred_z_check$mean_z[okz])) < 1e-8,
          max(abs(pred_z_check$sd_z[okz] - 1)) < 1e-6)

# Bulk expression: finite 1,037 x 36 matrix, locked z reference.
bulk_mat <- as.matrix(bulk1037[, paste0(genes, "_log2TPM")])
bulk_z   <- as.matrix(bulk1037[, paste0(genes, "_z")])
stopifnot(identical(dim(bulk_mat), c(1037L, 36L)),
          sum(!is.finite(bulk_mat)) == 0L, sum(!is.finite(bulk_z)) == 0L,
          all(bulk1037$z_reference == "eligible_1037"),
          all(bulk1037$z_reference_n == 1037L))

bulk_z_check <- do.call(rbind, lapply(genes, function(g) {
  z <- bulk_z[, paste0(g, "_z")]
  data.frame(gene = g, n = length(z), mean_z = mean(z), sd_z = stats::sd(z),
             min_log2tpm = min(bulk_mat[, paste0(g, "_log2TPM")]),
             max_log2tpm = max(bulk_mat[, paste0(g, "_log2TPM")]),
             stringsAsFactors = FALSE)
}))
stopifnot(max(abs(bulk_z_check$mean_z)) < 1e-6,
          max(abs(bulk_z_check$sd_z - 1)) < 1e-5)

# The 200-case bulk file is an exact subset of the 1,037-case file.
stopifnot(setequal(bulk200$case_submitter_id, input200$case_submitter_id))
bulk200 <- bulk200[match(input200$case_submitter_id, bulk200$case_submitter_id), ]
stopifnot(identical(bulk200$case_submitter_id, input200$case_submitter_id),
          all(bulk200$in_casecohort_200 == 1L))
max_z_subset_diff <- max(abs(
  as.matrix(bulk200[, paste0(genes, "_z")]) -
    bulk_z[match(bulk200$case_submitter_id, bulk1037$case_submitter_id), ,
           drop = FALSE]))
stopifnot(max_z_subset_diff < 1e-12)

message("Expression lock verified: predicted 135/200 evaluable per present gene; ",
        "bulk 1,037 x 36 complete.")

# ---------------------------------------------------------------------------
# Measurement concordance (expression-only; computed before any OS merge)
# ---------------------------------------------------------------------------

message("Computing predicted-vs-bulk Spearman concordance ...")

conc_rows <- vector("list", length(genes))
for (j in seq_along(genes)) {
  g <- genes[j]
  rd <- registry[registry$gene == g, ]
  pv <- pred_x[, g]
  bv <- bulk200[[paste0(g, "_log2TPM")]]
  ok <- is.finite(pv) & is.finite(bv)
  n <- sum(ok)
  if (n >= 4L && stats::sd(pv[ok]) > 0 && stats::sd(bv[ok]) > 0) {
    ct <- suppressWarnings(stats::cor.test(pv[ok], bv[ok], method = "spearman",
                                           exact = TRUE, conf.level = 0.95))
    rho <- unname(ct$estimate); pval <- ct$p.value
    zz <- atanh(rho); sez <- 1 / sqrt(n - 3)
    lo <- tanh(zz - stats::qnorm(0.975) * sez)
    hi <- tanh(zz + stats::qnorm(0.975) * sez)
    ci_method <- "Fisher z (n-3); p from cor.test AS 89 exact"
  } else {
    rho <- NA_real_; pval <- NA_real_; lo <- NA_real_; hi <- NA_real_
    ci_method <- NA_character_
  }
  conc_rows[[j]] <- data.frame(
    gene = g, category = rd$category, expected_direction = rd$expected_direction,
    predicted_estimable = if (n_per_gene[g] > 0L) "yes" else "no",
    n_predicted = sum(is.finite(pv)), n_bulk = sum(is.finite(bv)), n_pairs = n,
    spearman_rho = rho, ci_low = lo, ci_high = hi, p_value = pval,
    ci_method = ci_method,
    stringsAsFactors = FALSE)
}
conc <- do.call(rbind, conc_rows)
rownames(conc) <- NULL
stopifnot(nrow(conc) == 36L,
          all(conc$n_pairs[conc$predicted_estimable == "yes"] == 135L),
          all(conc$n_pairs[conc$predicted_estimable == "no"] == 0L))

# ---------------------------------------------------------------------------
# Analysis frames (OS merge happens only after the measurement table exists)
# ---------------------------------------------------------------------------

message("Preparing outcome analysis frames ...")

# --- Predicted case-cohort ---------------------------------------------------
d_pred <- input200
d_pred$sampling_weight <- ifelse(d_pred$os_event == 1L, 1, W_CENSORED)
d_pred$age <- suppressWarnings(as.numeric(d_pred$age))
d_pred$sex <- droplevels(normalize_sex(d_pred$sex))
d_pred$stage <- droplevels(normalize_stage(d_pred$stage))
d_pred$chemotherapy <- droplevels(normalize_chemo(d_pred$chemotherapy))
d_pred$case_submitter_id <- trimws(as.character(d_pred$case_submitter_id))
for (g in genes) {
  d_pred[[paste0(g, "_z")]] <- pred_z[match(d_pred$case_submitter_id, cases), g]
  d_pred[[paste0(g, "_x")]] <- pred_x[match(d_pred$case_submitter_id, cases), g]
}
stopifnot(sum(is.finite(d_pred[[paste0("CD274", "_z")]])) == 135L,
          sum(d_pred$os_event == 1L) == 145L,
          sum(d_pred$os_event == 0L) == 55L)

# --- Bulk 1,037 --------------------------------------------------------------
keep <- c("case_submitter_id", "os_time_days", "os_event", "age_at_index",
          "sex_at_birth", "ajcc_pathologic_stage")
stopifnot(!anyDuplicated(cohort1037$case_submitter_id),
          all(bulk1037$case_submitter_id %in% cohort1037$case_submitter_id))
bulk <- merge(bulk1037, cohort1037[, keep], by = "case_submitter_id",
              all.x = TRUE, sort = FALSE)
bulk <- bulk[order(bulk$cohort_order), ]
stopifnot(nrow(bulk) == 1037L, !any(is.na(bulk$os_event)),
          !any(is.na(bulk$os_time_days)),
          sum(bulk$os_event == 1L) == 145L)

# Chemotherapy: A1 rule from the locked treatment table (same rule as input_200).
tr <- read.delim(TREATMENTS, stringsAsFactors = FALSE, quote = "",
                 na.strings = c("", "NA"))
tt   <- tolower(trimws(ifelse(is.na(tr$treatment_type), "", tr$treatment_type)))
tc   <- tolower(trimws(ifelse(is.na(tr$tx_class), "", tr$tx_class)))
toth <- tolower(trimws(ifelse(is.na(tr$treatment_or_therapy), "",
                              tr$treatment_or_therapy)))
is_chemo  <- tt == "chemotherapy" | tc == "chemotherapy"
chemo_yes <- unique(tr$case_submitter_id[is_chemo & !is.na(toth) & toth == "yes"])
chemo_unk <- unique(tr$case_submitter_id[is_chemo & !is.na(toth) &
                                           !(toth %in% c("yes", "no"))])
any_rec   <- unique(tr$case_submitter_id)
bulk$chemotherapy <- ifelse(bulk$case_submitter_id %in% chemo_yes, "Yes",
                            ifelse(bulk$case_submitter_id %in% chemo_unk, "Missing",
                                   ifelse(bulk$case_submitter_id %in% any_rec,
                                          "No", "Missing")))
bulk$age <- suppressWarnings(as.numeric(bulk$age_at_index))
bulk$sex <- droplevels(normalize_sex(bulk$sex_at_birth))
bulk$stage <- droplevels(normalize_stage(bulk$ajcc_pathologic_stage))
bulk$chemotherapy <- droplevels(normalize_chemo(bulk$chemotherapy))
bulk$sampling_weight <- 1

# Validate the A1 chemotherapy derivation against input_200 (200/200).
chk <- merge(input200[, c("case_submitter_id", "chemotherapy")],
             bulk[, c("case_submitter_id", "chemotherapy")],
             by = "case_submitter_id", suffixes = c("_input", "_derived"))
chemo_agree <- sum(normalize_chemo(chk$chemotherapy_input) ==
                     normalize_chemo(chk$chemotherapy_derived))
stopifnot(chemo_agree == 200L)

# ---------------------------------------------------------------------------
# Model helpers (same implementation as the primary case-cohort / A8 analysis)
# ---------------------------------------------------------------------------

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
  if (sum(ok) < 10L) stop("fewer than 10 analysable rows for ", score_col)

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
  if (!is.finite(se) || se <= 0) return(NULL)
  zc <- stats::qnorm(0.975)
  iter_ok <- if (!is.null(fm$iter)) isTRUE(fm$iter[1] < 20) else TRUE
  separation <- (!iter_ok) || any(abs(cf) > 10) || any(!is.finite(cf))

  list(
    beta = beta,
    se_model = se_model,
    se_robust = se_robust,
    se_used = se,
    variance = if (use_robust) "robust_cluster (subject-level sandwich approximation)" else "model",
    hr = exp(beta),
    ci_low = exp(beta - zc * se),
    ci_high = exp(beta + zc * se),
    p = 2 * stats::pnorm(-abs(beta / se)),
    converged = iter_ok,
    separation = separation,
    max_abs_coef = max(abs(cf), na.rm = TRUE),
    coxph = fm
  )
}

classify_result <- function(hr, lo, hi, q, expected) {
  if (!is.finite(hr) || !is.finite(lo) || !is.finite(hi)) return("not estimable")
  excludes_1 <- (lo > 1) || (hi < 1)
  if (expected == "exploratory") {
    if (excludes_1) return("exploratory association")
    return("no evidence of association")
  }
  consistent <- if (expected == "HR<1") hr < 1 else hr > 1
  if (!excludes_1) return("no evidence of association")
  if (!consistent) return("direction-inconsistent")
  if (is.finite(q) && q <= 0.05) return("direction-consistent and BH-significant")
  "direction-consistent, nominally significant, not BH-significant"
}

cox_ph <- function(fit) {
  z <- tryCatch(survival::cox.zph(fit), error = function(e) NULL)
  if (is.null(z)) return(c(score = NA_real_, global = NA_real_))
  tb <- z$table
  score_p <- if ("score_z" %in% rownames(tb)) unname(tb["score_z", "p"]) else NA_real_
  global_p <- if ("GLOBAL" %in% rownames(tb)) unname(tb["GLOBAL", "p"]) else NA_real_
  c(score = score_p, global = global_p)
}

run_adjusted <- function(d, score_col, weighted, se_type, robust = TRUE,
                         unadjusted = TRUE, weight_override = NULL) {
  out <- list()
  dd <- d
  if (!is.null(weight_override)) dd$sampling_weight <- weight_override
  df <- tryCatch(make_frame(dd, score_col, adjusted = TRUE), error = function(e) NULL)
  if (is.null(df)) return(out)
  if (stats::sd(df$score_z) <= 0 || !is.finite(stats::sd(df$score_z))) return(out)

  fits <- tryCatch(fit_pair(df, weighted = weighted, robust = robust),
                   error = function(e) NULL)
  if (is.null(fits)) return(out)
  ex <- tryCatch(extract_fit(fits, primary_se = se_type), error = function(e) NULL)
  if (is.null(ex)) return(out)
  ex$n <- nrow(df)
  ex$events <- sum(df$os_event == 1L)
  ex$censored <- sum(df$os_event == 0L)
  out$adjusted <- ex

  if (unadjusted) {
    dfu <- make_frame(dd, score_col, adjusted = FALSE)
    fitsu <- tryCatch(fit_pair(dfu, weighted = weighted, robust = robust),
                      error = function(e) NULL)
    if (!is.null(fitsu)) {
      exu <- tryCatch(extract_fit(fitsu, primary_se = se_type), error = function(e) NULL)
      if (!is.null(exu)) {
        exu$n <- nrow(dfu)
        exu$events <- sum(dfu$os_event == 1L)
        out$unadjusted <- exu
      }
    }
  }
  out
}

# ---------------------------------------------------------------------------
# Predicted RNA Cox models
# ---------------------------------------------------------------------------

message("Fitting predicted RNA Cox models (Prentice-weighted) ...")

pred_rows <- vector("list", length(genes))
names(pred_rows) <- genes
for (j in seq_along(genes)) {
  g <- genes[j]
  rd <- registry[registry$gene == g, ]
  if (n_per_gene[g] == 0L) {
    pred_rows[[g]] <- data.frame(
      gene = g, category = rd$category, expected_direction = rd$expected_direction,
      in_predicted_panel = "no", estimable = "no",
      not_estimable_reason = "gene absent from STPath 15,414-gene panel; documented aliases also absent; no substitution",
      n = 0L, events = 0L, censored = 0L,
      stringsAsFactors = FALSE)
    next
  }
  res <- run_adjusted(d_pred, paste0(g, "_z"), weighted = TRUE,
                      se_type = "robust", robust = TRUE, unadjusted = TRUE)
  if (is.null(res$adjusted)) {
    pred_rows[[g]] <- data.frame(
      gene = g, category = rd$category, expected_direction = rd$expected_direction,
      in_predicted_panel = "yes", estimable = "no",
      not_estimable_reason = "model not estimable (no evaluable cases or zero variance)",
      n = 0L, events = 0L, censored = 0L,
      stringsAsFactors = FALSE)
    next
  }
  a <- res$adjusted; u <- res$unadjusted
  ph <- cox_ph(a$coxph)

  # S-A9.2: rescale to per 1 Prentice-weighted SD of z.
  zz <- d_pred[[paste0(g, "_z")]]
  xx <- d_pred[[paste0(g, "_x")]]
  ww <- d_pred$sampling_weight
  okw <- is.finite(zz) & is.finite(ww) & ww > 0
  mu_w <- sum(ww[okw] * zz[okw]) / sum(ww[okw])
  sd_w <- sqrt(sum(ww[okw] * (zz[okw] - mu_w)^2) / sum(ww[okw]))
  zc <- stats::qnorm(0.975)
  okx <- is.finite(xx) & is.finite(ww) & ww > 0
  sd_x <- stats::sd(xx[okx])
  mu_wx <- sum(ww[okx] * xx[okx]) / sum(ww[okx])
  sd_wx <- sqrt(sum(ww[okx] * (xx[okx] - mu_wx)^2) / sum(ww[okx]))

  # S-A9.1: unweighted Cox, same evaluable cases and covariates.
  unw <- run_adjusted(d_pred, paste0(g, "_z"), weighted = FALSE,
                      se_type = "robust", robust = TRUE, unadjusted = FALSE)$adjusted

  # S-A9.3: complete-case covariates, weighted model.
  cc <- d_pred[as.character(d_pred$stage) != "Missing" &
                 as.character(d_pred$sex) != "Missing" &
                 as.character(d_pred$chemotherapy) != "Missing" &
                 is.finite(d_pred$age), ]
  ccres <- run_adjusted(cc, paste0(g, "_z"), weighted = TRUE,
                        se_type = "robust", robust = TRUE, unadjusted = FALSE)$adjusted

  # S-A9.5: evaluable-subcohort censored weight 892 / n_evaluable_censored.
  n_eval_cens <- sum(d_pred$os_event == 0L &
                       is.finite(d_pred[[paste0(g, "_z")]]))
  w_alt <- ifelse(d_pred$os_event == 1L, 1, 892 / n_eval_cens)
  altres <- if (n_eval_cens > 0L) {
    run_adjusted(d_pred, paste0(g, "_z"), weighted = TRUE,
                 se_type = "robust", robust = TRUE, unadjusted = FALSE,
                 weight_override = w_alt)$adjusted
  } else NULL

  pred_rows[[g]] <- data.frame(
    gene = g, category = rd$category, expected_direction = rd$expected_direction,
    in_predicted_panel = "yes", estimable = "yes",
    not_estimable_reason = NA_character_,
    n = a$n, events = a$events, censored = a$censored,
    hr_unadjusted = u$hr, ci_low_unadjusted = u$ci_low,
    ci_high_unadjusted = u$ci_high, p_unadjusted = u$p,
    hr = a$hr, ci_low = a$ci_low, ci_high = a$ci_high, p = a$p,
    q_bh = NA_real_,
    se_model = a$se_model, se_robust = a$se_robust, se_primary = a$se_used,
    variance_type = a$variance,
    sd_expression = sd_x, sd_prentice_expression = sd_wx,
    hr_per_prentice_sd = exp(a$beta * sd_w),
    ci_low_per_prentice_sd = exp((a$beta - zc * a$se_used) * sd_w),
    ci_high_per_prentice_sd = exp((a$beta + zc * a$se_used) * sd_w),
    prentice_sd_z = sd_w,
    hr_unweighted_sensitivity = if (is.null(unw)) NA_real_ else unw$hr,
    ci_low_unweighted_sensitivity = if (is.null(unw)) NA_real_ else unw$ci_low,
    ci_high_unweighted_sensitivity = if (is.null(unw)) NA_real_ else unw$ci_high,
    p_unweighted_sensitivity = if (is.null(unw)) NA_real_ else unw$p,
    n_completecase = if (is.null(ccres)) NA_integer_ else ccres$n,
    hr_completecase = if (is.null(ccres)) NA_real_ else ccres$hr,
    ci_low_completecase = if (is.null(ccres)) NA_real_ else ccres$ci_low,
    ci_high_completecase = if (is.null(ccres)) NA_real_ else ccres$ci_high,
    p_completecase = if (is.null(ccres)) NA_real_ else ccres$p,
    n_evaluable_censored_sens = n_eval_cens,
    censored_weight_sensitivity = if (n_eval_cens > 0L) 892 / n_eval_cens else NA_real_,
    hr_evaluable_subcohort = if (is.null(altres)) NA_real_ else altres$hr,
    ci_low_evaluable_subcohort = if (is.null(altres)) NA_real_ else altres$ci_low,
    ci_high_evaluable_subcohort = if (is.null(altres)) NA_real_ else altres$ci_high,
    p_evaluable_subcohort = if (is.null(altres)) NA_real_ else altres$p,
    ph_score_p = unname(ph["score"]), ph_global_p = unname(ph["global"]),
    separation_flag = a$separation,
    converged = a$converged,
    stringsAsFactors = FALSE)
  message(sprintf("  %-8s n=%d events=%d HR=%.3f (%.3f-%.3f) p=%.4g",
                  g, a$n, a$events, a$hr, a$ci_low, a$ci_high, a$p))
}

pred_cols <- unique(unlist(lapply(pred_rows, names)))
pred_tab <- do.call(rbind, lapply(pred_rows, function(d) {
  for (cc in setdiff(pred_cols, names(d))) d[[cc]] <- NA
  d[, pred_cols, drop = FALSE]
}))
rownames(pred_tab) <- NULL
# BH family = 34 estimable predicted genes (VTCN1 and HLA-B have no p-value).
bh_idx <- which(is.finite(pred_tab$p))
pred_tab$q_bh[bh_idx] <- p.adjust(pred_tab$p[bh_idx], method = "BH")
# Transparency column: BH with the planned family size of 36 (absent genes still
# have no p-value). The SAP-locked primary q is q_bh (family 34).
pred_tab$q_bh_planned36 <- NA_real_
pred_tab$q_bh_planned36[bh_idx] <- p.adjust(pred_tab$p[bh_idx], method = "BH", n = 36)
pred_tab$direction_flag <- mapply(classify_result, pred_tab$hr, pred_tab$ci_low,
                                  pred_tab$ci_high, pred_tab$q_bh,
                                  pred_tab$expected_direction)
pred_tab$direction_flag[pred_tab$estimable == "no"] <- "not estimable"
pred_tab$bh_family_size <- length(bh_idx)
stopifnot(nrow(pred_tab) == 36L, length(bh_idx) == 34L,
          all(pred_tab$n[bh_idx] == 135L),
          all(pred_tab$events[bh_idx] == 100L))

# ---------------------------------------------------------------------------
# Bulk RNA Cox models
# ---------------------------------------------------------------------------

message("Fitting bulk RNA Cox models (unweighted) ...")

bulk_rows <- vector("list", length(genes))
names(bulk_rows) <- genes
bulk_01a <- bulk[bulk$mapping_rule == "01A_exact", ]
bulk_cc  <- bulk[as.character(bulk$stage) != "Missing" &
                   as.character(bulk$sex) != "Missing" &
                   as.character(bulk$chemotherapy) != "Missing" &
                   is.finite(bulk$age), ]

for (j in seq_along(genes)) {
  g <- genes[j]
  rd <- registry[registry$gene == g, ]
  res <- run_adjusted(bulk, paste0(g, "_z"), weighted = FALSE,
                      se_type = "model", robust = FALSE, unadjusted = TRUE)
  if (is.null(res$adjusted)) stop("bulk model failed for ", g)
  a <- res$adjusted; u <- res$unadjusted
  ph <- cox_ph(a$coxph)

  # S-A9 bulk sensitivity: strict 01A only.
  r01 <- run_adjusted(bulk_01a, paste0(g, "_z"), weighted = FALSE,
                      se_type = "model", robust = FALSE, unadjusted = FALSE)$adjusted
  # S-A9.3: complete-case covariates.
  rcc <- run_adjusted(bulk_cc, paste0(g, "_z"), weighted = FALSE,
                      se_type = "model", robust = FALSE, unadjusted = FALSE)$adjusted

  bulk_rows[[g]] <- data.frame(
    gene = g, category = rd$category, expected_direction = rd$expected_direction,
    n = a$n, events = a$events, censored = a$censored,
    hr_unadjusted = u$hr, ci_low_unadjusted = u$ci_low,
    ci_high_unadjusted = u$ci_high, p_unadjusted = u$p,
    hr = a$hr, ci_low = a$ci_low, ci_high = a$ci_high, p = a$p, q_bh = NA_real_,
    se_model = a$se_model, variance_type = "model",
    sd_expression = stats::sd(bulk[[paste0(g, "_log2TPM")]]),
    n_01A_only = if (is.null(r01)) NA_integer_ else r01$n,
    hr_01A_only = if (is.null(r01)) NA_real_ else r01$hr,
    ci_low_01A_only = if (is.null(r01)) NA_real_ else r01$ci_low,
    ci_high_01A_only = if (is.null(r01)) NA_real_ else r01$ci_high,
    p_01A_only = if (is.null(r01)) NA_real_ else r01$p,
    n_completecase = if (is.null(rcc)) NA_integer_ else rcc$n,
    hr_completecase = if (is.null(rcc)) NA_real_ else rcc$hr,
    ci_low_completecase = if (is.null(rcc)) NA_real_ else rcc$ci_low,
    ci_high_completecase = if (is.null(rcc)) NA_real_ else rcc$ci_high,
    p_completecase = if (is.null(rcc)) NA_real_ else rcc$p,
    ph_score_p = unname(ph["score"]), ph_global_p = unname(ph["global"]),
    separation_flag = a$separation, converged = a$converged,
    stringsAsFactors = FALSE)
  message(sprintf("  %-8s n=%d events=%d HR=%.3f (%.3f-%.3f) p=%.4g",
                  g, a$n, a$events, a$hr, a$ci_low, a$ci_high, a$p))
}

bulk_tab <- do.call(rbind, bulk_rows)
rownames(bulk_tab) <- NULL
bulk_tab$q_bh <- p.adjust(bulk_tab$p, method = "BH")
bulk_tab$direction_flag <- mapply(classify_result, bulk_tab$hr, bulk_tab$ci_low,
                                  bulk_tab$ci_high, bulk_tab$q_bh,
                                  bulk_tab$expected_direction)
bulk_tab$bh_family_size <- nrow(bulk_tab)
stopifnot(nrow(bulk_tab) == 36L, all(bulk_tab$n == 1037L),
          all(bulk_tab$events == 145L))

# ---------------------------------------------------------------------------
# Concordance flags: both BH, predicted BH only, bulk BH only, neither
# ---------------------------------------------------------------------------

message("Assigning cross-modality concordance flags ...")

conc$predicted_hr <- pred_tab$hr[match(conc$gene, pred_tab$gene)]
conc$predicted_p <- pred_tab$p[match(conc$gene, pred_tab$gene)]
conc$predicted_q <- pred_tab$q_bh[match(conc$gene, pred_tab$gene)]
conc$bulk_hr <- bulk_tab$hr[match(conc$gene, bulk_tab$gene)]
conc$bulk_p <- bulk_tab$p[match(conc$gene, bulk_tab$gene)]
conc$bulk_q <- bulk_tab$q_bh[match(conc$gene, bulk_tab$gene)]
conc$predicted_bh_significant <- is.finite(conc$predicted_q) & conc$predicted_q <= 0.05
conc$bulk_bh_significant <- is.finite(conc$bulk_q) & conc$bulk_q <= 0.05
conc$direction_agree <- ifelse(is.finite(conc$predicted_hr) & is.finite(conc$bulk_hr),
                               sign(log(conc$predicted_hr)) == sign(log(conc$bulk_hr)),
                               NA)

conc$concordance_flag <- ifelse(
  conc$predicted_bh_significant & conc$bulk_bh_significant, "both_bh",
  ifelse(conc$predicted_bh_significant & !conc$bulk_bh_significant, "predicted_bh_only",
         ifelse(!conc$predicted_bh_significant & conc$bulk_bh_significant, "bulk_bh_only",
                "neither")))
conc$concordance_flag_label <- ifelse(
  conc$concordance_flag == "both_bh", "both BH",
  ifelse(conc$concordance_flag == "predicted_bh_only", "predicted BH only",
         ifelse(conc$concordance_flag == "bulk_bh_only", "bulk BH only",
                "neither")))
conc$concordance_description <- ifelse(
  conc$concordance_flag == "both_bh", "both BH-significant",
  ifelse(conc$concordance_flag == "predicted_bh_only", "predicted BH-significant only",
         ifelse(conc$concordance_flag == "bulk_bh_only", "bulk BH-significant only",
                "neither BH-significant")))
conc$notes <- ""
conc$notes[conc$predicted_estimable == "no"] <-
  "VTCN1/HLA-B absent from predicted STPath panel; predicted Cox and Spearman not estimable; bulk estimated"
conc$notes[!is.na(conc$direction_agree) & !conc$direction_agree] <-
  "predicted and bulk HRs are opposite in direction"

# ---------------------------------------------------------------------------
# Write required tables
# ---------------------------------------------------------------------------

message("Writing tables ...")

write.csv(pred_tab, file.path(PANEL_DIR, "predicted_immune_cox.csv"),
          row.names = FALSE, na = "")
write.csv(bulk_tab, file.path(PANEL_DIR, "bulk_immune_cox.csv"),
          row.names = FALSE, na = "")
write.csv(conc, file.path(PANEL_DIR, "immune_concordance.csv"),
          row.names = FALSE, na = "")

# ---------------------------------------------------------------------------
# Forest plots
# ---------------------------------------------------------------------------

message("Building forest plots ...")

cat_levels <- c("Checkpoint", "Costimulatory/coinhibitory", "Antigen presentation",
                "IFN/chemokine", "Cytotoxic")
pal5 <- c("Checkpoint" = "#D55E00",
          "Costimulatory/coinhibitory" = "#CC79A7",
          "Antigen presentation" = "#0072B2",
          "IFN/chemokine" = "#009E73",
          "Cytotoxic" = "#E69F00")

forest_df <- function(tab, category_levels = cat_levels) {
  d <- tab[is.finite(tab$hr) & is.finite(tab$ci_low) & is.finite(tab$ci_high), ]
  d$category <- factor(d$category, levels = category_levels)
  d$gene <- factor(d$gene, levels = rev(d$gene[order(d$category, d$hr)]))
  d
}

forest_plot <- function(d, title, subtitle, xlab = "HR per 1 SD (95% CI)") {
  sig <- ifelse(is.finite(d$q_bh) & d$q_bh <= 0.05, "BH q <= 0.05", "BH q > 0.05")
  d$sig <- factor(sig, levels = c("BH q <= 0.05", "BH q > 0.05"))
  ggplot(d, aes(x = hr, y = gene, colour = category)) +
    geom_vline(xintercept = 1, linetype = "dashed", colour = "grey40", linewidth = 0.4) +
    geom_errorbarh(aes(xmin = ci_low, xmax = ci_high), height = 0.22, linewidth = 0.5) +
    geom_point(aes(shape = sig, size = sig), fill = "white") +
    scale_x_log10() +
    scale_colour_manual(values = pal5, drop = FALSE) +
    scale_shape_manual(values = c("BH q <= 0.05" = 16, "BH q > 0.05" = 1), drop = FALSE) +
    scale_size_manual(values = c("BH q <= 0.05" = 2.4, "BH q > 0.05" = 1.7), drop = FALSE) +
    labs(title = title, subtitle = subtitle, x = xlab, y = NULL,
         colour = "Category", shape = "Significance", size = "Significance") +
    theme_classic(base_size = 9) +
    theme(legend.position = "right",
          plot.title = element_text(face = "bold", size = 11),
          plot.subtitle = element_text(size = 8, colour = "grey30"),
          axis.text.y = element_text(size = 7.5))
}

pd <- forest_df(pred_tab)
bp <- forest_df(bulk_tab)

p1 <- forest_plot(pd,
  "Predicted immune-region RNA expression and overall survival",
  "Prentice-weighted Cox, adjusted for age, sex, stage, chemotherapy; 135 evaluable cases; HR per 1 SD; BH across 34 estimable genes")
p2 <- forest_plot(bp,
  "Bulk RNA immune-panel expression and overall survival",
  "Unweighted Cox, adjusted for age, sex, stage, chemotherapy; 1,037 cases; HR per 1 SD; BH across 36 genes")

ggsave(file.path(FIG_DIR, "predicted_immune_cox_forest.pdf"), p1,
       width = 8.2, height = 7.2, device = cairo_pdf)
ggsave(file.path(FIG_DIR, "predicted_immune_cox_forest.png"), p1,
       width = 8.2, height = 7.2, dpi = 300, bg = "white")
ggsave(file.path(FIG_DIR, "bulk_immune_cox_forest.pdf"), p2,
       width = 8.2, height = 7.4, device = cairo_pdf)
ggsave(file.path(FIG_DIR, "bulk_immune_cox_forest.png"), p2,
       width = 8.2, height = 7.4, dpi = 300, bg = "white")

# Combined plot: predicted and bulk per gene.
comb <- rbind(
  data.frame(gene = pred_tab$gene, category = pred_tab$category,
             modality = "Predicted RNA (Prentice-weighted, n=135)",
             hr = pred_tab$hr, ci_low = pred_tab$ci_low, ci_high = pred_tab$ci_high,
             q_bh = pred_tab$q_bh, stringsAsFactors = FALSE),
  data.frame(gene = bulk_tab$gene, category = bulk_tab$category,
             modality = "Bulk RNA (unweighted, n=1,037)",
             hr = bulk_tab$hr, ci_low = bulk_tab$ci_low, ci_high = bulk_tab$ci_high,
             q_bh = bulk_tab$q_bh, stringsAsFactors = FALSE))
comb <- comb[is.finite(comb$hr) & is.finite(comb$ci_low) & is.finite(comb$ci_high), ]
comb$category <- factor(comb$category, levels = cat_levels)
ord <- bulk_tab$gene[order(match(bulk_tab$category, cat_levels), bulk_tab$hr)]
ord <- c(ord, setdiff(rev(unique(comb$gene)), ord))
comb$gene <- factor(comb$gene, levels = rev(ord))
comb$modality <- factor(comb$modality, levels = c(
  "Predicted RNA (Prentice-weighted, n=135)",
  "Bulk RNA (unweighted, n=1,037)"))
pos <- position_dodge(width = 0.55)
pc <- ggplot(comb, aes(x = hr, y = gene, colour = modality, shape = modality)) +
  geom_vline(xintercept = 1, linetype = "dashed", colour = "grey40", linewidth = 0.4) +
  geom_errorbarh(aes(xmin = ci_low, xmax = ci_high), height = 0.22,
                 linewidth = 0.45, position = pos) +
  geom_point(size = 1.7, position = pos) +
  scale_x_log10() +
  scale_colour_manual(values = c("#0072B2", "#D55E00")) +
  scale_shape_manual(values = c(16, 17)) +
  labs(title = "A9 immune-panel expression and overall survival: predicted vs bulk RNA",
       subtitle = "Adjusted for age, sex, stage, chemotherapy; HR per 1 SD; 36 pre-specified genes; exploratory secondary analysis",
       x = "HR per 1 SD (95% CI)", y = NULL, colour = NULL, shape = NULL) +
  theme_classic(base_size = 9) +
  theme(legend.position = "top",
        plot.title = element_text(face = "bold", size = 11),
        plot.subtitle = element_text(size = 8, colour = "grey30"),
        axis.text.y = element_text(size = 7.2))
ggsave(file.path(FIG_DIR, "immune_cox_forest_combined.pdf"), pc,
       width = 8.2, height = 7.4, device = cairo_pdf)
ggsave(file.path(FIG_DIR, "immune_cox_forest_combined.png"), pc,
       width = 8.2, height = 7.4, dpi = 300, bg = "white")

# Measurement scatter panels.
sc <- data.frame()
for (j in seq_along(genes)) {
  g <- genes[j]
  pv <- pred_x[, g]; bv <- bulk200[[paste0(g, "_log2TPM")]]
  ok <- is.finite(pv) & is.finite(bv)
  if (!any(ok)) next
  rho <- conc$spearman_rho[conc$gene == g]
  sc <- rbind(sc, data.frame(gene = g,
                             predicted = pv[ok], bulk = bv[ok],
                             label = sprintf("%s (rho=%.2f)", g, rho),
                             stringsAsFactors = FALSE))
}
sc$label <- factor(sc$label, levels = unique(sc$label[order(match(sub(" \\(.*$", "", sc$label), genes))]))
ps <- ggplot(sc, aes(x = predicted, y = bulk)) +
  geom_point(size = 0.55, alpha = 0.55, colour = "#0072B2") +
  geom_smooth(method = "lm", formula = y ~ x, se = FALSE, linewidth = 0.4,
              colour = "#D55E00") +
  facet_wrap(~ label, scales = "free", ncol = 6) +
  labs(title = "Predicted immune-region vs bulk expression (evaluable 200-case overlap)",
       subtitle = "Spearman rho shown per panel; predicted = median over immune-region STPath spots at immunity > 0.7; bulk = log2(TPM+1); VTCN1 and HLA-B not estimable in predicted RNA",
       x = "Predicted expression (median, log1p scale)",
       y = "Bulk log2(TPM + 1)") +
  theme_bw(base_size = 7) +
  theme(strip.text = element_text(size = 6.5),
        plot.title = element_text(face = "bold", size = 10),
        plot.subtitle = element_text(size = 7, colour = "grey30"),
        panel.grid.minor = element_blank())
ggsave(file.path(FIG_DIR, "immune_measurement_scatter.pdf"), ps,
       width = 11, height = 11, device = cairo_pdf)
ggsave(file.path(FIG_DIR, "immune_measurement_scatter.png"), ps,
       width = 11, height = 11, dpi = 250, bg = "white")

# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------

message("Writing metadata ...")

meta <- list(
  analysis = "R2.5 SAP Amendment A9 immune-region RNA panel Cox and measurement analysis",
  sap = "SAP_A9_immune_rna_panel.md",
  run_timestamp = format(Sys.time(), "%Y-%m-%dT%H:%M:%S%z", tz = "Asia/Shanghai"),
  r_version = R.version.string,
  survival_version = as.character(packageVersion("survival")),
  ggplot2_version = as.character(packageVersion("ggplot2")),
  script = "immune_rna_panel/scripts/run_immune_cox_analysis.R",
  script_sha256 = sha256(file.path(PANEL_DIR, "scripts", "run_immune_cox_analysis.R")),
  inputs = list(
    sap_sha256 = sha256(file.path(PANEL_DIR, "SAP_A9_immune_rna_panel.md")),
    registry_sha256 = sha256(file.path(PANEL_DIR, "immune_rna_registry.tsv")),
    predicted_expression_sha256 = sha256(file.path(PANEL_DIR, "predicted_immune_rna_200.csv")),
    bulk_expression_1037_sha256 = sha256(file.path(PANEL_DIR, "bulk_immune_rna_1037.csv")),
    bulk_expression_200_sha256 = sha256(file.path(PANEL_DIR, "bulk_immune_rna_200.csv")),
    input_200_sha256 = sha256(file.path(STATS_DIR, "input_200.csv")),
    cohort_1037_sha256 = sha256(file.path(TCGA_DIR, "cohort_200_all_eligible.csv")),
    treatments_long_sha256 = sha256(TREATMENTS)
  ),
  design = list(
    predicted = "Prentice-weighted Cox; weights 1 (events) and 892/55 (censored); Efron ties; robust subject-level sandwich SE (approximation, not Barlow/Self)",
    bulk = "Unweighted Cox; Efron ties; model-based SE",
    covariates = "age (continuous, median-centred) + sex + stage (I/II/III/IV/Missing) + chemotherapy (No/Yes/Missing)",
    predicted_n = 135L, predicted_events = 100L, predicted_censored = 35L,
    bulk_n = 1037L, bulk_events = 145L,
    bh_predicted_family = 34L, bh_bulk_family = 36L,
    immunity_threshold = 0.7, min_immune_spots = 30L,
    absent_from_predicted_panel = c("VTCN1", "HLA-B"),
    expression_lock_verified = TRUE,
    measurement_computed_before_os_merge = TRUE
  ),
  outputs = list(
    predicted_immune_cox = "predicted_immune_cox.csv",
    bulk_immune_cox = "bulk_immune_cox.csv",
    immune_concordance = "immune_concordance.csv"
  ),
  outcome_data = "OS only (os_event, os_time_days); no immunotherapy exposure or response data"
)
write_json(meta, file.path(PANEL_DIR, "immune_cox_analysis_metadata.json"),
           pretty = TRUE, auto_unbox = TRUE, digits = NA)

message("Main analysis complete.")
