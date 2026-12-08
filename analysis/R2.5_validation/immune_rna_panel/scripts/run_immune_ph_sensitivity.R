#!/usr/bin/env Rscript
# R2.5 SAP Amendment A9 - S-A9.4 proportional-hazards diagnostic sensitivity.
# Time-varying coefficient for score_z: score_z + tt(score_z), tt = x * log(t + 1).
# Reported for every estimable gene in both modalities; flagged where score PH p < 0.05.

suppressPackageStartupMessages(library(survival))

BASE <- "/path/to/histoviriomics/analysis/R2.5_validation"
PANEL_DIR <- file.path(BASE, "immune_rna_panel")
STATS_DIR <- file.path(BASE, "stats")
TCGA_DIR <- file.path(BASE, "tcga_pilot")
TREATMENTS <- "/path/to/tcga/tcga/meta/treatments_long.tsv"
source(file.path(STATS_DIR, "casecohort_stats.R"))
W_CENSORED <- 892 / 55

registry <- read.delim(file.path(PANEL_DIR, "immune_rna_registry.tsv"),
                       stringsAsFactors = FALSE)
genes <- registry$gene
pred_long <- read.csv(file.path(PANEL_DIR, "predicted_immune_rna_200.csv"),
                      stringsAsFactors = FALSE, check.names = FALSE)
bulk1037 <- read.csv(file.path(PANEL_DIR, "bulk_immune_rna_1037.csv"),
                     stringsAsFactors = FALSE, check.names = FALSE)
input200 <- read.csv(file.path(STATS_DIR, "input_200.csv"),
                     stringsAsFactors = FALSE, check.names = FALSE)
cohort1037 <- read.csv(file.path(TCGA_DIR, "cohort_200_all_eligible.csv"),
                       stringsAsFactors = FALSE, check.names = FALSE)

pred_z <- matrix(NA_real_, nrow = nrow(input200), ncol = length(genes),
                 dimnames = list(input200$case_submitter_id, genes))
for (j in seq_along(genes)) {
  g <- pred_long[pred_long$gene == genes[j], ]
  idx <- match(g$case, rownames(pred_z))
  ok <- !is.na(idx) & g$estimable == "yes" & is.finite(g$z)
  pred_z[idx[ok], j] <- g$z[ok]
}

d_pred <- input200
d_pred$sampling_weight <- ifelse(d_pred$os_event == 1L, 1, W_CENSORED)
d_pred$age <- suppressWarnings(as.numeric(d_pred$age))
d_pred$sex <- droplevels(normalize_sex(d_pred$sex))
d_pred$stage <- droplevels(normalize_stage(d_pred$stage))
d_pred$chemotherapy <- droplevels(normalize_chemo(d_pred$chemotherapy))
for (g in genes) d_pred[[paste0(g, "_z")]] <-
  pred_z[match(d_pred$case_submitter_id, rownames(pred_z)), g]
d_pred$case_submitter_id <- trimws(as.character(d_pred$case_submitter_id))

keep <- c("case_submitter_id", "os_time_days", "os_event", "age_at_index",
          "sex_at_birth", "ajcc_pathologic_stage")
bulk <- merge(bulk1037, cohort1037[, keep], by = "case_submitter_id",
              all.x = TRUE, sort = FALSE)
bulk <- bulk[order(bulk$cohort_order), ]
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
bulk$age <- suppressWarnings(as.numeric(bulk$age_at_index))
bulk$sex <- droplevels(normalize_sex(bulk$sex_at_birth))
bulk$stage <- droplevels(normalize_stage(bulk$ajcc_pathologic_stage))
bulk$chemotherapy <- droplevels(normalize_chemo(bulk$chemotherapy))
bulk$sampling_weight <- 1

make_frame <- function(d, score_col) {
  ok <- is.finite(d[[score_col]]) & is.finite(d$os_time_days) &
    !is.na(d$os_event) & is.finite(d$sampling_weight) & d$sampling_weight > 0
  df <- data.frame(case_submitter_id = d$case_submitter_id[ok],
                   os_time_days = d$os_time_days[ok],
                   os_event = as.integer(d$os_event)[ok],
                   score_z = d[[score_col]][ok],
                   sampling_weight = d$sampling_weight[ok],
                   stringsAsFactors = FALSE)
  df$age_c <- d$age[ok] - median(d$age[ok], na.rm = TRUE)
  df$sex <- droplevels(factor(as.character(d$sex)[ok],
                              levels = c("Female", "Male", "Missing")))
  df$stage <- droplevels(factor(as.character(d$stage)[ok],
                                levels = c("I", "II", "III", "IV", "Missing")))
  df$chemotherapy <- droplevels(factor(as.character(d$chemotherapy)[ok],
                                       levels = c("No", "Yes", "Missing")))
  df
}

fit_tv <- function(df, weighted) {
  terms <- c("score_z", "tt(score_z)", "age_c")
  if (nlevels(df$sex) >= 2L) terms <- c(terms, "sex")
  if (nlevels(df$stage) >= 2L) terms <- c(terms, "stage")
  if (nlevels(df$chemotherapy) >= 2L) terms <- c(terms, "chemotherapy")
  f <- stats::as.formula(paste("Surv(os_time_days, os_event) ~",
                               paste(terms, collapse = " + ")))
  if (weighted) {
    survival::coxph(f, data = df, weights = sampling_weight, ties = "efron",
                    tt = function(x, t, ...) x * log(t + 1))
  } else {
    survival::coxph(f, data = df, ties = "efron",
                    tt = function(x, t, ...) x * log(t + 1))
  }
}

rows <- list()
for (modality in c("predicted", "bulk")) {
  d <- if (modality == "predicted") d_pred else bulk
  weighted <- modality == "predicted"
  for (g in genes) {
    if (modality == "predicted" && sum(is.finite(d[[paste0(g, "_z")]])) == 0L) next
    df <- tryCatch(make_frame(d, paste0(g, "_z")), error = function(e) NULL)
    if (is.null(df) || nrow(df) < 10L) next
    fit <- tryCatch(fit_tv(df, weighted), error = function(e) NULL)
    if (is.null(fit)) next
    cf <- summary(fit)$coefficients
    term <- "tt(score_z)"
    if (!term %in% rownames(cf)) next
    rows[[length(rows) + 1L]] <- data.frame(
      gene = g, modality = modality, n = nrow(df),
      events = sum(df$os_event == 1L),
      beta_timevarying = unname(cf[term, "coef"]),
      se_timevarying = unname(cf[term, "se(coef)"]),
      p_timevarying = unname(cf[term, "Pr(>|z|)"]),
      note = "tt(score_z) = score_z * log(t + 1); test of time-varying coefficient",
      stringsAsFactors = FALSE)
  }
}
out <- do.call(rbind, rows)
rownames(out) <- NULL
write.csv(out, file.path(PANEL_DIR, "immune_ph_timevarying.csv"),
          row.names = FALSE, na = "")
message("Wrote immune_ph_timevarying.csv")
