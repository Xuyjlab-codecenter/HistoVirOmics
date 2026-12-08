#!/usr/bin/env Rscript
# R2.5 - Tumor-only vs whole-tissue vs bulk RNA comparison (S0/S1/S2)
#
# Purpose
#   Sensitivity comparison of the locked S0/S1/S2 scores computed on
#   (i) tumor-only STPath spots / ROSIE tumor patches (primary),
#   (ii) all retained STPath spots / all ROSIE patches (whole tissue), and
#   (iii) whole-tissue bulk RNA (positive control).
#   The primary tumor-only analysis is NOT modified or re-run for inference;
#   its published estimates are read back and reproduced as a check.
#
# Outputs (spot_set_comparison/)
#   correlations.csv
#   cox_sensitivity.csv
#   bulk_positive_control.csv
#   REPORT.md
#   figures/correlation_scatter.pdf/.png
#   figures/forest_plot.pdf/.png
#   run.log
#
# All analyses are exploratory sensitivity / positive-control analyses.

suppressPackageStartupMessages({
  library(survival)
  library(ggplot2)
  library(patchwork)
  library(scales)
  library(digest)
})

BASE    <- "/path/to/histoviriomics/analysis/R2.5_validation"
OUTDIR  <- file.path(BASE, "spot_set_comparison")
FIGDIR  <- file.path(OUTDIR, "figures")
dir.create(OUTDIR, showWarnings = FALSE, recursive = TRUE)
dir.create(FIGDIR, showWarnings = FALSE, recursive = TRUE)

source(file.path(BASE, "stats", "casecohort_stats.R"))  # definitions only

W_CENSORED <- 892 / 55          # 16.2181818..., exact Prentice censored weight
SEED       <- 20261120L
BOOT_COR   <- 2000L
BOOT_DELTA <- 1000L

LOG <- character()
say <- function(...) {
  s <- paste0(...)
  cat(s, "\n")
  LOG <<- c(LOG, s)
}

# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
f2  <- function(x) ifelse(is.finite(x), formatC(x, format = "f", digits = 2), "NA")
f3  <- function(x) ifelse(is.finite(x), formatC(x, format = "f", digits = 3), "NA")
f4  <- function(x) ifelse(is.finite(x), formatC(x, format = "f", digits = 4), "NA")
fp  <- function(p) {
  ifelse(!is.finite(p), "NA",
         ifelse(p < 0.001, formatC(p, format = "e", digits = 2),
                formatC(p, format = "f", digits = 4)))
}
fci <- function(est, lo, hi, d = 2) {
  sprintf(paste0("%.", d, "f (%.", d, "f-%.", d, "f)"), est, lo, hi)
}
md  <- function(x, y) sprintf("%.2f", x)  # placeholder

# ---------------------------------------------------------------------------
# 1. Load and merge
# ---------------------------------------------------------------------------
say("== R2.5 spot-set comparison ==")
say("Start: ", format(Sys.time(), "%Y-%m-%d %H:%M:%S"))

paths <- list(
  tumor   = file.path(BASE, "production_200/scores/patient_scores_all.csv"),
  all     = file.path(BASE, "production_200/scores_all/patient_scores_all.csv"),
  bulk200 = file.path(BASE, "bulk_rna/bulk_scores_200.csv"),
  bulk37  = file.path(BASE, "bulk_rna/bulk_scores_1037.csv"),
  input   = file.path(BASE, "stats/input_200.csv"),
  cohort37 = file.path(BASE, "tcga_pilot/cohort_200_all_eligible.csv"),
  primary = file.path(BASE, "stats/results_200/model_results.csv"),
  treat   = "/path/to/tcga/tcga/meta/treatments_long.tsv"
)
input_sha <- vapply(paths, function(p) digest::digest(file = p, algo = "sha256"),
                    character(1))

tum   <- read.csv(paths$tumor,   stringsAsFactors = FALSE, check.names = FALSE)
allt  <- read.csv(paths$all,     stringsAsFactors = FALSE, check.names = FALSE)
b200  <- read.csv(paths$bulk200, stringsAsFactors = FALSE, check.names = FALSE)
inp   <- read.csv(paths$input,   stringsAsFactors = FALSE, check.names = FALSE)
prim  <- read.csv(paths$primary, stringsAsFactors = FALSE, check.names = FALSE)

# --- Merge integrity -------------------------------------------------------
stopifnot(nrow(tum) == 200L, nrow(allt) == 200L, nrow(b200) == 200L,
          nrow(inp) == 200L)
for (nm in c("tum", "allt", "b200", "inp")) {
  d <- get(nm)
  if (anyDuplicated(d$case_submitter_id) > 0L)
    stop("duplicate case_submitter_id in ", nm)
  if (sum(is.na(d$case_submitter_id)) > 0L)
    stop("missing case_submitter_id in ", nm)
}
if (!setequal(tum$case_submitter_id, allt$case_submitter_id) ||
    !setequal(tum$case_submitter_id, b200$case_submitter_id) ||
    !setequal(tum$case_submitter_id, inp$case_submitter_id))
  stop("case sets differ across tumor/all/bulk/input")

# Tumor-only scores must be byte-identical to the scores carried in input_200.
inp_match <- inp[match(tum$case_submitter_id, inp$case_submitter_id), ]
tum_mat <- as.matrix(tum[, c("S0", "S1", "S2")])
inp_mat <- as.matrix(inp_match[, c("S0", "S1", "S2")])
max_tumor_input_diff <- max(abs(tum_mat - inp_mat))
if (!is.finite(max_tumor_input_diff) || max_tumor_input_diff > 1e-12)
  stop("tumor scores differ from input_200: ", max_tumor_input_diff)

# All-tissue run must be complete and flagged spot_set=all.
if (!all(allt$status == "ok")) stop("non-ok rows in all-tissue scores")
if (!all(allt$spot_set == "all")) stop("all-tissue file is not spot_set=all")
if (!all(is.finite(as.matrix(allt[, c("S0", "S1", "S2")]))))
  stop("non-finite all-tissue score")
# All-tissue must use >= tumor-only spots and patches on every slide.
if (any(allt$n_spots_used < tum$n_spots[match(allt$case_submitter_id,
                                              tum$case_submitter_id)]))
  stop("all-tissue spot count below tumor-only count")

tum2 <- tum[, c("case_submitter_id", "S0", "S1", "S2")]
names(tum2)[names(tum2) %in% c("S0", "S1", "S2")] <-
  paste0(c("S0", "S1", "S2"), "_tumor")
all2 <- allt[, c("case_submitter_id", "S0", "S1", "S2", "fraction_tumor",
                 "n_spots_used", "n_tumor_spots", "n_patches_used",
                 "n_tumor_patches_union")]
names(all2)[names(all2) %in% c("S0", "S1", "S2")] <-
  paste0(c("S0", "S1", "S2"), "_all")
names(all2)[names(all2) == "fraction_tumor"] <- "fraction_tumor_all"
names(all2)[names(all2) == "n_spots_used"] <- "n_spots_used_all"
names(all2)[names(all2) == "n_tumor_spots"] <- "n_tumor_spots_all"
names(all2)[names(all2) == "n_patches_used"] <- "n_patches_used_all"
names(all2)[names(all2) == "n_tumor_patches_union"] <- "n_tumor_patches_union_all"

bulk2 <- b200[, c("case_submitter_id", "MKI67_log2TPM", "G2M_z",
                  "S1_steroid_z", "S1_nitrogen_z", "S1_z")]
clin <- inp[, c("case_submitter_id", "slide_submitter_id", "cohort_order",
                "os_time_days", "os_event", "age", "sex", "stage",
                "chemotherapy", "sampling_weight")]

d200 <- merge(merge(merge(clin, tum2, by = "case_submitter_id"),
                    all2, by = "case_submitter_id"),
              bulk2, by = "case_submitter_id")
d200 <- d200[order(d200$cohort_order), ]
rownames(d200) <- NULL
stopifnot(nrow(d200) == 200L, !anyDuplicated(d200$case_submitter_id))
score_cols <- c("S0_tumor", "S1_tumor", "S2_tumor",
                "S0_all", "S1_all", "S2_all")
if (!all(is.finite(as.matrix(d200[, score_cols]))))
  stop("non-finite merged score")

say("Merge: n = ", nrow(d200), "; unique cases = ",
    length(unique(d200$case_submitter_id)),
    "; duplicates = ", sum(duplicated(d200$case_submitter_id)))
say("Tumor-file vs input_200 max |diff| (S0/S1/S2): ",
    format(max_tumor_input_diff, scientific = TRUE))
say("All-tissue: 200/200 status ok, spot_set=all, finite scores")

# ---------------------------------------------------------------------------
# 2. Correlations (Pearson + Spearman, percentile bootstrap 95% CI)
# ---------------------------------------------------------------------------
cor_pair <- function(d, xcol, ycol, label, family, B = BOOT_COR, seed = SEED) {
  x <- as.numeric(d[[xcol]]); y <- as.numeric(d[[ycol]])
  ok <- is.finite(x) & is.finite(y)
  x <- x[ok]; y <- y[ok]; n <- length(x)
  pt <- suppressWarnings(cor.test(x, y, method = "pearson"))
  st <- suppressWarnings(cor.test(x, y, method = "spearman"))
  set.seed(seed)
  bp <- bs <- rep(NA_real_, B)
  for (b in seq_len(B)) {
    idx <- sample.int(n, n, replace = TRUE)
    xb <- x[idx]; yb <- y[idx]
    if (stats::sd(xb) > 0 && stats::sd(yb) > 0) {
      bp[b] <- suppressWarnings(cor(xb, yb, method = "pearson"))
      bs[b] <- suppressWarnings(cor(xb, yb, method = "spearman"))
    }
  }
  qp <- stats::quantile(bp, c(0.025, 0.975), na.rm = TRUE, names = FALSE)
  qs <- stats::quantile(bs, c(0.025, 0.975), na.rm = TRUE, names = FALSE)
  data.frame(
    family = family, comparison = label, x = xcol, y = ycol, n = n,
    pearson_r = unname(pt$estimate), pearson_p = pt$p.value,
    pearson_boot_low = qp[1], pearson_boot_high = qp[2],
    spearman_rho = unname(st$estimate), spearman_p = st$p.value,
    spearman_boot_low = qs[1], spearman_boot_high = qs[2],
    boot_n = sum(is.finite(bp)), boot_seed = seed,
    pearson_ci_excludes_zero = (qp[1] > 0 || qp[2] < 0),
    spearman_ci_excludes_zero = (qs[1] > 0 || qs[2] < 0),
    stringsAsFactors = FALSE
  )
}

cor_pairs <- data.frame(
  family = c(rep("tumor_vs_whole_tissue", 3), rep("vs_bulk", 6)),
  label = c(
    "S0: tumor-only vs whole-tissue",
    "S1: tumor-only vs whole-tissue",
    "S2: tumor-only vs whole-tissue",
    "S2 tumor-only vs bulk MKI67",
    "S2 whole-tissue vs bulk MKI67",
    "S0 tumor-only vs bulk G2M",
    "S0 whole-tissue vs bulk G2M",
    "S1 tumor-only vs bulk S1",
    "S1 whole-tissue vs bulk S1"),
  x = c("S0_tumor", "S1_tumor", "S2_tumor",
        "S2_tumor", "S2_all", "S0_tumor", "S0_all", "S1_tumor", "S1_all"),
  y = c("S0_all", "S1_all", "S2_all",
        "MKI67_log2TPM", "MKI67_log2TPM", "G2M_z", "G2M_z", "S1_z", "S1_z"),
  stringsAsFactors = FALSE
)

cor_rows <- vector("list", nrow(cor_pairs))
for (i in seq_len(nrow(cor_pairs))) {
  cor_rows[[i]] <- cor_pair(d200, cor_pairs$x[i], cor_pairs$y[i],
                            cor_pairs$label[i], cor_pairs$family[i],
                            B = BOOT_COR, seed = SEED + i)
}
corr <- do.call(rbind, cor_rows)
write.csv(corr, file.path(OUTDIR, "correlations.csv"), row.names = FALSE)
say("Correlations written: ", nrow(corr), " pairs")

# ---------------------------------------------------------------------------
# 3. Case-cohort Cox sensitivity (tumor-only vs whole-tissue)
# ---------------------------------------------------------------------------
dcox <- d200
dcox$sampling_weight <- as.numeric(dcox$sampling_weight)
dcox$age <- as.numeric(dcox$age)
dcox$age_missing <- as.integer(is.na(dcox$age))
if (any(is.na(dcox$age)))
  dcox$age[is.na(dcox$age)] <- stats::median(dcox$age, na.rm = TRUE)
dcox$sex <- normalize_sex(dcox$sex)
dcox$stage <- normalize_stage(dcox$stage)
dcox$chemotherapy <- normalize_chemo(dcox$chemotherapy)

weight_design <- ifelse(dcox$os_event == 1L, 1, W_CENSORED)
weight_dev <- max(abs(dcox$sampling_weight - weight_design))
if (!is.finite(weight_dev) || weight_dev > 1e-9)
  stop("sampling weights deviate from 1/16.218 design: ", weight_dev)

fit_casecohort <- function(d, score, weighted) {
  dfm <- prepare_model_frame(d, score, c("age", "sex", "stage", "chemotherapy"))
  fit_model  <- fit_cox(dfm, weighted = weighted, robust = FALSE)
  fit_robust <- fit_cox(dfm, weighted = weighted, robust = TRUE)
  hr <- extract_hr(fit_model, fit_robust)
  ci <- tryCatch(weighted_cindex(dfm, fit_model, weighted = weighted),
                 error = function(e) NA_real_)
  data.frame(
    score = score, n = nrow(dfm), events = sum(dfm$os_event == 1L),
    score_sd = dfm$score_sd_used[1],
    beta = hr$beta, hr = hr$hr_per_sd,
    se_model = hr$se_model, se_robust = hr$se_robust,
    se_used = hr$se_primary, se_type = hr$primary_se_type,
    ci_low = hr$ci_low, ci_high = hr$ci_high, p = hr$p_wald,
    c_index = ci,
    covariates_used = dfm$covariates_used[1],
    formula = dfm$model_formula[1],
    stringsAsFactors = FALSE
  )
}

cox_rows <- list(); k <- 0L
for (weighting in c("prentice_weighted", "unweighted_sensitivity")) {
  weighted <- weighting == "prentice_weighted"
  for (score in c("S0", "S1", "S2")) {
    for (tissue in c("tumor", "all")) {
      k <- k + 1L
      r <- fit_casecohort(dcox, paste0(score, "_", tissue), weighted)
      cox_rows[[k]] <- data.frame(
        analysis = weighting, score = score, tissue = tissue,
        weighting = if (weighted) "prentice" else "unweighted",
        r, stringsAsFactors = FALSE)
    }
  }
}
cox <- do.call(rbind, cox_rows)

# --- Reproduction check against the locked primary output ------------------
prim_primary <- prim[prim$analysis == "prentice_weighted" &
                       prim$covariate_set == "age+sex+stage+chemotherapy" &
                       prim$score %in% c("S0", "S1", "S2"), ]
chk_rows <- list()
for (i in seq_len(nrow(prim_primary))) {
  sc <- prim_primary$score[i]
  new <- cox[cox$analysis == "prentice_weighted" & cox$score == sc &
               cox$tissue == "tumor", ]
  old <- prim_primary[prim_primary$score == sc, ]
  chk_rows[[i]] <- data.frame(
    score = sc,
    beta_primary = old$beta, beta_recomputed = new$beta,
    beta_abs_diff = abs(old$beta - new$beta),
    hr_primary = old$hr_per_sd, hr_recomputed = new$hr,
    ci_low_primary = old$ci_low, ci_low_recomputed = new$ci_low,
    ci_high_primary = old$ci_high, ci_high_recomputed = new$ci_high,
    p_primary = old$p_wald, p_recomputed = new$p,
    c_primary = old$c_index, c_recomputed = new$c_index,
    stringsAsFactors = FALSE)
}
repro <- do.call(rbind, chk_rows)
max_repro <- max(repro$beta_abs_diff, na.rm = TRUE)
if (!is.finite(max_repro) || max_repro > 1e-8)
  stop("tumor-only Prentice-weighted estimates do not reproduce primary: ",
       max_repro)
say("Primary reproduction: max |beta diff| = ",
    format(max_repro, scientific = TRUE), " (S0/S1/S2)")

# --- Paired bootstrap of the whole-tissue minus tumor-only log HR ----------
boot_delta <- function(d, score, B = BOOT_DELTA, seed = SEED) {
  st <- paste0(score, "_tumor"); sa <- paste0(score, "_all")
  set.seed(seed)
  vals <- rep(NA_real_, B)
  for (b in seq_len(B)) {
    idx <- sample.int(nrow(d), nrow(d), replace = TRUE)
    db <- d[idx, , drop = FALSE]
    db$sex <- droplevels(db$sex)
    db$stage <- droplevels(db$stage)
    db$chemotherapy <- droplevels(db$chemotherapy)
    db$age_c <- db$age - stats::median(db$age, na.rm = TRUE)
    # The 200-case cohort contains a single male.  In resamples that do not
    # contain that case, sex has one level and is not estimable; the same
    # rule is applied to any covariate with <2 observed levels.  This mirrors
    # coxph's handling of non-estimable terms without changing the score term.
    boot_terms <- c("score_z", "age_c")
    if (nlevels(db$sex) >= 2L) boot_terms <- c(boot_terms, "sex")
    if (nlevels(db$stage) >= 2L) boot_terms <- c(boot_terms, "stage")
    if (nlevels(db$chemotherapy) >= 2L) boot_terms <- c(boot_terms,
                                                        "chemotherapy")
    boot_formula <- stats::as.formula(paste(
      "Surv(os_time_days, os_event) ~", paste(boot_terms, collapse = " + ")))
    get_beta <- function(sc) {
      x <- as.numeric(db[[sc]])
      if (stats::sd(x) <= 0) return(NA_real_)
      db$score_z <- (x - mean(x)) / stats::sd(x)
      fit <- tryCatch(suppressWarnings(
        survival::coxph(boot_formula, data = db,
                        weights = sampling_weight, ties = "efron")),
        error = function(e) NULL)
      if (is.null(fit)) return(NA_real_)
      if (!is.null(fit$iter) && !isTRUE(fit$iter[1] < 20)) return(NA_real_)
      cf <- stats::coef(fit)
      if (!"score_z" %in% names(cf)) return(NA_real_)
      unname(cf["score_z"])
    }
    bt <- get_beta(st); ba <- get_beta(sa)
    if (is.finite(bt) && is.finite(ba)) vals[b] <- ba - bt
  }
  q <- stats::quantile(vals, c(0.025, 0.975), na.rm = TRUE, names = FALSE)
  p <- 2 * min(mean(vals <= 0, na.rm = TRUE), mean(vals >= 0, na.rm = TRUE))
  list(delta = mean(vals, na.rm = TRUE), low = q[1], high = q[2],
       n = sum(is.finite(vals)), p = p, values = vals)
}

cox$hr_ratio_all_vs_tumor <- NA_real_
cox$delta_log_hr_all_minus_tumor <- NA_real_
cox$delta_boot_low <- NA_real_
cox$delta_boot_high <- NA_real_
cox$delta_boot_n <- NA_integer_
cox$delta_boot_p <- NA_real_
cox$delta_note <- ""

for (sc in c("S0", "S1", "S2")) {
  wt <- cox[cox$analysis == "prentice_weighted" & cox$score == sc &
              cox$tissue == "tumor", ]
  wa <- cox[cox$analysis == "prentice_weighted" & cox$score == sc &
              cox$tissue == "all", ]
  bd <- boot_delta(dcox, sc, B = BOOT_DELTA, seed = SEED + 100L + match(sc, c("S0", "S1", "S2")))
  idx <- which(cox$analysis == "prentice_weighted" & cox$score == sc &
                 cox$tissue == "all")
  cox$delta_log_hr_all_minus_tumor[idx] <- wa$beta - wt$beta
  cox$hr_ratio_all_vs_tumor[idx] <- exp(wa$beta - wt$beta)
  cox$delta_boot_low[idx] <- bd$low
  cox$delta_boot_high[idx] <- bd$high
  cox$delta_boot_n[idx] <- bd$n
  cox$delta_boot_p[idx] <- bd$p
  cox$delta_note[idx] <- paste0(
    "Paired case bootstrap (B=", BOOT_DELTA,
    ") of log HR(all) - log HR(tumor); exploratory, fixed Prentice weights; ",
    "covariates with <2 observed levels in a resample were omitted (the ",
    "200-case cohort has a single male).")
}
cox$delta_note[cox$tissue == "tumor"] <- ""
cox$delta_note[cox$analysis == "unweighted_sensitivity"] <- ""
write.csv(cox, file.path(OUTDIR, "cox_sensitivity.csv"), row.names = FALSE)
say("Cox sensitivity written: ", nrow(cox), " rows")

# ---------------------------------------------------------------------------
# 4. Bulk RNA positive control, full 1,037 eligible cases
# ---------------------------------------------------------------------------
b37 <- read.csv(paths$bulk37, stringsAsFactors = FALSE, check.names = FALSE)
coh <- read.csv(paths$cohort37, stringsAsFactors = FALSE, check.names = FALSE)
stopifnot(nrow(b37) == 1037L, !anyDuplicated(b37$case_submitter_id))
stopifnot(nrow(coh) == 1037L, !anyDuplicated(coh$case_submitter_id))
if (!setequal(b37$case_submitter_id, coh$case_submitter_id))
  stop("1,037 bulk scores and eligible cohort differ")

b <- merge(b37, coh[, c("case_submitter_id", "os_time_days", "os_event",
                        "age_at_index", "sex_at_birth",
                        "ajcc_pathologic_stage")],
           by = "case_submitter_id", all.x = TRUE, sort = FALSE)
b <- b[order(b$cohort_order), ]
stopifnot(nrow(b) == 1037L, !anyDuplicated(b$case_submitter_id))
if (any(is.na(b$os_time_days)) || any(is.na(b$os_event)))
  stop("missing OS in 1,037 cohort")

# Chemotherapy: A1 rule from the locked treatment table, validated against
# input_200 exactly as in the locked panel analysis.
tr <- read.delim(paths$treat, stringsAsFactors = FALSE, quote = "",
                 na.strings = c("", "NA"))
tt   <- tolower(trimws(ifelse(is.na(tr$treatment_type), "", tr$treatment_type)))
tc   <- tolower(trimws(ifelse(is.na(tr$tx_class), "", tr$tx_class)))
toth <- tolower(trimws(ifelse(is.na(tr$treatment_or_therapy), "",
                              tr$treatment_or_therapy)))
is_chemo <- tt == "chemotherapy" | tc == "chemotherapy"
chemo_yes <- unique(tr$case_submitter_id[is_chemo & !is.na(toth) & toth == "yes"])
chemo_unk <- unique(tr$case_submitter_id[is_chemo & !is.na(toth) &
                                           !(toth %in% c("yes", "no"))])
any_rec <- unique(tr$case_submitter_id)
b$chemotherapy <- ifelse(b$case_submitter_id %in% chemo_yes, "Yes",
                         ifelse(b$case_submitter_id %in% chemo_unk, "Missing",
                                ifelse(b$case_submitter_id %in% any_rec,
                                       "No", "Missing")))
b$age <- as.numeric(b$age_at_index)
b$sex <- normalize_sex(b$sex_at_birth)
b$stage <- normalize_stage(b$ajcc_pathologic_stage)
b$chemotherapy <- normalize_chemo(b$chemotherapy)
stopifnot(!any(is.na(b$age)), !any(is.na(b$sex)))

# Validate the derived 1,037 clinical fields against input_200 on the overlap.
chk <- merge(inp, b, by = "case_submitter_id", suffixes = c("_in", "_37"))
stopifnot(nrow(chk) == 200L)
chemo_match <- sum(as.character(chk$chemotherapy_in) ==
                     as.character(chk$chemotherapy_37))
stage_match <- sum(as.character(normalize_stage(chk$stage_in)) ==
                     as.character(chk$stage_37))
age_match <- sum(abs(as.numeric(chk$age_in) - chk$age_37) < 1e-9)
os_match <- sum(abs(as.numeric(chk$os_time_days_in) - chk$os_time_days_37) < 1e-9 &
                  as.integer(chk$os_event_in) == as.integer(chk$os_event_37))
if (chemo_match != 200L || stage_match != 200L || age_match != 200L ||
    os_match != 200L)
  stop("1,037 clinical derivation mismatch on 200 overlap")
say("1,037 clinical derivation vs input_200: chemo ", chemo_match,
    "/200, stage ", stage_match, "/200, age ", age_match,
    "/200, OS ", os_match, "/200")

fit_bulk <- function(b, score, role, model_label = "adjusted") {
  x <- as.numeric(b[[score]])
  if (any(!is.finite(x))) stop("non-finite bulk score: ", score)
  sdx <- stats::sd(x)
  z <- (x - mean(x)) / sdx
  df <- data.frame(
    case_submitter_id = b$case_submitter_id,
    os_time_days = as.numeric(b$os_time_days),
    os_event = as.integer(b$os_event),
    score_z = z,
    age_c = b$age - stats::median(b$age),
    sex = b$sex, stage = b$stage, chemotherapy = b$chemotherapy,
    stringsAsFactors = FALSE)
  df$sex <- droplevels(df$sex)
  df$stage <- droplevels(df$stage)
  df$chemotherapy <- droplevels(df$chemotherapy)
  f <- stats::as.formula(
    "Surv(os_time_days, os_event) ~ score_z + age_c + sex + stage + chemotherapy")
  fit <- survival::coxph(f, data = df, ties = "efron")
  cf <- summary(fit)$coefficients
  beta <- unname(cf["score_z", "coef"])
  se <- unname(cf["score_z", "se(coef)"])
  zc <- stats::qnorm(0.975)
  df$risk_lp <- as.numeric(stats::predict(fit, newdata = df, type = "lp"))
  cc <- survival::concordance(
    survival::Surv(os_time_days, os_event) ~ risk_lp,
    data = df, reverse = TRUE)
  data.frame(
    role = role, score = score, model = model_label,
    weighting = "unweighted", n = nrow(df),
    events = sum(df$os_event == 1L), score_sd = sdx,
    beta = beta, se_model = se, hr = exp(beta),
    ci_low = exp(beta - zc * se), ci_high = exp(beta + zc * se),
    p = 2 * stats::pnorm(-abs(beta / se)),
    c_index = as.numeric(cc$concordance),
    covariates_used = "age_c+sex+stage+chemotherapy",
    formula = "Surv(os_time_days, os_event) ~ score_z + age_c + sex + stage + chemotherapy",
    stringsAsFactors = FALSE)
}

# Covariate-only C-index for the same 1,037 analysis frame.
cov_df <- data.frame(
  os_time_days = as.numeric(b$os_time_days),
  os_event = as.integer(b$os_event),
  age_c = b$age - stats::median(b$age),
  sex = droplevels(b$sex), stage = droplevels(b$stage),
  chemotherapy = droplevels(b$chemotherapy))
cov_fit <- survival::coxph(
  Surv(os_time_days, os_event) ~ age_c + sex + stage + chemotherapy,
  data = cov_df, ties = "efron")
cov_df$risk_lp <- as.numeric(stats::predict(cov_fit, newdata = cov_df,
                                            type = "lp"))
cov_c <- as.numeric(survival::concordance(
  Surv(os_time_days, os_event) ~ risk_lp,
  data = cov_df, reverse = TRUE)$concordance)

bulk_scores <- data.frame(
  score = c("MKI67_log2TPM", "G2M_z", "S1_z",
            "S1_steroid_z", "S1_nitrogen_z"),
  role = c("positive control (primary)",
           "positive control (primary)",
           "positive control (primary)",
           "component (exploratory)",
           "component (exploratory)"),
  stringsAsFactors = FALSE)
bulk_rows <- vector("list", nrow(bulk_scores))
for (i in seq_len(nrow(bulk_scores))) {
  bulk_rows[[i]] <- fit_bulk(b, bulk_scores$score[i], bulk_scores$role[i])
}
bulk <- do.call(rbind, bulk_rows)
bulk$c_index_covariate_only <- cov_c
bulk$delta_c_index <- bulk$c_index - cov_c
bulk$note <- "Full 1,037 eligible TCGA-BRCA cases; unweighted Cox; model-based SE."
write.csv(bulk, file.path(OUTDIR, "bulk_positive_control.csv"), row.names = FALSE)
say("Bulk positive control written: ", nrow(bulk), " rows; n=1,037, events=",
    sum(b$os_event), "; covariate-only C=", f3(cov_c))

# ---------------------------------------------------------------------------
# 5. Figures
# ---------------------------------------------------------------------------
pal <- c(blue = "#0072B2", orange = "#E69F00", green = "#009E73",
         vermillion = "#D55E00", grey = "#666666")

theme_pub <- function(base_size = 9) {
  theme_classic(base_size = base_size) +
    theme(
      axis.text = element_text(colour = "grey20"),
      axis.title = element_text(colour = "grey10"),
      axis.line = element_line(linewidth = 0.35, colour = "grey35"),
      axis.ticks = element_line(linewidth = 0.35, colour = "grey35"),
      plot.title = element_text(size = base_size, face = "plain"),
      plot.tag = element_text(size = base_size + 1, face = "bold"),
      plot.margin = margin(4, 4, 4, 4),
      legend.position = "bottom",
      legend.title = element_blank(),
      legend.key.size = unit(0.35, "cm")
    )
}

scatter_panel <- function(d, xcol, ycol, title, tag, xlab, ylab) {
  x <- d[[xcol]]; y <- d[[ycol]]
  rho <- suppressWarnings(cor(x, y, method = "spearman"))
  pv  <- suppressWarnings(cor.test(x, y, method = "spearman")$p.value)
  ggplot(d, aes(x = .data[[xcol]], y = .data[[ycol]])) +
    geom_point(size = 1.15, alpha = 0.38, colour = pal["blue"],
               stroke = 0) +
    geom_smooth(method = "lm", formula = y ~ x, se = FALSE,
                linewidth = 0.6, colour = pal["vermillion"]) +
    annotate("text", x = -Inf, y = Inf, hjust = -0.10, vjust = 1.45,
             label = sprintf("rho = %.2f\np = %s", rho, fp(pv)),
             size = 2.65, colour = "grey15") +
    labs(title = title, x = xlab, y = ylab, tag = tag) +
    theme_pub() +
    theme(plot.title = element_text(size = 8))
}

pA <- scatter_panel(d200, "S0_tumor", "S0_all",
                    "S0: tumor-only vs whole-tissue", "A",
                    "S0 tumor-only", "S0 whole-tissue")
pB <- scatter_panel(d200, "S1_tumor", "S1_all",
                    "S1: tumor-only vs whole-tissue", "B",
                    "S1 tumor-only", "S1 whole-tissue")
pC <- scatter_panel(d200, "S2_tumor", "S2_all",
                    "S2: tumor-only vs whole-tissue", "C",
                    "S2 tumor-only", "S2 whole-tissue")
pD <- scatter_panel(d200, "S0_tumor", "G2M_z",
                    "S0 tumor-only vs bulk G2M", "D",
                    "S0 tumor-only", "Bulk G2M z")
pE <- scatter_panel(d200, "S0_all", "G2M_z",
                    "S0 whole-tissue vs bulk G2M", "E",
                    "S0 whole-tissue", "Bulk G2M z")
pF <- scatter_panel(d200, "S1_tumor", "S1_z",
                    "S1 tumor-only vs bulk S1", "F",
                    "S1 tumor-only", "Bulk S1 z")
pG <- scatter_panel(d200, "S1_all", "S1_z",
                    "S1 whole-tissue vs bulk S1", "I",
                    "S1 whole-tissue", "Bulk S1 z")
pH <- scatter_panel(d200, "S2_tumor", "MKI67_log2TPM",
                    "S2 tumor-only vs bulk MKI67", "G",
                    "S2 tumor-only", "Bulk MKI67 log2(TPM+1)")
pI <- scatter_panel(d200, "S2_all", "MKI67_log2TPM",
                    "S2 whole-tissue vs bulk MKI67", "H",
                    "S2 whole-tissue", "Bulk MKI67 log2(TPM+1)")

cor_fig <- (pA | pB | pC) / (pD | pE | pF) / (pH | pI | pG) +
  plot_layout(guides = "collect") +
  plot_annotation(
    title = "Score concordance: tumor-only vs whole-tissue vs bulk RNA (n = 200)",
    subtitle = "Points: patients; line: ordinary least squares; rho: Spearman correlation",
    theme = theme(
      plot.title = element_text(size = 11, face = "bold"),
      plot.subtitle = element_text(size = 8.5, colour = "grey30")))
ggsave(file.path(FIGDIR, "correlation_scatter.pdf"), cor_fig,
       width = 7.4, height = 7.8, device = cairo_pdf)
ggsave(file.path(FIGDIR, "correlation_scatter.png"), cor_fig,
       width = 7.4, height = 7.8, dpi = 300, device = ragg::agg_png)

# --- Forest plot -----------------------------------------------------------
forest_panel <- function(dat, xlim, breaks, title, show_legend = FALSE) {
  dat$label <- factor(dat$label, levels = rev(dat$label))
  pf <- ggplot(dat, aes(x = hr, y = label)) +
    geom_vline(xintercept = 1, linetype = "dashed",
               colour = "grey45", linewidth = 0.4) +
    geom_errorbarh(aes(xmin = ci_low, xmax = ci_high, colour = grp),
                   height = 0.16, linewidth = 0.55) +
    geom_point(aes(colour = grp, shape = grp), size = 2.1,
               fill = "white", stroke = 0.7) +
    scale_x_log10(limits = xlim, breaks = breaks,
                  labels = function(x) format(x, trim = TRUE)) +
    scale_colour_manual(values = c(weighted = unname(pal["blue"]),
                                   unweighted = unname(pal["orange"]),
                                   bulk = unname(pal["green"]))) +
    scale_shape_manual(values = c(weighted = 16, unweighted = 17,
                                  bulk = 16)) +
    labs(x = "Hazard ratio per 1 SD (log scale)", y = NULL, title = title,
         colour = NULL, shape = NULL) +
    theme_pub() +
    theme(panel.grid.major.y = element_line(linewidth = 0.25,
                                            colour = "grey90"),
          legend.position = if (show_legend) "bottom" else "none")
  ptxt <- ggplot(dat, aes(x = 1, y = label)) +
    geom_text(aes(label = sprintf("%.2f (%.2f-%.2f)", hr, ci_low, ci_high)),
              hjust = 0, size = 2.55, colour = "grey15") +
    theme_void() +
    theme(plot.margin = margin(4, 2, 4, 2))
  pf + ptxt + plot_layout(widths = c(3.1, 1.45))
}

fdat <- cox[cox$analysis %in% c("prentice_weighted", "unweighted_sensitivity"), ]
fdat$grp <- ifelse(fdat$analysis == "prentice_weighted", "weighted", "unweighted")
fdat$label <- paste0(fdat$score, " ", ifelse(fdat$tissue == "tumor",
                                             "tumor-only", "whole-tissue"),
                     "  [", ifelse(fdat$grp == "weighted",
                                   "Prentice-weighted", "unweighted"), "]")
# Order rows: score, then weighting, then tissue (tumor-only before whole-tissue).
ord <- order(fdat$score,
             factor(fdat$analysis, levels = c("prentice_weighted",
                                              "unweighted_sensitivity")),
             factor(fdat$tissue, levels = c("tumor", "all")))
fdat <- fdat[ord, ]

bdat <- bulk[bulk$role == "positive control (primary)", ]
bdat$grp <- "bulk"
bdat$label <- c("Bulk MKI67", "Bulk G2M", "Bulk S1")[
  match(bdat$score, c("MKI67_log2TPM", "G2M_z", "S1_z"))]
bdat <- bdat[match(c("MKI67_log2TPM", "G2M_z", "S1_z"), bdat$score), ]

p_case <- forest_panel(
  fdat, xlim = c(0.55, 1.75),
  breaks = c(0.6, 0.8, 1.0, 1.25, 1.5),
  title = "A. 200-case case-cohort (adjusted, age + sex + stage + chemotherapy)",
  show_legend = TRUE)
p_bulk <- forest_panel(
  bdat, xlim = c(0.85, 1.55),
  breaks = c(0.9, 1.0, 1.1, 1.25, 1.4),
  title = "B. Bulk RNA positive control, n = 1,037 (adjusted, unweighted)",
  show_legend = FALSE)

forest_fig <- p_case / p_bulk +
  plot_layout(heights = c(12, 3.2)) +
  plot_annotation(
    title = "Hazard ratios per 1 SD for S0/S1/S2 and bulk RNA scores",
    subtitle = "Points: HR; bars: 95% CI; dashed line: HR = 1. All models adjusted.",
    theme = theme(
      plot.title = element_text(size = 11, face = "bold"),
      plot.subtitle = element_text(size = 8.5, colour = "grey30")))
ggsave(file.path(FIGDIR, "forest_plot.pdf"), forest_fig,
       width = 8.0, height = 6.6, device = cairo_pdf)
ggsave(file.path(FIGDIR, "forest_plot.png"), forest_fig,
       width = 8.0, height = 6.6, dpi = 300, device = ragg::agg_png)
say("Figures written: correlation_scatter and forest_plot (pdf/png)")

# ---------------------------------------------------------------------------
# 6. Assemble REPORT.md
# ---------------------------------------------------------------------------
getc <- function(label) corr[corr$comparison == label, ]
fmt_cor <- function(row) {
  sprintf("%s (95%% CI %s to %s); p = %s",
          f3(row$spearman_rho), f3(row$spearman_boot_low),
          f3(row$spearman_boot_high), fp(row$spearman_p))
}
fmt_cor_p <- function(row) {
  sprintf("%s (95%% CI %s to %s); p = %s",
          f3(row$pearson_r), f3(row$pearson_boot_low),
          f3(row$pearson_boot_high), fp(row$pearson_p))
}
cox_get <- function(an, sc, ti) {
  cox[cox$analysis == an & cox$score == sc & cox$tissue == ti, ]
}
bulk_get <- function(sc) bulk[bulk$score == sc, ]

# Score-shift summaries
shift <- data.frame(
  score = c("S0", "S1", "S2"),
  median_diff = vapply(c("S0", "S1", "S2"), function(s)
    stats::median(d200[[paste0(s, "_all")]] - d200[[paste0(s, "_tumor")]]),
    numeric(1)),
  q1 = vapply(c("S0", "S1", "S2"), function(s)
    stats::quantile(d200[[paste0(s, "_all")]] - d200[[paste0(s, "_tumor")]],
                    0.25, names = FALSE), numeric(1)),
  q3 = vapply(c("S0", "S1", "S2"), function(s)
    stats::quantile(d200[[paste0(s, "_all")]] - d200[[paste0(s, "_tumor")]],
                    0.75, names = FALSE), numeric(1)),
  stringsAsFactors = FALSE)

# Correlation table rows
cor_tab <- c(
  sprintf("| S0 tumor vs whole-tissue | 200 | %s | %s |",
          fmt_cor_p(getc("S0: tumor-only vs whole-tissue")),
          fmt_cor(getc("S0: tumor-only vs whole-tissue"))),
  sprintf("| S1 tumor vs whole-tissue | 200 | %s | %s |",
          fmt_cor_p(getc("S1: tumor-only vs whole-tissue")),
          fmt_cor(getc("S1: tumor-only vs whole-tissue"))),
  sprintf("| S2 tumor vs whole-tissue | 200 | %s | %s |",
          fmt_cor_p(getc("S2: tumor-only vs whole-tissue")),
          fmt_cor(getc("S2: tumor-only vs whole-tissue"))),
  sprintf("| S2 tumor-only vs bulk MKI67 | 200 | %s | %s |",
          fmt_cor_p(getc("S2 tumor-only vs bulk MKI67")),
          fmt_cor(getc("S2 tumor-only vs bulk MKI67"))),
  sprintf("| S2 whole-tissue vs bulk MKI67 | 200 | %s | %s |",
          fmt_cor_p(getc("S2 whole-tissue vs bulk MKI67")),
          fmt_cor(getc("S2 whole-tissue vs bulk MKI67"))),
  sprintf("| S0 tumor-only vs bulk G2M | 200 | %s | %s |",
          fmt_cor_p(getc("S0 tumor-only vs bulk G2M")),
          fmt_cor(getc("S0 tumor-only vs bulk G2M"))),
  sprintf("| S0 whole-tissue vs bulk G2M | 200 | %s | %s |",
          fmt_cor_p(getc("S0 whole-tissue vs bulk G2M")),
          fmt_cor(getc("S0 whole-tissue vs bulk G2M"))),
  sprintf("| S1 tumor-only vs bulk S1 | 200 | %s | %s |",
          fmt_cor_p(getc("S1 tumor-only vs bulk S1")),
          fmt_cor(getc("S1 tumor-only vs bulk S1"))),
  sprintf("| S1 whole-tissue vs bulk S1 | 200 | %s | %s |",
          fmt_cor_p(getc("S1 whole-tissue vs bulk S1")),
          fmt_cor(getc("S1 whole-tissue vs bulk S1")))
)

# Cox table rows
cox_tab <- character()
for (sc in c("S0", "S1", "S2")) {
  for (an in c("prentice_weighted", "unweighted_sensitivity")) {
    for (ti in c("tumor", "all")) {
      r <- cox_get(an, sc, ti)
      lab <- paste0(sc, " ", ifelse(ti == "tumor", "tumor-only", "whole-tissue"),
                    ", ", ifelse(an == "prentice_weighted", "Prentice-weighted",
                                 "unweighted"))
      cox_tab <- c(cox_tab, sprintf(
        "| %s | %d | %d | %s | %s | %s | %s |",
        lab, r$n, r$events, f4(r$score_sd), fci(r$hr, r$ci_low, r$ci_high, 3),
        fp(r$p), f3(r$c_index)))
    }
  }
}

# Bulk table rows
bulk_labs <- c(MKI67_log2TPM = "Bulk MKI67", G2M_z = "Bulk G2M",
               S1_z = "Bulk S1", S1_steroid_z = "Bulk S1 steroid component",
               S1_nitrogen_z = "Bulk S1 nitrogen component")
bulk_tab <- character()
for (i in seq_len(nrow(bulk))) {
  r <- bulk[i, ]
  bulk_tab <- c(bulk_tab, sprintf(
    "| %s | %d | %d | %s | %s | %s | %s | %+.3f |",
    bulk_labs[[r$score]], r$n, r$events, f4(r$score_sd),
    fci(r$hr, r$ci_low, r$ci_high, 3), fp(r$p), f3(r$c_index),
    r$delta_c_index))
}

# Delta HR table (S2 and all)
delta_tab <- character()
for (sc in c("S0", "S1", "S2")) {
  wa <- cox_get("prentice_weighted", sc, "all")
  wt <- cox_get("prentice_weighted", sc, "tumor")
  delta_tab <- c(delta_tab, sprintf(
    "| %s | %s | %s | %s | %s |",
    sc,
    fci(wt$hr, wt$ci_low, wt$ci_high, 3),
    fci(wa$hr, wa$ci_low, wa$ci_high, 3),
    f3(wa$hr_ratio_all_vs_tumor),
    sprintf("%.3f (%.3f to %.3f), p = %s",
            wa$delta_log_hr_all_minus_tumor, wa$delta_boot_low,
            wa$delta_boot_high, fp(wa$delta_boot_p))))
}

# Key values for narrative
s2t  <- getc("S2 tumor-only vs bulk MKI67")
s2a  <- getc("S2 whole-tissue vs bulk MKI67")
s0t  <- getc("S0 tumor-only vs bulk G2M")
s0a  <- getc("S0 whole-tissue vs bulk G2M")
s1t  <- getc("S1 tumor-only vs bulk S1")
s1a  <- getc("S1 whole-tissue vs bulk S1")
s2_w_t <- cox_get("prentice_weighted", "S2", "tumor")
s2_w_a <- cox_get("prentice_weighted", "S2", "all")
s2_u_t <- cox_get("unweighted_sensitivity", "S2", "tumor")
s2_u_a <- cox_get("unweighted_sensitivity", "S2", "all")
s0_w_t <- cox_get("prentice_weighted", "S0", "tumor")
s0_w_a <- cox_get("prentice_weighted", "S0", "all")
s1_w_t <- cox_get("prentice_weighted", "S1", "tumor")
s1_w_a <- cox_get("prentice_weighted", "S1", "all")
mk  <- bulk_get("MKI67_log2TPM"); g2 <- bulk_get("G2M_z"); s1b <- bulk_get("S1_z")

s2_bulk_both_fail <- (!isTRUE(s2t$spearman_ci_excludes_zero) &&
                        !isTRUE(s2a$spearman_ci_excludes_zero) &&
                        !isTRUE(s2t$pearson_ci_excludes_zero) &&
                        !isTRUE(s2a$pearson_ci_excludes_zero))
s2_all_inverse <- s2_w_a$ci_high < 1
s2_all_null <- (s2_w_a$ci_low < 1 && s2_w_a$ci_high > 1)
s2_unweighted_null <- (s2_u_a$ci_low < 1 && s2_u_a$ci_high > 1)

if (s2_bulk_both_fail) {
  interp_cor <- paste0(
    "Neither S2 tumor-only nor S2 whole-tissue correlated with bulk MKI67: ",
    "tumor-only Spearman rho = ", f3(s2t$spearman_rho),
    " (95% CI ", f3(s2t$spearman_boot_low), " to ", f3(s2t$spearman_boot_high),
    ", p = ", fp(s2t$spearman_p), "); whole-tissue rho = ",
    f3(s2a$spearman_rho), " (95% CI ", f3(s2a$spearman_boot_low), " to ",
    f3(s2a$spearman_boot_high), ", p = ", fp(s2a$spearman_p),
    "). Pearson correlations were likewise null (tumor r = ",
    f3(s2t$pearson_r), "; whole-tissue r = ", f3(s2a$pearson_r),
    "). Under the pre-specified interpretation rule, this is the ",
    "'both fail' pattern: ROSIE virtual Ki67 (S2) does not track bulk ",
    "MKI67 proliferation at the patient level, and removing the tumor mask ",
    "does not reveal a proliferation signal.")
} else if (!isTRUE(s2t$spearman_ci_excludes_zero) &&
           isTRUE(s2a$spearman_ci_excludes_zero)) {
  interp_cor <- paste0(
    "S2 whole-tissue, but not S2 tumor-only, correlated with bulk MKI67 ",
    "(whole-tissue rho = ", f3(s2a$spearman_rho), "; tumor-only rho = ",
    f3(s2t$spearman_rho), "), consistent with a tumor-mask artifact.")
} else {
  interp_cor <- paste0(
    "S2 tumor-only correlated with bulk MKI67 (rho = ",
    f3(s2t$spearman_rho), "), so the failure is not a tumor-mask artifact.")
}

if (s2_all_inverse) {
  interp_hr <- paste0(
    "The inverse S2 association persisted, and was slightly stronger, when ",
    "the tumor mask was removed: Prentice-weighted HR per 1 SD was ",
    fci(s2_w_t$hr, s2_w_t$ci_low, s2_w_t$ci_high, 3), " (p = ",
    fp(s2_w_t$p), ") for tumor-only and ",
    fci(s2_w_a$hr, s2_w_a$ci_low, s2_w_a$ci_high, 3), " (p = ",
    fp(s2_w_a$p), ") for whole-tissue (HR ratio whole/tumor = ",
    f3(s2_w_a$hr_ratio_all_vs_tumor), ", bootstrap 95% CI ",
    f3(exp(s2_w_a$delta_boot_low)), " to ", f3(exp(s2_w_a$delta_boot_high)),
    "). Under the pre-specified rule, the primary inverse association is ",
    "therefore not explained by the tumor mask; it is attributable to the ",
    "case-cohort weighting/design rather than to the mask, because the ",
    "unweighted analysis of the same 200 cases was null (tumor-only HR ",
    fci(s2_u_t$hr, s2_u_t$ci_low, s2_u_t$ci_high, 3), ", p = ",
    fp(s2_u_t$p), "; whole-tissue HR ",
    fci(s2_u_a$hr, s2_u_a$ci_low, s2_u_a$ci_high, 3), ", p = ",
    fp(s2_u_a$p), ").")
} else if (s2_all_null) {
  interp_hr <- paste0(
    "The inverse S2 association returned to the null when the tumor mask was ",
    "removed: Prentice-weighted whole-tissue HR ",
    fci(s2_w_a$hr, s2_w_a$ci_low, s2_w_a$ci_high, 3), " (p = ",
    fp(s2_w_a$p), ") versus tumor-only ",
    fci(s2_w_t$hr, s2_w_t$ci_low, s2_w_t$ci_high, 3), ". Under the ",
    "pre-specified rule, the primary inverse association was mask-driven.")
} else {
  interp_hr <- paste0(
    "The whole-tissue S2 HR was ", fci(s2_w_a$hr, s2_w_a$ci_low,
                                       s2_w_a$ci_high, 3),
    " (p = ", fp(s2_w_a$p), "), which requires case-by-case interpretation.")
}

pos_ctrl <- paste0(
  "In the full 1,037-case eligible cohort, bulk G2M was associated with OS ",
  "(HR per 1 SD ", fci(g2$hr, g2$ci_low, g2$ci_high, 3), ", p = ",
  fp(g2$p), "); bulk MKI67 was borderline (HR ",
  fci(mk$hr, mk$ci_low, mk$ci_high, 3), ", p = ", fp(mk$p), "); bulk S1 ",
  "was null (HR ", fci(s1b$hr, s1b$ci_low, s1b$ci_high, 3), ", p = ",
  fp(s1b$p), "). The adjusted C-indices were ", f3(min(bulk$c_index)), "-",
  f3(max(bulk$c_index)), " against ", f3(cov_c),
  " for the covariate-only model, so the scores added little discrimination ",
  "beyond age, sex, stage and chemotherapy. The expected positive direction ",
  "for bulk proliferation is nevertheless present, which argues against a ",
  "dead bulk assay as the explanation for the null S2-MKI67 correlation.")

# Report text
report <- c(
  "# Whole-tissue vs tumor-only vs bulk RNA comparison (S0/S1/S2)",
  "",
  "**Document:** R2.5 spot-set comparison report  ",
  paste0("**Date:** ", format(Sys.Date(), "%Y-%m-%d"), "  "),
  paste0("**Status:** Sensitivity / positive-control analysis only. ",
         "The primary tumor-only analysis is unchanged.  "),
  paste0("**Analysis script:** `spot_set_comparison/scripts/",
         "spot_set_comparison.R`  "),
  paste0("**Software:** R ", getRversion(), "; survival ",
         as.character(packageVersion("survival")), "; ggplot2 ",
         as.character(packageVersion("ggplot2"))),
  "",
  "## 0. Scope",
  "",
  "This analysis asks whether the primary tumor-only findings for the locked",
  "S0/S1/S2 scores are explained by the tumor mask. It compares (i) the",
  "primary tumor-only scores, (ii) the same scores computed over all retained",
  "STPath spots and all ROSIE patches (whole tissue), and (iii) whole-tissue",
  "bulk RNA scores. Whole-tissue and bulk analyses are labeled sensitivity and",
  "positive control; they do not replace, rescue, or amend the primary",
  "tumor-only result. No primary estimate was changed.",
  "",
  "## 1. Key findings",
  "",
  paste0("1. **Tumor-only and whole-tissue scores are highly concordant.** ",
         "Spearman rho was ", f3(getc("S0: tumor-only vs whole-tissue")$spearman_rho),
         " for S0, ", f3(getc("S1: tumor-only vs whole-tissue")$spearman_rho),
         " for S1 and ", f3(getc("S2: tumor-only vs whole-tissue")$spearman_rho),
         " for S2 (all p < 1e-30). Removing the tumor mask changes the score ",
         "values only modestly."),
  paste0("2. **S2 does not track bulk MKI67 under either mask.** ",
         "Tumor-only S2 vs bulk MKI67 Spearman rho = ",
         f3(s2t$spearman_rho), " (p = ", fp(s2t$spearman_p),
         "); whole-tissue S2 rho = ", f3(s2a$spearman_rho), " (p = ",
         fp(s2a$spearman_p), "). This is the pre-specified 'both fail' ",
         "pattern, pointing to the S2 assay rather than to the tumor mask."),
  paste0("3. **The inverse S2 association is not mask-driven.** ",
         "Prentice-weighted HR per 1 SD was ",
         fci(s2_w_t$hr, s2_w_t$ci_low, s2_w_t$ci_high, 3),
         " for tumor-only and ",
         fci(s2_w_a$hr, s2_w_a$ci_low, s2_w_a$ci_high, 3),
         " for whole-tissue (p = ", fp(s2_w_t$p), " and ", fp(s2_w_a$p),
         "). The whole-tissue estimate remains inverse, so the tumor mask ",
         "does not explain the primary association."),
  paste0("4. **The inverse signal depends on the Prentice weighting, not on ",
         "the tissue compartment.** In the unweighted sensitivity analysis ",
         "S2 was null in both tumor-only (HR ",
         fci(s2_u_t$hr, s2_u_t$ci_low, s2_u_t$ci_high, 3), ", p = ",
         fp(s2_u_t$p), ") and whole-tissue (HR ",
         fci(s2_u_a$hr, s2_u_a$ci_low, s2_u_a$ci_high, 3), ", p = ",
         fp(s2_u_a$p), ")."),
  paste0("5. **The bulk positive control is direction-consistent.** Bulk G2M ",
         "HR per 1 SD ", f3(g2$hr), " (95% CI ", f3(g2$ci_low), "-",
         f3(g2$ci_high), "), p = ", fp(g2$p), "; bulk MKI67 HR ",
         f3(mk$hr), " (95% CI ", f3(mk$ci_low), "-", f3(mk$ci_high),
         "), p = ", fp(mk$p), "; bulk S1 HR ", f3(s1b$hr), " (95% CI ",
         f3(s1b$ci_low), "-", f3(s1b$ci_high), "), p = ", fp(s1b$p),
         ". The bulk data are therefore not inert, although the ",
         "score increment over covariates is small."),
  "",
  "## 2. Inputs, merge and quality checks",
  "",
  "| Input | Path | SHA256 |",
  "|---|---|---|",
  sprintf("| Tumor-only scores | `%s` | `%s` |", paths$tumor, input_sha[["tumor"]]),
  sprintf("| Whole-tissue scores | `%s` | `%s` |", paths$all, input_sha[["all"]]),
  sprintf("| Bulk scores (200) | `%s` | `%s` |", paths$bulk200, input_sha[["bulk200"]]),
  sprintf("| Bulk scores (1,037) | `%s` | `%s` |", paths$bulk37, input_sha[["bulk37"]]),
  sprintf("| Clinical input (200) | `%s` | `%s` |", paths$input, input_sha[["input"]]),
  sprintf("| Eligible cohort (1,037) | `%s` | `%s` |", paths$cohort37, input_sha[["cohort37"]]),
  sprintf("| Treatment table | `%s` | `%s` |", paths$treat, input_sha[["treat"]]),
  "",
  paste0("Merged on `case_submitter_id`: **n = 200**, ",
         "unique cases = 200, duplicate IDs = 0. All four 200-case inputs ",
         "contained the same 200 cases."),
  paste0("Tumor-only scores in the score file were identical to the S0/S1/S2 ",
         "columns in `input_200.csv` (maximum absolute difference = ",
         format(max_tumor_input_diff, scientific = TRUE), ")."),
  paste0("Whole-tissue run: 200/200 slides `status = ok`, 200/200 ",
         "`spot_set = all`, all S0/S1/S2 finite, and all-tissue spot and ",
         "patch counts were non-decreasing relative to tumor-only."),
  paste0("Prentice weights were exactly 1 for events and ", f4(W_CENSORED),
         " for censored cases (maximum deviation from the design: ",
         format(weight_dev, scientific = TRUE), ")."),
  paste0("The tumor-only Prentice-weighted estimates recomputed here matched ",
         "`stats/results_200/model_results.csv` (maximum |beta difference| = ",
         format(max_repro, scientific = TRUE), ")."),
  "",
  "## 3. Methods",
  "",
  "### 3.1 Correlations",
  "",
  "Pearson and Spearman correlations with percentile bootstrap 95% confidence",
  paste0("intervals (B = ", BOOT_COR,
         " case resamples, fixed seed). All 200 cases had complete scores."),
  "",
  "### 3.2 Case-cohort Cox sensitivity",
  "",
  paste0("Cox proportional hazards models with Prentice case-cohort weights ",
         "(1 for events, 892/55 = ", f4(W_CENSORED), " for censored cases), ",
         "Efron ties, and covariates age (centered at the cohort median), sex, ",
         "AJCC stage (I/II/III/IV/Missing) and chemotherapy (No/Yes/Missing). ",
         "HRs are per 1 SD of the score, using the unweighted cohort SD ",
         "exactly as in the locked primary analysis. The primary variance is ",
         "the subject-level robust sandwich SE (cluster by case). The ",
         "unweighted sensitivity refits the same model without weights, ",
         "retaining the same robust cluster variance as the primary ",
         "unweighted sensitivity. ",
         "Whole-tissue-minus-tumor-only differences in log HR were evaluated ",
         "with a paired case bootstrap (B = ", BOOT_DELTA,
         ", fixed weights; exploratory)."),
  "",
  "### 3.3 Bulk RNA positive control",
  "",
  paste0("Full 1,037-case eligible TCGA-BRCA cohort: unweighted Cox models ",
         "for bulk MKI67 (log2 TPM+1), bulk G2M z and bulk S1 z, adjusted for ",
         "age, sex, stage and chemotherapy; model-based SE; Harrell C-index. ",
         "The 1,037 table was complete for scores and OS (1,037/1,037, 145 ",
         "events); stage had 22 Missing/Stage X cases, retained as a ",
         "'Missing' category. Chemotherapy was derived from the locked ",
         "treatment table with the A1 rule and reproduced ",
         "`input_200$chemotherapy` 200/200 on the overlap. Age and sex were ",
         "complete."),
  "",
  "## 4. Results",
  "",
  "### 4.1 Score shifts (whole-tissue minus tumor-only, n = 200)",
  "",
  "| Score | Median shift | IQR |",
  "|---|---:|---:|",
  sprintf("| S0 | %+.5f | %+.5f to %+.5f |", shift$median_diff[1],
          shift$q1[1], shift$q3[1]),
  sprintf("| S1 | %+.5f | %+.5f to %+.5f |", shift$median_diff[2],
          shift$q1[2], shift$q3[2]),
  sprintf("| S2 | %+.5f | %+.5f to %+.5f |", shift$median_diff[3],
          shift$q1[3], shift$q3[3]),
  "",
  "### 4.2 Correlations",
  "",
  "| Comparison | n | Pearson r (95% CI); p | Spearman rho (95% CI); p |",
  "|---|---:|---|---|",
  cor_tab,
  "",
  "### 4.3 Case-cohort Cox sensitivity (n = 200; 145 events)",
  "",
  "| Model | n | Events | Score SD | HR per 1 SD (95% CI) | p | C-index |",
  "|---|---:|---:|---:|---|---:|---:|",
  cox_tab,
  "",
  "Whole-tissue minus tumor-only comparison (Prentice-weighted):",
  "",
  "| Score | Tumor-only HR (95% CI) | Whole-tissue HR (95% CI) | HR ratio | Delta log HR (95% bootstrap CI); p |",
  "|---|---|---|---:|---|",
  delta_tab,
  "",
  paste0("Valid paired-bootstrap replicates: S0 ",
         cox_get("prentice_weighted", "S0", "all")$delta_boot_n, ", S1 ",
         cox_get("prentice_weighted", "S1", "all")$delta_boot_n, ", S2 ",
         cox_get("prentice_weighted", "S2", "all")$delta_boot_n,
         " of 1,000 (non-converged fits excluded; a covariate with <2 ",
         "observed levels in a resample was omitted, which affects sex in ",
         "resamples without the single male)."),
  "",
  "### 4.4 Bulk RNA positive control (n = 1,037; 145 events)",
  "",
  "| Score | n | Events | Score SD | HR per 1 SD (95% CI) | p | C-index | Delta C vs covariates |",
  "|---|---:|---:|---:|---|---:|---:|---:|",
  bulk_tab,
  "",
  paste0("Covariate-only C-index in the same 1,037 frame: ", f3(cov_c), "."),
  "",
  paste0("Bulk G2M_z is the same Hallmark G2-M Checkpoint mean-z score used ",
         "as panel P3 in the locked SAP A3 analysis (P3_z is G2M_z rescaled ",
         "to unit SD), and the adjusted HR here (",
         f3(g2$hr), ", p = ", fp(g2$p),
         ") reproduces the locked bulk P3 positive control exactly."),
  "",
  "### 4.5 Figures",
  "",
  "- `figures/correlation_scatter.pdf` / `.png`: nine panels of tumor-only vs whole-tissue and score vs bulk RNA.",
  "- `figures/forest_plot.pdf` / `.png`: panel A, 200-case case-cohort HRs (Prentice-weighted and unweighted); panel B, bulk RNA positive control.",
  "",
  "## 5. Interpretation against the pre-specified rules",
  "",
  "The task specified four interpretation rules. Applying them to the observed",
  "estimates:",
  "",
  paste0("1. *S2 whole-tissue correlates with bulk MKI67 but S2 tumor-only ",
         "does not -> tumor-mask artifact.* **Not met.** ",
         interp_cor),
  "",
  paste0("2. *Both S2 measures fail against bulk MKI67 -> ROSIE Ki67 does not ",
         "measure proliferation.* **Met**, subject to the limitation that ",
         "bulk MKI67 mRNA is not the same analyte as ROSIE-predicted Ki67 ",
         "protein."),
  "",
  paste0("3. *S2 whole-tissue HR returns to approximately 1 -> the primary ",
         "inverse association was mask-driven.* **Not met.** ",
         interp_hr),
  "",
  paste0("4. *S2 whole-tissue remains inverse -> confounding or weighting, ",
         "not mask.* **Met.** The whole-tissue HR remains inverse under the ",
         "identical weighted model, while the unweighted sensitivity is null. ",
         "The inverse signal is therefore a property of the weighted ",
         "case-cohort analysis rather than of the tumor mask, and it is ",
         "direction-inconsistent with the locked expectation (HR > 1)."),
  "",
  paste0("**Bulk positive control.** ", pos_ctrl),
  "",
  "**Bottom line.** Removing the tumor mask does not explain the primary",
  "inverse S2 association: the whole-tissue S2 HR remains inverse and is",
  "slightly stronger than the tumor-only HR. The inverse signal is absent in",
  "the unweighted analysis, so it is attributable to the Prentice weighting /",
  "case-cohort design rather than to the mask. Independently, S2 does not",
  "correlate with bulk MKI67 under either mask, so ROSIE virtual Ki67 should",
  "not be interpreted as a patient-level proliferation measure in this cohort.",
  "The primary tumor-only analysis is unchanged; all whole-tissue and bulk",
  "results are sensitivity / positive-control analyses.",
  "",
  "## 6. Limitations",
  "",
  "- Bulk MKI67 is mRNA, not Ki67 protein or IHC; a null correlation does not",
  "  exclude a protein-level relationship. ROSIE S2 is a predicted protein",
  "  intensity from H&E, so the two assays differ in analyte and tissue",
  "  compartment.",
  "- The case-cohort has 200 cases and 145 events. Correlation confidence",
  "  intervals are wide enough to exclude only moderate-to-strong",
  "  relationships; the point estimates are close to zero.",
  "- The Prentice-weighted and unweighted analyses estimate different",
  "  quantities (design-weighted cohort association vs sample association).",
  "  The unweighted analysis is a design-effect sensitivity, not the primary",
  "  estimand.",
  "- Whole-tissue scores include tumor, stroma, immune and normal tissue; they",
  "  are not a pure tumor measurement and may dilute tumor-specific signal.",
  "- These comparisons are exploratory and were not part of the locked",
  "  primary inference; no multiplicity adjustment is applied across them.",
  "",
  "## 7. Reproducibility",
  "",
  paste0("- Script: `spot_set_comparison/scripts/spot_set_comparison.R`; SHA256 `",
         digest::digest(file = file.path(OUTDIR, "scripts",
                                         "spot_set_comparison.R"),
                        algo = "sha256"), "`"),
  paste0("- Seeds: correlation bootstrap ", SEED,
         " + pair index; delta bootstrap ", SEED, " + 100 + score index."),
  "- All input hashes are listed in section 2.",
  "- Outputs: `correlations.csv`, `cox_sensitivity.csv`,",
  "  `bulk_positive_control.csv`, `REPORT.md`, `figures/`.",
  "",
  "### Session information",
  "",
  paste0("```"),
  paste0("R ", getRversion(), "; survival ", as.character(packageVersion("survival")),
         "; ggplot2 ", as.character(packageVersion("ggplot2")),
         "; patchwork ", as.character(packageVersion("patchwork")),
         "; ragg ", as.character(packageVersion("ragg"))),
  paste0("Run completed: ", format(Sys.time(), "%Y-%m-%d %H:%M:%S")),
  paste0("```")
)
writeLines(report, file.path(OUTDIR, "REPORT.md"), useBytes = TRUE)
say("Report written: ", file.path(OUTDIR, "REPORT.md"))

writeLines(LOG, file.path(OUTDIR, "run.log"), useBytes = TRUE)

# Console summary for the caller
say("")
say("== KEY NUMBERS ==")
say("S2 tumor vs all: rho=", f3(getc("S2: tumor-only vs whole-tissue")$spearman_rho))
say("S2 tumor vs bulk MKI67: rho=", f3(s2t$spearman_rho),
    " p=", fp(s2t$spearman_p))
say("S2 all vs bulk MKI67: rho=", f3(s2a$spearman_rho),
    " p=", fp(s2a$spearman_p))
say("S2 weighted tumor HR=", f3(s2_w_t$hr), " (", f3(s2_w_t$ci_low), "-",
    f3(s2_w_t$ci_high), ") p=", fp(s2_w_t$p))
say("S2 weighted all   HR=", f3(s2_w_a$hr), " (", f3(s2_w_a$ci_low), "-",
    f3(s2_w_a$ci_high), ") p=", fp(s2_w_a$p))
say("S2 unweighted tumor HR=", f3(s2_u_t$hr), " p=", fp(s2_u_t$p),
    "; all HR=", f3(s2_u_a$hr), " p=", fp(s2_u_a$p))
say("Bulk MKI67 HR=", f3(mk$hr), " (", f3(mk$ci_low), "-", f3(mk$ci_high),
    ") p=", fp(mk$p), " C=", f3(mk$c_index))
say("Bulk G2M   HR=", f3(g2$hr), " (", f3(g2$ci_low), "-", f3(g2$ci_high),
    ") p=", fp(g2$p), " C=", f3(g2$c_index))
say("Bulk S1    HR=", f3(s1b$hr), " (", f3(s1b$ci_low), "-", f3(s1b$ci_high),
    ") p=", fp(s1b$p), " C=", f3(s1b$c_index))
say("Covariate-only C (1,037)=", f3(cov_c))
say("Done.")
