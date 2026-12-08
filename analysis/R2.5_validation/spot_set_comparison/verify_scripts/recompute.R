#!/usr/bin/env Rscript
# Independent recomputation for the R2.5 tumor-vs-all-vs-bulk verification.
# Does NOT source the project's casecohort_stats.R; implements the model directly.
suppressPackageStartupMessages(library(survival))
options(stringsAsFactors = FALSE)

BASE <- "/path/to/histoviriomics/analysis/R2.5_validation"
OUTDIR <- "/tmp/verify_spot_set"
dir.create(OUTDIR, showWarnings = FALSE)

## ---------------------------------------------------------------------------
## Load
## ---------------------------------------------------------------------------
tum  <- read.csv(file.path(BASE, "production_200/scores/patient_scores_all.csv"),
                 check.names = FALSE)
allt <- read.csv(file.path(BASE, "production_200/scores_all/patient_scores_all.csv"),
                 check.names = FALSE)
inp  <- read.csv(file.path(BASE, "stats/input_200.csv"), check.names = FALSE)
b200 <- read.csv(file.path(BASE, "bulk_rna/bulk_scores_200.csv"), check.names = FALSE)
b37  <- read.csv(file.path(BASE, "bulk_rna/bulk_scores_1037.csv"), check.names = FALSE)
coh  <- read.csv(file.path(BASE, "tcga_pilot/cohort_200_all_eligible.csv"),
                 check.names = FALSE)
coxfile <- read.csv(file.path(BASE, "spot_set_comparison/cox_sensitivity.csv"),
                    check.names = FALSE)
corfile <- read.csv(file.path(BASE, "spot_set_comparison/correlations.csv"),
                    check.names = FALSE)
bulkfile <- read.csv(file.path(BASE, "spot_set_comparison/bulk_positive_control.csv"),
                     check.names = FALSE)
prim <- read.csv(file.path(BASE, "stats/results_200/model_results.csv"),
                 check.names = FALSE)

## ---------------------------------------------------------------------------
## Merge (same construction as the analysis, independently coded)
## ---------------------------------------------------------------------------
t2 <- tum[, c("case_submitter_id", "S0", "S1", "S2")]
names(t2)[2:4] <- c("S0_tumor", "S1_tumor", "S2_tumor")
a2 <- allt[, c("case_submitter_id", "S0", "S1", "S2", "n_spots_used",
               "n_tumor_spots", "n_patches_used", "n_tumor_patches_union")]
names(a2)[2:4] <- c("S0_all", "S1_all", "S2_all")
names(a2)[5:8] <- c("n_spots_used_all", "n_tumor_spots_all",
                    "n_patches_used_all", "n_tumor_patches_union_all")
d <- merge(inp[, c("case_submitter_id", "cohort_order", "os_time_days", "os_event",
                   "age", "sex", "stage", "chemotherapy", "sampling_weight")],
           t2, by = "case_submitter_id")
d <- merge(d, a2, by = "case_submitter_id")
d <- merge(d, b200[, c("case_submitter_id", "MKI67_log2TPM", "G2M_z", "S1_z")],
           by = "case_submitter_id")
d <- d[order(d$cohort_order), ]
rownames(d) <- NULL
stopifnot(nrow(d) == 200L, !anyDuplicated(d$case_submitter_id))

## ---------------------------------------------------------------------------
## Normalisation (explicit copy of the locked rules, independently coded)
## ---------------------------------------------------------------------------
norm_sex <- function(x) {
  x0 <- toupper(trimws(as.character(x)))
  out <- rep("Missing", length(x0))
  out[x0 %in% c("M", "MALE", "1")] <- "Male"
  out[x0 %in% c("F", "FEMALE", "0")] <- "Female"
  factor(out, levels = c("Female", "Male", "Missing"))
}
norm_stage <- function(x) {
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
                                "NOTREPORTED", "NOTREPORTED", "[NOTAVAILABLE]")
  out[bad] <- "Missing"
  factor(out, levels = c("I", "II", "III", "IV", "Missing"))
}
norm_chemo <- function(x) {
  x0 <- toupper(trimws(as.character(x)))
  out <- rep("Missing", length(x0))
  out[x0 %in% c("YES", "Y", "TRUE", "1", "TREATED", "CHEMO",
                 "CHEMOTHERAPY", "RECEIVED")] <- "Yes"
  out[x0 %in% c("NO", "N", "FALSE", "0", "UNTREATED", "NONE",
                 "NOTREATED", "NO TREATMENT")] <- "No"
  factor(out, levels = c("No", "Yes", "Missing"))
}
d$sex <- norm_sex(d$sex)
d$stage <- norm_stage(d$stage)
d$chemotherapy <- norm_chemo(d$chemotherapy)
cat("Normalised levels: sex", paste(levels(d$sex), collapse = "/"),
    "| stage", paste(levels(d$stage), collapse = "/"),
    "| chemo", paste(levels(d$chemotherapy), collapse = "/"), "\n")
cat("Stage counts:", paste(names(table(d$stage)), table(d$stage), sep = "=",
                           collapse = ", "), "\n")
cat("Weight check: events",
    paste(unique(d$sampling_weight[d$os_event == 1]), collapse = ","),
    "| censored",
    paste(unique(d$sampling_weight[d$os_event == 0]), collapse = ","), "\n")

## ---------------------------------------------------------------------------
## Cox models
## ---------------------------------------------------------------------------
fit_one <- function(dat, score, weighted) {
  x <- as.numeric(dat[[score]])
  sdx <- sd(x)
  df <- data.frame(
    os_time_days = as.numeric(dat$os_time_days),
    os_event = as.integer(dat$os_event),
    score_z = (x - mean(x)) / sdx,
    age_c = as.numeric(dat$age) - median(as.numeric(dat$age)),
    sex = dat$sex, stage = dat$stage, chemotherapy = dat$chemotherapy,
    sampling_weight = as.numeric(dat$sampling_weight),
    case_submitter_id = dat$case_submitter_id)
  f <- Surv(os_time_days, os_event) ~ score_z + age_c + sex + stage + chemotherapy
  if (weighted) {
    fit <- coxph(f, data = df, weights = sampling_weight, ties = "efron",
                 robust = TRUE, cluster = case_submitter_id)
  } else {
    fit <- coxph(f, data = df, ties = "efron",
                 robust = TRUE, cluster = case_submitter_id)
  }
  sm <- summary(fit)$coefficients
  zc <- qnorm(0.975)
  b <- unname(sm["score_z", "coef"])
  se <- unname(sm["score_z", "robust se"])
  data.frame(score = score, weighting = ifelse(weighted, "prentice_weighted", "unweighted_sensitivity"),
             n = nrow(df), events = sum(df$os_event == 1),
             score_sd = sdx, beta = b, se_robust = se, hr = exp(b),
             ci_low = exp(b - zc * se), ci_high = exp(b + zc * se),
             p = 2 * pnorm(-abs(b / se)), stringsAsFactors = FALSE)
}

res <- list(); k <- 0L
for (w in c(TRUE, FALSE)) {
  for (s in c("S0", "S1", "S2")) {
    for (ti in c("tumor", "all")) {
      k <- k + 1L
      r <- fit_one(d, paste0(s, "_", ti), w)
      r$tissue <- ti
      r$base_score <- s
      res[[k]] <- r
    }
  }
}
res <- do.call(rbind, res)
res$label <- paste(res$weighting, res$score, res$tissue)
print(res[, c("label", "n", "events", "score_sd", "beta", "se_robust", "hr",
              "ci_low", "ci_high", "p")], digits = 12, row.names = FALSE)

## Compare with cox_sensitivity.csv
cmp <- merge(res, coxfile[, c("analysis", "score", "tissue", "beta", "se_robust",
                              "hr", "ci_low", "ci_high", "p")],
             by.x = c("weighting", "base_score", "tissue"),
             by.y = c("analysis", "score", "tissue"))
cmp$d_beta <- abs(cmp$beta.x - cmp$beta.y)
cmp$d_se <- abs(cmp$se_robust.x - cmp$se_robust.y)
cmp$d_hr <- abs(cmp$hr.x - cmp$hr.y)
cmp$d_ci_low <- abs(cmp$ci_low.x - cmp$ci_low.y)
cmp$d_ci_high <- abs(cmp$ci_high.x - cmp$ci_high.y)
cmp$d_p <- abs(cmp$p.x - cmp$p.y)
cat("\nMax abs diffs vs cox_sensitivity.csv (12 models):\n")
print(sapply(cmp[, c("d_beta", "d_se", "d_hr", "d_ci_low", "d_ci_high", "d_p")],
             max), digits = 12)

## Two key HRs explicitly
key <- res[res$weighting == "prentice_weighted" & res$base_score == "S2", ]
cat("\nKEY HRs: S2 Prentice-weighted\n")
print(key[, c("tissue", "beta", "se_robust", "hr", "ci_low", "ci_high", "p")],
      digits = 12, row.names = FALSE)

## Primary reproduction: tumor-only prentice vs locked model_results.csv
prim_primary <- prim[prim$analysis == "prentice_weighted" &
                       prim$covariate_set == "age+sex+stage+chemotherapy" &
                       prim$score %in% c("S0", "S1", "S2"), ]
prc <- merge(res[res$weighting == "prentice_weighted" & res$tissue == "tumor", ],
             prim_primary[, c("score", "beta", "hr_per_sd", "se_robust",
                              "ci_low", "ci_high", "p_wald")],
             by.x = "base_score", by.y = "score")
cat("\nPrimary reproduction vs stats/results_200/model_results.csv:\n")
cat("max |beta diff| =", format(max(abs(prc$beta.x - prc$beta.y)), scientific = TRUE),
    "; max |HR diff| =", format(max(abs(prc$hr - prc$hr_per_sd)), scientific = TRUE),
    "; max |SE diff| =", format(max(abs(prc$se_robust.x - prc$se_robust.y)), scientific = TRUE), "\n")
print(prc, digits = 12, row.names = FALSE)

## ---------------------------------------------------------------------------
## Correlations: exact point estimates + bootstrap CIs for 3 key pairs
## ---------------------------------------------------------------------------
cor_pairs <- list(
  list(label = "S2 tumor-only vs bulk MKI67", x = "S2_tumor", y = "MKI67_log2TPM", row = 4L, seed = 20261124L),
  list(label = "S2 whole-tissue vs bulk MKI67", x = "S2_all", y = "MKI67_log2TPM", row = 5L, seed = 20261125L),
  list(label = "S0 tumor-only vs bulk G2M", x = "S0_tumor", y = "G2M_z", row = 6L, seed = 20261126L)
)
cat("\nCorrelations (R cor.test) and exact bootstrap CIs:\n")
for (p in cor_pairs) {
  x <- d[[p$x]]; y <- d[[p$y]]; n <- length(x); B <- 2000L
  pt <- cor.test(x, y, method = "pearson")
  st <- cor.test(x, y, method = "spearman")
  set.seed(p$seed)
  bp <- bs <- rep(NA_real_, B)
  for (b in seq_len(B)) {
    idx <- sample.int(n, n, replace = TRUE)
    if (sd(x[idx]) > 0 && sd(y[idx]) > 0) {
      bp[b] <- suppressWarnings(cor(x[idx], y[idx], method = "pearson"))
      bs[b] <- suppressWarnings(cor(x[idx], y[idx], method = "spearman"))
    }
  }
  qp <- quantile(bp, c(.025, .975), na.rm = TRUE, names = FALSE)
  qs <- quantile(bs, c(.025, .975), na.rm = TRUE, names = FALSE)
  ref <- corfile[corfile$comparison == p$label, ]
  cat(sprintf("%s | n=%d | pearson=%.15f [%.6f, %.6f] p=%.6g | spearman=%.15f [%.6f, %.6f] p=%.6g\n",
              p$label, n, pt$estimate, qp[1], qp[2], pt$p.value,
              st$estimate, qs[1], qs[2], st$p.value))
  cat(sprintf("   vs correlations.csv: d_pearson=%.3g d_spearman=%.3g d_p_pearson=%.3g d_p_spearman=%.3g d_ci_low=%.3g d_ci_high=%.3g boot_n=%d\n",
              abs(pt$estimate - ref$pearson_r), abs(st$estimate - ref$spearman_rho),
              abs(pt$p.value - ref$pearson_p), abs(st$p.value - ref$spearman_p),
              abs(qp[1] - ref$pearson_boot_low), abs(qp[2] - ref$pearson_boot_high),
              sum(is.finite(bp))))
}

## All 9 pairs point estimates vs correlations.csv
cat("\nAll 9 correlation point estimates vs correlations.csv:\n")
all_pairs <- data.frame(
  comparison = c("S0: tumor-only vs whole-tissue",
                 "S1: tumor-only vs whole-tissue",
                 "S2: tumor-only vs whole-tissue",
                 "S2 tumor-only vs bulk MKI67",
                 "S2 whole-tissue vs bulk MKI67",
                 "S0 tumor-only vs bulk G2M",
                 "S0 whole-tissue vs bulk G2M",
                 "S1 tumor-only vs bulk S1",
                 "S1 whole-tissue vs bulk S1"),
  x = c("S0_tumor", "S1_tumor", "S2_tumor", "S2_tumor", "S2_all",
        "S0_tumor", "S0_all", "S1_tumor", "S1_all"),
  y = c("S0_all", "S1_all", "S2_all", "MKI67_log2TPM", "MKI67_log2TPM",
        "G2M_z", "G2M_z", "S1_z", "S1_z"))
for (i in seq_len(nrow(all_pairs))) {
  pr <- cor.test(d[[all_pairs$x[i]]], d[[all_pairs$y[i]]], method = "pearson")
  sp <- cor.test(d[[all_pairs$x[i]]], d[[all_pairs$y[i]]], method = "spearman")
  ref <- corfile[corfile$comparison == all_pairs$comparison[i], ]
  cat(sprintf("%-35s pearson %.12f (d=%.2g) spearman %.12f (d=%.2g)\n",
              all_pairs$comparison[i], pr$estimate,
              abs(pr$estimate - ref$pearson_r), sp$estimate,
              abs(sp$estimate - ref$spearman_rho)))
}

## ---------------------------------------------------------------------------
## Bulk positive control (1,037) independently rebuilt
## ---------------------------------------------------------------------------
tr <- read.delim("/path/to/tcga/tcga/meta/treatments_long.tsv",
                 quote = "", na.strings = c("", "NA"))
tt   <- tolower(trimws(ifelse(is.na(tr$treatment_type), "", tr$treatment_type)))
tc   <- tolower(trimws(ifelse(is.na(tr$tx_class), "", tr$tx_class)))
toth <- tolower(trimws(ifelse(is.na(tr$treatment_or_therapy), "",
                              tr$treatment_or_therapy)))
is_chemo <- tt == "chemotherapy" | tc == "chemotherapy"
chemo_yes <- unique(tr$case_submitter_id[is_chemo & !is.na(toth) & toth == "yes"])
chemo_unk <- unique(tr$case_submitter_id[is_chemo & !is.na(toth) &
                                           !(toth %in% c("yes", "no"))])
any_rec <- unique(tr$case_submitter_id)

b <- merge(b37, coh[, c("case_submitter_id", "os_time_days", "os_event",
                        "age_at_index", "sex_at_birth", "ajcc_pathologic_stage")],
           by = "case_submitter_id", all.x = TRUE, sort = FALSE)
b <- b[order(b$cohort_order), ]
stopifnot(nrow(b) == 1037L, !anyDuplicated(b$case_submitter_id),
          !any(is.na(b$os_time_days)), !any(is.na(b$os_event)))
b$chemotherapy <- ifelse(b$case_submitter_id %in% chemo_yes, "Yes",
                         ifelse(b$case_submitter_id %in% chemo_unk, "Missing",
                                ifelse(b$case_submitter_id %in% any_rec,
                                       "No", "Missing")))
b$age <- as.numeric(b$age_at_index)
b$sex <- norm_sex(b$sex_at_birth)
b$stage <- norm_stage(b$ajcc_pathologic_stage)
b$chemotherapy <- norm_chemo(b$chemotherapy)
stopifnot(!any(is.na(b$age)), !any(is.na(b$sex)))

## validate on the 200 overlap
chk <- merge(inp, b, by = "case_submitter_id", suffixes = c("_in", "_37"))
cat("\n1,037 clinical derivation vs input_200 on 200 overlap:\n")
cat("chemo match", sum(as.character(chk$chemotherapy_in) ==
                         as.character(chk$chemotherapy_37)),
    "/200; stage match", sum(as.character(norm_stage(chk$stage_in)) ==
                               as.character(chk$stage_37)),
    "/200; age match", sum(abs(as.numeric(chk$age_in) - chk$age_37) < 1e-9),
    "/200; OS match", sum(abs(as.numeric(chk$os_time_days_in) - chk$os_time_days_37) < 1e-9 &
                            as.integer(chk$os_event_in) == as.integer(chk$os_event_37)),
    "/200\n")

fit_bulk <- function(score) {
  x <- as.numeric(b[[score]]); sdx <- sd(x)
  df <- data.frame(os_time_days = as.numeric(b$os_time_days),
                   os_event = as.integer(b$os_event),
                   score_z = (x - mean(x)) / sdx,
                   age_c = b$age - median(b$age),
                   sex = b$sex, stage = b$stage, chemotherapy = b$chemotherapy)
  fit <- coxph(Surv(os_time_days, os_event) ~ score_z + age_c + sex + stage +
                 chemotherapy, data = df, ties = "efron")
  sm <- summary(fit)$coefficients
  zc <- qnorm(.975); bb <- sm["score_z", "coef"]; se <- sm["score_z", "se(coef)"]
  lp <- predict(fit, newdata = df, type = "lp")
  cc <- concordance(Surv(os_time_days, os_event) ~ lp, data = df, reverse = TRUE)
  data.frame(score = score, n = nrow(df), events = sum(df$os_event),
             score_sd = sdx, beta = bb, se = se, hr = exp(bb),
             ci_low = exp(bb - zc * se), ci_high = exp(bb + zc * se),
             p = 2 * pnorm(-abs(bb / se)), c_index = as.numeric(cc$concordance))
}
bl <- rbind(fit_bulk("MKI67_log2TPM"), fit_bulk("G2M_z"), fit_bulk("S1_z"))
cat("\nBulk positive control recomputed (n=1,037):\n")
print(bl, digits = 12, row.names = FALSE)
cat("vs bulk_positive_control.csv:\n")
for (i in seq_len(nrow(bl))) {
  ref <- bulkfile[bulkfile$score == bl$score[i], ]
  cat(sprintf("%-14s d_beta=%.3g d_se=%.3g d_hr=%.3g d_ci_low=%.3g d_ci_high=%.3g d_p=%.3g d_c=%.3g\n",
              bl$score[i], abs(bl$beta[i] - ref$beta),
              abs(bl$se[i] - ref$se_model), abs(bl$hr[i] - ref$hr),
              abs(bl$ci_low[i] - ref$ci_low), abs(bl$ci_high[i] - ref$ci_high),
              abs(bl$p[i] - ref$p), abs(bl$c_index[i] - ref$c_index)))
}

## covariate-only C-index
cov_fit <- coxph(Surv(os_time_days, os_event) ~ age_c + sex + stage + chemotherapy,
                 data = data.frame(os_time_days = as.numeric(b$os_time_days),
                                   os_event = as.integer(b$os_event),
                                   age_c = b$age - median(b$age),
                                   sex = b$sex, stage = b$stage,
                                   chemotherapy = b$chemotherapy), ties = "efron")
cov_df <- data.frame(os_time_days = as.numeric(b$os_time_days),
                     os_event = as.integer(b$os_event),
                     age_c = b$age - median(b$age),
                     sex = b$sex, stage = b$stage, chemotherapy = b$chemotherapy)
cov_df$lp <- predict(cov_fit, newdata = cov_df, type = "lp")
cov_c <- as.numeric(concordance(Surv(os_time_days, os_event) ~ lp,
                                data = cov_df, reverse = TRUE)$concordance)
cat("\nCovariate-only C-index:", sprintf("%.12f", cov_c), "\n")

write.csv(res, file.path(OUTDIR, "recomputed_cox.csv"), row.names = FALSE)
write.csv(bl, file.path(OUTDIR, "recomputed_bulk.csv"), row.names = FALSE)
cat("\nDONE\n")
