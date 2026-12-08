#!/usr/bin/env Rscript
# Environment/reference check: reproduce A6 PH5 PanCK at 0.7 from branch_PH5_PH6.csv
# using the same locked covariate coding and weighted Cox implementation.
suppressPackageStartupMessages(library(survival))

PP <- "/path/to/histoviriomics/analysis/R2.5_validation/protein_panel"
STATS <- "/path/to/histoviriomics/analysis/R2.5_validation/stats"
W_CENSORED <- 892 / 55
MIN_PATCHES <- 30L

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
  is_iv <- grepl("^IV", x1); is_iii <- grepl("^III", x1)
  is_ii <- grepl("^II", x1) & !is_iii
  is_i <- grepl("^I", x1) & !is_ii & !is_iii & !is_iv
  out[is_iv] <- "IV"; out[is_iii] <- "III"; out[is_ii] <- "II"; out[is_i] <- "I"
  num <- suppressWarnings(as.numeric(x1))
  out[!is.na(num) & num == 4] <- "IV"; out[!is.na(num) & num == 3] <- "III"
  out[!is.na(num) & num == 2] <- "II"; out[!is.na(num) & num == 1] <- "I"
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
  if (length(unique(df$age_missing)) > 1L && any(df$age_missing == 1L)) terms <- c(terms, "age_missing")
  for (v in c("sex", "stage", "chemotherapy")) {
    if (v %in% names(df) && nlevels(df[[v]]) >= 2L) terms <- c(terms, v)
  }
  terms
}

cm <- read.csv(file.path(PP, "channel_medians.csv"), stringsAsFactors = FALSE,
               check.names = FALSE)
coh <- read.csv(file.path(STATS, "input_200.csv"), stringsAsFactors = FALSE)

ss <- cm[cm$panel == "PH5_epithelial" & cm$channel == "PanCK" &
           abs(cm$threshold - 0.7) < 1e-9, , drop = FALSE]
stopifnot(nrow(ss) == 200L)
ev <- ss$n_patches >= MIN_PATCHES & is.finite(ss$median)
d <- coh[coh$case_submitter_id %in% ss$case[ev], , drop = FALSE]
d$x <- ss$median[match(d$case_submitter_id, ss$case)]
stopifnot(nrow(d) == sum(ev))
mu <- mean(d$x); sdd <- sd(d$x)
d$score_z <- (d$x - mu) / sdd
d <- add_covariates(d)
terms <- build_terms(d)
f <- as.formula(paste("Surv(os_time_days, os_event) ~", paste(terms, collapse = " + ")))
fit_rob <- coxph(f, data = d, weights = sampling_weight, ties = "efron",
                 robust = TRUE, cluster = case_submitter_id)
fit_mod <- coxph(f, data = d, weights = sampling_weight, ties = "efron")
sm <- summary(fit_rob)$coefficients
beta <- unname(sm["score_z", "coef"])
se_rob <- unname(sm["score_z", "robust se"])
se_mod <- unname(summary(fit_mod)$coefficients["score_z", "se(coef)"])
hr <- exp(beta); lo <- exp(beta - qnorm(.975) * se_rob); hi <- exp(beta + qnorm(.975) * se_rob)
p <- 2 * pnorm(-abs(beta / se_rob))
cc <- concordance(Surv(os_time_days, os_event) ~ predict(fit_mod, newdata = d, type = "lp"),
                  data = d, weights = sampling_weight, reverse = TRUE)
cat(sprintf("n=%d events=%d mean=%.14g sd=%.14g beta=%.14g se_model=%.14g se_robust=%.14g hr=%.14g lo=%.14g hi=%.14g p=%.14g cindex=%.14g\n",
            nrow(d), sum(d$os_event == 1L), mu, sdd, beta, se_mod, se_rob, hr, lo, hi, p,
            as.numeric(cc$concordance)))
