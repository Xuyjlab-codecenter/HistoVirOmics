#!/usr/bin/env Rscript
# Independent reproduction of the S2 paired case-bootstrap HR ratio.
suppressPackageStartupMessages(library(survival))
options(stringsAsFactors = FALSE)
BASE <- "/path/to/histoviriomics/analysis/R2.5_validation"

tum  <- read.csv(file.path(BASE, "production_200/scores/patient_scores_all.csv"))
allt <- read.csv(file.path(BASE, "production_200/scores_all/patient_scores_all.csv"))
inp  <- read.csv(file.path(BASE, "stats/input_200.csv"))

t2 <- tum[, c("case_submitter_id", "S0", "S1", "S2")]
names(t2)[2:4] <- c("S0_tumor", "S1_tumor", "S2_tumor")
a2 <- allt[, c("case_submitter_id", "S0", "S1", "S2")]
names(a2)[2:4] <- c("S0_all", "S1_all", "S2_all")
d <- merge(inp[, c("case_submitter_id", "cohort_order", "os_time_days", "os_event",
                   "age", "sex", "stage", "chemotherapy", "sampling_weight")],
           t2, by = "case_submitter_id")
d <- merge(d, a2, by = "case_submitter_id")
d <- d[order(d$cohort_order), ]; rownames(d) <- NULL

norm_sex <- function(x) {
  x0 <- toupper(trimws(as.character(x))); out <- rep("Missing", length(x0))
  out[x0 %in% c("M", "MALE", "1")] <- "Male"
  out[x0 %in% c("F", "FEMALE", "0")] <- "Female"
  factor(out, levels = c("Female", "Male", "Missing"))
}
norm_stage <- function(x) {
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
  bad <- is.na(x0) | x0 %in% c("", "NA", "N/A", "NULL", "UNKNOWN", "NOTREPORTED",
                                "NOTREPORTED", "[NOTAVAILABLE]")
  out[bad] <- "Missing"
  factor(out, levels = c("I", "II", "III", "IV", "Missing"))
}
norm_chemo <- function(x) {
  x0 <- toupper(trimws(as.character(x))); out <- rep("Missing", length(x0))
  out[x0 %in% c("YES", "Y", "TRUE", "1", "TREATED", "CHEMO", "CHEMOTHERAPY",
                 "RECEIVED")] <- "Yes"
  out[x0 %in% c("NO", "N", "FALSE", "0", "UNTREATED", "NONE", "NOTREATED",
                 "NO TREATMENT")] <- "No"
  factor(out, levels = c("No", "Yes", "Missing"))
}
d$sex <- norm_sex(d$sex); d$stage <- norm_stage(d$stage)
d$chemotherapy <- norm_chemo(d$chemotherapy)
d$sampling_weight <- as.numeric(d$sampling_weight)
d$age <- as.numeric(d$age)

boot_delta <- function(d, score, B = 1000L, seed) {
  st <- paste0(score, "_tumor"); sa <- paste0(score, "_all")
  set.seed(seed)
  vals <- rep(NA_real_, B)
  for (b in seq_len(B)) {
    idx <- sample.int(nrow(d), nrow(d), replace = TRUE)
    db <- d[idx, , drop = FALSE]
    db$sex <- droplevels(db$sex); db$stage <- droplevels(db$stage)
    db$chemotherapy <- droplevels(db$chemotherapy)
    db$age_c <- db$age - median(db$age, na.rm = TRUE)
    terms <- c("score_z", "age_c")
    if (nlevels(db$sex) >= 2L) terms <- c(terms, "sex")
    if (nlevels(db$stage) >= 2L) terms <- c(terms, "stage")
    if (nlevels(db$chemotherapy) >= 2L) terms <- c(terms, "chemotherapy")
    f <- as.formula(paste("Surv(os_time_days, os_event) ~",
                          paste(terms, collapse = " + ")))
    get_beta <- function(sc) {
      x <- as.numeric(db[[sc]])
      if (sd(x) <= 0) return(NA_real_)
      db$score_z <- (x - mean(x)) / sd(x)
      fit <- tryCatch(suppressWarnings(coxph(f, data = db,
                                             weights = sampling_weight,
                                             ties = "efron")),
                      error = function(e) NULL)
      if (is.null(fit)) return(NA_real_)
      if (!is.null(fit$iter) && !isTRUE(fit$iter[1] < 20)) return(NA_real_)
      cf <- coef(fit)
      if (!"score_z" %in% names(cf)) return(NA_real_)
      unname(cf["score_z"])
    }
    bt <- get_beta(st); ba <- get_beta(sa)
    if (is.finite(bt) && is.finite(ba)) vals[b] <- ba - bt
  }
  q <- quantile(vals, c(.025, .975), na.rm = TRUE, names = FALSE)
  p <- 2 * min(mean(vals <= 0, na.rm = TRUE), mean(vals >= 0, na.rm = TRUE))
  list(delta = mean(vals, na.rm = TRUE), low = q[1], high = q[2],
       n = sum(is.finite(vals)), p = p)
}

cat("survival version:", as.character(packageVersion("survival")), "\n")
for (sc in c("S0", "S1", "S2")) {
  seed <- 20261120L + 100L + match(sc, c("S0", "S1", "S2"))
  set.seed(1)  # no-op, deterministic
  r <- boot_delta(d, sc, B = 1000L, seed = seed)
  # full-sample delta
  fitb <- function(sc2) {
    x <- d[[sc2]]; df <- d
    df$score_z <- (x - mean(x)) / sd(x)
    df$age_c <- df$age - median(df$age)
    coxph(Surv(os_time_days, os_event) ~ score_z + age_c + sex + stage +
            chemotherapy, data = df, weights = sampling_weight,
          ties = "efron")
  }
  b1 <- coef(fitb(paste0(sc, "_tumor")))["score_z"]
  b2 <- coef(fitb(paste0(sc, "_all")))["score_z"]
  cat(sprintf("%s: delta_logHR=%.15f low=%.15f high=%.15f n=%d p=%.12f hr_ratio=%.15f\n",
              sc, b2 - b1, r$low, r$high, r$n, r$p, exp(b2 - b1)))
}
