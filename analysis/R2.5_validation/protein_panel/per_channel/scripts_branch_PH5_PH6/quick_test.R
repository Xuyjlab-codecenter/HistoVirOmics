suppressPackageStartupMessages(library(survival))
PP <- "/path/to/histoviriomics/analysis/R2.5_validation/protein_panel"
STATS <- "/path/to/histoviriomics/analysis/R2.5_validation/stats"
W_CENSORED <- 892/55

normalize_sex <- function(x) {
  x0 <- toupper(trimws(as.character(x))); out <- rep("Missing", length(x0))
  out[x0 %in% c("M","MALE","1")] <- "Male"
  out[x0 %in% c("F","FEMALE","0")] <- "Female"
  factor(out, levels=c("Female","Male","Missing"))
}
normalize_stage <- function(x) {
  x0 <- toupper(trimws(as.character(x)))
  x1 <- gsub("AJCC|PATHOLOGIC|CLINICAL|STAGE|[[:space:]]", "", x0)
  out <- rep("Missing", length(x1))
  is_iv <- grepl("^IV", x1); is_iii <- grepl("^III", x1)
  is_ii <- grepl("^II", x1) & !is_iii; is_i <- grepl("^I", x1) & !is_ii & !is_iii & !is_iv
  out[is_iv] <- "IV"; out[is_iii] <- "III"; out[is_ii] <- "II"; out[is_i] <- "I"
  num <- suppressWarnings(as.numeric(x1))
  out[!is.na(num)&num==4] <- "IV"; out[!is.na(num)&num==3] <- "III"
  out[!is.na(num)&num==2] <- "II"; out[!is.na(num)&num==1] <- "I"
  bad <- is.na(x0) | x0 %in% c("","NA","N/A","NULL","UNKNOWN","NOTREPORTED","[NOTAVAILABLE]")
  out[bad] <- "Missing"
  factor(out, levels=c("I","II","III","IV","Missing"))
}
normalize_chemo <- function(x) {
  x0 <- toupper(trimws(as.character(x))); out <- rep("Missing", length(x0))
  out[x0 %in% c("YES","Y","TRUE","1","TREATED","CHEMO","CHEMOTHERAPY","RECEIVED")] <- "Yes"
  out[x0 %in% c("NO","N","FALSE","0","UNTREATED","NONE","NOTREATED","NO TREATMENT")] <- "No"
  factor(out, levels=c("No","Yes","Missing"))
}
add_covariates <- function(df) {
  df$age <- suppressWarnings(as.numeric(df$age))
  age_med <- if (all(is.na(df$age))) NA_real_ else median(df$age, na.rm=TRUE)
  df$age_missing <- as.integer(is.na(df$age))
  if (!is.na(age_med)) df$age[is.na(df$age)] <- age_med
  df$age_c <- df$age - age_med
  df$sex <- normalize_sex(df$sex); df$stage <- normalize_stage(df$stage)
  df$chemotherapy <- normalize_chemo(df$chemotherapy)
  for (v in c("sex","stage","chemotherapy")) df[[v]] <- droplevels(df[[v]])
  df
}
build_terms <- function(df) {
  terms <- "score_z"
  if (length(unique(df$age_c[is.finite(df$age_c)]))>1L) terms <- c(terms,"age_c")
  if (length(unique(df$age_missing))>1L && any(df$age_missing==1L)) terms <- c(terms,"age_missing")
  for (v in c("sex","stage","chemotherapy")) if (v %in% names(df) && nlevels(df[[v]])>=2L) terms <- c(terms,v)
  terms
}
inp <- read.csv(file.path(STATS,"input_200.csv"), stringsAsFactors=FALSE)
cm <- read.csv(file.path(PP,"channel_medians.csv"), stringsAsFactors=FALSE, check.names=FALSE)
for (ch in c("PanCK","Ki67")) for (t in c(0.7,0.5)) {
  ss <- cm[cm$panel %in% c("PH5_epithelial","PH6_proliferation") & abs(cm$threshold-t)<1e-9 & cm$channel==ch & cm$n_patches>=30 & is.finite(cm$median),]
  idx <- match(inp$case_submitter_id, ss$case); keep <- !is.na(idx)
  d <- inp[keep,]; d$score_raw <- ss$median[idx[keep]]
  d <- add_covariates(d)
  mu <- mean(d$score_raw); sdv <- sd(d$score_raw)
  d$score_z <- (d$score_raw-mu)/sdv
  d$sampling_weight <- ifelse(d$os_event==1L,1,W_CENSORED)
  terms <- build_terms(d)
  f <- as.formula(paste("Surv(os_time_days, os_event) ~", paste(terms, collapse=" + ")))
  fit <- coxph(f, data=d, weights=sampling_weight, ties="efron", robust=TRUE, cluster=case_submitter_id)
  s <- summary(fit)
  cat("\n==",ch,t,"n=",nrow(d),"events=",sum(d$os_event==1L),"sd=",sdv,"terms=",paste(terms,collapse="+"),"\n")
  print(s$coefficients)
  cat("iter", fit$iter, "\n")
  cc <- concordance(Surv(os_time_days,os_event)~predict(fit,newdata=d,type="lp"), data=d, weights=sampling_weight, reverse=TRUE)
  cat("Cindex", as.numeric(cc$concordance), "\n")
}
