#!/usr/bin/env Rscript
# Simulation validation for casecohort_stats.R
#
# The simulation creates a full cohort of 1,037 subjects with exactly 145
# events (fixed administrative censoring at 2,000 days; cohorts are
# rejection-sampled to have exactly 145 events), then draws a case-cohort
# sample of all 145 events plus 55 random censored subjects.
# Prentice weights are 1 for events and 892/55 for censored subjects.
#
# Known per-SD log HRs are log(1.50), log(1.30), and log(1.20) for
# S0, S1, and S2. The script reports log-HR bias and 95% CI coverage over
# independent simulation replicates, and runs casecohort_stats.R end-to-end
# on one simulated dataset.
#
# No real TCGA outcomes are used.

suppressPackageStartupMessages(library(survival))

get_script_dir <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) > 0L) {
    return(dirname(normalizePath(sub("^--file=", "", file_arg[1L]))))
  }
  getwd()
}

script_dir <- get_script_dir()
stats_script <- file.path(script_dir, "casecohort_stats.R")
if (!file.exists(stats_script)) stop("Cannot find ", stats_script)
source(stats_script, local = FALSE)

parse_test_cli <- function(args) {
  out <- list(
    reps = 500L,
    bootstrap = 500L,
    seed = 20261117L,
    outdir = file.path(script_dir, "simulation_run")
  )
  i <- 1L
  while (i <= length(args)) {
    a <- args[[i]]
    if (!startsWith(a, "--")) stop("Unknown argument: ", a)
    a <- sub("^--", "", a)
    if (grepl("=", a, fixed = TRUE)) {
      key <- sub("=.*$", "", a)
      val <- sub("^[^=]*=", "", a)
    } else {
      key <- a
      if (i == length(args)) stop("Missing value for --", key)
      i <- i + 1L
      val <- args[[i]]
    }
    out[[key]] <- val
    i <- i + 1L
  }
  out$reps <- as.integer(out$reps)
  out$bootstrap <- as.integer(out$bootstrap)
  out$seed <- as.integer(out$seed)
  if (!is.finite(out$reps) || out$reps < 1L) stop("--reps must be >= 1")
  if (!is.finite(out$bootstrap) || out$bootstrap < 0L) {
    stop("--bootstrap must be >= 0")
  }
  out
}

# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

simulate_casecohort <- function(seed = 20261117L,
                                n_full = 1037L,
                                n_events = 145L,
                                n_censored_sample = 55L,
                                lambda0 = 0.000040,
                                C0 = 2000,
                                max_try = 1000L) {
  set.seed(seed)
  stopifnot(n_full > n_events, n_events > 0L,
            n_censored_sample > 0L,
            n_censored_sample <= (n_full - n_events))

  beta <- c(S0 = log(1.50), S1 = log(1.30), S2 = log(1.20))
  stage_eff <- c(I = 0, II = 0.25, III = 0.55, IV = 0.90)

  # Fixed administrative censoring at C0 days. Rejection-sample cohorts
  # until exactly n_events occur, matching the 145-event design.
  found <- FALSE
  for (attempt in seq_len(max_try)) {
    S0 <- stats::rnorm(n_full)
    S1 <- stats::rnorm(n_full)
    S2 <- stats::rnorm(n_full)
    age <- round(stats::rnorm(n_full, mean = 60, sd = 12))
    age <- pmin(pmax(age, 25), 90)
    sex <- sample(c("Female", "Male"), n_full, replace = TRUE,
                  prob = c(0.75, 0.25))
    stage <- sample(c("I", "II", "III", "IV"), n_full, replace = TRUE,
                    prob = c(0.20, 0.40, 0.30, 0.10))
    chemo <- sample(c("No", "Yes"), n_full, replace = TRUE,
                    prob = c(0.45, 0.55))

    lp <- beta["S0"] * S0 + beta["S1"] * S1 + beta["S2"] * S2 +
      0.30 * (age - 60) / 10 +
      0.15 * (sex == "Male") +
      stage_eff[stage] +
      0.10 * (chemo == "Yes")

    T_event <- -log(stats::runif(n_full)) / (lambda0 * exp(lp))
    event <- as.integer(T_event <= C0)
    if (sum(event) == n_events) {
      found <- TRUE
      break
    }
  }
  if (!found) stop("Could not simulate a cohort with exactly ", n_events, " events")
  time <- pmin(T_event, C0)

  cohort <- data.frame(
    case_submitter_id = sprintf("SIM%05d", seq_len(n_full)),
    os_time_days = time,
    os_event = event,
    S0 = S0, S1 = S1, S2 = S2,
    age = age, sex = sex, stage = stage, chemotherapy = chemo,
    stringsAsFactors = FALSE
  )

  event_idx <- which(cohort$os_event == 1L)
  cens_idx <- which(cohort$os_event == 0L)
  selected_cens <- sample(cens_idx, n_censored_sample, replace = FALSE)
  selected <- sort(c(event_idx, selected_cens))
  d <- cohort[selected, , drop = FALSE]
  d$sampling_weight <- ifelse(
    d$os_event == 1L, 1,
    (n_full - n_events) / n_censored_sample
  )
  d$cohort_design <- "case_cohort_all_events_plus_random_censored"
  rownames(d) <- NULL

  list(
    data = d,
    full_cohort = cohort,
    beta = beta,
    hr = exp(beta),
    C0 = C0,
    n_full = n_full,
    n_events = n_events,
    n_censored_sample = n_censored_sample,
    lambda0 = lambda0
  )
}

run_sim_rep <- function(rep_seed, ...) {
  sim <- simulate_casecohort(seed = rep_seed, ...)
  prep <- prepare_data(sim$data)
  d <- prep$data
  rows <- list()
  row_i <- 0L

  for (score in c("S0", "S1", "S2")) {
    for (model in c("unadjusted", "full")) {
      covars <- if (model == "unadjusted") {
        character(0)
      } else {
        c("age", "sex", "stage", "chemotherapy")
      }
      dfm <- prepare_model_frame(d, score, covars)
      fit <- fit_cox(dfm, weighted = TRUE, robust = FALSE)
      fit_robust <- tryCatch(fit_cox(dfm, weighted = TRUE, robust = TRUE),
                             error = function(e) NULL)
      hr <- extract_hr(fit, fit_robust)
      row_i <- row_i + 1L
      rows[[row_i]] <- data.frame(
        rep = rep_seed,
        score = score,
        model = model,
        beta_hat = hr$beta,
        se_model = hr$se_model,
        se_robust = hr$se_robust,
        ci_low_model = hr$ci_low_model,
        ci_high_model = hr$ci_high_model,
        ci_low_robust = hr$ci_low_robust,
        ci_high_robust = hr$ci_high_robust,
        true_beta_pop = unname(sim$beta[score]),
        true_beta_sample = unname(sim$beta[score] * dfm$score_sd_used[1L]),
        score_sd = dfm$score_sd_used[1L],
        n = nrow(dfm),
        events = sum(dfm$os_event == 1L),
        error = NA_character_,
        stringsAsFactors = FALSE
      )
    }
  }
  do.call(rbind, rows)
}

summarise_sim <- function(res) {
  key <- unique(res[, c("score", "model")])
  rows <- list()
  for (i in seq_len(nrow(key))) {
    score_i <- key$score[i]
    model_i <- key$model[i]
    x <- res[res$score == score_i & res$model == model_i, , drop = FALSE]

    ok_beta <- is.finite(x$beta_hat) & is.finite(x$true_beta_sample)
    n_ok <- sum(ok_beta)
    err <- x$beta_hat[ok_beta] - x$true_beta_sample[ok_beta]
    bias_log <- if (n_ok > 0L) mean(err) else NA_real_
    bias_mcse <- if (n_ok > 1L) stats::sd(err) / sqrt(n_ok) else NA_real_
    emp_sd <- if (n_ok > 1L) stats::sd(x$beta_hat[ok_beta]) else NA_real_

    ok_model <- ok_beta & is.finite(x$se_model) & x$se_model > 0
    ok_robust <- ok_beta & is.finite(x$se_robust) & x$se_robust > 0
    cov_model <- if (sum(ok_model) > 0L) {
      mean(abs(x$beta_hat[ok_model] - x$true_beta_sample[ok_model]) <=
             stats::qnorm(0.975) * x$se_model[ok_model])
    } else NA_real_
    cov_robust <- if (sum(ok_robust) > 0L) {
      mean(abs(x$beta_hat[ok_robust] - x$true_beta_sample[ok_robust]) <=
             stats::qnorm(0.975) * x$se_robust[ok_robust])
    } else NA_real_
    mean_se_model <- if (sum(ok_model) > 0L) mean(x$se_model[ok_model]) else NA_real_
    mean_se_robust <- if (sum(ok_robust) > 0L) mean(x$se_robust[ok_robust]) else NA_real_

    bias_nominal <- if (n_ok > 0L) mean(x$beta_hat[ok_beta] - x$true_beta_pop[ok_beta]) else NA_real_
    mean_true_hr_sample <- if (n_ok > 0L) mean(exp(x$true_beta_sample[ok_beta])) else NA_real_
    mean_hr <- if (n_ok > 0L) mean(exp(x$beta_hat[ok_beta])) else NA_real_

    cov_model_mcse <- if (!is.na(cov_model) && sum(ok_model) > 0L) {
      sqrt(cov_model * (1 - cov_model) / sum(ok_model))
    } else NA_real_
    cov_robust_mcse <- if (!is.na(cov_robust) && sum(ok_robust) > 0L) {
      sqrt(cov_robust * (1 - cov_robust) / sum(ok_robust))
    } else NA_real_

    rows[[i]] <- data.frame(
      score = score_i,
      model = model_i,
      true_hr_population_sd = exp(unique(x$true_beta_pop)[1L]),
      mean_true_hr_sample_sd = mean_true_hr_sample,
      mean_score_sd = mean(x$score_sd, na.rm = TRUE),
      mean_hr = mean_hr,
      hr_ratio = mean_hr / mean_true_hr_sample,
      mean_beta = mean(x$beta_hat[ok_beta]),
      bias_log = bias_log,
      bias_log_mcse = bias_mcse,
      bias_log_nominal = bias_nominal,
      empirical_sd = emp_sd,
      mean_se_model = mean_se_model,
      mean_se_robust = mean_se_robust,
      coverage_model = cov_model,
      coverage_model_mcse = cov_model_mcse,
      coverage_robust = cov_robust,
      coverage_robust_mcse = cov_robust_mcse,
      n_valid = n_ok,
      n_model_se = sum(ok_model),
      n_robust_se = sum(ok_robust),
      bias_ok_0.05 = abs(bias_log) <= 0.05,
      coverage_ok_model = cov_model >= 0.90 & cov_model <= 0.98,
      coverage_ok_robust = cov_robust >= 0.90 & cov_robust <= 0.98,
      coverage_ok_0.90_0.98 = cov_robust >= 0.90 & cov_robust <= 0.98,
      stringsAsFactors = FALSE
    )
  }
  do.call(rbind, rows)
}

# ---------------------------------------------------------------------------
# End-to-end run
# ---------------------------------------------------------------------------

run_end_to_end <- function(outdir, bootstrap = 500L, seed = 20261117L) {
  sim <- simulate_casecohort(seed = seed)
  data_path <- file.path(outdir, "simulated_casecohort_200.csv")
  utils::write.csv(sim$data, data_path, row.names = FALSE, na = "")

  e2e_dir <- file.path(outdir, "end_to_end")
  unlink(e2e_dir, recursive = TRUE)
  dir.create(e2e_dir, recursive = TRUE, showWarnings = FALSE)

  rscript <- file.path(R.home("bin"), "Rscript")
  args <- c(stats_script,
            "--input", data_path,
            "--output", e2e_dir,
            "--bootstrap", as.character(bootstrap),
            "--seed", as.character(seed))
  log <- system2(rscript, args = args, stdout = TRUE, stderr = TRUE)
  status <- attr(log, "status")
  if (is.null(status)) status <- 0L

  required <- c("summary.txt", "model_results.csv", "cohort_summary.csv",
                "weights_check.csv", "performance_primary.csv",
                "auc_results.csv", "calibration_results.csv",
                "dca_results.csv")
  present <- file.exists(file.path(e2e_dir, required))

  checks <- data.frame(
    check = c("Rscript exit status 0",
              "all required output files present",
              "24 model rows (2 analyses x 3 scores x 4 covariate sets)",
              "3 scores x 3 horizons in performance_primary",
              "all weighted primary HRs finite",
              "all weighted primary C-indices in [0,1]",
              "summary.txt non-empty"),
    pass = FALSE,
    detail = NA_character_,
    stringsAsFactors = FALSE
  )

  checks$pass[1L] <- identical(as.integer(status), 0L)
  checks$detail[1L] <- paste("status:", status)

  checks$pass[2L] <- all(present)
  checks$detail[2L] <- paste(required[!present], collapse = ", ")

  if (checks$pass[1L] && checks$pass[2L]) {
    mr <- utils::read.csv(file.path(e2e_dir, "model_results.csv"),
                          stringsAsFactors = FALSE)
    perf <- utils::read.csv(file.path(e2e_dir, "performance_primary.csv"),
                            stringsAsFactors = FALSE)
    primary <- mr[mr$analysis == "prentice_weighted" &
                    mr$covariate_set == "age+sex+stage+chemotherapy", , drop = FALSE]

    checks$pass[3L] <- nrow(mr) == 24L
    checks$detail[3L] <- paste("nrow(model_results) =", nrow(mr))
    checks$pass[4L] <- nrow(perf) == 9L
    checks$detail[4L] <- paste("nrow(performance_primary) =", nrow(perf))
    checks$pass[5L] <- all(is.finite(primary$hr_per_sd))
    checks$detail[5L] <- paste("finite HRs:", sum(is.finite(primary$hr_per_sd)),
                               "of", nrow(primary))
    checks$pass[6L] <- all(is.finite(primary$c_index) &
                             primary$c_index >= 0 & primary$c_index <= 1)
    checks$detail[6L] <- paste("C-index range:",
                               paste(range(primary$c_index, na.rm = TRUE),
                                     collapse = " to "))
    checks$pass[7L] <- file.info(file.path(e2e_dir, "summary.txt"))$size > 0
    checks$detail[7L] <- paste("summary.txt size:",
                               file.info(file.path(e2e_dir, "summary.txt"))$size)
  }

  list(
    status = as.integer(status),
    log = log,
    checks = checks,
    pass = all(checks$pass),
    data_path = data_path,
    output_dir = e2e_dir
  )
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

main <- function() {
  args <- parse_test_cli(commandArgs(trailingOnly = TRUE))
  dir.create(args$outdir, recursive = TRUE, showWarnings = FALSE)

  cat("Running", args$reps, "simulation replicates (Prentice-weighted Cox)...\n")
  sim_rows <- vector("list", args$reps)
  for (i in seq_len(args$reps)) {
    if (i %% 50L == 0L || i == 1L || i == args$reps) {
      cat("  replicate", i, "of", args$reps, "\n")
    }
    sim_rows[[i]] <- tryCatch(
      run_sim_rep(args$seed + i),
      error = function(e) {
        data.frame(
          rep = args$seed + i, score = NA_character_, model = NA_character_,
          beta_hat = NA_real_, se_model = NA_real_, se_robust = NA_real_,
          ci_low_model = NA_real_, ci_high_model = NA_real_,
          ci_low_robust = NA_real_, ci_high_robust = NA_real_,
          true_beta_pop = NA_real_, true_beta_sample = NA_real_,
          score_sd = NA_real_, n = NA_integer_, events = NA_integer_,
          error = conditionMessage(e), stringsAsFactors = FALSE
        )
      }
    )
  }
  sim_res <- do.call(rbind, sim_rows)
  utils::write.csv(sim_res, file.path(args$outdir, "simulation_replicates.csv"),
                   row.names = FALSE, na = "")

  sim_summary <- summarise_sim(sim_res)
  utils::write.csv(sim_summary, file.path(args$outdir, "simulation_results.csv"),
                   row.names = FALSE, na = "")

  cat("Running casecohort_stats.R end-to-end on one simulated dataset...\n")
  e2e <- run_end_to_end(args$outdir, bootstrap = args$bootstrap, seed = args$seed)
  writeLines(
    c(paste("status:", e2e$status),
      capture.output(print(e2e$checks)),
      "",
      "Rscript output:",
      e2e$log),
    file.path(args$outdir, "end_to_end_check.txt")
  )

  lines <- c(
    "R2.5 case-cohort simulation validation",
    paste0("Run timestamp: ", format(Sys.time(), "%Y-%m-%d %H:%M:%S")),
    paste0("Replicates: ", args$reps),
    paste0("Bootstrap replicates in end-to-end run: ", args$bootstrap),
    paste0("Simulation seed base: ", args$seed),
    "",
    "DESIGN",
    "  Full simulated cohort: 1,037 subjects; exactly 145 events by fixed administrative censoring at 2,000 days.",
    "  Case-cohort sample: all 145 events + 55 random censored subjects.",
    "  Prentice weights: events 1; censored 892/55 = 16.2181818.",
    "  Known per-population-SD HRs: S0 1.50, S1 1.30, S2 1.20.",
    "  Scores are standardised within each simulated case-cohort sample; the analysis target is therefore the HR per 1 sample SD. The sample-SD target is reported alongside the nominal population-SD HR.",
    "",
    "BIAS AND COVERAGE (weighted Cox; model-based and robust SEs)",
    "  Bias is mean(log HR_hat - log HR_true_sample). Coverage is the proportion of 95% Wald CIs containing the sample-SD truth.",
    "  bias_ok_0.05: |bias| <= 0.05 on the log-HR scale.",
    "  coverage_ok_model / coverage_ok_robust: 95% CI coverage between 0.90 and 0.98.",
    "  coverage_ok_0.90_0.98 is based on the robust SE (the primary inference in casecohort_stats.R)."
  )

  for (i in seq_len(nrow(sim_summary))) {
    r <- sim_summary[i, ]
    lines <- c(lines, paste0(
      "  ", r$score, " | ", r$model,
      " | true HR (pop SD)=", fmt_num(r$true_hr_population_sd, 3),
      " | mean HR=", fmt_num(r$mean_hr, 3),
      " | bias log=", fmt_num(r$bias_log, 3),
      " (MCSE ", fmt_num(r$bias_log_mcse, 3), ")",
      " | empirical SD=", fmt_num(r$empirical_sd, 3),
      " | mean SE model=", fmt_num(r$mean_se_model, 3),
      " | mean SE robust=", fmt_num(r$mean_se_robust, 3),
      " | coverage model=", fmt_num(r$coverage_model, 3),
      " | coverage robust=", fmt_num(r$coverage_robust, 3),
      " | bias_ok=", r$bias_ok_0.05,
      " | coverage_ok_model=", r$coverage_ok_model,
      " | coverage_ok_robust=", r$coverage_ok_robust
    ))
  }

  unadj <- sim_summary[sim_summary$model == "unadjusted", , drop = FALSE]
  overall_unadj_bias <- all(unadj$bias_ok_0.05, na.rm = TRUE)
  overall_unadj_cov <- all(unadj$coverage_ok_robust, na.rm = TRUE)
  overall_all_bias <- all(sim_summary$bias_ok_0.05, na.rm = TRUE)
  overall_all_cov <- all(sim_summary$coverage_ok_robust, na.rm = TRUE)

  lines <- c(
    lines,
    "",
    "OVERALL RECOVERY CHECKS",
    paste0("  Unadjusted models: all bias_ok = ", overall_unadj_bias,
           "; all robust coverage_ok = ", overall_unadj_cov),
    paste0("  All reported models: all bias_ok = ", overall_all_bias,
           "; all robust coverage_ok = ", overall_all_cov),
    "  The all-model check is stringent: with 55 censored subjects and Prentice weights of 16.22, adjusted models can show finite-sample bias/undercoverage even when the implementation is correct.",
    "",
    "END-TO-END SCRIPT CHECK",
    paste0("  Pass: ", e2e$pass),
    paste0("  Output directory: ", e2e$output_dir),
    paste0("  Simulated input: ", e2e$data_path)
  )
  for (i in seq_len(nrow(e2e$checks))) {
    lines <- c(lines, paste0("  ", if (isTRUE(e2e$checks$pass[i])) "PASS" else "FAIL",
                             " | ", e2e$checks$check[i],
                             " | ", e2e$checks$detail[i]))
  }

  lines <- c(
    lines,
    "",
    "INTERPRETATION",
    "  This is a synthetic validation of the analysis code, not a clinical result.",
    "  A finite-sample bias/coverage check cannot prove validity, but it can detect gross weighting or implementation errors."
  )

  writeLines(lines, file.path(args$outdir, "simulation_summary.txt"))
  cat(paste(lines, collapse = "\n"), "\n")
}

if (sys.nframe() == 0L) main()
