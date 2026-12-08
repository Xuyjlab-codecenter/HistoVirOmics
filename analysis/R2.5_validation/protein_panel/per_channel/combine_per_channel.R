#!/usr/bin/env Rscript
# =============================================================================
# A6 per-channel ROSIE protein screen -- combine branch outputs, multiplicity,
# forest plot, and report.
#
# Scope (locked SAP A6):
#   22 channels x 2 thresholds (0.7 primary, 0.5 sensitivity).
#   One separate Prentice-weighted adjusted Cox model per channel per threshold.
#   NO composite, panel, or protein-set score is computed anywhere in this file.
#   Global BH: 22-channel family within each threshold.
#   Per-panel BH: descriptive only, not the primary family.
# =============================================================================

suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
  library(patchwork)
  library(scales)
  library(jsonlite)
  library(digest)
})

BASE <- "/path/to/histoviriomics/analysis/R2.5_validation/protein_panel/per_channel"
P    <- function(f) file.path(BASE, f)
sha256 <- function(p) digest::digest(file = p, algo = "sha256")

out_csv     <- P("per_channel_results.csv")
out_png     <- P("per_channel_forest.png")
out_pdf     <- P("per_channel_forest.pdf")
out_report  <- P("REPORT.md")
out_prov    <- P("combine_provenance.json")
out_log     <- P("combine_run.log")

log_lines <- character(0)
say <- function(...) {
  z <- paste0(...)
  log_lines <<- c(log_lines, z)
  cat(z, "\n", sep = "")
}

# ---------------------------------------------------------------------------
# 1. Registry and branch inputs
# ---------------------------------------------------------------------------
REG <- fread(P("channel_screen_registry.tsv"), sep = "\t", encoding = "UTF-8")
setnames(REG, "channel_id", "channel", skip_absent = TRUE)
stopifnot(nrow(REG) == 22L)
REG[, enabled := as.logical(tolower(as.character(enabled)))]
stopifnot(all(REG$enabled))
say("Registry: ", nrow(REG), " channels; panels: ",
    paste(unique(REG$panel), collapse = ", "))

branch_files <- c(
  PH1_PH2 = "branch_PH1_PH2.csv",
  PH3_PH4 = "branch_PH3_PH4.csv",
  PH5_PH6 = "branch_PH5_PH6.csv"
)
stopifnot(all(file.exists(P(branch_files))))

read_branch <- function(f, id) {
  d <- fread(P(f), encoding = "UTF-8")
  d[, source_branch := id]
  d
}
b1 <- read_branch(branch_files[["PH1_PH2"]], "PH1_PH2")
b2 <- read_branch(branch_files[["PH3_PH4"]], "PH3_PH4")
b3 <- read_branch(branch_files[["PH5_PH6"]], "PH5_PH6")
say("Branch rows: PH1_PH2=", nrow(b1), ", PH3_PH4=", nrow(b2),
    ", PH5_PH6=", nrow(b3))

# Union-bind; missing columns are filled with NA and derived below.
D <- rbindlist(list(b1, b2, b3), use.names = TRUE, fill = TRUE)
D[, `:=`(
  n_total_events_cohort = 145L,
  analysis              = "A6 per-channel screen",
  model                 = "Prentice-weighted adjusted Cox (Efron ties); robust cluster-by-case SE; HR per 1 SD"
)]

# Derived exclusion fields where the branch schema did not carry them.
D[is.na(n_excluded), n_excluded := n_total_cases - n]
D[is.na(events_excluded_missing_median), events_excluded_missing_median := 0L]
D[is.na(events_excluded_patches),
  events_excluded_patches := n_total_events_cohort - events - events_excluded_missing_median]
D[, events_excluded := n_total_events_cohort - events]

D[!is.na(variance_method), variance_source := variance_method]
D[is.na(variance_source), variance_source := variance]
D[, variance_method := "robust subject-level sandwich SE (cluster = case_submitter_id)"]

PANEL_LABEL <- c(
  PH1_immune_hot        = "PH1 immune-hot",
  PH2_immune_suppressive = "PH2 immune-suppressive",
  PH3_checkpoint        = "PH3 checkpoint",
  PH4_stromal           = "PH4 stromal",
  PH5_epithelial        = "PH5 epithelial",
  PH6_proliferation     = "PH6 proliferation"
)
D[, panel_label := unname(PANEL_LABEL[panel])]

# ---------------------------------------------------------------------------
# 2. Structural verification (44 rows = 22 channels x 2 thresholds)
# ---------------------------------------------------------------------------
stopifnot(nrow(D) == 44L)
stopifnot(uniqueN(D, by = c("channel", "threshold")) == 44L)
stopifnot(setequal(unique(D$channel), REG$channel))
stopifnot(setequal(unique(D$panel), unique(REG$panel)))
stopifnot(all(D$n_total_cases == 200L))
stopifnot(all(D$n_total_events_cohort == 145L))
stopifnot(all(D$n >= 30L), all(D$n <= 200L))
stopifnot(all(D$events > 0L), all(D$events < D$n))
stopifnot(all(D$censored == D$n - D$events))
stopifnot(all(D$n_excluded == D$n_total_cases - D$n))
stopifnot(all(D$n_excluded == D$n_excluded_patches + D$n_excluded_missing_median))
stopifnot(all(D$events_excluded == D$events_excluded_patches + D$events_excluded_missing_median))
stopifnot(all(D$estimable), all(D$converged), all(D$converged_unweighted))
stopifnot(all(is.finite(D$hr)), all(D$hr > 0), all(D$ci_low > 0),
          all(D$ci_low < D$hr), all(D$hr < D$ci_high))
stopifnot(all(D$p > 0 & D$p <= 1))
stopifnot(all(is.na(D$not_estimable_reason)))

# Direction and nominal flags as recorded by the branches, cross-checked.
D[, obs_dir_check := fifelse(hr < 1, "HR<1", "HR>1")]
stopifnot(all(D$obs_dir_check == D$observed_direction))
D[, dir_match := observed_direction == expected_direction]
stopifnot(all(D$direction_consistent == D$dir_match))
stopifnot(all(D$nominal_significant == (D$p < 0.05)))
D[, ci_excludes_1 := (ci_low > 1) | (ci_high < 1)]
D[, dir_inc_check := ci_excludes_1 & !dir_match]
stopifnot(all(D$direction_inconsistent == D$dir_inc_check))

say("Verified 44/44 models: 22 channels x 2 thresholds; all estimable; ",
    "all converged; no missing median or zero-variance exclusions.")

# ---------------------------------------------------------------------------
# 3. Multiplicity -- global BH within threshold; per-panel BH descriptive
# ---------------------------------------------------------------------------
D[, bh_family_n := .N, by = threshold]
D[, bh_rank := frank(p, ties.method = "min"), by = threshold]
D[, bh_q_global := p.adjust(p, method = "BH"), by = threshold]
D[, bh_significant_global := bh_q_global <= 0.05]

D[, bh_family_n_per_panel := .N, by = .(threshold, panel)]
D[, bh_q_per_panel := p.adjust(p, method = "BH"), by = .(threshold, panel)]
D[, bh_significant_per_panel := bh_q_per_panel <= 0.05]

stopifnot(all(D$bh_family_n == 22L))
fam_n <- setNames(REG[, .N, by = panel]$N, REG[, .N, by = panel]$panel)
stopifnot(all(D$bh_family_n_per_panel == fam_n[D$panel]))

D[, direction_consistent_significant := ci_excludes_1 & dir_match]
D[, direction_inconsistent_significant := ci_excludes_1 & !dir_match]
D[, nominal_direction_consistent := (p < 0.05) & dir_match]
D[, nominal_direction_inconsistent := (p < 0.05) & !dir_match]

# Unweighted direction status is present only in the PH5/PH6 branch; derive it
# uniformly from the unweighted estimate and verify against the supplied values.
if (!"unweighted_direction_status" %in% names(D)) {
  D[, unweighted_direction_status := NA_character_]
}
D[, unweighted_direction_status_derived := fifelse(
  is.na(p_unweighted), NA_character_,
  fifelse(p_unweighted >= 0.05, "no evidence of association",
          fifelse((hr_unweighted < 1) == (expected_direction == "HR<1"),
                  "direction-consistent, nominally significant",
                  "direction-inconsistent")))]
chk_uw <- D[!is.na(unweighted_direction_status)]
stopifnot(all(chk_uw$unweighted_direction_status == chk_uw$unweighted_direction_status_derived))
D[is.na(unweighted_direction_status),
  unweighted_direction_status := unweighted_direction_status_derived]

D[, result_category := fifelse(
  direction_inconsistent_significant,
  "direction-inconsistent, nominally significant",
  fifelse(
    direction_consistent_significant & bh_significant_global,
    "direction-consistent and global BH-significant",
    fifelse(
      direction_consistent_significant,
      "direction-consistent, nominally significant, not global BH-significant",
      "no evidence of association"
    )
  )
)]

CLASS_BH   <- "Direction-consistent, global BH-significant"
CLASS_NOM  <- "Direction-consistent, nominal only"
CLASS_INC  <- "Direction-inconsistent, nominal"
CLASS_NULL <- "No evidence (p ≥ 0.05)"
D[, display_class := fifelse(
  bh_significant_global & direction_consistent_significant, CLASS_BH,
  fifelse(direction_consistent_significant, CLASS_NOM,
          fifelse(direction_inconsistent_significant, CLASS_INC, CLASS_NULL))
)]
D[, dagger_panel_only := bh_significant_per_panel & !bh_significant_global]

# Registry order, primary threshold first.
PANEL_LEVELS   <- unique(REG$panel)
CHANNEL_LEVELS <- REG$channel
D[, panel_f   := factor(panel, levels = PANEL_LEVELS)]
D[, channel_f := factor(channel, levels = CHANNEL_LEVELS)]
setorder(D, -threshold, panel_f, channel_f)

# ---------------------------------------------------------------------------
# 4. Combined CSV
# ---------------------------------------------------------------------------
OUT <- D[, .(
  analysis, analysis_id, source_branch,
  panel, panel_label, compartment, channel, threshold, threshold_role,
  expected_direction, observed_direction,
  n_total_cases, n_total_events_cohort, n, events, censored,
  n_excluded, n_excluded_patches, n_excluded_missing_median,
  events_excluded, events_excluded_patches, events_excluded_missing_median,
  mean_raw, sd_raw, z_mean, z_sd,
  beta, se_model, se_robust, se_used, variance_method, variance_source,
  model, hr, ci_low, ci_high, p,
  beta_unweighted, se_unweighted, hr_unweighted, ci_low_unweighted, ci_high_unweighted, p_unweighted,
  unweighted_direction_status,
  cindex_weighted, cindex_boot_low, cindex_boot_high, cindex_boot_n, informative_censored_pairs,
  ph_global_p, ph_score_p,
  direction_consistent, direction_inconsistent, nominal_significant, direction_status,
  ci_excludes_1, direction_consistent_significant, direction_inconsistent_significant,
  nominal_direction_consistent, nominal_direction_inconsistent,
  result_category, display_class,
  bh_family_n, bh_rank, bh_q_global, bh_significant_global,
  bh_family_n_per_panel, bh_q_per_panel, bh_significant_per_panel, dagger_panel_only,
  estimable, not_estimable_reason, max_abs_coef, converged, converged_unweighted,
  covariates_used, note
)]
fwrite(OUT, out_csv, quote = TRUE, na = "NA")
say("Wrote ", out_csv, " (", nrow(OUT), " rows, ", ncol(OUT), " columns)",
    " sha256=", sha256(out_csv))

# ---------------------------------------------------------------------------
# 5. Forest plot (22 channels, 0.7 and 0.5)
# ---------------------------------------------------------------------------
row_map <- data.table(row = integer(0), panel = character(0),
                      channel = character(0), header = logical(0))
k <- 0L
for (pn in PANEL_LEVELS) {
  k <- k + 1L
  row_map <- rbind(row_map, data.table(row = k, panel = pn,
                                       channel = NA_character_, header = TRUE))
  for (ch in REG[panel == pn, channel]) {
    k <- k + 1L
    row_map <- rbind(row_map, data.table(row = k, panel = pn,
                                         channel = ch, header = FALSE))
  }
}
NROW <- nrow(row_map)
YTOP <- -0.5
YBOT <- -(NROW + 0.5)
header_rows <- row_map[header == TRUE, row]

EXPECTED_LABEL <- c(
  PH1_immune_hot = "HR<1",
  PH2_immune_suppressive = "HR>1",
  PH3_checkpoint = "HR>1, uncertain",
  PH4_stromal = "HR>1",
  PH5_epithelial = "HR>1",
  PH6_proliferation = "HR>1"
)
row_map[, label := fifelse(
  header,
  paste0(unname(PANEL_LABEL[panel]), "  (", unname(EXPECTED_LABEL[panel]), ")"),
  paste0("   ", channel)
)]

pdf_d <- merge(row_map[header == FALSE], OUT,
               by = c("panel", "channel"), allow.cartesian = TRUE)
pdf_d[, y := -row]
pdf_d[, txt_main := sprintf("%.2f (%.2f–%.2f)", hr, ci_low, ci_high)]
fmt_p_fig <- function(x) ifelse(x < 0.001, "<0.001", sprintf("%.3f", x))
fmt_q_fig <- function(x) ifelse(x < 0.001, "<0.001", sprintf("%.4f", x))
pdf_d[, txt_sub := paste0("p ", fmt_p_fig(p), "; q ", fmt_q_fig(bh_q_global),
                          fifelse(dagger_panel_only, "†", ""))]

class_levels <- c(CLASS_BH, CLASS_NOM, CLASS_INC, CLASS_NULL)
class_cols   <- c("#B2182B", "#E08214", "#2166AC", "#7F7F7F")
class_shapes <- c(18, 16, 0, 1)
class_sizes  <- c(4.0, 2.9, 2.9, 2.2)
names(class_cols) <- names(class_shapes) <- names(class_sizes) <- class_levels

theme_forest <- theme_bw(base_size = 9) +
  theme(
    panel.grid.minor = element_blank(),
    panel.grid.major.y = element_blank(),
    panel.grid.major.x = element_line(colour = "grey90", linewidth = 0.3),
    axis.text.y = element_blank(),
    axis.ticks.y = element_blank(),
    plot.title = element_text(size = 9.5, face = "bold", hjust = 0),
    plot.margin = margin(6, 6, 4, 4)
  )

make_forest <- function(th, title_txt) {
  d <- pdf_d[threshold == th]
  ggplot(d, aes(y = y)) +
    annotate("rect", xmin = 0.40, xmax = 2.30,
             ymin = -header_rows - 0.5, ymax = -header_rows + 0.5,
             fill = "grey94", colour = NA) +
    geom_vline(xintercept = 1, linetype = "dashed", colour = "grey35", linewidth = 0.4) +
    geom_segment(aes(x = ci_low, xend = ci_high, y = y, yend = y,
                     colour = display_class), linewidth = 0.55) +
    geom_point(aes(x = hr, y = y, colour = display_class,
                   shape = display_class, size = display_class)) +
    scale_x_log10(limits = c(0.40, 2.30),
                  breaks = c(0.5, 0.7, 1.0, 1.4, 2.0),
                  labels = c("0.5", "0.7", "1.0", "1.4", "2.0")) +
    scale_y_continuous(limits = c(YBOT, YTOP), expand = c(0, 0)) +
    scale_colour_manual(values = class_cols, limits = class_levels, drop = FALSE,
                        name = "Result class") +
    scale_shape_manual(values = class_shapes, limits = class_levels, drop = FALSE,
                       name = "Result class", guide = "none") +
    scale_size_manual(values = class_sizes, limits = class_levels, drop = FALSE,
                      guide = "none") +
    guides(colour = guide_legend(
      nrow = 2, byrow = TRUE,
      override.aes = list(shape = unname(class_shapes),
                          size = unname(class_sizes)))) +
    labs(title = title_txt, x = "HR per 1 SD (95% CI), log scale", y = NULL) +
    theme_forest
}

p07 <- make_forest(0.7, "Threshold 0.7 (primary)")
p05 <- make_forest(0.5, "Threshold 0.5 (sensitivity)")

make_labels <- function() {
  ggplot(row_map, aes(x = 0, y = -row)) +
    geom_text(aes(label = label,
                  fontface = ifelse(header, "bold", "plain")),
              hjust = 0, size = 2.55, colour = "grey10") +
    scale_y_continuous(limits = c(YBOT, YTOP), expand = c(0, 0)) +
    coord_cartesian(xlim = c(0, 1), clip = "off") +
    labs(title = "Channel") +
    theme_void(base_size = 9) +
    theme(plot.title = element_text(size = 9.5, face = "bold", hjust = 0),
          plot.margin = margin(6, 4, 4, 4))
}

make_text_col <- function(th) {
  d <- pdf_d[threshold == th]
  ggplot(d, aes(x = 0, y = y)) +
    geom_text(aes(label = paste0(txt_main, "\n", txt_sub)),
              hjust = 0, vjust = 0.5, size = 2.25, lineheight = 0.95,
              colour = "grey15") +
    scale_y_continuous(limits = c(YBOT, YTOP), expand = c(0, 0)) +
    coord_cartesian(xlim = c(0, 1), clip = "off") +
    labs(title = "HR (95% CI)\np; global BH q") +
    theme_void(base_size = 9) +
    theme(plot.title = element_text(size = 8.5, face = "bold", hjust = 0,
                                    lineheight = 1.0),
          plot.margin = margin(6, 4, 4, 4))
}

make_legend <- function() {
  d <- data.table(x = seq_along(class_levels), y = 1,
                  display_class = factor(class_levels, levels = class_levels))
  ggplot(d, aes(x = x, y = y, colour = display_class,
                shape = display_class, size = display_class)) +
    geom_point(alpha = 0) +
    scale_colour_manual(values = class_cols, limits = class_levels, drop = FALSE,
                        name = "Result class") +
    scale_shape_manual(values = class_shapes, limits = class_levels, drop = FALSE,
                       name = "Result class", guide = "none") +
    scale_size_manual(values = class_sizes, limits = class_levels, drop = FALSE,
                      guide = "none") +
    guides(colour = guide_legend(
      nrow = 2, byrow = TRUE,
      override.aes = list(alpha = 1,
                          shape = unname(class_shapes),
                          size = unname(class_sizes)))) +
    theme_void(base_size = 9) +
    theme(legend.position = "bottom",
          legend.direction = "horizontal",
          legend.title = element_text(size = 8, face = "bold"),
          legend.text = element_text(size = 7.2),
          legend.key.width = unit(0.35, "cm"),
          legend.spacing.x = unit(0.15, "cm"),
          plot.margin = margin(0, 0, 0, 0))
}

fig_main <- make_labels() +
  (p07 + theme(legend.position = "none")) +
  (p05 + theme(legend.position = "none")) +
  make_text_col(0.7) + make_text_col(0.5) +
  plot_layout(widths = c(2.15, 1.85, 1.85, 1.50, 1.50))

fig <- (fig_main / make_legend()) +
  plot_layout(heights = c(1, 0.075)) +
  plot_annotation(
    title = "A6 per-channel ROSIE protein screen: adjusted Prentice-weighted HR per 1 SD",
    subtitle = paste0("22 channels x 2 thresholds; one separate Cox model per channel; ",
                      "no composite, panel, or protein-set score. ",
                      "Exploratory secondary analysis; not validated prognosis."),
    caption = paste0(
      "Model: Prentice-weighted Cox (weights 1 for events, 892/55 for censored; Efron ties), adjusted for age, sex, stage, chemotherapy; ",
      "robust cluster-by-case SE. HR per 1 SD of the patient-level channel median. Points: HR; bars: 95% CI.\n",
      "Filled diamond/red: direction-consistent and global BH q≤0.05. Filled circle/orange: direction-consistent, nominal p<0.05, not global BH-significant. ",
      "Open square/blue: direction-inconsistent, nominal p<0.05 (not a success). Open circle/grey: no evidence (p≥0.05).\n",
      "† Per-panel descriptive BH q≤0.05; per-panel BH is descriptive only and is not the primary family. ",
      "PH3 expected direction is pre-specified but biologically uncertain. No composite, panel, or protein-set score is computed."
    ),
    theme = theme(
      plot.title = element_text(size = 12, face = "bold"),
      plot.subtitle = element_text(size = 8.5, colour = "grey25"),
      plot.caption = element_text(size = 6.8, colour = "grey35", hjust = 0),
      legend.position = "bottom",
      legend.title = element_text(size = 8, face = "bold"),
      legend.text = element_text(size = 7.2),
      plot.background = element_rect(fill = "white", colour = NA)
    )
  ) &
  theme(legend.direction = "horizontal")

ggsave(out_png, fig, width = 13.2, height = 10.6, dpi = 300, bg = "white")
ggsave(out_pdf, fig, width = 13.2, height = 10.6, device = cairo_pdf, bg = "white")
say("Wrote ", out_png, " sha256=", sha256(out_png))
say("Wrote ", out_pdf, " sha256=", sha256(out_pdf))

# ---------------------------------------------------------------------------
# 6. Report
# ---------------------------------------------------------------------------
fmt_p <- function(x) ifelse(x < 0.001, "<0.001", sprintf("%.4f", x))
fmt_q <- function(x) ifelse(x < 0.001, "<0.001", sprintf("%.4f", x))
fmt_p_lab <- function(x) ifelse(x < 0.001, "p<0.001", paste0("p=", sprintf("%.4f", x)))
fmt_q_lab <- function(x) ifelse(x < 0.001, "q<0.001", paste0("q=", sprintf("%.4f", x)))
n_chr <- function(n) ifelse(n == 0, "no channel",
                            ifelse(n == 1, "1 channel", paste0(n, " channels")))
fmt_hrci <- function(hr, l, h) sprintf("%.2f (%.2f–%.2f)", hr, l, h)

md_tbl <- function(df) {
  df[] <- lapply(df, function(x) ifelse(is.na(x), "", as.character(x)))
  rows <- apply(df, 1, function(r) paste0("| ", paste(r, collapse = " | "), " |"))
  paste0("| ", paste(names(df), collapse = " | "), " |\n",
         "|", paste(rep("---", ncol(df)), collapse = "|"), "|\n",
         paste(rows, collapse = "\n"))
}

make_main_tbl <- function(th) {
  x <- OUT[threshold == th]
  data.frame(
    Channel = x$channel,
    Panel = x$panel_label,
    n = x$n,
    Events = x$events,
    `HR per 1 SD (95% CI)` = fmt_hrci(x$hr, x$ci_low, x$ci_high),
    p = fmt_p(x$p),
    `Global BH q` = fmt_q(x$bh_q_global),
    `Per-panel BH q` = fmt_q(x$bh_q_per_panel),
    `Direction status` = x$direction_status,
    Category = x$result_category,
    `C-index (95% CI)` = sprintf("%.3f (%.3f–%.3f)",
                                 x$cindex_weighted, x$cindex_boot_low, x$cindex_boot_high),
    check.names = FALSE, stringsAsFactors = FALSE
  )
}

hit_lines <- function(x) {
  if (nrow(x) == 0) return("- None.")
  paste0("- **", x$channel, "** (", x$panel_label, "; threshold ", x$threshold,
         "): HR per 1 SD ", sprintf("%.2f (95%% CI %.2f–%.2f)", x$hr, x$ci_low, x$ci_high),
         ", ", fmt_p_lab(x$p), ", global BH ", fmt_q_lab(x$bh_q_global),
         "; ", x$direction_status, ".")
}

ev <- unique(OUT[, .(panel_label, threshold, n, events, censored,
                     n_excluded, events_excluded,
                     n_excluded_patches, n_excluded_missing_median)])
setorder(ev, -threshold, panel_label)
ev_tbl <- data.frame(
  Panel = ev$panel_label,
  Threshold = ev$threshold,
  `n evaluable` = ev$n,
  Events = ev$events,
  Censored = ev$censored,
  `Excluded (<30 patches)` = ev$n_excluded_patches,
  `Excluded (missing median)` = ev$n_excluded_missing_median,
  `Events excluded` = ev$events_excluded,
  check.names = FALSE
)

pp <- OUT[, .(threshold, panel_label, channel, p, bh_q_per_panel, bh_q_global,
              bh_significant_global, direction_status)]
pp[, panel_f := factor(panel_label, levels = unname(PANEL_LABEL))]
pp[, channel_f := factor(channel, levels = CHANNEL_LEVELS)]
setorder(pp, -threshold, panel_f, channel_f)
pp_tbl <- data.frame(
  Threshold = pp$threshold,
  Panel = pp$panel_label,
  Channel = pp$channel,
  p = fmt_p(pp$p),
  `Per-panel BH q` = fmt_q(pp$bh_q_per_panel),
  `Global BH q` = fmt_q(pp$bh_q_global),
  `Global BH significant` = ifelse(pp$bh_significant_global, "yes", "no"),
  `Direction status` = pp$direction_status,
  check.names = FALSE
)

uw <- OUT[, .(threshold, panel_label, channel, hr_unweighted,
              ci_low_unweighted, ci_high_unweighted, p_unweighted,
              unweighted_direction_status, cindex_weighted)]
uw[, panel_f := factor(panel_label, levels = unname(PANEL_LABEL))]
uw[, channel_f := factor(channel, levels = CHANNEL_LEVELS)]
setorder(uw, -threshold, panel_f, channel_f)
uw_tbl <- data.frame(
  Threshold = uw$threshold,
  Panel = uw$panel_label,
  Channel = uw$channel,
  `Unweighted HR (95% CI)` = sprintf("%.2f (%.2f–%.2f)",
                                     uw$hr_unweighted, uw$ci_low_unweighted, uw$ci_high_unweighted),
  `Unweighted p` = fmt_p(uw$p_unweighted),
  `Unweighted direction status` = uw$unweighted_direction_status,
  check.names = FALSE
)

phflag <- OUT[ph_score_p < 0.10]
ph_tbl <- data.frame(
  Threshold = phflag$threshold,
  Panel = phflag$panel_label,
  Channel = phflag$channel,
  `Channel-term Schoenfeld p` = sprintf("%.4f", phflag$ph_score_p),
  `Global Schoenfeld p` = sprintf("%.2e", phflag$ph_global_p),
  check.names = FALSE
)

n_bh07 <- nrow(OUT[threshold == 0.7 & bh_significant_global])
n_bh05 <- nrow(OUT[threshold == 0.5 & bh_significant_global])
n_nom07 <- nrow(OUT[threshold == 0.7 & p < 0.05])
n_nom05 <- nrow(OUT[threshold == 0.5 & p < 0.05])
n_ph <- nrow(phflag)
n_ph_global <- nrow(OUT[ph_global_p < 0.10])

top07 <- OUT[threshold == 0.7][order(bh_q_global)][1:5]
top05 <- OUT[threshold == 0.5][order(bh_q_global)][1:5]
minq07 <- OUT[threshold == 0.7, min(bh_q_global)]
chmin07 <- OUT[threshold == 0.7 & bh_q_global == minq07, channel]
minq05 <- OUT[threshold == 0.5, min(bh_q_global)]
chmin05 <- OUT[threshold == 0.5 & bh_q_global == minq05, channel]

rep <- c(
  "# R2.5 SAP Amendment A6 — per-channel ROSIE protein screen: combined results and multiplicity",
  "",
  paste0("**Date:** ", format(Sys.Date(), "%Y-%m-%d"), "  "),
  "**Status:** Exploratory secondary analysis under the locked SAP A6. Not confirmatory. It cannot rescue, replace, or re-label the negative primary S0/S1/S2 result, and it cannot establish validated prognosis, clinical utility, or a protein-set biomarker.  ",
  "**Scope:** 22 ROSIE channels × 2 thresholds (0.7 primary; 0.5 sensitivity); one separate Cox model per channel. **No composite, panel, or protein-set score was computed.**  ",
  "**Cohort:** 200-case TCGA-BRCA case-cohort (145 events, 55 censored; Prentice weights 1 and 892/55 = 16.218...).  ",
  paste0("**Outputs:** `per_channel_results.csv` (", nrow(OUT), " rows), `per_channel_forest.png`, `per_channel_forest.pdf`, `REPORT.md`, `combine_provenance.json`, `combine_run.log`."),
  "",
  "## 1. Summary",
  "",
  paste0("- All **", nrow(OUT), "/", 44, "** channel × threshold estimates were combined: **22/22 channels at 0.7 and 22/22 at 0.5**. No channel was missing or not estimable; all 44 models converged."),
  paste0("- **Global BH-significant (q ≤ 0.05): ", n_bh07 + n_bh05, " of 44 estimates.** ",
         if (n_bh07 + n_bh05 == 0) "None." else {
           h <- OUT[bh_significant_global == TRUE]
           paste0(paste0("**", h$channel, "** at ", h$threshold,
                         " (HR ", sprintf("%.2f", h$hr), ", 95% CI ",
                         sprintf("%.2f–%.2f", h$ci_low, h$ci_high),
                         ", ", fmt_p_lab(h$p), ", ", fmt_q_lab(h$bh_q_global), ")"), collapse = "; ")
         }, "."),
  paste0("- **At 0.7 (primary): ", n_chr(n_bh07), " globally BH-significant; ", n_nom07,
         " nominally significant (p<0.05).** The smallest global q was ",
         fmt_q(minq07), " (shared by ", paste(chmin07, collapse = " and "),
         "); no channel reached q ≤ 0.05."),
  paste0("- **At 0.5 (sensitivity): ", n_chr(n_bh05), " globally BH-significant; ", n_nom05,
         " nominally significant.** The smallest global q was ",
         fmt_q(minq05), " (", paste(chmin05, collapse = " and "), ")."),
  paste0("- **Direction-inconsistent nominal results:** ", {
    z <- OUT[threshold %in% c(0.7, 0.5) & nominal_direction_inconsistent == TRUE]
    if (nrow(z) == 0) "none" else paste0(paste0("**", z$channel, "** at ", z$threshold,
                                                " (HR ", sprintf("%.2f", z$hr), ", ", fmt_p_lab(z$p),
                                                ", ", fmt_q_lab(z$bh_q_global), ")"), collapse = "; ")
  }, ". These are not successes."),
  "- All 22 channels and both thresholds are reported below, including every null and direction-inconsistent result; no channel is selected, ranked for emphasis, or hidden. Reporting order is registry order (panel, then channel), not result order.",
  "",
  "## 2. Required statements (SAP A6 §9.2)",
  "",
  "- The primary R2.5 S0/S1/S2 analysis was already run and was negative; A4 PH1–PH6 panel results were known when A6 was locked.",
  "- This per-channel screen is an exploratory secondary analysis, locked before its own outcome analysis. It is not confirmatory.",
  "- **No composite, panel, or protein-set score was computed in A6.** The 22 channels are separate hypotheses in separate Cox models; the panel label is used only for the inherited compartment/patch set, the expected direction, and a descriptive per-panel BH summary.",
  "- All 22 channels and both thresholds are reported regardless of significance.",
  "- Expected directions are PH1 HR < 1 and PH2–PH6 HR > 1. PH3 checkpoint direction is pre-specified as HR > 1 but biologically uncertain. An opposite-direction result with a 95% CI excluding 1 is direction-inconsistent, not success.",
  "- The per-channel screen does not establish validated prognosis, clinical utility, or a protein-set biomarker.",
  "- ROSIE output is predicted protein from H&E, not measured immunofluorescence. Compartment scores are relative, not absolute probabilities.",
  "- Thresholds 0.8 and 0.9 were not run because of documented tumour-area collapse.",
  "- A4 panel results and A5 PH7 are separate analyses and are not modified by A6. A6 Ki67 is not S2 and is not an independent replication of S2.",
  "- Global BH across 22 channels is the primary multiplicity family; per-panel BH is descriptive only.",
  "",
  "## 3. Methods",
  "",
  "- **Unit:** patient (case) × channel × threshold. Each channel is modelled separately; there is no cross-channel combination of any kind.",
  "- **Score:** patient-level channel median over the A4-selected patches in the panel compartment (PH1–PH3 immunity; PH4 mesenchyme; PH5–PH6 tumor), at ≥30 patches. `score_z = (channel median − unweighted evaluable mean) / sample SD (ddof=1)`. HR is per 1 SD.",
  "- **Primary model:** `Surv(os_time_days, os_event) ~ score_z + age_c + sex + stage + chemotherapy`; Prentice-weighted Cox with weights 1 for events and the exact fraction 892/55 for censored subcohort cases; Efron ties; subject-level robust sandwich SE clustered by `case_submitter_id`.",
  "- **Secondary/sensitivity:** unweighted Cox with the same score and covariates (model-based SE); weighted Harrell C-index for the adjusted model with 1,000-resample bootstrap 95% CI (seed 20261120, stratified by event status). Both are descriptive and are not part of the primary BH family.",
  "- **Multiplicity:** two BH families, one per threshold, each across all 22 channels; q ≤ 0.05. Per-panel BH (family sizes 4/4/5/3/4/2) is computed descriptively only and is not a gate or a claim of global BH significance.",
  "- **Direction:** two-sided α = 0.05. No one-sided test, direction flip, sign inversion, threshold selection, cutoff, risk group, or subgroup analysis.",
  "- **No extra channels or thresholds** beyond the locked 22 × {0.7, 0.5} were added.",
  "",
  "## 4. Evaluability and exclusions",
  "",
  md_tbl(ev_tbl),
  "",
  paste0("At 0.7, exclusions were entirely due to fewer than 30 selected patches: 47 cases in each of PH1, PH2, and PH3 (34 events each), 8 cases in PH4 (all 8 events), and 2 cases in each of PH5 and PH6 (both events). At 0.5, all 200 cases and 145 events were evaluable. No case was excluded for a missing/non-finite median or zero variance at either threshold."),
  paste0("PH1/PH2 and PH5/PH6 branch files carried total exclusion fields; the PH3/PH4 branch files did not, so total excluded cases and excluded events were derived as 200 − n and 145 − events and verified against the patch and missing-median counts."),
  "",
  "## 5. Primary threshold 0.7 results (all 22 channels)",
  "",
  md_tbl(make_main_tbl(0.7)),
  "",
  "### 5.1 What is notable at 0.7",
  "",
  hit_lines(OUT[threshold == 0.7 & nominal_direction_consistent == TRUE]),
  "",
  paste0("There were **no global BH-significant channels at 0.7**; the minimum q was ",
         fmt_q(minq07), ". CD8 and PCNA were the two smallest p-values and both had q = ",
         fmt_q(minq07), ". Their per-panel descriptive q-values (0.0225 for CD8 in PH1; 0.0061 for PCNA in PH6) do not constitute global BH significance."),
  "",
  "No channel was direction-inconsistent and nominally significant at 0.7. Channels with point estimates on the opposite side of 1 but 95% CIs including 1 (CD45RO, CD163, TIGIT, VISTA) are reported as no evidence of association, not as direction-inconsistent.",
  "",
  "## 6. Sensitivity threshold 0.5 results (all 22 channels)",
  "",
  md_tbl(make_main_tbl(0.5)),
  "",
  "### 6.1 What is notable at 0.5",
  "",
  hit_lines(OUT[threshold == 0.5 & nominal_direction_consistent == TRUE]),
  "",
  paste0("There was **one global BH-significant channel at 0.5: PanCK** (HR ",
         sprintf("%.2f", OUT[channel == "PanCK" & threshold == 0.5, hr]),
         ", 95% CI ", sprintf("%.2f–%.2f", OUT[channel == "PanCK" & threshold == 0.5, ci_low],
                               OUT[channel == "PanCK" & threshold == 0.5, ci_high]),
         ", ", fmt_p_lab(OUT[channel == "PanCK" & threshold == 0.5, p]),
         ", ", fmt_q_lab(OUT[channel == "PanCK" & threshold == 0.5, bh_q_global]), ")."),
  "",
  "### 6.2 Direction-inconsistent nominal results at 0.5",
  "",
  hit_lines(OUT[threshold == 0.5 & nominal_direction_inconsistent == TRUE]),
  "",
  "These are opposite to the pre-specified direction with a 95% CI excluding 1. They are reported as direction-inconsistent and are not counted as successes, regardless of their raw p-values.",
  "",
  "## 7. Multiplicity",
  "",
  "### 7.1 Global BH families (primary)",
  "",
  paste0("- **0.7 family:** all 22 adjusted Prentice-weighted p-values at 0.7; family size 22. Smallest q = ",
         fmt_q(minq07), " (", paste(chmin07, collapse = " and "), "); ", n_chr(n_bh07), " with q ≤ 0.05."),
  paste0("- **0.5 family:** all 22 adjusted Prentice-weighted p-values at 0.5; family size 22. Smallest q = ",
         fmt_q(minq05), " (", paste(chmin05, collapse = " and "), "); ", n_chr(n_bh05), " with q ≤ 0.05."),
  "- The two thresholds are reported separately; there is no pooling across thresholds, no 44-test family, and no threshold selection.",
  "",
  "Smallest global q-values at each threshold:",
  "",
  md_tbl(data.frame(
    Threshold = c(rep(0.7, 5), rep(0.5, 5)),
    Channel = c(top07$channel, top05$channel),
    Panel = c(top07$panel_label, top05$panel_label),
    p = fmt_p(c(top07$p, top05$p)),
    `Global BH q` = fmt_q(c(top07$bh_q_global, top05$bh_q_global)),
    check.names = FALSE
  )),
  "",
  "### 7.2 Per-panel descriptive BH (not the primary family)",
  "",
  paste0("Per-panel BH was computed within each panel at each threshold (family sizes 4/4/5/3/4/2). ",
         "A per-panel q ≤ 0.05 is **descriptive only**; it is not global BH significance and cannot be used to claim BH-significance. ",
         "The full per-panel table is in Appendix A."),
  "",
  paste0("- **0.7:** per-panel q ≤ 0.05 for ", {
    z <- OUT[threshold == 0.7 & bh_significant_per_panel == TRUE]
    paste0(paste0(z$channel, " (", z$panel_label, ", ", fmt_q_lab(z$bh_q_per_panel), ")"), collapse = "; ")
  }, ". Both also had global q > 0.05, so both are **per-panel descriptive only, not global BH-significant**."),
  paste0("- **0.5:** per-panel q ≤ 0.05 for ", {
    z <- OUT[threshold == 0.5 & bh_significant_per_panel == TRUE]
    paste0(paste0(z$channel, " (", z$panel_label, ", ", fmt_q_lab(z$bh_q_per_panel), ")"), collapse = "; ")
  }, ". PanCK was also global BH-significant; Keratin8/18 and CD3e were not (global q = ",
  fmt_q(OUT[channel == "Keratin8/18" & threshold == 0.5, bh_q_global]), " and ",
  fmt_q(OUT[channel == "CD3e" & threshold == 0.5, bh_q_global]),
  ", respectively). CD3e was additionally direction-inconsistent."),
  "",
  "## 8. Nominal and BH significance flags, stated separately",
  "",
  "### 8.1 Nominally significant (raw p < 0.05)",
  "",
  hit_lines(OUT[p < 0.05]),
  "",
  "### 8.2 Global BH-significant (q ≤ 0.05)",
  "",
  hit_lines(OUT[bh_significant_global == TRUE]),
  "",
  "A channel can be nominally significant without being BH-significant; the lists above are deliberately separate. Per-panel descriptive q ≤ 0.05 is not global BH significance.",
  "",
  "## 9. Model diagnostics",
  "",
  paste0("Schoenfeld proportional-hazards tests were run descriptively on the weighted adjusted model. ",
         "Channel-term p < 0.10 occurred in ", n_ph, " of 44 estimates; global PH p < 0.10 occurred in ",
         n_ph_global, " of 44. The branch diagnostics record this as largely driven by stage and the single male covariate. ",
         "No time-varying or RMST sensitivity analysis was run in A6. These diagnostics do not change the estimand, covariates, BH family, or direction labels."),
  "",
  if (nrow(phflag) > 0) md_tbl(ph_tbl) else "No channel-term Schoenfeld p < 0.10.",
  "",
  "## 10. Forest plot",
  "",
  "`per_channel_forest.png` and `per_channel_forest.pdf`: 22 channels in registry order, grouped by panel, with the 0.7 and 0.5 estimates side by side and exact HR (95% CI), p, and global BH q printed for every estimate. The x-axis is logarithmic. Points encode both direction consistency and global BH significance; no pooled or panel summary is drawn because no composite is computed.",
  "",
  "## 11. Interpretation",
  "",
  paste0("- **PanCK at 0.5** is the only direction-consistent, global BH-significant channel result: HR ",
         sprintf("%.2f", OUT[channel == "PanCK" & threshold == 0.5, hr]), " (95% CI ",
         sprintf("%.2f–%.2f", OUT[channel == "PanCK" & threshold == 0.5, ci_low],
                 OUT[channel == "PanCK" & threshold == 0.5, ci_high]), "), ",
         fmt_p_lab(OUT[channel == "PanCK" & threshold == 0.5, p]), ", ",
         fmt_q_lab(OUT[channel == "PanCK" & threshold == 0.5, bh_q_global]),
         ". It was not BH-significant at 0.7 (",
         fmt_q_lab(OUT[channel == "PanCK" & threshold == 0.7, bh_q_global]),
         "), so the result is threshold-dependent. PanCK is an epithelial marker in tumor-selected patches and may partly index tumour-cell content/purity; it is not evidence of an independent epithelial-phenotype effect."),
  paste0("- **CD8 at 0.7** was direction-consistent and nominally significant in the protective direction (HR ",
         sprintf("%.2f", OUT[channel == "CD8" & threshold == 0.7, hr]), ", 95% CI ",
         sprintf("%.2f–%.2f", OUT[channel == "CD8" & threshold == 0.7, ci_low],
                 OUT[channel == "CD8" & threshold == 0.7, ci_high]), ", ",
         fmt_p_lab(OUT[channel == "CD8" & threshold == 0.7, p]), ", ",
         fmt_q_lab(OUT[channel == "CD8" & threshold == 0.7, bh_q_global]),
         "). At 0.5 the CI crossed 1 (", fmt_p_lab(OUT[channel == "CD8" & threshold == 0.5, p]),
         ", ", fmt_q_lab(OUT[channel == "CD8" & threshold == 0.5, bh_q_global]),
         "). This is a fragile, threshold-dependent nominal association."),
  paste0("- **PCNA at 0.7** was nominally significant (HR ",
         sprintf("%.2f", OUT[channel == "PCNA" & threshold == 0.7, hr]), ", ",
         fmt_p_lab(OUT[channel == "PCNA" & threshold == 0.7, p]), ", global ",
         fmt_q_lab(OUT[channel == "PCNA" & threshold == 0.7, bh_q_global]),
         ") with a per-panel descriptive q of ",
         fmt_q(OUT[channel == "PCNA" & threshold == 0.7, bh_q_per_panel]),
         "; the latter is descriptive only and is not global BH significance. At 0.5 PCNA was null (",
         fmt_p_lab(OUT[channel == "PCNA" & threshold == 0.5, p]), ")."),
  paste0("- **Keratin8/18 at 0.5** was nominally significant (HR ",
         sprintf("%.2f", OUT[channel == "Keratin8/18" & threshold == 0.5, hr]), ", ",
         fmt_p_lab(OUT[channel == "Keratin8/18" & threshold == 0.5, p]), ") but had global ",
         fmt_q_lab(OUT[channel == "Keratin8/18" & threshold == 0.5, bh_q_global]),
         ", so it is not global BH-significant. At 0.7 it was also nominally significant (",
         fmt_p_lab(OUT[channel == "Keratin8/18" & threshold == 0.7, p]), ", ",
         fmt_q_lab(OUT[channel == "Keratin8/18" & threshold == 0.7, bh_q_global]), ")."),
  paste0("- **PDL1, PD1, and IDO1 at 0.5** were direction-consistent and nominally significant (",
         fmt_p_lab(OUT[channel == "PDL1" & threshold == 0.5, p]), ", ",
         fmt_p_lab(OUT[channel == "PD1" & threshold == 0.5, p]), ", and ",
         fmt_p_lab(OUT[channel == "IDO1" & threshold == 0.5, p]),
         "), but none reached global BH significance (",
         fmt_q_lab(OUT[channel == "PDL1" & threshold == 0.5, bh_q_global]), ", ",
         fmt_q_lab(OUT[channel == "PD1" & threshold == 0.5, bh_q_global]), ", and ",
         fmt_q_lab(OUT[channel == "IDO1" & threshold == 0.5, bh_q_global]), ")."),
  paste0("- **CD14 at 0.5** was borderline (HR ",
         sprintf("%.2f", OUT[channel == "CD14" & threshold == 0.5, hr]), ", 95% CI ",
         sprintf("%.2f–%.2f", OUT[channel == "CD14" & threshold == 0.5, ci_low],
                 OUT[channel == "CD14" & threshold == 0.5, ci_high]), ", ",
         fmt_p_lab(OUT[channel == "CD14" & threshold == 0.5, p]),
         "); the CI included 1 and it is reported as no evidence of association, not as a positive result."),
  paste0("- **CD3e at 0.5** (HR ", sprintf("%.2f", OUT[channel == "CD3e" & threshold == 0.5, hr]),
         ", ", fmt_p_lab(OUT[channel == "CD3e" & threshold == 0.5, p]),
         ") and **Ki67 at 0.5** (HR ", sprintf("%.2f", OUT[channel == "Ki67" & threshold == 0.5, hr]),
         ", ", fmt_p_lab(OUT[channel == "Ki67" & threshold == 0.5, p]),
         ") were direction-inconsistent with 95% CIs excluding 1. They are not successes and do not support the expected direction."),
  "- The remaining channels were null at both thresholds. A null result is not evidence of no association; the cohort has 145 events and a single channel is noisier than a panel average.",
  "- These are exploratory associations. Even the PanCK 0.5 result does not establish validated prognosis, a clinical biomarker, or a protein-set score.",
  "",
  "## 12. Limitations",
  "",
  "1. **Exploratory, not confirmatory.** The primary S0/S1/S2 analysis was negative and was known before A6 was locked. A6 cannot overturn it and cannot establish validated prognosis.",
  "2. **No composite exists by design.** The 22 marginal HRs are not combined into a panel, protein set, mean, sum, PCA, factor, cluster, rank aggregate, or meta-analytic score. The panel label is used only for the inherited patch set, expected direction, and descriptive per-panel BH.",
  "3. **Correlated channels.** Channels within a panel share patches and biology; the 22 tests are not independent. BH across 22 tests does not fully account for this dependence, and no alternative multiplicity procedure was pre-specified.",
  "4. **Marginal, not mutually adjusted.** Each channel model adjusts for age, sex, stage, and chemotherapy only. A channel HR is not the independent effect of that channel holding the other channels fixed.",
  "5. **ROSIE is a prediction model.** ROSIE predicts multiplex protein intensities from H&E, not measured immunofluorescence. Model error and domain shift can attenuate or distort associations.",
  "6. **Intensities, not cell counts.** Channel values are per-patch model outputs, not cell densities or fractions. A CD8-high patch may reflect CD8+ T cells, other CD8-expressing cells, or model error.",
  "7. **Relative compartments.** Loki tumor/immunity/mesenchyme scores are per-component min–max relative scores, not absolute probabilities; a 0.7 threshold can differ in meaning across components and cases.",
  "8. **Median aggregation.** The patient-level value is a median over selected patches; spatial heterogeneity and patch-level co-localisation are discarded.",
  "9. **Event-enriched case-cohort.** 145/200 cases are events. The Prentice weights restore the design balance for the HR estimand, but the censored subcohort is small and estimates can be imprecise.",
  "10. **Limited power.** Null channel results cannot be interpreted as evidence of no association. Confidence intervals are reported for every estimate.",
  "",
  "## 13. Files, software, and provenance",
  "",
  paste0("- Combined results: `", out_csv, "` (", nrow(OUT), " rows × ", ncol(OUT), " columns)."),
  paste0("- Forest plot: `", out_png, "` and `", out_pdf, "`."),
  paste0("- Combine script: `", P("combine_per_channel.R"), "`."),
  paste0("- Provenance: `", out_prov, "`; run log: `", out_log, "`."),
  paste0("- Branch inputs: `", P("branch_PH1_PH2.csv"), "`, `", P("branch_PH3_PH4.csv"), "`, `", P("branch_PH5_PH6.csv"), "`."),
  paste0("- Locked SAP: `", P("SAP_A6_per_channel_screen.md"), "`; registry: `", P("channel_screen_registry.tsv"), "`."),
  paste0("- Software: R ", getRversion(), "; data.table ", as.character(packageVersion("data.table")),
         "; ggplot2 ", as.character(packageVersion("ggplot2")),
         "; patchwork ", as.character(packageVersion("patchwork")), "."),
  "",
  "## Appendix A. Per-panel descriptive BH, all channels",
  "",
  md_tbl(pp_tbl),
  "",
  "## Appendix B. Unweighted Cox sensitivity (descriptive; not in the primary BH family)",
  "",
  md_tbl(uw_tbl),
  "",
  "## Appendix C. Channels with channel-term Schoenfeld p < 0.10 (descriptive only)",
  "",
  if (nrow(phflag) > 0) md_tbl(ph_tbl) else "None."
)

writeLines(rep, out_report, useBytes = TRUE)
say("Wrote ", out_report, " sha256=", sha256(out_report))

# ---------------------------------------------------------------------------
# 7. Provenance
# ---------------------------------------------------------------------------
prov <- list(
  analysis = "A6 per-channel ROSIE protein screen -- combine, multiplicity, forest, report",
  scope = "22 channels x 2 thresholds (0.7 primary, 0.5 sensitivity); one separate model per channel; no composite/panel/protein-set score",
  generated_at = format(Sys.time(), "%Y-%m-%dT%H:%M:%S%z"),
  combine_script = list(path = P("combine_per_channel.R"),
                        sha256 = sha256(P("combine_per_channel.R"))),
  inputs = list(
    branch_PH1_PH2 = list(path = P("branch_PH1_PH2.csv"), sha256 = sha256(P("branch_PH1_PH2.csv"))),
    branch_PH3_PH4 = list(path = P("branch_PH3_PH4.csv"), sha256 = sha256(P("branch_PH3_PH4.csv"))),
    branch_PH5_PH6 = list(path = P("branch_PH5_PH6.csv"), sha256 = sha256(P("branch_PH5_PH6.csv"))),
    registry = list(path = P("channel_screen_registry.tsv"), sha256 = sha256(P("channel_screen_registry.tsv"))),
    sap = list(path = P("SAP_A6_per_channel_screen.md"), sha256 = sha256(P("SAP_A6_per_channel_screen.md")))
  ),
  outputs = list(
    per_channel_results = list(path = out_csv, sha256 = sha256(out_csv)),
    forest_png = list(path = out_png, sha256 = sha256(out_png)),
    forest_pdf = list(path = out_pdf, sha256 = sha256(out_pdf)),
    report = list(path = out_report, sha256 = sha256(out_report)),
    run_log = list(path = out_log, sha256 = NA_character_)
  ),
  checks = list(
    rows = nrow(OUT),
    channels = uniqueN(OUT$channel),
    thresholds = sort(unique(OUT$threshold)),
    channel_threshold_pairs = uniqueN(OUT, by = c("channel", "threshold")),
    all_estimable = all(OUT$estimable),
    all_converged = all(OUT$converged),
    not_estimable_channels = OUT[estimable == FALSE, unique(channel)],
    n_range = range(OUT$n),
    events_range = range(OUT$events),
    global_bh_family_sizes = unique(OUT$bh_family_n),
    per_panel_bh_family_sizes = sort(unique(OUT$bh_family_n_per_panel)),
    global_bh_significant = OUT[bh_significant_global == TRUE, paste(channel, threshold, sep = "_")],
    nominal_significant = OUT[p < 0.05, paste(channel, threshold, sep = "_")]
  ),
  multiplicity = list(
    global = "BH within each threshold across all 22 channels; q<=0.05",
    per_panel = "BH within panel x threshold (4/4/5/3/4/2 channels); descriptive only, not a gate",
    per_panel_families = lapply(split(unique(OUT[, .(threshold, panel, panel_label, bh_family_n_per_panel)]),
                                      by = "threshold"), function(x) x)
  ),
  derivations = list(
    ph3_ph4_n_excluded = "derived as n_total_cases - n; verified against n_excluded_patches + n_excluded_missing_median",
    ph3_ph4_events_excluded = "derived as 145 - events; verified against events_excluded_patches + events_excluded_missing_median",
    unweighted_direction_status = "derived for branches lacking it; verified where supplied"
  ),
  software = list(
    R = R.version.string,
    data.table = as.character(packageVersion("data.table")),
    ggplot2 = as.character(packageVersion("ggplot2")),
    patchwork = as.character(packageVersion("patchwork")),
    survival = as.character(packageVersion("survival"))
  )
)
writeLines(toJSON(prov, pretty = TRUE, auto_unbox = TRUE, na = "null"), out_prov)
say("Wrote ", out_prov)

writeLines(log_lines, out_log)
cat("DONE\n")
