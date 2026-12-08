#!/usr/bin/env Rscript
# R2.5 SAP Amendment A7 -- combine the 28 remaining ROSIE channels at 0.7,
# compute global BH across the 27 biological channels, per-category descriptive
# BH, forest plot, and REPORT.md.
#
# No composite, panel, category, or protein-set score is computed.
# DAPI is technical and is excluded from the biological BH family.

suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
  library(patchwork)
  library(jsonlite)
  library(digest)
})

BASE  <- "/path/to/histoviriomics/analysis/R2.5_validation"
PP    <- file.path(BASE, "protein_panel")
OUT   <- file.path(PP, "per_channel_remaining")
STATS <- file.path(BASE, "stats")

say <- function(...) cat(..., "\n", sep = "")

# ---------------------------------------------------------------------------
# 0. Inputs
# ---------------------------------------------------------------------------
files <- c(
  branch_A_B     = file.path(OUT, "branch_A_B.csv"),
  branch_B_extra = file.path(OUT, "branch_B_extra.csv"),
  branch_C_D     = file.path(OUT, "branch_C_D.csv"),
  branch_E_DAPI  = file.path(OUT, "branch_E_DAPI.csv")
)
for (f in files) stopifnot(file.exists(f))

reg <- fread(file.path(OUT, "remaining_registry.tsv"), check.names = FALSE)
chmed <- fread(file.path(OUT, "remaining_channel_medians.csv"), check.names = FALSE)

stopifnot(nrow(reg) == 28L, uniqueN(reg$channel) == 28L)
reg[, in_biological_BH_reg := in_biological_BH %in% c(TRUE, "TRUE", "true")]

lst <- lapply(names(files), function(nm) {
  d <- fread(files[[nm]], check.names = FALSE, na.strings = c("NA", ""))
  d[, source_file := basename(files[[nm]])]
  d[, source_branch := nm]
  d
})
allcols <- unique(unlist(lapply(lst, names)))
lst <- lapply(lst, function(d) {
  miss <- setdiff(allcols, names(d))
  for (m in miss) d[[m]] <- NA
  setcolorder(d, allcols)
  d
})
D <- rbindlist(lst, use.names = TRUE, fill = TRUE)

# ---------------------------------------------------------------------------
# 1. Verification (fail loudly)
# ---------------------------------------------------------------------------
say("Combined rows: ", nrow(D), "; unique channels: ", uniqueN(D$channel))
stopifnot(nrow(D) == 28L)
stopifnot(uniqueN(D$channel) == 28L)
stopifnot(setequal(D$channel, reg$channel))
stopifnot(!anyDuplicated(D$channel))
stopifnot(all(D$threshold == 0.7))
stopifnot(all(as.logical(D$estimable)))
stopifnot(all(as.logical(D$converged)))
stopifnot(all(as.logical(D$converged_unweighted)))
stopifnot(all(D$n_total_cases == 200L))
stopifnot(all(D$n + D$n_excluded == D$n_total_cases))
stopifnot(all(D$censored == D$n - D$events))
stopifnot(all(is.finite(D$hr)), all(is.finite(D$ci_low)), all(is.finite(D$ci_high)))
stopifnot(max(abs(exp(D$beta) - D$hr)) < 1e-10)
stopifnot(max(abs(D$ci_low - exp(D$beta - qnorm(0.975) * D$se_used))) < 1e-10)
stopifnot(max(abs(D$ci_high - exp(D$beta + qnorm(0.975) * D$se_used))) < 1e-10)
stopifnot(max(abs(D$p - 2 * pnorm(-abs(D$beta / D$se_used)))) < 1e-10)
stopifnot(max(abs(D$z_sd - 1)) < 1e-8)
stopifnot(max(abs(D$z_mean)) < 1e-8)
stopifnot(all(D$variance == "robust_cluster"))
stopifnot(all(D$cindex_boot_n == 1000L))

# Registry consistency of fixed fields.
D <- merge(D,
           reg[, .(channel, category_reg = category, compartment_reg = compartment,
                   expected_direction_reg = expected_direction,
                   in_biological_BH_reg)],
           by = "channel", all.x = TRUE, sort = FALSE)
stopifnot(all(D$category == D$category_reg))
stopifnot(all(D$compartment == D$compartment_reg))
stopifnot(all(D$expected_direction == D$expected_direction_reg))
stopifnot(!anyNA(D$in_biological_BH_reg))
stopifnot(sum(D$in_biological_BH_reg) == 27L)
stopifnot(all(D[!is.na(in_biological_BH),
               in_biological_BH == in_biological_BH_reg]))
out <- D[, .(category, compartment, channel, expected_direction,
             in_biological_BH, in_biological_BH_reg)]
print(out)

# Branch-level row counts.
say("Rows by source branch:")
print(D[, .N, by = source_branch])
stopifnot(D[source_branch == "branch_A_B", .N] == 12L)
stopifnot(D[source_branch == "branch_B_extra", .N] == 2L)
stopifnot(D[source_branch == "branch_C_D", .N] == 9L)
stopifnot(D[source_branch == "branch_E_DAPI", .N] == 5L)

# Evaluability must be constant within category.
chk <- D[, .(n_uniq = uniqueN(n), ev_uniq = uniqueN(events),
             ex_uniq = uniqueN(n_excluded),
             ev_ex_uniq = uniqueN(events_excluded_patches)), by = category]
print(chk)
stopifnot(all(chk$n_uniq == 1L), all(chk$ev_uniq == 1L),
          all(chk$ex_uniq == 1L), all(chk$ev_ex_uniq == 1L))

stopifnot(all(is.finite(chmed$median[chmed$estimable %in% c(TRUE, "TRUE")])))
say("Input medians rows: ", nrow(chmed), "; channels: ", uniqueN(chmed$channel))

# ---------------------------------------------------------------------------
# 2. Multiplicity
# ---------------------------------------------------------------------------
D[, in_biological_BH := in_biological_BH_reg]
D[, bh_family := fifelse(in_biological_BH, "biological_27", "technical")]
D[, bh_family_m := fifelse(in_biological_BH, sum(in_biological_BH), NA_integer_)]
D[, bh_rank := NA_integer_]
D[in_biological_BH == TRUE, bh_rank := as.integer(rank(p, ties.method = "first"))]
D[, bh_q_global := NA_real_]
D[in_biological_BH == TRUE, bh_q_global := p.adjust(p, method = "BH")]
D[, bh_significant_global := !is.na(bh_q_global) & bh_q_global <= 0.05]
D[, bh_category_m := NA_integer_]
D[in_biological_BH == TRUE, bh_category_m := .N, by = category]
D[, bh_q_category := NA_real_]
D[in_biological_BH == TRUE, bh_q_category := p.adjust(p, method = "BH"), by = category]
D[, bh_significant_category := !is.na(bh_q_category) & bh_q_category <= 0.05]
D[, nominal_significant := p < 0.05]

# ---------------------------------------------------------------------------
# 3. Harmonised direction / result class
# ---------------------------------------------------------------------------
D[, result_class := "No evidence (pre-specified direction)"]
D[expected_direction == "exploratory",
  result_class := "Exploratory, no directional claim"]
D[expected_direction == "not applicable (technical)",
  result_class := "Technical, no directional claim"]
D[direction_inconsistent %in% TRUE, result_class := "Direction-inconsistent"]
D[direction_consistent %in% TRUE & nominal_significant & !bh_significant_global,
  result_class := "Direction-consistent, nominal only"]
D[bh_significant_global == TRUE & direction_consistent %in% TRUE,
  result_class := "Direction-consistent, global BH-significant"]

D[, direction_status_report := fifelse(
  expected_direction == "not applicable (technical)",
  "technical, no directional claim",
  fifelse(
    expected_direction == "exploratory",
    fifelse(nominal_significant,
            "exploratory, nominally significant (hypothesis-generating; no directional claim)",
            "exploratory, no directional claim"),
    fifelse(
      direction_inconsistent %in% TRUE,
      "direction-inconsistent",
      fifelse(
        bh_significant_global,
        "direction-consistent, global BH-significant",
        fifelse(nominal_significant,
                "direction-consistent, nominally significant (not global BH-significant)",
                "no evidence of association")))))]

# Registry reporting order.
D[, reg_order := match(channel, reg$channel)]
setorder(D, reg_order)
rownames(D) <- NULL

# ---------------------------------------------------------------------------
# 4. Write combined CSV
# ---------------------------------------------------------------------------
front <- c(
  "analysis_id", "branch", "source_branch", "source_file",
  "category", "compartment", "channel", "threshold", "threshold_role",
  "expected_direction", "observed_direction",
  "in_biological_BH", "bh_family", "bh_family_m", "bh_rank",
  "bh_q_global", "bh_significant_global",
  "bh_category_m", "bh_q_category", "bh_significant_category",
  "nominal_significant",
  "n_total_cases", "n", "events", "censored", "n_excluded",
  "n_excluded_patches", "n_excluded_missing_median",
  "events_excluded_patches", "events_excluded_missing_median",
  "mean_raw", "sd_raw", "z_mean", "z_sd",
  "beta", "se_model", "se_robust", "se_used", "variance",
  "hr", "ci_low", "ci_high", "p",
  "beta_unweighted", "se_unweighted",
  "hr_unweighted", "ci_low_unweighted", "ci_high_unweighted", "p_unweighted",
  "unweighted_direction_status",
  "cindex_weighted", "cindex_boot_low", "cindex_boot_high", "cindex_boot_n",
  "cindex_weighted_score_only", "informative_censored_pairs",
  "ph_global_p", "ph_score_p",
  "direction_consistent", "direction_inconsistent",
  "direction_status", "direction_status_report", "result_class",
  "estimable", "not_estimable_reason", "max_abs_coef",
  "converged", "converged_unweighted", "covariates_used", "note"
)
miss_front <- setdiff(front, names(D))
stopifnot(length(miss_front) == 0L)
out_csv <- file.path(OUT, "remaining_results.csv")
fwrite(D[, front, with = FALSE], out_csv, na = "NA")
say("Wrote ", out_csv, " (", nrow(D), " rows x ", length(front), " columns)")

# ---------------------------------------------------------------------------
# 5. Forest plot
# ---------------------------------------------------------------------------
sec_def <- data.table(
  category = c("A_B_cell_follicular", "B_T_cell_APC", "C_myeloid_granulocyte",
               "D_vascular_stromal", "E_epithelial_tumor", "technical"),
  section  = c("A. B-cell / follicular (immunity)",
               "B. T-cell / APC (immunity)",
               "C. Myeloid / granulocyte (immunity)",
               "D. Vascular / stromal (mesenchyme)",
               "E. Epithelial / tumour (tumour)",
               "Technical. DAPI (technical)")
)

row_map <- list()
k <- 0L
for (s in seq_len(nrow(sec_def))) {
  k <- k + 1L
  row_map[[length(row_map) + 1L]] <- data.table(
    category = sec_def$category[s], channel = NA_character_,
    row = k, header = TRUE, label = sec_def$section[s]
  )
  chs <- D[category == sec_def$category[s]][order(reg_order), channel]
  for (ch in chs) {
    k <- k + 1L
    row_map[[length(row_map) + 1L]] <- data.table(
      category = sec_def$category[s], channel = ch,
      row = k, header = FALSE, label = paste0("    ", ch)
    )
  }
}
row_map <- rbindlist(row_map)
NROW <- nrow(row_map)
YTOP <- 0.7
YBOT <- -(NROW + 0.7)
header_rows <- row_map[header == TRUE, row]

pdf_d <- merge(row_map[header == FALSE], D,
               by = c("category", "channel"), all.x = TRUE, sort = FALSE)
stopifnot(nrow(pdf_d) == 28L)
pdf_d[, y := -row]
pdf_d[, txt_main := sprintf("%.2f (%.2f–%.2f)", hr, ci_low, ci_high)]
fmt_p_fig <- function(x) ifelse(is.na(x), "—",
                                ifelse(x < 0.001, "<0.001", sprintf("%.3f", x)))
fmt_q_fig <- function(x) ifelse(is.na(x), "—",
                                ifelse(x < 0.001, "<0.001", sprintf("%.4f", x)))
pdf_d[, txt_sub := paste0("p ", fmt_p_fig(p), "; q ", fmt_q_fig(bh_q_global))]

class_levels <- c(
  "Direction-consistent, global BH-significant",
  "Direction-consistent, nominal only",
  "Direction-inconsistent",
  "No evidence (pre-specified direction)",
  "Exploratory, no directional claim",
  "Technical, no directional claim"
)
class_cols   <- c("#B2182B", "#E08214", "#2166AC", "#7F7F7F", "#762A83", "#000000")
class_shapes <- c(18, 16, 0, 1, 2, 3)
class_sizes  <- c(4.2, 3.0, 3.0, 2.4, 2.6, 2.8)
names(class_cols) <- names(class_shapes) <- names(class_sizes) <- class_levels
pdf_d[, display_class := factor(result_class, levels = class_levels)]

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

make_forest <- function() {
  ggplot(pdf_d, aes(y = y)) +
    annotate("rect", xmin = 0.30, xmax = 2.90,
             ymin = -header_rows - 0.5, ymax = -header_rows + 0.5,
             fill = "grey94", colour = NA) +
    geom_vline(xintercept = 1, linetype = "dashed", colour = "grey35", linewidth = 0.4) +
    geom_segment(aes(x = ci_low, xend = ci_high, y = y, yend = y,
                     colour = display_class), linewidth = 0.60) +
    geom_point(aes(x = hr, y = y, colour = display_class,
                   shape = display_class, size = display_class)) +
    scale_x_log10(limits = c(0.30, 2.90),
                  breaks = c(0.4, 0.5, 0.7, 1.0, 1.5, 2.0, 2.5),
                  labels = c("0.4", "0.5", "0.7", "1.0", "1.5", "2.0", "2.5")) +
    scale_y_continuous(limits = c(YBOT, YTOP), expand = c(0, 0)) +
    scale_colour_manual(values = class_cols, limits = class_levels, drop = FALSE,
                        name = "Result class") +
    scale_shape_manual(values = class_shapes, limits = class_levels, drop = FALSE,
                       name = "Result class", guide = "none") +
    scale_size_manual(values = class_sizes, limits = class_levels, drop = FALSE,
                      guide = "none") +
    guides(colour = guide_legend(
      nrow = 3, byrow = TRUE,
      override.aes = list(shape = unname(class_shapes),
                          size = unname(class_sizes)))) +
    labs(title = "HR per 1 SD (95% CI), log scale", x = NULL, y = NULL) +
    theme_forest
}

make_labels <- function() {
  ggplot(row_map, aes(x = 0, y = -row)) +
    geom_text(aes(label = label,
                  fontface = ifelse(header, "bold", "plain")),
              hjust = 0, size = 2.62, colour = "grey10") +
    scale_y_continuous(limits = c(YBOT, YTOP), expand = c(0, 0)) +
    coord_cartesian(xlim = c(0, 1), clip = "off") +
    labs(title = "Channel") +
    theme_void(base_size = 9) +
    theme(plot.title = element_text(size = 9.5, face = "bold", hjust = 0),
          plot.margin = margin(6, 4, 4, 4))
}

make_text_col <- function() {
  ggplot(pdf_d, aes(x = 0, y = y)) +
    geom_text(aes(label = paste0(txt_main, "\n", txt_sub)),
              hjust = 0, vjust = 0.5, size = 2.28, lineheight = 0.95,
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
                      name = "Result class", guide = "none") +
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
  (make_forest() + theme(legend.position = "none")) +
  make_text_col() +
  plot_layout(widths = c(1.95, 2.45, 1.42))

cap1 <- paste0("Model: Prentice-weighted Cox (weights 1 for events, 892/55 for censored; Efron ties), adjusted for age, sex, stage, chemotherapy; ",
               "robust cluster-by-case SE. HR per 1 SD of the patient-level channel median. Points: HR; bars: 95% CI.")
cap2 <- paste0("Red filled diamond: direction-consistent and global BH q≤0.05 across the 27 biological channels. ",
               "Orange filled circle: direction-consistent, nominal p<0.05, not global BH-significant. ",
               "Blue open square: direction-inconsistent (95% CI excludes 1 on the opposite side).")
cap3 <- paste0("Grey open circle: no evidence of association (p≥0.05). Purple open triangle: exploratory, no directional claim. ",
               "Black cross: DAPI technical channel, outside the biological BH family. ",
               "BH across 27 correlated biological channels; per-category BH is descriptive only. No composite or category score is computed.")
cap_txt <- paste(c(strwrap(cap1, 180), strwrap(cap2, 180), strwrap(cap3, 180)),
                 collapse = "\n")

fig <- (fig_main / make_legend()) +
  plot_layout(heights = c(1, 0.055)) +
  plot_annotation(
    title = "A7 remaining 28 ROSIE channels at threshold 0.7: adjusted Prentice-weighted HR per 1 SD",
    subtitle = paste0("27 biological channels + DAPI technical channel; one separate Cox model per channel; ",
                      "no composite, panel, category, or protein-set score. ",
                      "Exploratory secondary analysis; not validated prognosis."),
    caption = cap_txt,
    theme = theme(
      plot.title = element_text(size = 12, face = "bold"),
      plot.subtitle = element_text(size = 8.4, colour = "grey25"),
      plot.caption = element_text(size = 6.7, colour = "grey35", hjust = 0),
      plot.background = element_rect(fill = "white", colour = NA)
    )
  )

out_png <- file.path(OUT, "remaining_forest.png")
out_pdf <- file.path(OUT, "remaining_forest.pdf")
ggsave(out_png, fig, width = 12.6, height = 9.8, dpi = 300, bg = "white",
       device = ragg::agg_png)
ggsave(out_pdf, fig, width = 12.6, height = 9.8, device = cairo_pdf, bg = "white")
say("Wrote ", out_png)
say("Wrote ", out_pdf)

# ---------------------------------------------------------------------------
# 6. Report helpers
# ---------------------------------------------------------------------------
fmt_p <- function(x) ifelse(is.na(x), "—",
                            ifelse(x < 0.001, "<0.001", sprintf("%.4f", x)))
fmt_q <- function(x) ifelse(is.na(x), "—",
                            ifelse(x < 0.001, "<0.001", sprintf("%.4f", x)))
fmt_hr <- function(hr, lo, hi) sprintf("%.2f (%.2f–%.2f)", hr, lo, hi)
fmt_ci <- function(lo, hi) sprintf("%.2f–%.2f", lo, hi)
md_row <- function(...) paste0("| ", paste(c(...), collapse = " | "), " |")

D[, table_category := factor(category, levels = sec_def$category,
                             labels = c("A B-cell/follicular", "B T-cell/APC",
                                        "C Myeloid/granulocyte", "D Vascular/stromal",
                                        "E Epithelial/tumour", "Technical"))]

n_bh <- D[bh_significant_global == TRUE, .N]
bh_channels <- D[bh_significant_global == TRUE][order(bh_rank)]
nom_channels <- D[nominal_significant == TRUE][order(p)]
inc_channels <- D[direction_inconsistent %in% TRUE]
min_q <- D[in_biological_BH == TRUE, min(bh_q_global)]
max_global_ph <- max(D$ph_global_p, na.rm = TRUE)
score_ph <- D[!is.na(ph_score_p) & ph_score_p < 0.10][order(ph_score_p)]
score_ph_str <- paste0(score_ph$channel, " (p=", fmt_p(score_ph$ph_score_p), ")",
                       collapse = ", ")

# ---------------------------------------------------------------------------
# 7. REPORT.md
# ---------------------------------------------------------------------------
L <- character(0)
add <- function(...) L <<- c(L, paste0(...))

add("# R2.5 SAP Amendment A7 — remaining 28 ROSIE channels at threshold 0.7: combined results, multiplicity, and interpretation")
add("")
add("**Date:** 2026-11-20  ")
add("**Status:** Exploratory secondary analysis under the locked SAP Amendment A7. Not confirmatory. It cannot rescue, replace, or re-label the negative primary S0/S1/S2 result, and it does not establish validated prognosis, clinical utility, or a protein-set biomarker.  ")
add("**Scope:** All 28 remaining ROSIE channels (27 biological + DAPI technical) at threshold 0.7 only; one separate Prentice-weighted Cox model per channel. **No composite, panel, category, or protein-set score was computed.**  ")
add("**Cohort:** 200-case TCGA-BRCA case-cohort (145 events, 55 censored; Prentice weights 1 and 892/55 = 16.21818).  ")
add("**Outputs:** `remaining_results.csv` (28 rows), `remaining_forest.png`, `remaining_forest.pdf`, `REPORT.md`, `combine_remaining_provenance.json`, `combine_remaining_run.log`.")
add("")
add("## 1. Summary")
add("")
add(paste0("- **All 28/28 channels were combined and all 28/28 were estimable**: 27 biological channels plus the DAPI technical channel. All models converged; no channel was dropped, replaced, or marked not estimable."))
add(paste0("- **Global BH-significant across the 27 biological channels (q ≤ 0.05): ", n_bh, " channels.** ",
           paste0(bh_channels$channel, ": HR ", vapply(seq_len(nrow(bh_channels)), function(i)
             fmt_hr(bh_channels$hr[i], bh_channels$ci_low[i], bh_channels$ci_high[i]), ""),
             ", p=", fmt_p(bh_channels$p), ", q=", fmt_q(bh_channels$bh_q_global), collapse = "; "),
           ". Both are category E and direction-consistent (pre-specified HR > 1)."))
add(paste0("- **Nominally significant (p < 0.05): ", nrow(nom_channels), " channels.** ",
           paste0(nom_channels$channel, ": HR ", vapply(seq_len(nrow(nom_channels)), function(i)
             fmt_hr(nom_channels$hr[i], nom_channels$ci_low[i], nom_channels$ci_high[i]), ""),
             ", p=", fmt_p(nom_channels$p), ", q=", fmt_q(nom_channels$bh_q_global), collapse = "; "),
           ". TP63 and BCL2 are the two global BH-significant results. CD79a is nominally significant but **direction-inconsistent** (expected HR < 1; observed HR 1.50, 95% CI 1.05–2.13, q=",
           fmt_q(D[channel == "CD79a", bh_q_global]), ") and is **not** a supportive finding."))
add(paste0("- **No other biological channel reached nominal significance.** Global BH q ranged from ",
           fmt_q(min_q), " to ", fmt_q(max(D$bh_q_global, na.rm = TRUE)),
           "; the minimum q outside TP63/BCL2 was ", fmt_q(D[in_biological_BH == TRUE & !(channel %in% c("TP63","BCL2")), min(bh_q_global)]),
           " (CD79a, direction-inconsistent)."))
add(paste0("- **DAPI (technical, outside the biological BH family):** HR ", fmt_hr(D[channel == "DAPI", hr], D[channel == "DAPI", ci_low], D[channel == "DAPI", ci_high]),
           ", p=", fmt_p(D[channel == "DAPI", p]), ". No directional claim. The positive point estimate is a technical/QC observation, not a biological result."))
add(paste0("- **Unweighted sensitivity discordance (important):** the unweighted Cox did **not** reproduce the TP63 or BCL2 findings (TP63 unweighted p=",
           fmt_p(D[channel == "TP63", p_unweighted]), "; BCL2 unweighted p=", fmt_p(D[channel == "BCL2", p_unweighted]),
           "). The weighted Prentice analysis is the pre-specified primary model; the unweighted analysis is descriptive. The two global BH-significant results are therefore **not robust to the weighting choice**, and this is a material limitation."))
add("- **All 28 channels are reported below**, including every null, exploratory, and direction-inconsistent result. Reporting order is registry order within the fixed categories, not result order.")
add("")
add("## 2. Required statements (SAP A7)")
add("")
add("- The primary R2.5 S0/S1/S2 analysis was already run and was negative; A4 panel and A6 per-channel results were known when A7 was locked. A7 is a pre-specified exploratory secondary screen, not confirmatory, and it does not change any earlier result.")
add("- **No composite, panel, category, or protein-set score was computed in A7.** The 28 channels are separate hypotheses in separate marginal Cox models; the category label is used only for descriptive grouping and a descriptive per-category BH summary.")
add("- All 28 channels are reported regardless of significance; no channel is selected, ranked for emphasis, or hidden.")
add("- Expected directions were fixed at lock. An opposite-direction result with a 95% CI excluding 1 is direction-inconsistent, not success. Nine biological channels are exploratory with no directional claim: CD38, CD40, ICOS, HLA-A, HLA-E, CD45, CD39, CD34, ATM.")
add("- DAPI is a nuclear counterstain; it is technical, reported separately, and excluded from the 27-channel biological BH family.")
add("- **A7 does not establish validated prognosis, clinical utility, or a protein-set biomarker.** It cannot guide clinical decisions or replace the negative primary analysis.")
add("- ROSIE output is predicted protein from H&E, not measured immunofluorescence. Channel medians are relative, not absolute protein probabilities.")
add("- Threshold 0.7 only; no additional threshold, cutoff, risk group, subgroup, or time-varying/RMST sensitivity analysis was run.")
add("")
add("## 3. Methods")
add("")
add("- **Unit:** patient (case) × channel. One separate model per channel; there is no cross-channel combination of any kind.")
add("- **Score:** patient-level channel median over the A4-selected patches in the channel compartment (immunity for A/B/C; mesenchyme for D; tumour for E and DAPI), requiring ≥30 patches. `score_z = (channel median − unweighted evaluable-set mean) / sample SD (ddof = 1)`; HR is per 1 SD. Standardisation is outcome-blinded.")
add("- **Primary model:** `Surv(os_time_days, os_event) ~ score_z + age_c + sex + stage + chemotherapy`; Prentice-weighted Cox with weights 1 for events and the exact fraction 892/55 for censored subcohort cases; Efron ties; subject-level robust sandwich SE clustered by `case_submitter_id` (coxph approximation, not full Barlow/Self).")
add("- **Sensitivity:** unweighted Cox with the same `score_z` and covariates (model-based SE); weighted Harrell C-index for the adjusted model with 1,000-resample bootstrap 95% CI (seed 20261120, stratified by event status). Both are descriptive and are not part of the primary BH family.")
add("- **Multiplicity:** one global BH family across the 27 biological channels at 0.7; q ≤ 0.05. **Per-category BH is descriptive only** (family sizes A 6, B 8, C 4, D 5, E 4); it is not a gate or a claim of global BH significance. DAPI is outside the family.")
add("- **Direction:** two-sided α = 0.05. No one-sided test, direction flip, sign inversion, threshold selection, cutoff, risk group, or subgroup analysis.")
add("- **No extra channels or thresholds** beyond the locked 28 channels at 0.7 were added.")
add("")
add("## 4. Assembly and verification")
add("")
add("The combined file contains exactly **28 rows**: 27 biological channels plus DAPI. The registry (`remaining_registry.tsv`, 28 rows) was the authority for channel identity, category, compartment, expected direction, and biological-BH membership. All fixed fields matched the branch files; all 28 estimates were finite, all models converged, and all 28 had 1,000 successful C-index bootstrap resamples.")
add("")
add("Branch provenance:")
add("")
add(md_row("Source", "Rows", "Channels", "Notes"))
add(md_row("---", "---:", "---", "---"))
add(md_row("`branch_A_B.csv`", "12", "A: CD20, CD79a, CD21, CD38, CD40, ICOS; B: CD4, FoxP3, HLA-DR, HLA-A, HLA-E, IFNg", "Original A_B branch output"))
add(md_row("`branch_B_extra.csv`", "2", "B: CD45, CD39", "Completion of the locked 28-channel set: these two registry category-B channels were omitted from the original A_B invocation. Run with an exact copy of `run_branch_A_B.R` with only the channel list and output filename changed (`run_branch_B_extra.R`); identical model, weights, covariates, seed, and diagnostics."))
add(md_row("`branch_C_D.csv`", "9", "C: MPO, CD66, CD11c, CD141; D: CD31, CD34, Podoplanin, Gal3, CD44", "Original C_D branch output"))
add(md_row("`branch_E_DAPI.csv`", "5", "E: GATA3, TP63, BCL2, ATM; technical: DAPI", "Original E_DAPI branch output"))
add(md_row("**Total**", "**28**", "**27 biological + DAPI**", ""))
add("")
add("**Why CD45/CD39 were run at the combine step.** The locked SAP A7 and the 28-row registry require all 27 biological channels, including CD45 and CD39, to be reported and forbid disabling or removing a channel after lock. The original A_B branch file covered only 12 of the 14 category A/B channels. Because the locked input medians for CD45 and CD39 exist and the pre-specified model is fully fixed, the two channels were analysed with the identical branch A_B code and settings before any multiplicity calculation. No model, covariate, threshold, weight, or direction rule was changed. The combined family is therefore the full locked 27-channel biological family, not a result-dependent subset.")
add("")
add("### 4.1 Evaluability and exclusions")
add("")
add(md_row("Category", "Channels", "n evaluable", "Events", "Censored", "Excluded (<30 patches)", "Events excluded", "Excluded (missing median)"))
add(md_row("---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"))
ev_tab <- D[, .(channels = .N, n = unique(n), events = unique(events),
                censored = unique(censored),
                n_excluded = unique(n_excluded),
                ev_excl = unique(events_excluded_patches),
                miss = unique(n_excluded_missing_median)), by = table_category]
for (i in seq_len(nrow(ev_tab))) {
  add(md_row(as.character(ev_tab$table_category[i]), ev_tab$channels[i],
             ev_tab$n[i], ev_tab$events[i], ev_tab$censored[i],
             ev_tab$n_excluded[i], ev_tab$ev_excl[i], ev_tab$miss[i]))
}
add("")
add("Exclusions were entirely due to fewer than 30 selected patches in the relevant compartment: 47 cases (34 events) in each A/B/C channel, 8 cases (all 8 events) in each D channel, and 2 cases (both events) in each E/DAPI channel. No case was excluded for a missing or non-finite median, and no channel had zero variance. Evaluable sets are therefore n=153 with 111 events (A/B/C), n=192 with 137 events (D), and n=198 with 143 events (E/DAPI).")
add("")
add("### 4.2 Global BH family")
add("")
add(paste0("The global BH family contains exactly the **27 biological channels** (A 6 + B 8 + C 4 + D 5 + E 4). DAPI is excluded. BH was applied to the 27 raw two-sided p-values; q-values are monotone-adjusted and capped at 1. The family size, channel membership, and expected directions were fixed at lock."))
add("")
add("### 4.3 Per-category BH (descriptive only)")
add("")
add(md_row("Category", "Channels in category (m)", "Smallest p", "Smallest q", "BH-significant (q ≤ 0.05)"))
add(md_row("---", "---:", "---:", "---:", "---"))
cat_tab <- D[in_biological_BH == TRUE, .(m = .N,
                                         min_p = min(p),
                                         min_q = min(bh_q_category),
                                         sig = paste(channel[bh_significant_category == TRUE], collapse = ", ")),
             by = table_category]
for (i in seq_len(nrow(cat_tab))) {
  add(md_row(as.character(cat_tab$table_category[i]), cat_tab$m[i],
             fmt_p(cat_tab$min_p[i]), fmt_q(cat_tab$min_q[i]),
             ifelse(cat_tab$sig[i] == "", "none", cat_tab$sig[i])))
}
add("")
add("A per-category q ≤ 0.05 is **descriptive only**. It is not global BH significance and cannot be used to claim a category-level or protein-set effect. No category-level test or score was computed.")
add("")
add("## 5. Primary results: all 28 channels at threshold 0.7")
add("")
add(md_row("Channel", "Category", "n", "Events", "HR per 1 SD (95% CI)", "p", "Global BH q", "Category BH q", "Direction status", "C-index (95% CI)"))
add(md_row("---", "---", "---:", "---:", "---", "---:", "---:", "---:", "---", "---"))
for (i in seq_len(nrow(D))) {
  add(md_row(D$channel[i], as.character(D$table_category[i]), D$n[i], D$events[i],
             fmt_hr(D$hr[i], D$ci_low[i], D$ci_high[i]),
             fmt_p(D$p[i]), fmt_q(D$bh_q_global[i]), fmt_q(D$bh_q_category[i]),
             D$direction_status_report[i],
             paste0(sprintf("%.3f", D$cindex_weighted[i]), " (",
                    sprintf("%.3f", D$cindex_boot_low[i]), "–",
                    sprintf("%.3f", D$cindex_boot_high[i]), ")")))
}
add("")
add("`Global BH q` is “—” for DAPI because DAPI is technical and outside the biological family. `Category BH q` is descriptive only. The C-index is the weighted Harrell C-index for the adjusted model with a 1,000-resample bootstrap 95% CI (seed 20261120).")
add("")
add("### 5.1 Global BH-significant channels")
add("")
add(md_row("Channel", "Category", "HR per 1 SD (95% CI)", "p", "Global BH q", "Direction status", "Unweighted HR (95% CI)", "Unweighted p"))
add(md_row("---", "---", "---", "---:", "---:", "---", "---", "---:"))
for (i in seq_len(nrow(bh_channels))) {
  add(md_row(bh_channels$channel[i], as.character(bh_channels$table_category[i]),
             fmt_hr(bh_channels$hr[i], bh_channels$ci_low[i], bh_channels$ci_high[i]),
             fmt_p(bh_channels$p[i]), fmt_q(bh_channels$bh_q_global[i]),
             bh_channels$direction_status_report[i],
             fmt_hr(bh_channels$hr_unweighted[i], bh_channels$ci_low_unweighted[i], bh_channels$ci_high_unweighted[i]),
             fmt_p(bh_channels$p_unweighted[i])))
}
add("")
add(paste0("**TP63** and **BCL2** are the only global BH-significant results. Both are in category E (epithelial/tumour) and both are direction-consistent: higher predicted expression was pre-specified as adverse (HR > 1), and the observed HRs are 1.52 and 1.33 per 1 SD. Their per-category descriptive q-values are ",
           fmt_q(D[channel == "TP63", bh_q_category]), " and ", fmt_q(D[channel == "BCL2", bh_q_category]),
           " (family size 4)."))
add("")
add(paste0("**Critical sensitivity caveat.** The unweighted Cox sensitivity did not reproduce these associations: TP63 unweighted HR ",
           fmt_hr(D[channel == "TP63", hr_unweighted], D[channel == "TP63", ci_low_unweighted], D[channel == "TP63", ci_high_unweighted]),
           ", p=", fmt_p(D[channel == "TP63", p_unweighted]), "; BCL2 unweighted HR ",
           fmt_hr(D[channel == "BCL2", hr_unweighted], D[channel == "BCL2", ci_low_unweighted], D[channel == "BCL2", ci_high_unweighted]),
           ", p=", fmt_p(D[channel == "BCL2", p_unweighted]),
           ". The weighted HRs are larger than the unweighted HRs, so the BH-significant results depend on the case-cohort weighting and are not robust across the two analyses. They should be treated as hypothesis-generating only."))
add("")
add("### 5.2 Nominally significant channels (p < 0.05), regardless of BH")
add("")
add(md_row("Channel", "Category", "HR per 1 SD (95% CI)", "p", "Global BH q", "Direction status"))
add(md_row("---", "---", "---", "---:", "---:", "---"))
for (i in seq_len(nrow(nom_channels))) {
  add(md_row(nom_channels$channel[i], as.character(nom_channels$table_category[i]),
             fmt_hr(nom_channels$hr[i], nom_channels$ci_low[i], nom_channels$ci_high[i]),
             fmt_p(nom_channels$p[i]), fmt_q(nom_channels$bh_q_global[i]),
             nom_channels$direction_status_report[i]))
}
add("")
add(paste0("**CD79a** is the only direction-inconsistent result: the pre-specified expectation was HR < 1 for a B-cell/follicular marker, but the observed HR was ",
           sprintf("%.2f", D[channel == "CD79a", hr]), " (95% CI ", fmt_ci(D[channel == "CD79a", ci_low], D[channel == "CD79a", ci_high]),
           "), p=", fmt_p(D[channel == "CD79a", p]), ", global q=", fmt_q(D[channel == "CD79a", bh_q_global]),
           ". A 95% CI excluding 1 on the opposite side is a direction-inconsistent finding, not a success or a confirmation. The unweighted sensitivity was also null (HR ",
           fmt_hr(D[channel == "CD79a", hr_unweighted], D[channel == "CD79a", ci_low_unweighted], D[channel == "CD79a", ci_high_unweighted]),
           ", p=", fmt_p(D[channel == "CD79a", p_unweighted]), ")."))
add("")
add("### 5.3 Channels with no evidence of association")
add("")
noev <- D[result_class %in% c("No evidence (pre-specified direction)")]
add(paste0("**", nrow(noev), " channels** had a 95% CI including 1: ",
           paste(noev$channel, collapse = ", "), ". These are null results, not trends or near-misses, and are not interpreted as supportive. Some point estimates lie on the opposite side of 1 (for example CD20, CD21, CD4, CD141, Podoplanin, Gal3, CD44), but because the 95% CI includes 1 they are classified as no evidence of association, not direction-inconsistent; direction-inconsistency requires the CI to exclude 1 on the opposite side."))
add("")
add("### 5.4 Exploratory channels (no directional claim)")
add("")
expl <- D[expected_direction == "exploratory"]
add(paste0("**", nrow(expl), " channels** were pre-specified as exploratory with no directional claim: ",
           paste0(expl$channel, " (HR ", sprintf("%.2f", expl$hr), ", p=", fmt_p(expl$p), ", q=", fmt_q(expl$bh_q_global), ")",
                  collapse = "; "), ". None reached nominal significance; even a significant exploratory result would be hypothesis-generating only."))
add("")
add("### 5.5 DAPI technical channel")
add("")
add(paste0("**DAPI** (nuclear counterstain; tumour compartment) had HR ",
           fmt_hr(D[channel == "DAPI", hr], D[channel == "DAPI", ci_low], D[channel == "DAPI", ci_high]),
           ", p=", fmt_p(D[channel == "DAPI", p]), ", weighted C-index ",
           sprintf("%.3f", D[channel == "DAPI", cindex_weighted]), " (", sprintf("%.3f", D[channel == "DAPI", cindex_boot_low]), "–",
           sprintf("%.3f", D[channel == "DAPI", cindex_boot_high]), "). It is reported separately and is excluded from the biological BH family. No directional claim is made. Its positive point estimate (unweighted p=",
           fmt_p(D[channel == "DAPI", p_unweighted]), ") is best read as a technical/QC signal: predicted nuclear content may track tumour cellularity or other confounders rather than a biological effect."))
add("")
add("## 6. Proportional-hazards diagnostics")
add("")
add(paste0("Schoenfeld tests were run on the weighted adjusted model for descriptive purposes only. **The global PH test had p < 0.05 for all 28 channels** (maximum global p = ",
           fmt_p(max_global_ph), "), driven mainly by stage and sex. The score-term PH test had p < 0.10 for **",
           nrow(score_ph), " channels**: ", score_ph_str, ". For D (vascular/stromal), the score-term p-values were particularly small (CD31 p=",
           fmt_p(D[channel == "CD31", ph_score_p]), ", CD34 p=", fmt_p(D[channel == "CD34", ph_score_p]),
           ", Podoplanin p=", fmt_p(D[channel == "Podoplanin", ph_score_p]),
           ", Gal3 p=", fmt_p(D[channel == "Gal3", ph_score_p]),
           ", CD44 p=", fmt_p(D[channel == "CD44", ph_score_p]),
           "). These violations mean the reported HRs are model-based average effects over follow-up and may not represent a constant hazard ratio. No time-varying, RMST, or landmark sensitivity analysis was run (outside the locked A7 scope); this is a limitation, not a sensitivity result."))
add("")
add("## 7. Interpretation")
add("")
add(paste0("1. **Two of 27 biological channels survive global BH at 0.7: TP63 and BCL2, both in category E.** Their HRs are direction-consistent and their q-values are ",
           fmt_q(D[channel == "TP63", bh_q_global]), " and ", fmt_q(D[channel == "BCL2", bh_q_global]),
           ". This is the only multiplicity-controlled signal in A7."))
add(paste0("2. **The signal is not robust.** The unweighted Cox sensitivity gives p=",
           fmt_p(D[channel == "TP63", p_unweighted]), " for TP63 and p=",
           fmt_p(D[channel == "BCL2", p_unweighted]), " for BCL2; the weighted and unweighted estimates differ materially. The PH score-term tests are not significant for TP63 (p=",
           fmt_p(D[channel == "TP63", ph_score_p]), ") or BCL2 (p=", fmt_p(D[channel == "BCL2", ph_score_p]),
           "), but the global PH tests are significant and the case-cohort weighting is influential. The findings require external replication before any interpretation beyond hypothesis generation."))
add(paste0("3. **CD79a is direction-inconsistent.** The expected protective direction was not observed (HR ",
           sprintf("%.2f", D[channel == "CD79a", hr]), ", 95% CI ", fmt_ci(D[channel == "CD79a", ci_low], D[channel == "CD79a", ci_high]),
           "). This is not evidence that CD79a is harmful; it is evidence that the pre-specified directional hypothesis was not supported, and it is a caution against reading individual channel HRs as established biology."))
add(paste0("4. **The remaining biological channels show no evidence of association after multiplicity control.** The smallest global q outside TP63/BCL2 is ",
           fmt_q(D[in_biological_BH == TRUE & !(channel %in% c("TP63","BCL2")), min(bh_q_global)]),
           " (CD79a, direction-inconsistent). No category outside E contains a BH-significant channel. The per-category descriptive q-values for E (TP63 ",
           fmt_q(D[channel == "TP63", bh_q_category]), "; BCL2 ", fmt_q(D[channel == "BCL2", bh_q_category]),
           ") do not create a category-level or protein-set claim."))
add(paste0("5. **DAPI is a technical caveat, not a result.** Its HR of ", sprintf("%.2f", D[channel == "DAPI", hr]),
           " (95% CI ", fmt_ci(D[channel == "DAPI", ci_low], D[channel == "DAPI", ci_high]),
           ") with p=", fmt_p(D[channel == "DAPI", p]),
           " suggests that a non-biological nuclear signal has a non-trivial association with survival in this cohort. That argues for caution in interpreting any tumour-compartment channel, including E."))
add("6. **No composite conclusion is possible or permitted.** A7 estimates 28 separate marginal associations. It cannot say that \"the protein panel\" is prognostic, and it cannot rank channels as a biomarker signature.")
add("")
add("## 8. Limitations")
add("")
add("- **Exploratory, single cohort, no external validation.** The 200-case TCGA-BRCA case-cohort is one dataset; there is no independent replication. The results do not establish validated prognosis or clinical utility.")
add("- **Case-cohort weighting.** The primary Prentice-weighted estimates differ materially from the unweighted sensitivity for the two BH-significant channels. The weighting is pre-specified, but the discrepancy limits robustness.")
add("- **Proportional hazards is violated.** Global Schoenfeld p < 0.05 for all 28 channels; score-term p < 0.10 for 10 channels. HRs are average effects and may not be constant over follow-up.")
add("- **Correlated channels.** Channels within a category share the same patch set and are biologically correlated. The 28 marginal HRs are not mutually adjusted. BH across 27 correlated tests does not fully account for dependence; the effective number of independent tests is smaller than 27, so BH may be conservative or anti-conservative. Per-category BH is even more clearly descriptive.")
add("- **No joint control with A6.** A7's 27-channel BH family is disjoint from A6's 22-channel family. No joint 49-channel biological family was pre-specified, so there is no family-wise control across all 49 biological channels.")
add("- **One male in the cohort.** Sex adjustment is retained per SAP but the sex coefficient is large and imprecisely estimated; the model is effectively adjusted for a near-constant covariate.")
add("- **Predicted, not measured, protein.** ROSIE outputs are H&E-derived predictions, not immunofluorescence measurements. Channel medians are relative scores.")
add("- **Exclusions.** 47 cases (34 events) per A/B/C channel were excluded for fewer than 30 patches, so the A/B/C estimates apply to the subset with sufficient compartment patches, not the full cohort. D excluded 8 cases (8 events); E/DAPI excluded 2 cases (2 events).")
add("- **No time-varying or RMST analysis.** PH violations were not addressed with an alternative estimand because that is outside the locked A7 scope.")
add("- **No clinical utility, calibration, or decision-curve analysis.** None was pre-specified, and none is claimed.")
add("")
add("## 9. Outputs and reproducibility")
add("")
add("- `remaining_results.csv` — 28 rows, one per channel, with raw p, global BH q, per-category descriptive BH q, HR/CI, n/events, direction status, unweighted sensitivity, weighted C-index, and PH diagnostics.")
add("- `remaining_forest.png` / `remaining_forest.pdf` — 28 channels grouped by category, log-scale HR per 1 SD with 95% CI, p, and global BH q.")
add("- `REPORT.md` — this report.")
add("- `combine_remaining_provenance.json` — input/output hashes, row counts, model and BH specification, and session information.")
add("- `combine_remaining_run.log` — console log.")
add("")
add("**Bottom line.** In this exploratory, multiplicity-controlled screen of the 28 remaining ROSIE channels at threshold 0.7, **TP63 and BCL2 (both category E) are the only global BH-significant channels** (q = ",
    fmt_q(D[channel == "TP63", bh_q_global]), " and ", fmt_q(D[channel == "BCL2", bh_q_global]),
    "), and both are direction-consistent. **CD79a is direction-inconsistent** and is not a supportive result. The TP63/BCL2 findings are not reproduced in the unweighted sensitivity analysis, the proportional-hazards assumption is broadly violated, and DAPI shows a non-trivial technical association with survival. **No validated prognosis, clinical utility, or protein-set biomarker is established.**")
add("")

L <- gsub("p=<0.001", "p<0.001", L, fixed = TRUE)
L <- gsub("q=<0.001", "q<0.001", L, fixed = TRUE)
writeLines(L, file.path(OUT, "REPORT.md"), useBytes = TRUE)
say("Wrote ", file.path(OUT, "REPORT.md"))

# ---------------------------------------------------------------------------
# 8. Provenance JSON
# ---------------------------------------------------------------------------
sha256 <- function(path) digest(file = path, algo = "sha256", serialize = FALSE)
prov <- list(
  analysis = "R2.5 SAP Amendment A7 -- remaining 28 ROSIE channels at threshold 0.7; combined results and multiplicity",
  generated_at = format(Sys.time(), "%Y-%m-%dT%H:%M:%S%z"),
  output_csv = out_csv,
  output_csv_sha256 = sha256(out_csv),
  report = file.path(OUT, "REPORT.md"),
  report_sha256 = sha256(file.path(OUT, "REPORT.md")),
  forest_png = out_png,
  forest_png_sha256 = sha256(out_png),
  forest_pdf = out_pdf,
  forest_pdf_sha256 = sha256(out_pdf),
  n_rows = nrow(D),
  n_biological = sum(D$in_biological_BH),
  n_technical = sum(!D$in_biological_BH),
  channels = D$channel,
  threshold = 0.7,
  bh = list(
    global_family = "27 biological channels; DAPI excluded",
    global_family_size = 27L,
    method = "Benjamini-Hochberg",
    q_threshold = 0.05,
    global_significant = D[bh_significant_global == TRUE, channel],
    per_category = "descriptive only (A 6, B 8, C 4, D 5, E 4)",
    per_category_significant = D[bh_significant_category == TRUE, channel]
  ),
  direction = list(
    direction_inconsistent = D[direction_inconsistent %in% TRUE, channel],
    exploratory = D[expected_direction == "exploratory", channel],
    technical = D[expected_direction == "not applicable (technical)", channel]
  ),
  inputs = lapply(files, function(f) list(path = f, sha256 = sha256(f))),
  registry = list(path = file.path(OUT, "remaining_registry.tsv"),
                  sha256 = sha256(file.path(OUT, "remaining_registry.tsv"))),
  medians = list(path = file.path(OUT, "remaining_channel_medians.csv"),
                 sha256 = sha256(file.path(OUT, "remaining_channel_medians.csv"))),
  scripts = list(
    combine = list(path = file.path(OUT, "scripts", "combine_remaining.R"),
                   sha256 = sha256(file.path(OUT, "scripts", "combine_remaining.R"))),
    branch_B_extra = list(path = file.path(OUT, "scripts", "run_branch_B_extra.R"),
                          sha256 = sha256(file.path(OUT, "scripts", "run_branch_B_extra.R")))
  ),
  assembly_note = paste("branch_A_B.csv contains 12 rows (CD20, CD79a, CD21, CD38, CD40, ICOS, CD4, FoxP3, HLA-DR, HLA-A, HLA-E, IFNg).",
                        "CD45 and CD39 are registry category B and part of the locked 28-channel set but were omitted from the original A_B invocation;",
                        "they were run with an exact copy of run_branch_A_B.R (only channel list and output filename changed) as branch_B_extra.csv.",
                        "The combined file contains all 28 locked channels."),
  software = list(R = R.version.string,
                  survival = as.character(packageVersion("survival")),
                  data.table = as.character(packageVersion("data.table")),
                  ggplot2 = as.character(packageVersion("ggplot2")),
                  bootstrap_resamples = 1000L,
                  bootstrap_seed = 20261120L)
)
write_json(prov, file.path(OUT, "combine_remaining_provenance.json"),
           pretty = TRUE, auto_unbox = TRUE, digits = NA)
say("Wrote ", file.path(OUT, "combine_remaining_provenance.json"))

say("Done.")
