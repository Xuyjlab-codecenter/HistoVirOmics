#!/usr/bin/env python3
"""Export the full k x t five-class grid for Figure 3 panel I.

The canonical Fig3_I_threshold_sensitivity.csv (built by build_fig3.py) keeps
only the pre-specified k=9/t=0.1 performance row.  Panel I also needs the full
k x t grid for the agreement heatmap; this table supplies it without modifying
the canonical file.
"""
import os
import pandas as pd

ROOT = "/path/to/histoviriomics/analysis"
SRC = os.path.join(ROOT, "R1.3_sensitivity", "xenium_perf", "results",
                   "performance_grid.csv")
OUT = os.path.join(ROOT, "Validation_Figures", "source_data")

d = pd.read_csv(SRC)
rows = []
for _, r in d.iterrows():
    rows.append({
        "figure": "F3", "panel": "I", "unit_type": "analysis",
        "unit_id": f"five_class_k{int(r.k)}_t{r.threshold:g}",
        "unit_label": f"k={int(r.k)}, t={r.threshold:g}",
        "group": "five_class_grid", "x": r.threshold, "y": r.k,
        "metric": "five_class_agreement_grid", "value": r.class_accuracy_median,
        "ci_low": pd.NA, "ci_high": pd.NA, "n": r.n_pairs,
        "status": "exploratory",
        "source_file": SRC,
        "note": "median across 24 pairs; five classes at |r| threshold",
        "k": r.k, "t": r.threshold,
        "accuracy": r.class_accuracy_median,
        "auroc": r.auroc_median,
        "auroc_ci_low": r.auroc_ci_low,
        "auroc_ci_high": r.auroc_ci_high,
        "majority_baseline": r.majority_baseline_accuracy_median,
        "n_pairs": r.n_pairs,
    })
out = pd.DataFrame(rows)
path = os.path.join(OUT, "Fig3_I_five_class_grid.csv")
out.to_csv(path, index=False, na_rep="NA")
print(f"{path}: {len(out)} rows")
