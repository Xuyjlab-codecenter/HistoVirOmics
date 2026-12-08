#!/usr/bin/env python3
"""Consistency checks for the A4 panel score outputs."""
import os
import csv
import numpy as np
import pandas as pd

PP = "/path/to/histoviriomics/analysis/R2.5_validation/protein_panel"
scores = pd.read_csv(os.path.join(PP, "patient_protein_panel_scores.csv"))
meds = pd.read_csv(os.path.join(PP, "channel_medians.csv"))

print("score rows:", len(scores), "cases:", scores["case"].nunique(),
      "slides:", scores["slide"].nunique(), "panels:", scores["panel"].nunique(),
      "thresholds:", sorted(scores["threshold"].unique()))
print("median rows:", len(meds), "channels:", meds["channel"].nunique(),
      "cases:", meds["case"].nunique())

dup = scores.duplicated(["case", "panel", "threshold"]).sum()
print("duplicate score keys:", int(dup))
dup2 = meds.duplicated(["case", "panel", "threshold", "channel"]).sum()
print("duplicate median keys:", int(dup2))

print("\nper panel/threshold:")
for (p, t), g in scores.groupby(["panel", "threshold"], sort=False):
    ev = g["estimable"].astype(str).str.upper() == "TRUE"
    nscore = g["score"].notna().sum()
    assert nscore == ev.sum(), (p, t, nscore, ev.sum())
    assert (g.loc[~ev, "score"].isna()).all()
    print("%-24s %.1f  n=%3d  estimable=%3d  not=%3d  median_n=%8.1f  score mean=%+.4f sd=%.4f median=%+.4f" % (
        p, float(t), len(g), int(ev.sum()), int(len(g) - ev.sum()),
        float(g["n_patches"].median()),
        float(g.loc[ev, "score"].mean()) if ev.any() else float("nan"),
        float(g.loc[ev, "score"].std(ddof=1)) if ev.sum() > 1 else float("nan"),
        float(g.loc[ev, "score"].median()) if ev.any() else float("nan")))

# channel medians: one value per case x channel x threshold when n_patches>0
print("\nchannel medians by threshold:")
for t, g in meds.groupby("threshold"):
    print("threshold", t, "rows", len(g), "non-null medians", int(g["median"].notna().sum()),
          "cases with any selected patches", int(g.loc[g["n_patches"] > 0, "case"].nunique()))

print("\nCSV header score:", list(scores.columns))
print("CSV header medians:", list(meds.columns))
print("QC bytes:", os.path.getsize(os.path.join(PP, "protein_panel_QC.md")))
