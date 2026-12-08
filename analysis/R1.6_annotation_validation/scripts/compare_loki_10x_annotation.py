#!/usr/bin/env python3
"""Agreement between Loki automated region annotation and the 10x pathology annotation.

Inputs
------
- Loki patches: /path/to/models/cz_test1/out/loki/Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_image/
  multi_region_spot_{coords,weight,status}.csv
- 10x official pathology annotation GeoJSON:
  https://cf.10xgenomics.com/samples/xenium/4.0.0/Xenium_V1_Human_Kidney_FFPE_Protein_updated/Xenium_V1_Human_Kidney_FFPE_Protein_updated_annotation.geojson
  Coordinates are in the post-Xenium H&E frame at 0.2125 um/px; the Loki H&E TIFF is
  12048 x 30340 (0.425 um/px), so GeoJSON coordinates are divided by 2.

Outputs (results/)
------------------
- patch_level_annotations.csv
- confusion_binary_tumor.csv
- confusion_3class.csv
- metrics_summary.json
- per_class_metrics.csv
- class_areas.csv
"""
import json
import os
from collections import Counter

import numpy as np
import pandas as pd
from shapely.geometry import shape
from shapely.affinity import scale
from shapely import contains_xy
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score, average_precision_score)

ROOT = "/path/to/histoviriomics/analysis/R1.6_annotation_validation"
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
LOKI = "/path/to/models/cz_test1/out/loki/Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_image"
GEOJSON = os.path.join(DATA, "kidney_10x_annotation.geojson")
IMG_H = 30340
IMG_W = 12048
SCALE = 0.5  # GeoJSON 0.2125 um/px -> H&E TIFF 0.425 um/px

# ---------------------------------------------------------------- load
coords = pd.read_csv(os.path.join(LOKI, "multi_region_spot_coords.csv"))
weights = pd.read_csv(os.path.join(LOKI, "multi_region_spot_weight.csv"))
status = pd.read_csv(os.path.join(LOKI, "multi_region_spot_status.csv"))
assert (coords["spot"].values == weights["spot"].values).all()
assert (coords["spot"].values == status["spot"].values).all()
x = coords["X"].to_numpy()
y = coords["Y"].to_numpy()

g = json.load(open(GEOJSON))
polygons = []
for f in g["features"]:
    props = f["properties"]
    name = props.get("classification", {}).get("name", props.get("name"))
    geom = scale(shape(f["geometry"]), xfact=SCALE, yfact=SCALE, origin=(0, 0))
    polygons.append((name, geom))

# collapse to the four comparison classes
CLASS_MAP = {
    "Tumor": "Tumor",
    "Necrosis": "Necrosis",
    "Immune cells": "Immune",
    "Immune infiltration": "Immune",
    "Hemorrhage": "Stroma",
    "Adipose tissue": "Stroma",
    "Blood vessels": "Stroma",
}
classes = ["Tumor", "Immune", "Stroma", "Necrosis"]
inside = {c: np.zeros(len(x), dtype=bool) for c in classes}
areas = {}
for name, geom in polygons:
    c = CLASS_MAP.get(name)
    if c is None:
        continue
    inside[c] |= contains_xy(geom, x, y)
    areas.setdefault(c, []).append(geom.area)

n_class = np.sum([inside[c] for c in classes], axis=0)
in_any = n_class > 0

# pathology labels
# binary: any tumor polygon = Tumor; otherwise non-tumor (including unannotated? no: only annotated)
path_bin = np.where(inside["Tumor"], "Tumor",
                    np.where(in_any, "Non-tumor", "Unannotated"))
# 3-class: only patches with exactly one of Tumor/Immune/Stroma and no Necrosis
single = (np.sum([inside[c] for c in ["Tumor", "Immune", "Stroma"]], axis=0) == 1) & (~inside["Necrosis"])
path3 = np.full(len(x), "Unassigned", dtype=object)
path3[single & inside["Tumor"]] = "Tumor"
path3[single & inside["Immune"]] = "Immune"
path3[single & inside["Stroma"]] = "Stroma"

# Loki predictions
score_cols = ["tumor", "immunity", "mesenchye"]
scores = weights[score_cols].to_numpy()
loki_argmax = np.array(["Tumor", "Immune", "Stroma"])[np.argmax(scores, axis=1)]

# ---------------------------------------------------------------- binary tumor
bin_mask = path_bin != "Unannotated"
y_true_bin = (path_bin[bin_mask] == "Tumor").astype(int)
y_pred_bin = (loki_argmax[bin_mask] == "Tumor").astype(int)
y_score_bin = scores[bin_mask, 0]

cm_bin = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1])
tn, fp, fn, tp = cm_bin.ravel()
binary = {
    "n_patches_total": int(len(x)),
    "n_annotated": int(bin_mask.sum()),
    "n_tumor": int(y_true_bin.sum()),
    "n_non_tumor": int((1 - y_true_bin).sum()),
    "accuracy": float(accuracy_score(y_true_bin, y_pred_bin)),
    "sensitivity": float(tp / (tp + fn)) if (tp + fn) else None,
    "specificity": float(tn / (tn + fp)) if (tn + fp) else None,
    "precision": float(tp / (tp + fp)) if (tp + fp) else None,
    "f1": float(f1_score(y_true_bin, y_pred_bin, zero_division=0)),
    "kappa": float(cohen_kappa_score(y_true_bin, y_pred_bin)),
    "auroc": float(roc_auc_score(y_true_bin, y_score_bin)),
    "auprc": float(average_precision_score(y_true_bin, y_score_bin)),
    "confusion_labels": ["Non-tumor", "Tumor"],
    "confusion_matrix": cm_bin.tolist(),
}
pd.DataFrame(cm_bin, index=["true_Non-tumor", "true_Tumor"],
             columns=["pred_Non-tumor", "pred_Tumor"]).to_csv(
    os.path.join(RES, "confusion_binary_tumor.csv"))

# ---------------------------------------------------------------- 3-class
mask3 = path3 != "Unassigned"
y_true3 = path3[mask3]
y_pred3 = loki_argmax[mask3]
labels3 = ["Tumor", "Immune", "Stroma"]
cm3 = confusion_matrix(y_true3, y_pred3, labels=labels3)
p, r, f1, sup = precision_recall_fscore_support(y_true3, y_pred3, labels=labels3, zero_division=0)
three = {
    "n_patches_assigned": int(mask3.sum()),
    "n_excluded_overlap": int((n_class > 1).sum()),
    "n_excluded_necrosis": int(inside["Necrosis"].sum()),
    "n_excluded_unannotated": int((~in_any).sum()),
    "accuracy": float(accuracy_score(y_true3, y_pred3)),
    "balanced_accuracy": float(balanced_accuracy_score(y_true3, y_pred3)),
    "kappa": float(cohen_kappa_score(y_true3, y_pred3)),
    "macro_f1": float(f1_score(y_true3, y_pred3, labels=labels3, average="macro", zero_division=0)),
    "confusion_labels": labels3,
    "confusion_matrix": cm3.tolist(),
}
pd.DataFrame(cm3, index=[f"true_{c}" for c in labels3],
             columns=[f"pred_{c}" for c in labels3]).to_csv(
    os.path.join(RES, "confusion_3class.csv"))
per_class = pd.DataFrame({
    "class": labels3, "precision": p, "recall": r, "f1": f1, "support": sup,
})
per_class.to_csv(os.path.join(RES, "per_class_metrics.csv"), index=False)

# one-vs-rest AUROC for each pathology class against the matched Loki score
score_map = {"Tumor": "tumor", "Immune": "immunity", "Stroma": "mesenchye"}
ovr = {}
for c in ["Tumor", "Immune", "Stroma"]:
    m = bin_mask if c != "Stroma" else bin_mask  # all annotated patches
    yt = inside[c][m].astype(int)
    if yt.sum() > 0 and yt.sum() < len(yt):
        ovr[c] = {
            "n_positive": int(yt.sum()),
            "n_negative": int((1 - yt).sum()),
            "auroc": float(roc_auc_score(yt, scores[m, score_cols.index(score_map[c])])),
            "auprc": float(average_precision_score(yt, scores[m, score_cols.index(score_map[c])])),
        }
    else:
        ovr[c] = {"n_positive": int(yt.sum()), "n_negative": int((1 - yt).sum()),
                  "auroc": None, "auprc": None}

# multi-label status detection (Loki percentile thresholds)
status_map = {"Tumor": "tumor", "Immune": "immunity", "Stroma": "mesenchye"}
det = {}
for c in ["Tumor", "Immune", "Stroma"]:
    yt = inside[c][bin_mask].astype(int)
    yp = (status[status_map[c]].to_numpy()[bin_mask] == 1).astype(int)
    if yt.sum() > 0:
        det[c] = {
            "n_positive": int(yt.sum()),
            "sensitivity": float(((yp == 1) & (yt == 1)).sum() / yt.sum()),
            "specificity": float(((yp == 0) & (yt == 0)).sum() / max(1, (yt == 0).sum())),
            "accuracy": float(accuracy_score(yt, yp)),
            "kappa": float(cohen_kappa_score(yt, yp)),
        }

summary = {
    "inputs": {"n_patches": int(len(x)), "geojson_features": len(g["features"]),
               "coordinate_scale": SCALE, "image_height": IMG_H, "image_width": IMG_W},
    "binary_tumor": binary,
    "three_class": three,
    "one_vs_rest_auroc": ovr,
    "multilabel_status_detection": det,
    "class_patch_counts": {c: int(inside[c].sum()) for c in classes},
    "class_areas_px": {c: float(np.sum(v)) for c, v in areas.items()},
    "overlap_counts": {str(k): int(v) for k, v in Counter(n_class.tolist()).items()},
}
with open(os.path.join(RES, "metrics_summary.json"), "w") as fh:
    json.dump(summary, fh, indent=2)

out = coords.copy()
out["loki_tumor"] = scores[:, 0]
out["loki_immunity"] = scores[:, 1]
out["loki_mesenchye"] = scores[:, 2]
out["loki_argmax"] = loki_argmax
out["pathology_binary"] = path_bin
out["pathology_3class"] = path3
for c in classes:
    out[f"in_{c}"] = inside[c].astype(int)
out["n_pathology_classes"] = n_class
out.to_csv(os.path.join(RES, "patch_level_annotations.csv"), index=False)

class_rows = []
for c in classes:
    for a in areas.get(c, []):
        class_rows.append({"class": c, "area_px2": float(a), "area_mm2": float(a * (0.425 / 1000) ** 2)})
pd.DataFrame(class_rows).to_csv(os.path.join(RES, "class_areas.csv"), index=False)

print(json.dumps(summary, indent=2))
