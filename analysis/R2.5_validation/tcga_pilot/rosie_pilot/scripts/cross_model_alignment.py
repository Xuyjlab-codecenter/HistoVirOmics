#!/usr/bin/env python
"""Align ROSIE 50-protein patches to STPath spots on the same crop.

Both models were run on the same TCGA-BRCA crop. ROSIE used a 64-px grid, so
every STPath 224-px-stride spot has a ROSIE patch within <=32*sqrt(2) px
(~22 um). This script reports that distance and cross-model consistency
between STPath predicted epithelial/stromal/immune programs and ROSIE
predicted proteins. It is a technical consistency check, not accuracy.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr


def score(X, genes, gene_list):
    idx = [np.where(genes == g)[0][0] for g in gene_list if np.any(genes == g)]
    if not idx:
        return None, []
    sub = X[:, idx]
    mu = sub.mean(0, keepdims=True)
    sd = sub.std(0, keepdims=True) + 1e-8
    z = (sub - mu) / sd
    return z.mean(1), [g for g in gene_list if np.any(genes == g)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stpath-dir", required=True)
    ap.add_argument("--rosie-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sz = np.load(os.path.join(args.stpath_dir, "pred_gene_expression.npz"), allow_pickle=False)
    sX = sz["X"]; sgenes = sz["genes"].astype(str)
    spots = pd.read_csv(os.path.join(args.stpath_dir, "spots.csv"))
    s_coords = spots[["center_x_crop", "center_y_crop"]].to_numpy()

    rz = np.load(os.path.join(args.rosie_dir, "protein_predictions.npz"), allow_pickle=False)
    rX = rz["X"]; r_coords = rz["centers_crop"]; proteins = rz["proteins"].astype(str)

    tree = cKDTree(r_coords)
    dist, nn = tree.query(s_coords, k=1)

    epithelial, epi_genes = score(sX, sgenes, ["EPCAM", "KRT8", "KRT18", "GATA3", "ESR1", "ERBB2"])
    stromal, str_genes = score(sX, sgenes, ["COL1A1", "COL1A2", "COL3A1", "VIM", "ACTA2", "FN1"])
    immune, imm_genes = score(sX, sgenes, ["CD3D", "CD8A", "MS4A1", "CD68", "CD14", "PTPRC"])

    out = pd.DataFrame({
        "spot_id": spots["spot_id"],
        "center_x_crop": s_coords[:, 0], "center_y_crop": s_coords[:, 1],
        "center_x_level0": spots["center_x_level0"], "center_y_level0": spots["center_y_level0"],
        "rosie_patch_index": nn,
        "rosie_dist_px": dist,
        "rosie_dist_um": dist * 0.497,
        "stpath_epithelial_score": epithelial,
        "stpath_stromal_score": stromal,
        "stpath_immune_score": immune,
    })
    for k, p in enumerate(proteins):
        out[f"rosie_{p}"] = rX[nn, k]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out.to_csv(args.out, index=False)

    corrs = {}
    for score_name, rp in [("stpath_epithelial_score", "PanCK"),
                           ("stpath_epithelial_score", "EpCAM"),
                           ("stpath_stromal_score", "Vimentin"),
                           ("stpath_stromal_score", "aSMA"),
                           ("stpath_stromal_score", "CollagenIV"),
                           ("stpath_immune_score", "CD45"),
                           ("stpath_immune_score", "CD8"),
                           ("stpath_immune_score", "CD68")]:
        if score_name in out and rp in proteins:
            rho, p = spearmanr(out[score_name], out[f"rosie_{rp}"])
            corrs[f"{score_name}__ROSIE_{rp}"] = {"spearman_rho": round(float(rho), 4),
                                                   "p": float(p), "n": int(len(out))}
    summary = {
        "n_spots": int(len(out)),
        "nearest_distance_px": {"min": float(dist.min()), "median": float(np.median(dist)),
                                "p95": float(np.percentile(dist, 95)), "max": float(dist.max())},
        "nearest_distance_um": {"median": float(np.median(dist) * 0.497),
                                "max": float(dist.max() * 0.497)},
        "stpath_score_genes": {"epithelial": epi_genes, "stromal": str_genes, "immune": imm_genes},
        "cross_model_spearman": corrs,
    }
    with open(os.path.splitext(args.out)[0] + "_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
