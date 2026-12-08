#!/usr/bin/env python3
"""Chunked STPath inference for Atera (avoids the full-slide OOM).

Coordinates are normalized once over the whole slide; the model is then run
on contiguous spatial chunks of 4,000 spots and the predictions are
concatenated. Chunking slightly limits long-range spatial context but
preserves local geometry and makes the run fit on a 24 GB GPU.
"""
import os
import sys
sys.path.insert(0, "/tmp/stpath_stub")
sys.path.insert(0, "/path/to/models/STPath-main")
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import json
import numpy as np
import pandas as pd
import torch
import anndata as ad
from stpath.app.pipeline.inference import STPathInference
from stpath.data.dataset import rescale_coords

ROOT = "/path/to/histoviriomics/analysis/Atera_validation"
SPOT_DIR = os.path.join(ROOT, "stpath", "WTA_Preview_FFPE_Breast_Cancer")
STPath_ROOT = "/path/to/models/STPath-main"
GENE_VOC_PATH = os.path.join(STPath_ROOT, "utils_data/symbol2ensembl.json")
MODEL_WEIGHT_PATH = os.path.join(STPath_ROOT, "pretrained_weights/stpath/stfm.pth")
GENE_ST_CSV_PATH = os.path.join(STPath_ROOT, "gene_st.csv")
ORGAN = "Breast"
TECH = "Visium"
CHUNK = 4000
DEVICE = 0

def main():
    coords = np.load(os.path.join(SPOT_DIR, "coords.npy")).astype(np.float32)
    features = np.load(os.path.join(SPOT_DIR, "img_features.npy")).astype(np.float32)
    center = coords + 224 / 2
    print("spots", coords.shape, features.shape, flush=True)
    df = pd.read_csv(GENE_ST_CSV_PATH)
    genes = df[df.columns[1]].dropna().unique().tolist()
    with open(GENE_VOC_PATH) as f:
        voc = set(json.load(f).keys())
    genes = [g for g in genes if g in voc]
    print("genes", len(genes), flush=True)

    agent = STPathInference(GENE_VOC_PATH, MODEL_WEIGHT_PATH, device=DEVICE)
    # normalize coordinates globally, and disable re-normalization per chunk
    c_all = rescale_coords(torch.from_numpy(coords)).numpy()
    agent._normalize_coords = lambda c: c
    order = np.lexsort((coords[:, 0], coords[:, 1]))  # y then x
    preds = []
    for start in range(0, len(order), CHUNK):
        idx = order[start:start + CHUNK]
        c = c_all[idx]
        f = features[idx]
        print(f"chunk {start//CHUNK+1}/{(len(order)+CHUNK-1)//CHUNK}: {len(idx)} spots", flush=True)
        adata = agent.inference(
            coords=c, img_features=f, organ_type=ORGAN, tech_type=TECH,
            save_gene_names=genes)
        preds.append(np.asarray(adata.X, dtype=np.float32))
        del adata
        torch.cuda.empty_cache()
    X = np.vstack(preds)
    out = ad.AnnData(X=X)
    out.obs_names = [f"spot_{i}" for i in range(len(X))]
    out.var_names = pd.Index(genes)
    out.obsm["coordinates"] = c_all
    out.obsm["raw_corner_coordinates"] = coords
    out.write_h5ad(os.path.join(SPOT_DIR, "pred_gene_expression.h5ad"), compression="gzip")
    pd.DataFrame(center, index=out.obs_names, columns=["x", "y"]).to_csv(
        os.path.join(SPOT_DIR, "pred_coords.csv"))
    # also save a compact npz for metrics
    np.savez_compressed(os.path.join(SPOT_DIR, "pred_expression.npz"),
                        X=X, genes=np.array(genes), coords=center)
    print("saved", X.shape, flush=True)

if __name__ == "__main__":
    main()
