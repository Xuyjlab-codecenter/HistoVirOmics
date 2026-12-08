#!/usr/bin/env python3
"""Stage 2: chunked STPath inference for one Atera sample."""
import argparse
import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
sys.path.insert(0, "/tmp/stpath_stub")
sys.path.insert(0, "/path/to/models/STPath-main")

import numpy as np
import pandas as pd
import torch
import anndata as ad
from stpath.app.pipeline.inference import STPathInference
from stpath.data.dataset import rescale_coords

STPATH_ROOT = "/path/to/models/STPath-main"
GENE_VOC_PATH = os.path.join(STPATH_ROOT, "utils_data/symbol2ensembl.json")
MODEL_WEIGHT_PATH = os.path.join(STPATH_ROOT, "pretrained_weights/stpath/stfm.pth")
GENE_ST_CSV_PATH = os.path.join(STPATH_ROOT, "gene_st.csv")
CHUNK = 4000
SPOT_SIZE = 224


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spot-dir", required=True)
    ap.add_argument("--organ", required=True)
    ap.add_argument("--tech", default="Visium")
    ap.add_argument("--chunk", type=int, default=CHUNK)
    args = ap.parse_args()

    coords = np.load(os.path.join(args.spot_dir, "coords.npy")).astype(np.float32)
    features = np.load(os.path.join(args.spot_dir, "img_features.npy")).astype(np.float32)
    center = coords + SPOT_SIZE / 2
    print("spots", coords.shape, features.shape, "organ", args.organ, flush=True)

    df = pd.read_csv(GENE_ST_CSV_PATH)
    genes = df[df.columns[1]].dropna().unique().tolist()
    with open(GENE_VOC_PATH) as f:
        voc = set(json.load(f).keys())
    genes = [g for g in genes if g in voc]
    print("genes", len(genes), flush=True)

    agent = STPathInference(GENE_VOC_PATH, MODEL_WEIGHT_PATH, device=0)
    c_all = rescale_coords(torch.from_numpy(coords)).numpy()
    agent._normalize_coords = lambda c: c
    order = np.lexsort((coords[:, 0], coords[:, 1]))
    preds = []
    for start in range(0, len(order), args.chunk):
        idx = order[start:start + args.chunk]
        print(f"chunk {start // args.chunk + 1}/"
              f"{(len(order) + args.chunk - 1) // args.chunk}: {len(idx)}", flush=True)
        adata = agent.inference(
            coords=c_all[idx], img_features=features[idx],
            organ_type=args.organ, tech_type=args.tech, save_gene_names=genes)
        preds.append(np.asarray(adata.X, dtype=np.float32))
        del adata
        torch.cuda.empty_cache()
    X = np.vstack(preds)
    out = ad.AnnData(X=X)
    out.obs_names = [f"spot_{i}" for i in range(len(X))]
    out.var_names = pd.Index(genes)
    out.obsm["coordinates"] = c_all
    out.obsm["raw_corner_coordinates"] = coords
    out.write_h5ad(os.path.join(args.spot_dir, "pred_gene_expression.h5ad"),
                   compression="gzip")
    pd.DataFrame(center, index=out.obs_names, columns=["x", "y"]).to_csv(
        os.path.join(args.spot_dir, "pred_coords.csv"))
    np.savez_compressed(os.path.join(args.spot_dir, "pred_expression.npz"),
                        X=X, genes=np.array(genes), coords=center)
    print("saved", X.shape, flush=True)


if __name__ == "__main__":
    main()
