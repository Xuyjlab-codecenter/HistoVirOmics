#!/usr/bin/env python
"""geneXprotein_wa: local protein-gene coupling on a Wasserstein neighbourhood.

Adapted from /path/to/data/chenzhe/gene_protein.py.  Same 53 pairs, same five
classes at t=0.1, same central-vs-neighbourhood-median rule, same scanpy
downstream and zarr layout.  Only the neighbourhood changes: k=9 smallest
Wasserstein distances (Cell: Area/Perimeter/Eccentricity distributions)
among spots within Euclidean 224 px, instead of Euclidean k=9.

Spots with no assigned cells have no cell distribution.  They are excluded
from the Wasserstein graph and use a documented fallback: self plus the k-1
nearest cell-bearing spots by Euclidean distance.  This keeps n_obs and obs
order identical to the production store.

Modes
-----
--neighbor-metric wasserstein (default): Plan A.
--neighbor-metric euclid: verbatim original Euclidean k=9, for validation.
--threshold-mode float64 (default): classify on the full-precision Spearman r
  (README constraint).  float32 reproduces the original threshold behaviour.
"""
import argparse
import json
import os
import resource
import shutil
import time
import warnings

warnings.filterwarnings("ignore")

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import zarr
from scipy.spatial import KDTree
from scipy.stats import rankdata

import wa_common as wc

SLICES = "/path/to/histoviriomics/slices"
MAP_FILE = "/path/to/data/chenzhe/gene_protein.xls"
R_THRESHOLD = 0.1
K_NEIGHBORS = 9
HALF_SIDE = 50


def clean_protein(name):
    name = str(name).strip().replace("/", "_").replace(" ", "_")
    return name


def load_feature_pairs(map_file):
    df_map = pd.read_excel(map_file, usecols=["SP", "ST"])
    df_map = df_map.dropna(subset=["SP", "ST"])
    pairs = []
    for _, row in df_map.iterrows():
        protein = clean_protein(row["SP"])
        gene_str = str(row["ST"]).strip().replace("、", ",").replace(" ", ",")
        for gene in [g.strip() for g in gene_str.split(",") if g.strip()]:
            pairs.append((protein, gene))
    return pairs


def to_square(cx, cy, half_side=HALF_SIDE):
    left, right = cx - half_side, cx + half_side
    bottom, top = cy - half_side, cy + half_side
    return np.array([[left, top], [right, top], [right, bottom], [left, bottom]], dtype=np.float32)


def spearman_columns(A, B):
    """Spearman correlation for every column pair; equals scipy.spearmanr to 1e-16."""
    ra = rankdata(A, axis=0, method="average").astype(np.float64)
    rb = rankdata(B, axis=0, method="average").astype(np.float64)
    ra -= ra.mean(axis=0)
    rb -= rb.mean(axis=0)
    na = np.sqrt((ra * ra).sum(axis=0))
    nb = np.sqrt((rb * rb).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (ra * rb).sum(axis=0) / (na * nb)


def process_sample(sample, out_root, metric, k, threshold_mode, pad, timings):
    sample_path = os.path.join(SLICES, sample)
    gene_zarr = os.path.join(sample_path, "gene_daixiepathway", "output_adata.zarr")
    protein_csv = os.path.join(sample_path, "MIF", "MIF_expression_dynamic_radius.csv")
    out_dir = os.path.join(out_root, sample, "geneXprotein_wa")
    out_zarr = os.path.join(out_dir, "gene_protein_correlations.zarr")
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    feature_pairs = load_feature_pairs(MAP_FILE)

    # ---- read inputs ----
    t = time.perf_counter()
    df_protein_raw = pd.read_csv(protein_csv, index_col=0).T
    df_protein_raw.columns = [clean_protein(c) for c in df_protein_raw.columns]
    adata_gene = ad.read_zarr(gene_zarr)
    X_gene = adata_gene.X.toarray() if hasattr(adata_gene.X, "toarray") else adata_gene.X
    df_gene = pd.DataFrame(X_gene, index=adata_gene.obs_names, columns=adata_gene.var_names)
    spatial = pd.DataFrame(adata_gene.obsm["spatial"], index=adata_gene.obs_names, columns=["x", "y"])
    cell_measure = os.path.join(sample_path, "cell") + "/" + [
        f for f in os.listdir(os.path.join(sample_path, "cell")) if f.endswith("_measurements.txt")
    ][0]
    df_cell = wc.read_cell_measures(cell_measure)
    timings["read_inputs"] = time.perf_counter() - t

    # ---- align ----
    t = time.perf_counter()
    common_spots = df_protein_raw.index.intersection(df_gene.index)
    df_protein = df_protein_raw.loc[common_spots]
    df_gene = df_gene.loc[common_spots]
    spatial = spatial.loc[common_spots]
    n_spots = len(common_spots)
    timings["align"] = time.perf_counter() - t

    # ---- neighbourhood ----
    t = time.perf_counter()
    stats = {"sample": sample, "metric": metric, "k": k, "threshold_mode": threshold_mode,
             "n_spots": int(n_spots), "n_pairs": len(feature_pairs)}
    if metric == "euclid":
        kdtree = KDTree(spatial.values)
        distances, indices = kdtree.query(spatial.values, k=min(k, n_spots))
        neighbours = [(indices[i].astype(np.int64), distances[i].astype(np.float64)) for i in range(n_spots)]
        stats["n_zero_cell_spots"] = None
        stats["n_fallback"] = 0
        stats["k_eff_lt_k"] = 0
    else:
        # cell -> spot on the full gene spot set, exactly as lixue
        spot_coords = adata_gene.obsm["spatial"]
        spot_names = adata_gene.obs_names.tolist()
        df_cell = wc.assign_cells_to_spots(df_cell, spot_coords, spot_names)
        dists_by_spot = wc.build_distributions(df_cell, spot_names)
        distributions = [dists_by_spot.get(str(s)) for s in common_spots]
        valid = np.array([d is not None for d in distributions], dtype=bool)
        n_zero = int((~valid).sum())
        counts = np.array([0 if d is None else len(d) for d in distributions])
        stats["n_zero_cell_spots"] = n_zero
        stats["n_single_cell_spots"] = int((counts == 1).sum())
        stats["n_fallback"] = n_zero
        valid_idx = np.where(valid)[0]
        coords_valid = np.asarray(spatial.values, dtype=np.float64)[valid_idx]
        dists_valid = [distributions[i] for i in valid_idx]
        i_idx, j_idx, d, _ = wc.wasserstein_pairs(coords_valid, dists_valid, radius=wc.RADIUS, log=stats)
        neigh_valid = wc.knn_from_pairs(len(valid_idx), i_idx, j_idx, d, k=k)
        neighbours = [None] * n_spots
        for pos, nb in enumerate(neigh_valid):
            neighbours[valid_idx[pos]] = nb
        fallback = wc.fallback_neighbors_euclid(np.asarray(spatial.values, dtype=np.float64), valid, k=k)
        n_fb = 0
        for i in range(n_spots):
            if neighbours[i] is None:
                neighbours[i] = fallback[i]
                n_fb += 1
        stats["n_fallback_used"] = n_fb
        stats["sigma_w"] = wc.sigma_from_pairs(d)
        k_eff = np.array([len(neighbours[i][0]) for i in valid_idx])
        stats["k_eff_min"] = int(k_eff.min())
        stats["k_eff_median"] = float(np.median(k_eff))
        stats["k_eff_lt_k"] = int((k_eff < k).sum())
        if pad and stats["k_eff_lt_k"] > 0:
            euc = wc.euclid_knn(np.asarray(spatial.values, dtype=np.float64), k=k)
            padded = 0
            for i in valid_idx:
                idx, dd = neighbours[i]
                if len(idx) >= k:
                    continue
                have = set(idx.tolist())
                extra = [(j, dij) for j, dij in zip(euc[i][0], euc[i][1]) if int(j) not in have]
                need = k - len(idx)
                add = extra[:need]
                if add:
                    padded += 1
                neighbours[i] = (np.concatenate([idx, np.array([a[0] for a in add], dtype=np.int64)]),
                                 np.concatenate([dd, np.array([a[1] for a in add], dtype=np.float64)]))
            stats["n_padded"] = padded
        else:
            stats["n_padded"] = 0
    timings["neighbourhood"] = time.perf_counter() - t

    # ---- local Spearman ----
    t = time.perf_counter()
    n_features = len(feature_pairs)
    corr64 = np.zeros((n_spots, n_features), dtype=np.float64)
    protein_cols = [p for p, _ in feature_pairs]
    gene_cols = [g for _, g in feature_pairs]
    prot_ok = np.array([p in df_protein.columns for p in protein_cols])
    gene_ok = np.array([g in df_gene.columns for g in gene_cols])
    both = prot_ok & gene_ok
    P = np.full((n_spots, n_features), np.nan, dtype=np.float64)
    G = np.full((n_spots, n_features), np.nan, dtype=np.float64)
    P[:, prot_ok] = df_protein[list(np.array(protein_cols)[prot_ok])].to_numpy(dtype=np.float64)
    G[:, gene_ok] = df_gene[list(np.array(gene_cols)[gene_ok])].to_numpy(dtype=np.float64)
    for i in range(n_spots):
        nb, _ = neighbours[i]
        if len(nb) < 3:
            continue
        valid_cols = both
        if not valid_cols.any():
            continue
        vals = spearman_columns(G[np.ix_(nb, np.where(valid_cols)[0])],
                                P[np.ix_(nb, np.where(valid_cols)[0])])
        corr64[i, np.where(valid_cols)[0]] = vals
    corr64 = np.nan_to_num(corr64, nan=0.0)
    corr_matrix = corr64.astype(np.float32)
    timings["spearman"] = time.perf_counter() - t

    # ---- AnnData ----
    t = time.perf_counter()
    adata_corr = ad.AnnData(X=corr_matrix)
    adata_corr.obs_names = common_spots
    adata_corr.var_names = [f"{p}*{g}" for p, g in feature_pairs]
    adata_corr.obsm["spatial"] = spatial.values.astype(np.float32)
    timings["anndata_init"] = time.perf_counter() - t

    # ---- five-class labels ----
    t = time.perf_counter()
    thr = corr64 if threshold_mode == "float64" else corr_matrix.astype(np.float64)
    labels_all = np.full((n_spots, n_features), "Null correlation", dtype=object)
    ok_idx = np.where(both)[0]
    for i in range(n_spots):
        nb = np.asarray(neighbours[i][0], dtype=np.int64)
        c = thr[i, ok_idx]
        gene_cur = G[i, ok_idx]
        prot_cur = P[i, ok_idx]
        gene_med = np.median(G[np.ix_(nb, ok_idx)], axis=0)
        prot_med = np.median(P[np.ix_(nb, ok_idx)], axis=0)
        lab = np.full(len(ok_idx), "Null correlation", dtype=object)
        sig = np.abs(c) > R_THRESHOLD
        pos = sig & (c > 0)
        neg = sig & (c < 0)
        lab[pos] = "Positive correlation"
        m1 = neg & (gene_cur > gene_med) & (prot_cur < prot_med)
        m2 = neg & (gene_cur < gene_med) & (prot_cur > prot_med)
        lab[m1] = "mRNA+ protein-"
        lab[m2] = "mRNA- protein+"
        lab[neg & ~m1 & ~m2] = "Negative correlation (other)"
        labels_all[i, ok_idx] = lab
    class_df = pd.DataFrame(labels_all, index=common_spots, columns=adata_corr.var_names)
    for col in class_df.columns:
        adata_corr.obs[col.replace("*", "_star_")] = class_df[col].values

    def majority_vote(row):
        counts = row.value_counts()
        return counts.idxmax() if not counts.empty else "Null correlation"

    adata_corr.obs["majority_class"] = class_df.apply(majority_vote, axis=1).values
    timings["labels"] = time.perf_counter() - t
    stats["class_counts"] = {k: int(v) for k, v in adata_corr.obs["majority_class"].value_counts().items()}

    # ---- scanpy downstream ----
    t = time.perf_counter()
    if adata_corr.n_vars > 1:
        sc.pp.highly_variable_genes(adata_corr, n_top_genes=min(300, adata_corr.n_vars), flavor="cell_ranger")
    else:
        adata_corr.var["highly_variable"] = True
    n_comps = min(50, adata_corr.n_vars - 1) if adata_corr.n_vars > 1 else 1
    sc.pp.pca(adata_corr, n_comps=n_comps, svd_solver="arpack")
    n_neighbors = min(15, adata_corr.n_obs - 1) if adata_corr.n_obs > 1 else 1
    sc.pp.neighbors(adata_corr, n_neighbors=n_neighbors)
    sc.tl.umap(adata_corr)
    sc.tl.leiden(adata_corr, key_added="clusters")
    adata_corr.obsm["X_hvg"] = adata_corr[:, adata_corr.var["highly_variable"]].X.copy()
    stats["n_hvg"] = int(adata_corr.var["highly_variable"].sum())
    timings["scanpy"] = time.perf_counter() - t

    # ---- segmentations ----
    t = time.perf_counter()
    n_cells = adata_corr.n_obs
    segmentations = np.zeros((n_cells, 4, 2), dtype=np.float32)
    for i in range(n_cells):
        cx, cy = adata_corr.obsm["spatial"][i, 0], adata_corr.obsm["spatial"][i, 1]
        segmentations[i, :, :] = to_square(cx, cy)
    adata_corr.obsm["segmentations"] = segmentations
    timings["segmentations"] = time.perf_counter() - t

    # ---- write zarr ----
    t = time.perf_counter()
    adata_corr.write_zarr(out_zarr, chunks=[adata_corr.shape[0], 10])
    root = zarr.open_group(out_zarr, mode="a")
    obs_group = root["obs"]
    all_strings = []
    for col in adata_corr.obs.columns:
        if col == "clusters":
            continue
        all_strings.extend(adata_corr.obs[col].unique())
    max_str_len = max(len(str(s)) for s in all_strings) + 1
    for col_name in adata_corr.obs.columns:
        if col_name == "clusters":
            continue
        if col_name in obs_group:
            del obs_group[col_name]
        obs_group.create_dataset(col_name, data=np.array(adata_corr.obs[col_name], dtype=f"<U{max_str_len}"), chunks=True)
    if "clusters" in obs_group:
        del obs_group["clusters"]
    obs_group.create_dataset("clusters", data=adata_corr.obs["clusters"].values.astype(np.int32), chunks=True)
    stats["max_str_len"] = int(max_str_len)
    timings["zarr"] = time.perf_counter() - t

    stats["timings"] = timings
    stats["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    with open(os.path.join(out_dir, "run_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k != "timings"}, indent=1))
    print(json.dumps(timings, indent=1))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample")
    ap.add_argument("--out-root", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pilot"))
    ap.add_argument("--neighbor-metric", choices=["wasserstein", "euclid"], default="wasserstein")
    ap.add_argument("--k", type=int, default=K_NEIGHBORS)
    ap.add_argument("--threshold-mode", choices=["float64", "float32"], default="float64")
    ap.add_argument("--pad", action="store_true")
    args = ap.parse_args()
    timings = {}
    t0 = time.perf_counter()
    process_sample(args.sample, args.out_root, args.neighbor_metric, args.k, args.threshold_mode, args.pad, timings)
    print(f"TOTAL {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
