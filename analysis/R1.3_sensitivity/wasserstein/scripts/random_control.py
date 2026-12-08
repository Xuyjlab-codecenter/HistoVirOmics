#!/usr/bin/env python
"""Random-neighbourhood control for geneXprotein_wa.

Draws, for every spot, the same number of neighbours (self + 8) uniformly from
the Euclidean-224 candidate set, then runs the identical Spearman/label
pipeline.  If the Wasserstein result is indistinguishable from this control,
the metric is not adding spatial information.
"""
import glob
import json
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wa_common as wc

SLICES = "/path/to/histoviriomics/slices"
MAP_FILE = "/path/to/data/chenzhe/gene_protein.xls"
R_THRESHOLD = 0.1


def clean_protein(name):
    return str(name).strip().replace("/", "_").replace(" ", "_")


def load_pairs():
    df = pd.read_excel(MAP_FILE, usecols=["SP", "ST"]).dropna()
    out = []
    for _, row in df.iterrows():
        p = clean_protein(row["SP"])
        for g in str(row["ST"]).replace("、", ",").replace(" ", ",").split(","):
            if g.strip():
                out.append((p, g.strip()))
    return out


def spearman_columns(A, B):
    ra = rankdata(A, axis=0, method="average").astype(np.float64)
    rb = rankdata(B, axis=0, method="average").astype(np.float64)
    ra -= ra.mean(0); rb -= rb.mean(0)
    na = np.sqrt((ra * ra).sum(0)); nb = np.sqrt((rb * rb).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (ra * rb).sum(0) / (na * nb)


def run(sample, seed=0):
    p = os.path.join(SLICES, sample)
    gene = ad.read_zarr(os.path.join(p, "gene_daixiepathway", "output_adata.zarr"))
    names = gene.obs_names.tolist()
    coords = np.asarray(gene.obsm["spatial"], dtype=np.float64)
    Xg = gene.X.toarray() if hasattr(gene.X, "toarray") else np.asarray(gene.X)
    df_gene = pd.DataFrame(Xg, index=gene.obs_names, columns=gene.var_names)
    mif = pd.read_csv(os.path.join(p, "MIF", "MIF_expression_dynamic_radius.csv"), index_col=0).T
    mif.columns = [clean_protein(c) for c in mif.columns]
    pairs = load_pairs()
    common = mif.index.intersection(df_gene.index)
    df_gene = df_gene.loc[common]
    df_prot = mif.loc[common]
    coords_c = coords[[names.index(str(s)) for s in common]]
    n = len(common)
    prot_cols = [x for x, _ in pairs]
    gene_cols = [y for _, y in pairs]
    ok = np.array([(x in df_prot.columns) and (y in df_gene.columns) for x, y in pairs])
    P = np.full((n, len(pairs)), np.nan, dtype=np.float64)
    G = np.full((n, len(pairs)), np.nan, dtype=np.float64)
    for j, (pc, gc) in enumerate(pairs):
        if pc in df_prot.columns:
            P[:, j] = df_prot[pc].to_numpy(dtype=np.float64)
        if gc in df_gene.columns:
            G[:, j] = df_gene[gc].to_numpy(dtype=np.float64)

    df_cell = wc.read_cell_measures(glob.glob(os.path.join(p, "cell", "*_measurements.txt"))[0])
    df_cell = wc.assign_cells_to_spots(df_cell, gene.obsm["spatial"], names)
    dists = wc.build_distributions(df_cell, names)
    valid = np.array([dists.get(str(s)) is not None for s in common])
    vpos = np.where(valid)[0]
    vcoords = coords_c[vpos]
    tree = KDTree(vcoords)
    cand = tree.query_ball_point(vcoords, r=wc.RADIUS)
    rng = np.random.default_rng(seed)

    corr = np.zeros((n, len(pairs)), dtype=np.float64)
    neighbours = []
    for pos, i in enumerate(vpos):
        c = [j for j in cand[pos] if j != pos]
        take = min(8, len(c))
        pick = rng.choice(len(c), size=take, replace=False) if take else np.array([], int)
        nb = np.array([pos] + [c[k] for k in pick], dtype=np.int64)
        neighbours.append(nb)
    # zero-cell spots use the same Euclidean fallback as the WA writer
    fallback = wc.fallback_neighbors_euclid(coords_c, valid, k=9)
    nb_by_spot = {int(vpos[k]): neighbours[k] for k in range(len(vpos))}
    for i in np.where(~valid)[0]:
        nb_by_spot[int(i)] = fallback[i][0]
    for i in range(n):
        nb = nb_by_spot[i]
        if len(nb) < 3:
            continue
        corr[i, ok] = spearman_columns(G[np.ix_(nb, np.where(ok)[0])], P[np.ix_(nb, np.where(ok)[0])])
    corr = np.nan_to_num(corr, nan=0.0).astype(np.float32)

    # labels (full precision threshold, same as WA default)
    labels = np.full((n, len(pairs)), "Null correlation", dtype=object)
    ok_idx = np.where(ok)[0]
    for i in range(n):
        nb = nb_by_spot[i]
        c = corr[i, ok_idx].astype(np.float64)
        gc = G[i, ok_idx]; pc = P[i, ok_idx]
        gm = np.median(G[np.ix_(nb, ok_idx)], axis=0)
        pm = np.median(P[np.ix_(nb, ok_idx)], axis=0)
        lab = np.full(len(ok_idx), "Null correlation", dtype=object)
        sig = np.abs(c) > R_THRESHOLD
        pos_ = sig & (c > 0); neg = sig & (c < 0)
        lab[pos_] = "Positive correlation"
        m1 = neg & (gc > gm) & (pc < pm); m2 = neg & (gc < gm) & (pc > pm)
        lab[m1] = "mRNA+ protein-"; lab[m2] = "mRNA- protein+"
        lab[neg & ~m1 & ~m2] = "Negative correlation (other)"
        labels[i, ok_idx] = lab

    orig = ad.read_zarr(os.path.join(p, "geneXprotein", "gene_protein_correlations.zarr"))
    Xo = np.asarray(orig.X).astype(np.float64)
    # align obs order (orig common order equals ours)
    assert orig.obs_names.equals(pd.Index(common))
    cols = [c for c in orig.obs.columns if "_star_" in c]
    pair_agree = []
    for j, c in enumerate(cols):
        pair_agree.append(np.mean(orig.obs[c].values == labels[:, j]))
    maj = pd.DataFrame(labels, index=common).apply(lambda row: row.value_counts().idxmax(), axis=1)
    out = {
        "sample": sample, "seed": seed, "n": n,
        "matrix_pearson_vs_orig": float(np.corrcoef(Xo.ravel(), corr.astype(np.float64).ravel())[0, 1]),
        "pair_label_agreement_mean": float(np.mean(pair_agree)),
        "pair_label_agreement_min": float(np.min(pair_agree)),
        "majority_agreement": float(np.mean(orig.obs["majority_class"].values == maj.values)),
        "class_fractions": {k: float(v) for k, v in maj.value_counts(normalize=True).items()},
    }
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    s = sys.argv[1]
    seeds = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0]
    outs = [run(s, seed) for seed in seeds]
    if len(outs) > 1:
        print("MEAN across seeds:", json.dumps({
            k: float(np.mean([o[k] for o in outs]))
            for k in ["matrix_pearson_vs_orig", "pair_label_agreement_mean", "majority_agreement"]}, indent=1))
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work",
                           "random_control_%s.json" % s[:8]), "w") as f:
        json.dump(outs, f, indent=1)
