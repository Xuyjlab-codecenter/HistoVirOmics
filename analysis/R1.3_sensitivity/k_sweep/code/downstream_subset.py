"""Optional downstream stability on a stratified subset.

Primary proxy for the writer's PCA -> kNN graph -> Leiden pipeline:
scanpy PCA (50 comps) -> scanpy kNN graph (k=15) -> networkx Louvain
(Leiden is not installable here; Louvain on the same graph is the closest
cheap proxy).  KMeans on the PCA scores is kept as a secondary metric.
ARI is computed against the k=9 run and against the stored k=9 clusters.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_v] = '1'

import sys, time, traceback, argparse
import numpy as np
import pandas as pd
import zarr
import anndata as ad
import scanpy as sc
import networkx as nx
from multiprocessing import get_context
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kcore

ROOT = '/path/to/histoviriomics/slices'
BASE = '/path/to/histoviriomics/analysis/R1.3_sensitivity/k_sweep'
SUBDIR = os.path.join(BASE, 'results', 'subset')
KS = kcore.KS
REF_K = kcore.REF_K


def make_subset(n_per_decile=10, seed=0):
    inv = pd.read_csv(os.path.join(BASE, 'results', 'sample_inventory.csv'))
    inv = inv[inv['gene_zarr'] & inv['protein_csv'] & inv['corr_zarr']].copy()
    inv['decile'] = pd.qcut(inv['n_spots_gene'], 10, labels=False, duplicates='drop')
    rng = np.random.default_rng(seed)
    picks = []
    for d, g in inv.groupby('decile'):
        g = g.sort_values('sample')
        idx = rng.choice(len(g), size=min(n_per_decile, len(g)), replace=False)
        picks.append(g.iloc[np.sort(idx)].assign(decile=d))
    out = pd.concat(picks, ignore_index=True)
    return out


def _read_stored_clusters(sd):
    zg = zarr.open_group(os.path.join(sd, 'geneXprotein',
                                      'gene_protein_correlations.zarr'), mode='r')
    node = zg['obs/clusters']
    if hasattr(node, 'keys'):  # categorical group (older layout)
        codes = np.asarray(node['codes'][:])
        cats = np.asarray(node['categories'][:], dtype=object)
        nc = len(cats)
    else:  # plain array: int cluster ids or strings
        arr = np.asarray(node[:])
        if arr.dtype.kind in 'OUS':
            codes, uniq = pd.factorize(arr.astype(str))
            nc = len(uniq)
        else:
            codes = arr.astype(np.int64)
            nc = len(np.unique(codes))
    return codes, int(nc)


def _louvain_labels(X):
    """scanpy PCA + kNN graph + networkx Louvain on the connectivities."""
    n = X.shape[0]
    a = ad.AnnData(X=np.asarray(X, dtype=np.float32))
    ncomp = int(min(50, X.shape[1] - 1, max(1, n - 1)))
    sc.pp.pca(a, n_comps=ncomp, svd_solver='arpack')
    nn = int(min(15, max(2, n - 1)))
    sc.pp.neighbors(a, n_neighbors=nn)
    C = a.obsp['connectivities']
    G = nx.from_scipy_sparse_array(C)
    comms = nx.algorithms.community.louvain_communities(
        G, weight='weight', resolution=1.0, seed=0)
    lab = np.full(n, -1, dtype=np.int32)
    for ci, c in enumerate(comms):
        lab[list(c)] = ci
    return lab, len(comms), a.obsm['X_pca']


def run_one(sample):
    t0 = time.time()
    try:
        sd = os.path.join(ROOT, sample)
        _, _, ex = kcore.process_sample(sd, ks=KS, compute_downstream=True)
        rmaps = ex['r_maps']
        stored, nc_stored = _read_stored_clusters(sd)

        lou = {}
        pcs = {}
        for k in KS:
            lab, ncl, Z = _louvain_labels(rmaps[k])
            lou[k] = (lab, ncl)
            pcs[k] = Z
        ref_lab = lou[REF_K][0]
        # KMeans secondary, on the same PCA scores
        km = {}
        for k in KS:
            model = KMeans(n_clusters=max(2, nc_stored), n_init=10, random_state=0)
            km[k] = model.fit_predict(pcs[k])
        km_ref = km[REF_K]

        rows = []
        for k in KS:
            lab, ncl = lou[k]
            rows.append(dict(
                sample=sample, n_spots=int(rmaps[k].shape[0]),
                n_pairs_used=int(ex['valid'].sum()), n_stored_clusters=nc_stored,
                k=int(k), n_louvain_clusters=int(ncl),
                ari_louvain_vs_k9=float(adjusted_rand_score(ref_lab, lab)),
                ari_louvain_vs_stored=float(adjusted_rand_score(stored, lab)),
                ari_kmeans_vs_k9=float(adjusted_rand_score(km_ref, km[k])),
                ari_kmeans_vs_stored=float(adjusted_rand_score(stored, km[k])),
                seconds=time.time() - t0))
        return rows
    except Exception as e:
        return [dict(sample=sample, error=f'{type(e).__name__}: {e}',
                     traceback=traceback.format_exc()[-1500:])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--n-per-decile', type=int, default=10)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()
    os.makedirs(SUBDIR, exist_ok=True)

    sub = make_subset(args.n_per_decile, args.seed)
    sub[['sample', 'decile', 'n_spots_gene']].to_csv(
        os.path.join(SUBDIR, 'sample_list.csv'), index=False)
    samples = sub['sample'].tolist()
    if args.limit:
        samples = samples[:args.limit]
    print(f'subset: {len(samples)} samples across {sub.decile.nunique()} deciles')
    print(sub.groupby('decile')['n_spots_gene'].agg(['count', 'min', 'median', 'max']).to_string())

    t0 = time.time()
    rows = []
    ctx = get_context('fork')
    with ctx.Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(run_one, samples, chunksize=1), 1):
            rows.extend(res)
            if i % 5 == 0 or i == len(samples):
                print(f'{i}/{len(samples)} samples, {time.time()-t0:.0f}s', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(SUBDIR, 'downstream_subset.csv'), index=False)
    ok = df[df['error'].isna()] if 'error' in df else df
    g = ok.groupby('k').agg(
        n_samples=('sample', 'nunique'),
        n_louvain_clusters_median=('n_louvain_clusters', 'median'),
        ari_louvain_vs_k9_median=('ari_louvain_vs_k9', 'median'),
        ari_louvain_vs_k9_q25=('ari_louvain_vs_k9', lambda x: np.nanpercentile(x, 25)),
        ari_louvain_vs_k9_q75=('ari_louvain_vs_k9', lambda x: np.nanpercentile(x, 75)),
        ari_louvain_vs_stored_median=('ari_louvain_vs_stored', 'median'),
        ari_louvain_vs_stored_q25=('ari_louvain_vs_stored', lambda x: np.nanpercentile(x, 25)),
        ari_louvain_vs_stored_q75=('ari_louvain_vs_stored', lambda x: np.nanpercentile(x, 75)),
        ari_kmeans_vs_k9_median=('ari_kmeans_vs_k9', 'median'),
        ari_kmeans_vs_stored_median=('ari_kmeans_vs_stored', 'median'),
    ).reset_index()
    g.to_csv(os.path.join(SUBDIR, 'downstream_summary.csv'), index=False)
    print(g.to_string(index=False))
    print('total seconds', time.time() - t0)


if __name__ == '__main__':
    main()
