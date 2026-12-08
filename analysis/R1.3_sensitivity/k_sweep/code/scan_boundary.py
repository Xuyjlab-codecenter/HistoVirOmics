"""Scan every sample's stored five-class labels at the exact |r|=0.1 boundary.

The writer's `abs(corr) > 0.1` on a float32 corr behaves differently under
NumPy 1 (float32 promoted to float64 -> exact 0.1 is non-Null) and NumPy 2
(weak promotion -> exact 0.1 is Null).  This scan documents which convention
each stored sample follows.
"""
import os, sys, json
import numpy as np
import zarr
from multiprocessing import Pool

ROOT = '/path/to/histoviriomics/slices'
OUT = '/path/to/histoviriomics/analysis/R1.3_sensitivity/k_sweep/results/boundary_convention.csv'


def scan(s):
    sd = os.path.join(ROOT, s)
    cz = os.path.join(sd, 'geneXprotein', 'gene_protein_correlations.zarr')
    zg = zarr.open_group(cz, mode='r')
    X = np.asarray(zg['X'][:], dtype=np.float32)
    names = np.asarray(zg['var/_index'][:], dtype=object)
    thr = np.float32(0.1)
    rec = dict(sample=s, n_spots=int(X.shape[0]), n_pairs=int(X.shape[1]),
               n_at_boundary=0, n_boundary_nonnull=0, n_other_cells=0)
    # validity from zero columns
    for j in range(X.shape[1]):
        col = X[:, j]
        b = np.where((col == thr) | (col == -thr))[0]
        if len(b) == 0:
            continue
        obsname = str(names[j]).replace('*', '_star_')
        try:
            labels = np.asarray(zg['obs/' + obsname][:], dtype=object)
        except Exception:
            rec['missing_obs'] = obsname
            continue
        nonnull = int((labels[b] != 'Null correlation').sum())
        rec['n_at_boundary'] += int(len(b))
        rec['n_boundary_nonnull'] += nonnull
    rec['frac_boundary_nonnull'] = (rec['n_boundary_nonnull'] / rec['n_at_boundary']
                                    if rec['n_at_boundary'] else np.nan)
    return rec


if __name__ == '__main__':
    samples = sorted(os.listdir(ROOT))
    with Pool(16) as p:
        rows = p.map(scan, samples, chunksize=8)
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    tot = df.n_at_boundary.sum()
    non = df.n_boundary_nonnull.sum()
    print('samples', len(df), 'boundary cells', tot, 'non-null', non, f'({non/tot:.3f})')
    print('samples all-nonnull:', int((df.frac_boundary_nonnull == 1).sum()))
    print('samples all-null:', int((df.frac_boundary_nonnull == 0).sum()))
    print('mixed samples:', int(((df.frac_boundary_nonnull > 0) & (df.frac_boundary_nonnull < 1)).sum()))
    print('no boundary cells:', int((df.n_at_boundary == 0).sum()))
    print(df.frac_boundary_nonnull.describe())
