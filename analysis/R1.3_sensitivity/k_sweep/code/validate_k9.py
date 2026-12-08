"""Validate vectorised k=9 output against the existing writer output on 3 samples."""
import os, sys, time
import numpy as np
import pandas as pd
import anndata as ad
from scipy.stats import spearmanr
from scipy.spatial import KDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kcore


def validate_sample(sample, sample_dir):
    c = ad.read_zarr(os.path.join(sample_dir, 'geneXprotein', 'gene_protein_correlations.zarr'))
    pairs = kcore.read_pairs(os.path.join(sample_dir, 'geneXprotein', 'gene_protein_correlations.zarr'))
    row, prow, ex = kcore.process_sample(sample_dir, ks=[9], compute_downstream=True)
    r = ex['r_maps'][9].astype(np.float64)
    cls = ex['cls'][9]
    maj = ex['maj'][9]
    ref = np.asarray(c.X, dtype=np.float64)
    valid = ex['valid']
    pair_names = ex['pair_names']

    # ----- r maps vs stored float32 X -----
    diff = np.abs(r - ref)
    stats = dict(sample=sample, n=c.n_obs,
                 max_abs_diff_X=float(diff.max()),
                 mean_abs_diff_X=float(diff.mean()),
                 max_abs_diff_valid=float(diff[:, valid].max()),
                 missing_cols=';'.join(p for p, v in zip(pair_names, valid) if not v),
                 missing_col_all_zero=bool(np.all(ref[:, ~valid] == 0)) if (~valid).any() else None)
    # per-pair max diff
    stats['worst_pair'] = pair_names[int(np.argmax(diff.max(axis=0)))]
    stats['worst_pair_maxdiff'] = float(diff.max(axis=0).max())

    # ----- direct float64 spearmanr spot-check -----
    s = kcore.load_sample(sample_dir, pairs)
    tree = KDTree(s['spatial'])
    idx = tree.query(s['spatial'], k=9)[1]
    rng = np.random.default_rng(0)
    n = s['G'].shape[0]
    vj = np.where(valid)[0]
    max_d_ref = 0.0
    n_checked = 0
    for _ in range(150):
        i = int(rng.integers(n))
        j = int(rng.choice(vj))
        gi, pi = s['gene_idx'][j], s['prot_idx'][j]
        gv = s['G'][idx[i], gi]
        pv = s['P'][idx[i], pi]
        rr, _ = spearmanr(gv, pv)
        if not np.isfinite(rr):
            rr = 0.0
        max_d_ref = max(max_d_ref, abs(rr - r[i, j]))
        n_checked += 1
    stats['max_abs_diff_vs_scipy_float64'] = float(max_d_ref)
    stats['spot_checks'] = n_checked

    # ----- class labels vs stored obs -----
    mism = 0
    total = 0
    bad_cols = []
    for j, pn in enumerate(pair_names):
        col = pn.replace('*', '_star_')
        stored = np.asarray(c.obs[col].astype(str))
        ours = kcore.CLASSES[cls[:, j]]
        mm = int((stored != ours).sum())
        mism += mm
        total += len(stored)
        if mm:
            bad_cols.append((pn, mm))
    stats['class_cell_mismatch'] = mism
    stats['class_cell_total'] = total
    stats['class_bad_cols'] = str(bad_cols[:5])

    # ----- majority vs stored -----
    stored_maj = np.asarray(c.obs['majority_class'].astype(str))
    ours_maj = kcore.CLASSES[maj]
    stats['majority_mismatch'] = int((stored_maj != ours_maj).sum())

    # pandas reference majority from stored class columns
    cols = [pn.replace('*', '_star_') for pn in pair_names]
    dfc = c.obs[cols].astype(str)
    def mv(row):
        vc = row.value_counts()
        return vc.idxmax() if not vc.empty else 'Null correlation'
    pd_maj = dfc.apply(mv, axis=1).to_numpy()
    stats['pandas_vs_stored_majority_mismatch'] = int((pd_maj != stored_maj).sum())
    stats['ours_vs_pandas_majority_mismatch'] = int((ours_maj != pd_maj).sum())
    return stats, row[0]


if __name__ == '__main__':
    inv = pd.read_csv('/tmp/sample_inventory.csv')
    picks = []
    # first sample (941 spots) + median-size + a large one (closest to 10k)
    picks.append('00408140-d006-4cfa-be92-c8475edb5bde')
    for target in [1548, 10000]:
        cand = inv.assign(d=(inv.n_spots_gene - target).abs()).sort_values('d').iloc[0]
        picks.append(cand['sample'])
    picks = list(dict.fromkeys(picks))
    print('validating on:', picks)
    allstats = []
    for s in picks:
        t0 = time.time()
        st, row = validate_sample(s, os.path.join('/path/to/histoviriomics/slices', s))
        st['seconds'] = time.time() - t0
        allstats.append(st)
        print(st)
    pd.DataFrame(allstats).to_csv('/path/to/histoviriomics/analysis/R1.3_sensitivity/k_sweep/results/validation_k9.csv', index=False)
    print('saved validation_k9.csv')
