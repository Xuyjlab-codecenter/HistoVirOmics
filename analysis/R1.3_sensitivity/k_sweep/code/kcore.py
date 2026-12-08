"""Vectorised local-Spearman / five-class pipeline, replicating
/path/to/data/chenzhe/gene_protein.py lines 94-147 (KDTree k incl. self,
local Spearman, five-class labels at |r|>0.1, central vs neighbourhood median).
"""
import os
import numpy as np
import pandas as pd
import zarr
from scipy.spatial import KDTree
from scipy.stats import rankdata

CLASS_POS = 'Positive correlation'
CLASS_OTHER = 'Negative correlation (other)'
CLASS_NULL = 'Null correlation'
CLASS_MRNA_P_PROT_M = 'mRNA+ protein-'
CLASS_MRNA_M_PROT_P = 'mRNA- protein+'
CLASSES = np.array([CLASS_POS, CLASS_OTHER, CLASS_NULL,
                    CLASS_MRNA_P_PROT_M, CLASS_MRNA_M_PROT_P])
# integer codes
C_POS, C_OTHER, C_NULL, C_MP, C_PM = 0, 1, 2, 3, 4
CLASS_SHORT = {
    C_POS: 'positive',
    C_OTHER: 'negative_other',
    C_NULL: 'null',
    C_MP: 'mrna_pos_prot_neg',
    C_PM: 'mrna_neg_prot_pos',
}

R_THRESHOLD = 0.1
KS = [5, 9, 15, 25]
REF_K = 9


def clean_protein(name):
    name = str(name).strip().replace('/', '_').replace(' ', '_')
    return name


def _to_object(arr):
    return np.asarray(arr, dtype=object)


def read_pairs(corr_zarr):
    """53 'Protein*Gene' pair names from var/_index."""
    zg = zarr.open_group(corr_zarr, mode='r')
    names = _to_object(zg['var/_index'][:])
    pairs = []
    for nm in names:
        p, g = str(nm).split('*', 1)
        pairs.append((p, g))
    return pairs


def _read_gene_matrix(gene_zarr, genes):
    """Read only requested gene columns from the anndata zarr.

    Returns (obs_names, var_names, matrix[n_obs, n_requested], found_mask).
    Uses direct zarr orthogonal selection for dense X; falls back to anndata.
    """
    zg = zarr.open_group(gene_zarr, mode='r')
    obs_names = _to_object(zg['obs/_index'][:])
    var_names = _to_object(zg['var/_index'][:])

    # first occurrence position per gene
    pos = {}
    for i, g in enumerate(var_names):
        g = str(g)
        if g not in pos:
            pos[g] = i
    gene_pos = np.array([pos.get(g, -1) for g in genes], dtype=np.int64)
    found = gene_pos >= 0

    node = zg['X']
    if hasattr(node, 'shape'):
        take = gene_pos[found]
        sub = np.asarray(node.oindex[:, take])
        mat = np.full((len(obs_names), len(genes)), np.nan, dtype=np.float64)
        mat[:, found] = sub.astype(np.float64, copy=False)
    else:  # pragma: no cover - fallback for sparse/encoded X
        import anndata as ad
        a = ad.read_zarr(gene_zarr)
        mat = np.full((a.n_obs, len(genes)), np.nan, dtype=np.float64)
        ok = [g in a.var_names for g in genes]
        if any(ok):
            idx = [list(a.var_names).index(g) for g in genes if g in a.var_names]
            X = a.X.toarray() if hasattr(a.X, 'toarray') else np.asarray(a.X)
            mat[:, np.array(ok)] = X[:, idx]
    return obs_names, var_names, mat, found


def load_sample(sample_dir, pairs):
    """Load and align one sample exactly like the writer.

    Returns dict with:
      spots (object array, common order = protein-index order),
      spatial (n,2) float64, G (n,n_genes) float64, P (n,n_prot) float64,
      gene_idx, prot_idx (indices into G/P per pair), pair_valid (bool),
      gene_found (per pair), prot_found (per pair), meta
    """
    gene_zarr = os.path.join(sample_dir, 'gene_daixiepathway', 'output_adata.zarr')
    protein_csv = os.path.join(sample_dir, 'MIF', 'MIF_expression_dynamic_radius.csv')

    df_prot_raw = pd.read_csv(protein_csv, index_col=0).T
    df_prot_raw.columns = [clean_protein(c) for c in df_prot_raw.columns]

    genes = [g for _, g in pairs]
    proteins = [p for p, _ in pairs]
    ugenes = list(dict.fromkeys(genes))
    uprots = list(dict.fromkeys(proteins))

    obs_names, var_names, Gobs, gene_found_vec = _read_gene_matrix(gene_zarr, ugenes)
    gene_found = dict(zip(ugenes, gene_found_vec))

    # gene row lookup (first occurrence)
    obs_pos = {}
    for i, s in enumerate(obs_names):
        s = str(s)
        if s not in obs_pos:
            obs_pos[s] = i

    # common spots: protein index order, same as df_protein_raw.index.intersection(df_gene.index)
    prot_index = pd.Index([str(s) for s in df_prot_raw.index])
    gene_index = pd.Index([str(s) for s in obs_names])
    common = prot_index.intersection(gene_index)  # preserves protein order
    row_idx = np.array([obs_pos[str(s)] for s in common], dtype=np.int64)

    G = Gobs[row_idx, :]  # (n, n_ugenes)

    # protein submatrix in common order, only needed proteins
    dfp = df_prot_raw.loc[common, :]
    P = np.empty((len(common), len(uprots)), dtype=np.float64)
    prot_found = {}
    for j, p in enumerate(uprots):
        if p in dfp.columns:
            col = dfp[p]
            if isinstance(col, pd.DataFrame):
                col = col.iloc[:, 0]
            P[:, j] = pd.to_numeric(col, errors='coerce').to_numpy(dtype=np.float64)
            prot_found[p] = True
        else:
            P[:, j] = np.nan
            prot_found[p] = False

    # spatial: read and reindex to common order
    zg = zarr.open_group(gene_zarr, mode='r')
    spatial_all = np.asarray(zg['obsm/spatial'][:], dtype=np.float64)
    spatial = spatial_all[row_idx]

    ug_pos = {g: i for i, g in enumerate(ugenes)}
    up_pos = {p: i for i, p in enumerate(uprots)}
    gene_idx = np.array([ug_pos[g] for g in genes], dtype=np.int64)
    prot_idx = np.array([up_pos[p] for p in proteins], dtype=np.int64)
    pair_valid = np.array([gene_found[g] and prot_found[p] for p, g in pairs], dtype=bool)

    return dict(spots=np.asarray(common, dtype=object), spatial=spatial,
                G=G, P=P, gene_idx=gene_idx, prot_idx=prot_idx,
                pair_valid=pair_valid, gene_found=gene_found,
                prot_found=prot_found, n_common=len(common),
                n_gene_obs=len(obs_names), n_prot_spots=len(df_prot_raw))


def _rank_all(M, idx):
    """Gather neighbour values and average-rank along neighbour axis, feature
    by feature (memory-friendly for large samples).

    M: (n, m); idx: (n, k). Returns ranks (n, m, k) float32 (rank values are
    multiples of 0.5 and exactly representable), medians (n, m) float64,
    and all-finite window mask (n, m) bool.
    """
    n, m = M.shape
    k = idx.shape[1]
    R = np.empty((n, m, k), dtype=np.float32)
    med = np.empty((n, m), dtype=np.float64)
    finite = np.empty((n, m), dtype=bool)
    for j in range(m):
        nb = M[:, j][idx]                     # (n, k)
        finite[:, j] = np.isfinite(nb).all(axis=1)
        med[:, j] = np.median(nb, axis=1)
        R[:, j, :] = rankdata(nb, axis=1, method='average')
    return R, med, finite


def compute_for_k(sample, k, tree=None):
    """Compute local r (n, n_pairs) and five-class codes (n, n_pairs)."""
    G, P = sample['G'], sample['P']
    spatial = sample['spatial']
    gene_idx, prot_idx = sample['gene_idx'], sample['prot_idx']
    valid = sample['pair_valid']
    n = G.shape[0]
    npairs = len(gene_idx)

    if tree is None:
        tree = KDTree(spatial)
    kk = min(k, n)
    idx = tree.query(spatial, k=kk)[1]
    if idx.ndim == 1:
        idx = idx[:, None]

    Rg, medG, finG = _rank_all(G, idx)   # (n, ng, kk)
    Rp, medP, finP = _rank_all(P, idx)   # (n, np, kk)

    r = np.zeros((n, npairs), dtype=np.float64)
    cls = np.full((n, npairs), C_NULL, dtype=np.int8)
    for j in range(npairs):
        if not valid[j]:
            continue
        gi, pi = gene_idx[j], prot_idx[j]
        win_ok = finG[:, gi] & finP[:, pi]
        rx = Rg[:, gi, :].astype(np.float64)
        ry = Rp[:, pi, :].astype(np.float64)
        rx -= rx.mean(axis=1, keepdims=True)
        ry -= ry.mean(axis=1, keepdims=True)
        num = (rx * ry).sum(axis=1)
        den = np.sqrt((rx * rx).sum(axis=1) * (ry * ry).sum(axis=1))
        rr = np.zeros(n, dtype=np.float64)
        nz = (den > 0) & win_ok
        rr[nz] = num[nz] / den[nz]
        r[:, j] = rr

        # The writer stores corr_matrix as float32 and classifies from that
        # array.  It ran under NumPy 1.x, where a float32 scalar compared to
        # the Python float 0.1 is promoted to float64; NumPy 2 uses weak
        # promotion and would turn exact r=0.1 cells into ties.  Cast
        # explicitly to reproduce the writer's strict > / < semantics.
        rr32_64 = rr.astype(np.float32).astype(np.float64)
        gc = G[:, gi]
        pc = P[:, pi]
        gm = medG[:, gi]
        pm = medP[:, pi]
        pos = (rr32_64 > R_THRESHOLD) & win_ok
        neg = (rr32_64 < -R_THRESHOLD) & win_ok
        c1 = neg & (gc > gm) & (pc < pm)
        c2 = neg & (gc < gm) & (pc > pm)
        cj = np.full(n, C_NULL, dtype=np.int8)
        cj[pos] = C_POS
        cj[c1] = C_MP
        cj[c2] = C_PM
        cj[neg & ~c1 & ~c2] = C_OTHER
        cls[:, j] = cj

    return r, cls


def majority_class(cls):
    """Replicate writer's row-wise `value_counts().idxmax()`.

    Ties are broken by first occurrence of the class within the row (pandas
    value_counts ordering for equal counts), matching the reference run.
    """
    n, m = cls.shape
    counts = np.zeros((n, 5), dtype=np.int16)
    first = np.full((n, 5), m, dtype=np.int16)
    for c in range(5):
        mask = cls == c
        counts[:, c] = mask.sum(axis=1)
        has = mask.any(axis=1)
        first[has, c] = mask[has].argmax(axis=1)
    best = counts.max(axis=1, keepdims=True)
    is_best = counts == best
    first_masked = np.where(is_best, first, m)
    return first_masked.argmin(axis=1).astype(np.int8)


def _pearson(a, b):
    """Fast Pearson r without BLAS (small-operation friendly)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    if not np.isfinite(den) or den <= 0:
        return np.nan
    return float((a * b).sum() / den)


def _pearson_cols(A, B):
    """Column-wise Pearson r for (n, m) arrays."""
    A = np.asarray(A, dtype=np.float64) - np.asarray(A, dtype=np.float64).mean(axis=0, keepdims=True)
    B = np.asarray(B, dtype=np.float64) - np.asarray(B, dtype=np.float64).mean(axis=0, keepdims=True)
    num = (A * B).sum(axis=0)
    den = np.sqrt((A * A).sum(axis=0) * (B * B).sum(axis=0))
    out = np.full(A.shape[1], np.nan)
    ok = np.isfinite(den) & (den > 0)
    out[ok] = num[ok] / den[ok]
    return out


def metrics_vs_ref(r, cls, maj, r_ref, cls_ref, maj_ref, valid):
    """Per-sample metrics of a k-run vs the k=9 reference."""
    v = valid
    out = {}
    idx = np.where(v)[0]
    if len(idx):
        A, B = r[:, idx], r_ref[:, idx]
        pear = _pearson_cols(A, B)
        Ar = rankdata(A, axis=0, method='average')
        Br = rankdata(B, axis=0, method='average')
        spear = _pearson_cols(Ar, Br)
    else:
        pear = spear = np.array([])
    out['pair_pearson_median'] = float(np.nanmedian(pear)) if len(pear) else np.nan
    out['pair_pearson_mean'] = float(np.nanmean(pear)) if len(pear) else np.nan
    out['pair_pearson_q25'] = float(np.nanpercentile(pear, 25)) if len(pear) else np.nan
    out['pair_pearson_q75'] = float(np.nanpercentile(pear, 75)) if len(pear) else np.nan
    out['pair_pearson_min'] = float(np.nanmin(pear)) if len(pear) else np.nan
    out['pair_spearman_median'] = float(np.nanmedian(spear)) if len(spear) else np.nan
    out['n_pairs_corr'] = int(np.isfinite(pear).sum())
    out['label_agreement'] = float((cls[:, v] == cls_ref[:, v]).mean()) if v.any() else np.nan
    # Sensitivity: exact |r|=0.1 cells are a discrete small-k artifact and the
    # stored corpus is mixed at this boundary (see results/boundary_convention.csv).
    b = (np.abs(r.astype(np.float32)) == np.float32(R_THRESHOLD)) | \
        (np.abs(r_ref.astype(np.float32)) == np.float32(R_THRESHOLD))
    bv = b[:, v]
    out['frac_cells_at_boundary'] = float(bv.mean()) if v.any() else np.nan
    out['label_agreement_excl_boundary'] = (
        float((cls[:, v] == cls_ref[:, v])[~bv].mean()) if v.any() and (~bv).any() else np.nan)
    out['majority_agreement'] = float((maj == maj_ref).mean())
    for c, name in CLASS_SHORT.items():
        out['frac_' + name] = float((cls[:, v] == c).mean()) if v.any() else np.nan
        out['majfrac_' + name] = float((maj == c).mean())
    out['mean_r'] = float(r[:, v].mean()) if v.any() else np.nan
    out['mean_abs_r'] = float(np.abs(r[:, v]).mean()) if v.any() else np.nan
    # 5x5 transition counts k=9 class -> k class (and majority class)
    if v.any():
        tr = np.bincount((cls_ref[:, v].astype(np.int64) * 5 + cls[:, v].astype(np.int64)).ravel(),
                         minlength=25)
        mt = np.bincount(maj_ref.astype(np.int64) * 5 + maj.astype(np.int64), minlength=25)
    else:
        tr = np.zeros(25, dtype=np.int64)
        mt = np.zeros(25, dtype=np.int64)
    for a in range(5):
        for b in range(5):
            out[f'trans_{CLASS_SHORT[a]}_to_{CLASS_SHORT[b]}'] = int(tr[a * 5 + b])
            out[f'majtrans_{CLASS_SHORT[a]}_to_{CLASS_SHORT[b]}'] = int(mt[a * 5 + b])
    return out


def process_sample(sample_dir, ks=KS, ref_k=REF_K, compute_downstream=False):
    """Full k-sweep for one sample. Returns (per_sample_rows, per_pair_rows, extras)."""
    import time
    t0 = time.time()
    pairs = read_pairs(os.path.join(sample_dir, 'geneXprotein', 'gene_protein_correlations.zarr'))
    sample = load_sample(sample_dir, pairs)
    tree = KDTree(sample['spatial'])
    n = sample['G'].shape[0]
    valid = sample['pair_valid']
    pair_names = [f'{p}*{g}' for p, g in pairs]

    r_ref = cls_ref = maj_ref = None
    rows, prow = [], []
    store = {}
    t_load = time.time() - t0
    n_nonfinite_gene = int((~np.isfinite(sample['G'])).sum())
    n_nonfinite_prot = int((~np.isfinite(sample['P'])).sum())
    for k in ks:
        t1 = time.time()
        r, cls = compute_for_k(sample, k, tree=tree)
        maj = majority_class(cls)
        dt = time.time() - t1
        store[k] = (r, cls, maj, dt)
        if k == ref_k:
            r_ref, cls_ref, maj_ref = r, cls, maj
    if r_ref is None:
        r, cls = compute_for_k(sample, ref_k, tree=tree)
        maj = majority_class(cls)
        r_ref, cls_ref, maj_ref = r, cls, maj
        store[ref_k] = (r, cls, maj, np.nan)

    vidx = np.where(valid)[0]
    for k in ks:
        r, cls, maj, dt = store[k]
        m = metrics_vs_ref(r, cls, maj, r_ref, cls_ref, maj_ref, valid)
        rows.append(dict(sample=os.path.basename(sample_dir.rstrip('/')), k=k,
                         n_spots=n, n_gene_obs=sample['n_gene_obs'],
                         n_prot_spots=sample['n_prot_spots'],
                         n_pairs_total=len(pairs), n_pairs_valid=int(valid.sum()),
                         n_pairs_missing=int((~valid).sum()),
                         missing_pairs=';'.join(pair_names[j] for j in np.where(~valid)[0]),
                         n_nonfinite_gene_cells=n_nonfinite_gene,
                         n_nonfinite_protein_cells=n_nonfinite_prot,
                         runtime_s=dt, load_s=t_load, **m))

        # per-pair metrics, vectorised across pairs
        if k != ref_k and len(vidx):
            A, B = r[:, vidx], r_ref[:, vidx]
            pear = _pearson_cols(A, B)
            spear = _pearson_cols(rankdata(A, axis=0, method='average'),
                                  rankdata(B, axis=0, method='average'))
        else:
            pear = np.ones(len(vidx))
            spear = np.ones(len(vidx))
        lab_agr = (cls == cls_ref).mean(axis=0)
        b = (np.abs(r.astype(np.float32)) == np.float32(R_THRESHOLD)) | \
            (np.abs(r_ref.astype(np.float32)) == np.float32(R_THRESHOLD))
        agree = cls == cls_ref
        with np.errstate(invalid='ignore', divide='ignore'):
            lab_agr_excl = np.where((~b).sum(axis=0) > 0,
                                    (agree & ~b).sum(axis=0) / np.maximum((~b).sum(axis=0), 1),
                                    np.nan)
        frac = {c: (cls == c).mean(axis=0) for c in CLASS_SHORT}
        reffrac = {c: (cls_ref == c).mean(axis=0) for c in CLASS_SHORT}
        pmap = {j: (pear[i], spear[i]) for i, j in enumerate(vidx)}
        for j, pn in enumerate(pair_names):
            entry = dict(sample=os.path.basename(sample_dir.rstrip('/')), k=k, pair=pn,
                         valid=bool(valid[j]),
                         mean_r=float(r[:, j].mean()),
                         mean_abs_r=float(np.abs(r[:, j]).mean()),
                         label_agreement=float(lab_agr[j]),
                         label_agreement_excl_boundary=float(lab_agr_excl[j]))
            if valid[j] and k != ref_k:
                entry['pearson_r_vs_ref'] = float(pmap[j][0])
                entry['spearman_r_vs_ref'] = float(pmap[j][1])
            elif k == ref_k and valid[j]:
                entry['pearson_r_vs_ref'] = 1.0
                entry['spearman_r_vs_ref'] = 1.0
            else:
                entry['pearson_r_vs_ref'] = np.nan
                entry['spearman_r_vs_ref'] = np.nan
            for c, name in CLASS_SHORT.items():
                entry['frac_' + name] = float(frac[c][j])
                entry['reffrac_' + name] = float(reffrac[c][j])
            prow.append(entry)

    total_s = time.time() - t0
    # Corpus-wide fidelity check: our k=9 float32 r maps vs stored X.
    try:
        zc = zarr.open_group(os.path.join(sample_dir, 'geneXprotein',
                                          'gene_protein_correlations.zarr'), mode='r')
        Xs = np.asarray(zc['X'][:], dtype=np.float32)
        k9_diff = float(np.max(np.abs(r_ref.astype(np.float32) - Xs))) \
            if Xs.shape == r_ref.shape else np.nan
    except Exception:
        k9_diff = np.nan
    for row in rows:
        row['total_s'] = total_s
        row['k9_max_abs_diff_vs_stored_X'] = k9_diff

    extras = {}
    if compute_downstream:
        extras['r_maps'] = {k: store[k][0].astype(np.float32) for k in ks}
        extras['cls'] = {k: store[k][1] for k in ks}
        extras['maj'] = {k: store[k][2] for k in ks}
        extras['pair_names'] = pair_names
        extras['valid'] = valid
    return rows, prow, extras
