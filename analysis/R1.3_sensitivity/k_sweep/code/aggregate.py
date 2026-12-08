"""Aggregate per-sample / per-pair k-sweep outputs into summary tables."""
import os, glob, json
import numpy as np
import pandas as pd

BASE = '/path/to/histoviriomics/analysis/R1.3_sensitivity/k_sweep'
RES = os.path.join(BASE, 'results')
PSDIR = os.path.join(RES, 'per_sample')
PPDIR = os.path.join(RES, 'per_pair')
KS = [5, 9, 15, 25]
REF_K = 9

METRICS = ['pair_pearson_median', 'pair_pearson_mean', 'pair_pearson_q25',
           'pair_pearson_q75', 'pair_pearson_min', 'pair_spearman_median',
           'label_agreement', 'label_agreement_excl_boundary', 'frac_cells_at_boundary',
           'majority_agreement', 'mean_r', 'mean_abs_r',
           'frac_positive', 'frac_negative_other', 'frac_null',
           'frac_mrna_pos_prot_neg', 'frac_mrna_neg_prot_pos',
           'majfrac_positive', 'majfrac_negative_other', 'majfrac_null',
           'majfrac_mrna_pos_prot_neg', 'majfrac_mrna_neg_prot_pos']


def q25(x):
    x = pd.to_numeric(x, errors='coerce').dropna()
    return float(np.percentile(x, 25)) if len(x) else np.nan


def q75(x):
    x = pd.to_numeric(x, errors='coerce').dropna()
    return float(np.percentile(x, 75)) if len(x) else np.nan


def main():
    # ---------------- per-sample ----------------
    files = sorted(glob.glob(os.path.join(PSDIR, '*.csv')))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    # annotate the boundary/label-convention cohort (see scan_boundary.py)
    bpath = os.path.join(RES, 'boundary_convention.csv')
    if os.path.exists(bpath):
        b = pd.read_csv(bpath)[['sample', 'n_at_boundary', 'n_boundary_nonnull',
                                'frac_boundary_nonnull']]
        df = df.merge(b, on='sample', how='left')
        df['cohort'] = np.where(df['frac_boundary_nonnull'] == 0, 'named_numpy2',
                                np.where(df['frac_boundary_nonnull'] == 1,
                                         'uuid_numpy1', 'other'))
    df.to_csv(os.path.join(RES, 'per_sample_metrics.csv'), index=False)

    counts = df.groupby('sample')['k'].nunique()
    complete = counts[counts == len(KS)].index
    dfc = df[df['sample'].isin(complete)].copy()

    # ---------------- coverage ----------------
    run_files = sorted(glob.glob(os.path.join(RES, 'run_results_*.csv')))
    runtime_wall = np.nan
    if run_files:
        rr = pd.concat([pd.read_csv(f) for f in run_files], ignore_index=True)
        rr = rr.drop_duplicates('sample', keep='last')
    else:
        rr = pd.DataFrame()
    per_sample_total = df.groupby('sample')['total_s'].first()
    cov = dict(
        n_samples_with_output=int(counts.shape[0]),
        n_samples_completed=int(len(complete)),
        n_samples_incomplete=int((counts != len(KS)).sum()),
        n_samples_error=int((rr['status'] == 'error').sum()) if len(rr) else np.nan,
        n_spots_total=int(dfc.groupby('sample')['n_spots'].first().sum()),
        n_pairs_total=53,
        n_pairs_valid_per_sample=int(dfc['n_pairs_valid'].iloc[0]) if len(dfc) else np.nan,
        missing_pair='PanCK*KRT19 (KRT19 absent from all gene panels)',
        total_compute_seconds=float(per_sample_total.sum()),
        median_sample_seconds=float(per_sample_total.median()),
        mean_sample_seconds=float(per_sample_total.mean()),
        max_sample_seconds=float(per_sample_total.max()),
        k_list=','.join(map(str, KS)),
        reference_k=REF_K,
    )
    # latest completed run wall-clock
    mfs = sorted(glob.glob(os.path.join(BASE, 'logs', 'manifest_*.json')))
    for mf in reversed(mfs):
        with open(mf) as f:
            man = json.load(f)
        if 'wall_seconds' in man:
            cov['latest_run_id'] = man['run_id']
            cov['latest_run_wall_seconds'] = man['wall_seconds']
            cov['latest_run_workers'] = man['workers']
            break
    pd.DataFrame([cov]).to_csv(os.path.join(RES, 'coverage_summary.csv'), index=False)
    print(json.dumps(cov, indent=2))

    # ---------------- by k ----------------
    rows = []
    for k, g in dfc.groupby('k'):
        rec = dict(k=int(k), n_samples=int(g['sample'].nunique()),
                   n_spots=int(g['n_spots'].sum()))
        for m in METRICS:
            if m not in g:
                continue
            rec[m + '_mean'] = float(g[m].mean())
            rec[m + '_median'] = float(g[m].median())
            rec[m + '_sd'] = float(g[m].std())
            rec[m + '_q25'] = q25(g[m])
            rec[m + '_q75'] = q75(g[m])
        for thr in (0.9, 0.8, 0.7):
            rec[f'frac_samples_pairpearson_ge_{int(thr*100)}'] = float(
                (g['pair_pearson_median'] >= thr).mean())
            rec[f'frac_samples_labelagreement_ge_{int(thr*100)}'] = float(
                (g['label_agreement'] >= thr).mean())
        rec['frac_samples_majority_ge_80'] = float((g['majority_agreement'] >= 0.8).mean())
        rec['frac_samples_majority_ge_90'] = float((g['majority_agreement'] >= 0.9).mean())
        rows.append(rec)
    byk = pd.DataFrame(rows).sort_values('k')
    byk.to_csv(os.path.join(RES, 'aggregate_by_k.csv'), index=False)
    print(byk[['k', 'pair_pearson_median_median', 'pair_spearman_median_median',
               'label_agreement_median', 'majority_agreement_median']].to_string(index=False))

    # ---------------- by cohort (label-convention batch) ----------------
    if 'cohort' in dfc:
        rows = []
        for (cohort, k), g in dfc.groupby(['cohort', 'k']):
            rec = dict(cohort=cohort, k=int(k), n_samples=int(g['sample'].nunique()),
                       n_spots=int(g['n_spots'].sum()))
            for m in ['pair_pearson_median', 'pair_spearman_median', 'label_agreement',
                      'label_agreement_excl_boundary', 'majority_agreement',
                      'mean_r', 'mean_abs_r']:
                rec[m + '_median'] = float(g[m].median())
                rec[m + '_q25'] = q25(g[m])
                rec[m + '_q75'] = q75(g[m])
            rows.append(rec)
        pd.DataFrame(rows).sort_values(['cohort', 'k']).to_csv(
            os.path.join(RES, 'aggregate_by_cohort.csv'), index=False)

    # ---------------- by size bin ----------------
    bins = [0, 500, 1000, 2000, 5000, 10000, np.inf]
    labels = ['<500', '500-1k', '1k-2k', '2k-5k', '5k-10k', '>=10k']
    dfc['size_bin'] = pd.cut(dfc['n_spots'], bins=bins, labels=labels, right=False)
    rows = []
    for (sb, k), g in dfc.groupby(['size_bin', 'k'], observed=True):
        rec = dict(size_bin=str(sb), k=int(k), n_samples=int(g['sample'].nunique()),
                   n_spots=int(g['n_spots'].sum()))
        for m in ['pair_pearson_median', 'pair_spearman_median',
                  'label_agreement', 'majority_agreement', 'mean_r', 'mean_abs_r',
                  'frac_positive', 'frac_negative_other', 'frac_null']:
            rec[m + '_median'] = float(g[m].median())
            rec[m + '_q25'] = q25(g[m])
            rec[m + '_q75'] = q75(g[m])
        rows.append(rec)
    bysb = pd.DataFrame(rows).sort_values(['size_bin', 'k'])
    bysb.to_csv(os.path.join(RES, 'aggregate_by_size_bin.csv'), index=False)

    # ---------------- per pair ----------------
    pfiles = sorted(glob.glob(os.path.join(PPDIR, '*.csv')))
    dp = pd.concat([pd.read_csv(f) for f in pfiles], ignore_index=True)
    dp.to_csv(os.path.join(RES, 'per_pair_metrics.csv'), index=False)
    dpc = dp[dp['sample'].isin(complete)]
    rows = []
    for (pair, k), g in dpc.groupby(['pair', 'k']):
        gv = g[g['valid']]
        rec = dict(pair=pair, k=int(k), n_samples=int(len(g)),
                   n_valid=int(g['valid'].sum()),
                   valid_all=bool(g['valid'].all()))
        rec['pearson_vs_ref_median'] = float(gv['pearson_r_vs_ref'].median()) if len(gv) else np.nan
        rec['pearson_vs_ref_mean'] = float(gv['pearson_r_vs_ref'].mean()) if len(gv) else np.nan
        rec['pearson_vs_ref_q25'] = q25(gv['pearson_r_vs_ref']) if len(gv) else np.nan
        rec['pearson_vs_ref_q75'] = q75(gv['pearson_r_vs_ref']) if len(gv) else np.nan
        rec['spearman_vs_ref_median'] = float(gv['spearman_r_vs_ref'].median()) if len(gv) else np.nan
        rec['label_agreement_median'] = float(gv['label_agreement'].median()) if len(gv) else np.nan
        rec['mean_r_median'] = float(gv['mean_r'].median()) if len(gv) else np.nan
        rec['mean_abs_r_median'] = float(gv['mean_abs_r'].median()) if len(gv) else np.nan
        for name in ['positive', 'negative_other', 'null',
                     'mrna_pos_prot_neg', 'mrna_neg_prot_pos']:
            rec['frac_' + name + '_median'] = float(gv['frac_' + name].median()) if len(gv) else np.nan
        rows.append(rec)
    bypair = pd.DataFrame(rows).sort_values(['pair', 'k'])
    bypair.to_csv(os.path.join(RES, 'aggregate_by_pair.csv'), index=False)

    # ---------------- transition matrices (k=9 class -> k class) ----------------
    import re
    for prefix, fname in [('trans_', 'transition_matrix_by_k.csv'),
                          ('majtrans_', 'majority_transition_by_k.csv')]:
        cols = [c for c in dfc.columns if c.startswith(prefix)]
        if not cols:
            print(f'no {prefix}* columns found; skipping {fname}')
            continue
        recs = []
        for k, g in dfc.groupby('k'):
            sums = g[cols].sum()
            for c in cols:
                mt = re.match(r'^' + prefix + r'(.+)_to_(.+)$', c)
                if not mt:
                    continue
                fc = 'null_correlation' if mt.group(1) == 'null' else mt.group(1)
                tc = 'null_correlation' if mt.group(2) == 'null' else mt.group(2)
                recs.append(dict(k=int(k), from_class=fc, to_class=tc,
                                 count=int(sums[c])))
        tr = pd.DataFrame(recs)
        tr['prob'] = tr['count'] / tr.groupby(['k', 'from_class'])['count'].transform('sum')
        tr.to_csv(os.path.join(RES, fname), index=False)

    # ---------------- thresholds table (compact, for report) ----------------
    keep = ['k', 'n_samples', 'pair_pearson_median_median', 'pair_pearson_median_q25',
            'pair_pearson_median_q75', 'pair_spearman_median_median',
            'label_agreement_median', 'label_agreement_q25', 'label_agreement_q75',
            'majority_agreement_median', 'majority_agreement_q25', 'majority_agreement_q75',
            'frac_samples_pairpearson_ge_90', 'frac_samples_pairpearson_ge_80',
            'frac_samples_labelagreement_ge_90', 'frac_samples_labelagreement_ge_80',
            'frac_samples_majority_ge_90', 'frac_samples_majority_ge_80']
    byk[keep].to_csv(os.path.join(RES, 'aggregate_key_table.csv'), index=False)
    print('\nwrote aggregate tables')


if __name__ == '__main__':
    main()
