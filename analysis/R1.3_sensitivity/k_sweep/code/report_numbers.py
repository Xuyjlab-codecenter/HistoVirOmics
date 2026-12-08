"""Print the key numbers needed to compose REPORT.md."""
import os
import numpy as np
import pandas as pd

BASE = '/path/to/histoviriomics/analysis/R1.3_sensitivity/k_sweep'
RES = os.path.join(BASE, 'results')


def main():
    print('=' * 70)
    print('COVERAGE')
    print('=' * 70)
    cov = pd.read_csv(os.path.join(RES, 'coverage_summary.csv'))
    print(cov.T.to_string(header=False))

    print('\n' + '=' * 70)
    print('VALIDATION (3 samples, k=9 vs stored X)')
    print('=' * 70)
    v = pd.read_csv(os.path.join(RES, 'validation_k9.csv'))
    print(v[['sample', 'n', 'max_abs_diff_X', 'max_abs_diff_vs_scipy_float64',
             'class_cell_mismatch', 'class_cell_total', 'majority_mismatch']].to_string(index=False))

    print('\n' + '=' * 70)
    print('KEY TABLE BY K')
    print('=' * 70)
    key = pd.read_csv(os.path.join(RES, 'aggregate_key_table.csv'))
    print(key.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    byk = pd.read_csv(os.path.join(RES, 'aggregate_by_k.csv')).sort_values('k')
    print('\nFIVE-CLASS FRACTIONS (median across samples)')
    cols = ['k', 'frac_positive_median', 'frac_negative_other_median',
            'frac_null_median', 'frac_mrna_pos_prot_neg_median',
            'frac_mrna_neg_prot_pos_median', 'mean_r_median', 'mean_abs_r_median']
    print(byk[cols].to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print('\nMAJORITY CLASS FRACTIONS (median across samples)')
    mcols = ['k', 'majfrac_positive_median', 'majfrac_negative_other_median',
             'majfrac_null_median', 'majfrac_mrna_pos_prot_neg_median',
             'majfrac_mrna_neg_prot_pos_median']
    print(byk[mcols].to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print('\nBOUNDARY SENSITIVITY')
    bcols = ['k', 'frac_cells_at_boundary_median', 'label_agreement_median',
             'label_agreement_excl_boundary_median', 'majority_agreement_median']
    print(byk[bcols].to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    cpath = os.path.join(RES, 'aggregate_by_cohort.csv')
    if os.path.exists(cpath):
        print('\nCOHORT ROBUSTNESS')
        co = pd.read_csv(cpath)
        print(co[['cohort', 'k', 'n_samples', 'pair_pearson_median_median',
                  'label_agreement_median', 'majority_agreement_median']].to_string(
            index=False, float_format=lambda x: f'{x:.4f}'))

    print('\n' + '=' * 70)
    print('TRANSITIONS FROM k=9 POSITIVE / NULL')
    print('=' * 70)
    tr = pd.read_csv(os.path.join(RES, 'transition_matrix_by_k.csv'), keep_default_na=False)
    for k in sorted(tr.k.unique()):
        if int(k) == 9:
            continue
        print(f'-- k={int(k)} --')
        for fc in ['positive', 'null_correlation', 'negative_other']:
            sub = tr[(tr.k == k) & (tr.from_class == fc)].sort_values('count', ascending=False)
            print(f'  from {fc}: ' + ', '.join(f'{r.to_class}={r.prob:.3f}' for r in sub.itertuples()))
    mt = pd.read_csv(os.path.join(RES, 'majority_transition_by_k.csv'))
    print('\nMAJORITY-CLASS TRANSITIONS')
    for k in sorted(mt.k.unique()):
        if int(k) == 9:
            continue
        sub = mt[mt.k == k].sort_values('count', ascending=False).head(6)
        print(f'  k={int(k)}: ' + ', '.join(f'{r.from_class}->{r.to_class}={r.prob:.3f}' for r in sub.itertuples()))

    print('\n' + '=' * 70)
    print('PER-PAIR EXTREMES (median Pearson vs ref, k=25)')
    print('=' * 70)
    byp = pd.read_csv(os.path.join(RES, 'aggregate_by_pair.csv'))
    s = byp[byp.k == 25].sort_values('pearson_vs_ref_median')
    print(s[['pair', 'n_valid', 'pearson_vs_ref_median', 'label_agreement_median',
             'mean_abs_r_median']].head(8).to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print('...')
    print(s[['pair', 'n_valid', 'pearson_vs_ref_median', 'label_agreement_median',
             'mean_abs_r_median']].tail(5).to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    print('\n' + '=' * 70)
    print('SIZE BINS')
    print('=' * 70)
    bysb = pd.read_csv(os.path.join(RES, 'aggregate_by_size_bin.csv'))
    print(bysb[['size_bin', 'k', 'n_samples', 'pair_pearson_median_median',
                'label_agreement_median']].to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    print('\n' + '=' * 70)
    print('BENCHMARK')
    print('=' * 70)
    bm = pd.read_csv(os.path.join(RES, 'benchmark_5samples.csv'))
    print(bm[['sample', 'n_spots', 'seconds', 'maxrss_mb']].to_string(index=False, float_format=lambda x: f'{x:.2f}'))

    dp = os.path.join(RES, 'subset', 'downstream_summary.csv')
    if os.path.exists(dp):
        print('\n' + '=' * 70)
        print('DOWNSTREAM SUBSET (KMeans ARI)')
        print('=' * 70)
        print(pd.read_csv(dp).to_string(index=False, float_format=lambda x: f'{x:.4f}'))


if __name__ == '__main__':
    main()
