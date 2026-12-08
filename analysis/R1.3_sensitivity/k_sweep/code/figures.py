"""Figures for the neighbourhood-size (k) sensitivity analysis."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

BASE = '/path/to/histoviriomics/analysis/R1.3_sensitivity/k_sweep'
RES = os.path.join(BASE, 'results')
FIG = os.path.join(BASE, 'figures')
os.makedirs(FIG, exist_ok=True)

SURFACE = '#fcfcfb'
INK = '#0b0b0b'
INK2 = '#52514e'
MUTED = '#8a8983'
GRID = '#e8e7e2'
CAT2 = ['#2a78d6', '#eb6834']
CAT3 = ['#2a78d6', '#eb6834', '#1baf7a']
CAT5 = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']
SEQ4 = ['#86b6ef', '#3987e5', '#1c5cab', '#0d366b']  # ordinal k=5,9,15,25
SEQ_CMAP = LinearSegmentedColormap.from_list(
    'seq_blue', ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b'])


def setup():
    plt.rcParams.update({
        'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE,
        'savefig.facecolor': SURFACE,
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
        'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
        'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7,
        'axes.edgecolor': '#c9c8c2', 'axes.linewidth': 0.6,
        'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.color': INK2, 'ytick.color': INK2,
        'axes.labelcolor': INK, 'text.color': INK,
        'grid.color': GRID, 'grid.linewidth': 0.6, 'grid.linestyle': '-',
        'legend.frameon': False, 'lines.linewidth': 1.8,
        'lines.markersize': 4.5, 'figure.dpi': 120,
    })


def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(FIG, f'{name}.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('wrote', name)


def _band(ax, x, med, q25, q75, color, label, z=3):
    ax.fill_between(x, q25, q75, color=color, alpha=0.16, linewidth=0, zorder=z - 1)
    ax.plot(x, med, color=color, marker='o', markeredgecolor=SURFACE,
            markeredgewidth=0.8, label=label, zorder=z)


def _k_axis(ax):
    ax.set_xticks([5, 9, 15, 25])
    ax.set_xticklabels(['5', '9\n(ref)', '15', '25'])
    ax.set_xlabel('Neighbourhood size k (including self)')
    ax.grid(axis='y', zorder=0)
    ax.set_axisbelow(True)


def fig_stability():
    byk = pd.read_csv(os.path.join(RES, 'aggregate_by_k.csv')).sort_values('k')
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.6), constrained_layout=True)
    k = byk['k'].values

    ax = axes[0, 0]
    _band(ax, k, byk['pair_pearson_median_median'], byk['pair_pearson_median_q25'],
          byk['pair_pearson_median_q75'], CAT2[0], 'Pearson r of r-maps')
    _band(ax, k, byk['pair_spearman_median_median'], byk['pair_spearman_median_q25'],
          byk['pair_spearman_median_q75'], CAT2[1], 'Spearman rho of r-maps')
    _k_axis(ax)
    ax.set_ylim(0.45, 1.02)
    ax.set_ylabel('Correlation with k=9 map\n(median, IQR across samples)')
    ax.set_title('A. Per-pair local-r maps vs k=9')
    ax.legend(loc='lower left', handlelength=1.4)
    ax.annotate('Pearson', (k[-1], byk['pair_pearson_median_median'].iloc[-1]),
                xytext=(6, 9), textcoords='offset points', va='center',
                color=INK2, fontsize=7, annotation_clip=False)
    ax.annotate('Spearman', (k[-1], byk['pair_spearman_median_median'].iloc[-1]),
                xytext=(6, -11), textcoords='offset points', va='center',
                color=INK2, fontsize=7, annotation_clip=False)
    ax.set_xlim(4.0, 27.5)

    ax = axes[0, 1]
    _band(ax, k, byk['label_agreement_median'], byk['label_agreement_q25'],
          byk['label_agreement_q75'], CAT2[0], 'Five-class label agreement')
    _band(ax, k, byk['majority_agreement_median'], byk['majority_agreement_q25'],
          byk['majority_agreement_q75'], CAT2[1], 'majority_class agreement')
    _k_axis(ax)
    ax.set_ylim(0.45, 1.02)
    ax.set_ylabel('Agreement with k=9\n(median, IQR across samples)')
    ax.set_title('B. Cell labels and majority class vs k=9')
    ax.legend(loc='lower left', handlelength=1.4)
    ax.annotate('labels', (k[-1], byk['label_agreement_median'].iloc[-1]),
                xytext=(4, 0), textcoords='offset points', va='center',
                color=INK2, fontsize=7)
    ax.annotate('majority', (k[-1], byk['majority_agreement_median'].iloc[-1]),
                xytext=(4, 0), textcoords='offset points', va='center',
                color=INK2, fontsize=7, annotation_clip=False)
    ax.set_xlim(4.0, 27.5)

    ax = axes[1, 0]
    classes = [('positive', 'Positive correlation'),
               ('negative_other', 'Negative correlation (other)'),
               ('null', 'Null correlation'),
               ('mrna_pos_prot_neg', 'mRNA+ protein-'),
               ('mrna_neg_prot_pos', 'mRNA- protein+')]
    for (key, lab), col in zip(classes, CAT5):
        ax.plot(k, byk['frac_' + key + '_median'], color=col, marker='o',
                markeredgecolor=SURFACE, markeredgewidth=0.8, label=lab)
    _k_axis(ax)
    ax.set_ylim(0, 0.62)
    ax.set_ylabel('Fraction of spot-pair cells\n(median across samples)')
    ax.set_title('C. Five-class composition vs k')
    ax.legend(loc='upper left', ncol=2, handlelength=1.4, columnspacing=1.0)

    ax = axes[1, 1]
    x = np.arange(len(k))
    w = 0.26
    series = [('frac_samples_pairpearson_ge_80', 'pair r-map Pearson $\\geq$ 0.8', CAT3[0]),
              ('frac_samples_labelagreement_ge_80', 'label agreement $\\geq$ 0.8', CAT3[1]),
              ('frac_samples_majority_ge_80', 'majority agreement $\\geq$ 0.8', CAT3[2])]
    for i, (col, lab, c) in enumerate(series):
        ax.bar(x + (i - 1) * w, byk[col], width=w, color=c, label=lab,
               edgecolor=SURFACE, linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in k])
    ax.set_xlabel('Neighbourhood size k')
    ax.set_ylabel('Fraction of samples meeting threshold')
    ax.set_ylim(0, 1.18)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(axis='y', zorder=0)
    ax.set_axisbelow(True)
    ax.set_title('D. Per-sample stability thresholds')
    ax.legend(loc='upper left', handlelength=1.2, fontsize=6.8)

    fig.suptitle('Neighbourhood-size (k) sensitivity of local gene-protein correlations',
                 fontsize=11, color=INK)
    save(fig, 'fig1_stability_vs_k')


def fig_heatmap():
    byp = pd.read_csv(os.path.join(RES, 'aggregate_by_pair.csv'))
    allpairs = byp['pair'].drop_duplicates().tolist()
    pv = byp.pivot(index='pair', columns='k', values='pearson_vs_ref_median').reindex(allpairs)
    valid = byp.groupby('pair')['valid_all'].first()
    ks = [5, 15, 25]
    pv = pv[[c for c in ks if c in pv.columns]]
    # order: weakest at k=25 first (bottom), strongest top; missing pair last
    order = pv[pv.columns[-1]].sort_values(ascending=True, na_position='last').index.tolist()
    missing = [p for p in order if not valid.get(p, True)]
    order = [p for p in order if p not in missing] + missing
    pv = pv.loc[order]
    fig, ax = plt.subplots(figsize=(5.6, 10.6), constrained_layout=True)
    data = pv.values.astype(float)
    masked = np.ma.masked_invalid(data)
    cmap = SEQ_CMAP.copy()
    cmap.set_bad('#e5e4df')
    im = ax.pcolormesh(np.arange(len(ks) + 1), np.arange(len(order) + 1), masked,
                       cmap=cmap, vmin=0.4, vmax=1.0,
                       edgecolors=SURFACE, linewidth=1.0)
    ax.set_xticks(np.arange(len(ks)) + 0.5)
    ax.set_xticklabels([f'k={c}' for c in ks])
    ax.set_yticks(np.arange(len(order)) + 0.5)
    ax.set_yticklabels(order, fontsize=5.8, color=INK2)
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label('Median per-pair Pearson\n(r map vs k=9)', fontsize=7.5)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, color=INK2)
    if missing:
        ypos = len(order) - 0.5
        ax.annotate('PanCK*KRT19: KRT19 absent from\nthe gene panel (all cells Null at every k)',
                    xy=(0.02, ypos), xycoords=('axes fraction', 'data'),
                    va='center', ha='left', fontsize=6.4, color=INK2,
                    annotation_clip=False)
    ax.set_title('Per-pair stability of local-r maps across k', fontsize=10)
    save(fig, 'fig2_pair_heatmap')


def fig_size():
    bysb = pd.read_csv(os.path.join(RES, 'aggregate_by_size_bin.csv'))
    bins = ['<500', '500-1k', '1k-2k', '2k-5k', '5k-10k', '>=10k']
    bysb['size_bin'] = pd.Categorical(bysb['size_bin'], categories=bins, ordered=True)
    counts = bysb.groupby('size_bin', observed=True)['n_samples'].max()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), constrained_layout=True)
    x = np.arange(len(bins))
    for ax, metric, title in [
            (axes[0], 'pair_pearson_median_median', 'A. Per-pair r-map Pearson vs k=9'),
            (axes[1], 'label_agreement_median', 'B. Five-class label agreement vs k=9')]:
        for k, col in zip([5, 15, 25], [SEQ4[0], SEQ4[2], SEQ4[3]]):
            g = bysb[bysb['k'] == k].set_index('size_bin').reindex(bins)
            ax.plot(x, g[metric].values, color=col, marker='o',
                    markeredgecolor=SURFACE, markeredgewidth=0.8, label=f'k={k}')
        ax.set_xticks(x)
        ax.set_xticklabels([f'{b}\n(n={int(counts.get(b, 0))})' for b in bins], fontsize=6.8)
        ax.set_xlabel('Spots per sample (size bin)')
        ax.set_ylabel('Median across samples')
        ax.set_ylim(0.50, 0.80)
        ax.grid(axis='y', zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(title)
    axes[0].legend(loc='lower right', ncol=3, handlelength=1.2)
    fig.suptitle('Stability vs k by sample size (1007 samples; k=9 is the reference, =1.0 by construction)',
                 fontsize=10)
    save(fig, 'fig3_size_stratified')


def fig_coverage():
    ps = pd.read_csv(os.path.join(RES, 'per_sample_metrics.csv'))
    first = ps.groupby('sample').first().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.6), constrained_layout=True)
    ax = axes[0]
    n = first['n_spots'].values
    bins = np.logspace(np.log10(max(n.min(), 50)), np.log10(n.max()), 31)
    ax.hist(n, bins=bins, color=CAT2[0], edgecolor=SURFACE, linewidth=0.8)
    ax.set_xscale('log')
    ax.set_xlabel('Spots per sample (log scale)')
    ax.set_ylabel('Number of samples')
    ax.set_title(f'A. Coverage: {len(first)} samples, {n.sum():,} spots')
    ax.grid(axis='y', zorder=0)
    ax.set_axisbelow(True)
    ax = axes[1]
    ax.scatter(n, first['total_s'].values, s=10, color=CAT2[0], alpha=0.5,
               linewidths=0)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Spots per sample (log scale)')
    ax.set_ylabel('Wall-clock per sample (s, log scale)')
    ax.set_title('B. Runtime scaling')
    ax.grid(True, zorder=0)
    ax.set_axisbelow(True)
    save(fig, 'fig4_coverage_runtime')


def fig_downstream():
    path = os.path.join(RES, 'subset', 'downstream_summary.csv')
    if not os.path.exists(path):
        print('no downstream summary yet, skipping')
        return
    g = pd.read_csv(path).sort_values('k')
    per = pd.read_csv(os.path.join(RES, 'subset', 'downstream_subset.csv'))
    per = per[per.get('error').isna()] if 'error' in per else per
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), constrained_layout=True)

    # Panel A: ARI for alternative k (k=9 reference omitted: ARI=1 by definition)
    ax = axes[0]
    ga = g[g['k'] != 9]
    _band(ax, ga['k'].values, ga['ari_louvain_vs_k9_median'],
          ga['ari_louvain_vs_k9_q25'], ga['ari_louvain_vs_k9_q75'],
          CAT2[0], 'Louvain vs k=9 (primary)')
    _band(ax, ga['k'].values, ga['ari_louvain_vs_stored_median'],
          ga['ari_louvain_vs_stored_q25'], ga['ari_louvain_vs_stored_q75'],
          CAT2[1], 'Louvain vs stored k=9 clusters')
    _band(ax, ga['k'].values, ga['ari_kmeans_vs_k9_median'],
          ga['ari_kmeans_vs_k9_median'], ga['ari_kmeans_vs_k9_median'],
          CAT3[2], 'KMeans vs k=9 (secondary)')
    ax.set_xticks([5, 15, 25])
    ax.set_xticklabels(['5', '15', '25'])
    ax.set_xlabel('Neighbourhood size k')
    ax.set_ylabel('Adjusted Rand index\n(median, IQR across samples)')
    ax.set_ylim(0, 0.33)
    ax.grid(axis='y', zorder=0)
    ax.set_axisbelow(True)
    ax.set_title('A. Cluster ARI vs k=9 (k=9 omitted; ARI=1)')
    ax.legend(loc='upper left', handlelength=1.4, fontsize=6.8)
    ax.annotate('Louvain vs k=9', (ga['k'].values[-1], ga['ari_louvain_vs_k9_median'].iloc[-1]),
                xytext=(6, 7), textcoords='offset points', va='center',
                color=INK2, fontsize=6.6, annotation_clip=False)
    ax.annotate('vs stored', (ga['k'].values[-1], ga['ari_louvain_vs_stored_median'].iloc[-1]),
                xytext=(6, -10), textcoords='offset points', va='center',
                color=INK2, fontsize=6.6, annotation_clip=False)
    ax.set_xlim(3.0, 27.5)

    # Panel B: number of Louvain clusters vs k
    ax = axes[1]
    gc = per.groupby('k')['n_louvain_clusters']
    med = gc.median().reindex([5, 9, 15, 25])
    q1 = gc.quantile(0.25).reindex([5, 9, 15, 25])
    q3 = gc.quantile(0.75).reindex([5, 9, 15, 25])
    x = np.array([5, 9, 15, 25])
    ax.fill_between(x, q1.values, q3.values, color=CAT2[0], alpha=0.16, linewidth=0)
    ax.plot(x, med.values, color=CAT2[0], marker='o', markeredgecolor=SURFACE,
            markeredgewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(['5', '9\n(ref)', '15', '25'])
    ax.set_xlabel('Neighbourhood size k')
    ax.set_ylabel('Louvain clusters per sample\n(median, IQR)')
    ax.set_title('B. Downstream cluster granularity')
    ax.grid(axis='y', zorder=0)
    ax.set_axisbelow(True)
    for xi, yi in zip(x, med.values):
        ax.annotate(f'{yi:.0f}', (xi, yi), xytext=(0, 8), textcoords='offset points',
                    ha='center', color=INK2, fontsize=7)

    fig.suptitle(f'Downstream cluster stability (100-sample stratified subset)', fontsize=10.5)
    save(fig, 'fig5_downstream_ari')


if __name__ == '__main__':
    setup()
    fig_stability()
    fig_heatmap()
    fig_size()
    fig_coverage()
    fig_downstream()
