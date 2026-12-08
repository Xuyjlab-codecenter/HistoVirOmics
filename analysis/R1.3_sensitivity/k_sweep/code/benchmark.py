"""Benchmark the full k-sweep on 5 samples spanning the size range."""
import os, sys, time, resource
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kcore

ROOT = '/path/to/histoviriomics/slices'
inv = pd.read_csv('/tmp/sample_inventory.csv')
picks = []
for target in [300, 1000, 3000, 12000, 38000]:
    cand = inv.assign(d=(inv.n_spots_gene - target).abs()).sort_values('d').iloc[0]
    picks.append((cand['sample'], int(cand['n_spots_gene'])))
picks = list(dict.fromkeys(picks))
print('benchmark samples:', picks)
rows = []
for s, n in picks:
    sd = os.path.join(ROOT, s)
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = time.time()
    row, prow, ex = kcore.process_sample(sd, ks=kcore.KS)
    dt = time.time() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rec = dict(sample=s, n_spots=n, seconds=dt,
               maxrss_mb=rss / 1024, n_rows=len(row), n_prow=len(prow),
               per_k_s={r['k']: r['runtime_s'] for r in row})
    rows.append(rec)
    print(rec)
df = pd.DataFrame(rows)
df.to_csv('/path/to/histoviriomics/analysis/R1.3_sensitivity/k_sweep/results/benchmark_5samples.csv', index=False)
print('total benchmark seconds', df.seconds.sum())
print(df[['n_spots', 'seconds', 'maxrss_mb']])
