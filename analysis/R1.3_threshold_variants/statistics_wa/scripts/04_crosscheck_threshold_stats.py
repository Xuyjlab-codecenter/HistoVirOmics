#!/usr/bin/env python
"""Cross-check the WA cohort metrics against each store's threshold_stats.json.

The production builder wrote, for every sample and threshold, exact five-class
counts/fractions over all 53 and the 52 valid pairs plus majority_class
fractions and per-pair counts.  This script recomputes those same quantities
from the statistics produced by 01_compute_fullcohort_wa.py and reports the
maximum absolute difference.  Expect ~1e-7 or better (float32 per-pair arrays)
and exactly zero for the per-sample fraction tables.

Outputs (results/):
  crosscheck_threshold_stats.csv   per-sample x threshold max abs diffs
  crosscheck_summary.csv           metric-level summary
"""
import json
import os

import numpy as np
import pandas as pd

BASE = "/path/to/histoviriomics/slices_wa_staging"
ROOT = "/path/to/histoviriomics/analysis/R1.3_threshold_variants/statistics_wa"
RESULTS = os.path.join(ROOT, "results")
THRESHOLDS = [0.1, 0.3, 0.5, 0.7]
CLASS_KEYS = ["Positive correlation", "Negative correlation (other)",
              "Null correlation", "mRNA+ protein-", "mRNA- protein+"]
NEG_KEYS = ["Negative correlation (other)", "mRNA+ protein-",
            "mRNA- protein+"]


def main():
    m = pd.read_csv(os.path.join(RESULTS, "per_sample_threshold_metrics.csv"))
    z = np.load(os.path.join(RESULTS, "per_pair_arrays.npz"),
                allow_pickle=True)
    samples = z["samples"].astype(str)
    pairs = z["pairs"].astype(str)
    s_index = {s: i for i, s in enumerate(samples)}
    n_spots = m.drop_duplicates("sample").set_index("sample")["n_spots"]

    rows = []
    for s in samples:
        stats_path = os.path.join(BASE, s, "geneXprotein_wa",
                                  "threshold_stats.json")
        with open(stats_path) as fh:
            st = json.load(fh)
        for ti, t in enumerate(THRESHOLDS):
            ts = st["thresholds"]["%g" % t]
            ls = ts["label_stats"]
            mj = ts["majority_stats"]
            n = int(ls["n_spots"])
            g = m[(m["sample"] == s) & (m.threshold == t)].iloc[0]

            fr5_ref = np.array([ls["fractions_valid52"][k] for k in CLASS_KEYS])
            fr5_ours = np.array([g.frac_pos_5c, g.frac_negother_5c,
                                 g.frac_null_5c, g.frac_mrnaP_protN_5c,
                                 g.frac_mrnaN_protP_5c])
            hz = float(np.max(np.abs(fr5_ref - fr5_ours)))

            # 3-class all-53 (KRT19 included, Null)
            all53 = ls["fractions_all53"]
            pos3_ref = all53["Positive correlation"]
            neg3_ref = sum(all53[k] for k in NEG_KEYS)
            null3_ref = all53["Null correlation"]
            hz3 = float(max(abs(pos3_ref - g.frac_pos_3c_all53),
                            abs(neg3_ref - g.frac_neg_3c_all53),
                            abs(null3_ref - g.frac_null_3c_all53)))

            mj_ref = np.array([mj["fractions"][k] for k in CLASS_KEYS])
            mj_ours = np.array([g.maj_frac_pos_5c, g.maj_frac_negother_5c,
                                g.maj_frac_null_5c, g.maj_frac_mrnaP_protN_5c,
                                g.maj_frac_mrnaN_protP_5c])
            hm = float(np.max(np.abs(mj_ref - mj_ours)))

            # per-pair 5-class counts vs float32 per-pair fraction arrays
            j = s_index[s]
            n_pairs = len(pairs)
            ref_counts = np.empty((n_pairs, 5), dtype=np.float64)
            for jj, p in enumerate(pairs):
                pc = ls["per_pair_counts"][p]
                ref_counts[jj] = [pc[k] for k in CLASS_KEYS]
            ours_counts = z["frac_5c"][j, ti].astype(np.float64) * n
            hp = float(np.max(np.abs(ref_counts - ours_counts)))
            hpr = float(np.max(np.abs(ref_counts - ours_counts) /
                               np.maximum(ref_counts, 1.0)))

            rows.append(dict(
                sample=s, threshold=float(t), n_spots=n,
                max_absdiff_frac5c_valid52=hz,
                max_absdiff_frac3c_all53=hz3,
                max_absdiff_majority5c=hm,
                max_absdiff_per_pair_counts=hp,
                max_rel_absdiff_per_pair_counts=hpr,
            ))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(RESULTS, "crosscheck_threshold_stats.csv"),
             index=False)

    summ = []
    for col in ["max_absdiff_frac5c_valid52", "max_absdiff_frac3c_all53",
                "max_absdiff_majority5c", "max_absdiff_per_pair_counts",
                "max_rel_absdiff_per_pair_counts"]:
        x = d[col].to_numpy(dtype=float)
        summ.append(dict(metric=col, n=len(x), max_absdiff=float(x.max()),
                         median_absdiff=float(np.median(x)),
                         allclose_1e_9=bool(np.allclose(x, 0, atol=1e-9)),
                         allclose_1e_4=bool(np.allclose(x, 0, atol=1e-4))))
    sm = pd.DataFrame(summ)
    sm.to_csv(os.path.join(RESULTS, "crosscheck_summary.csv"), index=False)
    print(sm.to_string(index=False))


if __name__ == "__main__":
    main()
