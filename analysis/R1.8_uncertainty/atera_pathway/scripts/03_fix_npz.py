#!/usr/bin/env python3
"""Rewrite residual_model npz files with plain unicode string arrays.

The first two sample runs stored the low-rank string arrays from pandas
Series as object arrays, which require allow_pickle=True to load.  This
rewrites them without changing any numeric content.
"""
import glob
import os

import numpy as np

OUT = "/path/to/histoviriomics/analysis/R1.8_uncertainty/atera_pathway"

for p in sorted(glob.glob(os.path.join(OUT, "residual_model_*.npz"))):
    z = np.load(p, allow_pickle=True)
    arrays = {k: z[k] for k in z.files}
    arrays["pathways"] = np.asarray(list(arrays["pathways"]), dtype=str)
    arrays["spots"] = np.asarray(list(arrays["spots"]), dtype=str)
    np.savez_compressed(p, **arrays)
    check = np.load(p, allow_pickle=False)
    print(os.path.basename(p), {k: check[k].shape for k in check.files},
          "ok")
