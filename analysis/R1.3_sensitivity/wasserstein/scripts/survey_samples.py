#!/usr/bin/env python
"""Survey /path/to/histoviriomics/slices for pilot sample selection.

Reads only zarr metadata (JSON) and file presence, so it is cheap over 1007 samples.
Outputs a TSV with n_spots, cell file, MIF shape, existing lixue/geneXprotein n_obs.
"""
import glob
import json
import os
import sys

import pandas as pd

SLICES = "/path/to/histoviriomics/slices"


def zarr_shape(path):
    try:
        with open(os.path.join(path, ".zarray")) as f:
            return json.load(f)["shape"]
    except Exception:
        return None


def main(out_tsv):
    rows = []
    samples = sorted(d for d in os.listdir(SLICES) if os.path.isdir(os.path.join(SLICES, d)))
    for i, s in enumerate(samples):
        p = os.path.join(SLICES, s)
        gene = os.path.join(p, "gene_daixiepathway", "output_adata.zarr")
        gene_shape = zarr_shape(os.path.join(gene, "obs", "_index"))
        cell_files = glob.glob(os.path.join(p, "cell", "*_measurements.txt"))
        mif = os.path.join(p, "MIF", "MIF_expression_dynamic_radius.csv")
        lix_obs = zarr_shape(os.path.join(p, "lixue", "lixue.zarr", "obs", "_index"))
        gp_obs = zarr_shape(os.path.join(p, "geneXprotein", "gene_protein_correlations.zarr", "obs", "_index"))
        rows.append(dict(
            sample=s,
            n_spots=gene_shape[0] if gene_shape else -1,
            cell_measure=os.path.basename(cell_files[0]) if cell_files else "",
            cell_measure_mb=round(os.path.getsize(cell_files[0]) / 1e6, 1) if cell_files else -1,
            mif=os.path.exists(mif),
            lixue_n=(lix_obs[0] if lix_obs else -1),
            gxp_n=(gp_obs[0] if gp_obs else -1),
        ))
        if (i + 1) % 200 == 0:
            print(f"scanned {i+1}/{len(samples)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_tsv, sep="\t", index=False)
    print(df.describe())
    print("complete inputs:", int(((df.n_spots > 0) & (df.cell_measure != "") & df.mif & (df.lixue_n > 0) & (df.gxp_n > 0)).sum()))


if __name__ == "__main__":
    main(sys.argv[1])
