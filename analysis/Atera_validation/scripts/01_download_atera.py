#!/usr/bin/env python3
"""Download the Atera WTA breast cancer preview sample from the public
SpatialData-DB (Lamin) Zarr store and save:
  - H&E image as a TIFF (cropped Atera image, s0 level)
  - measured AnnData (170,057 cells x 18,028 genes) with spatial coordinates
  - metadata JSON including the image-to-um affine
Store: s3://scverse-spatial-eu-central-1/.lamindb/jCLxdY1tWKmbfWOB.zarr
"""
import json
import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import zarr
import s3fs
import tifffile
import anndata as ad
from scipy.sparse import csr_matrix

ROOT = "/path/to/histoviriomics/analysis/Atera_validation"
DATA = os.path.join(ROOT, "data")
STORE = "scverse-spatial-eu-central-1/.lamindb/jCLxdY1tWKmbfWOB.zarr"
SAMPLE = "WTA_Preview_FFPE_Breast_Cancer"

def main():
    os.makedirs(DATA, exist_ok=True)
    fs = s3fs.S3FileSystem(anon=True, asynchronous=True)
    g = zarr.open_group(store=zarr.storage.FsspecStore(fs, path=STORE), mode="r")
    root_attrs = dict(g.attrs)
    with open(os.path.join(DATA, "atera_store_attrs.json"), "w") as f:
        json.dump(root_attrs, f, indent=2)

    # H&E image
    he_path = os.path.join(DATA, f"{SAMPLE}_he_image.tif")
    if not os.path.exists(he_path):
        im = g["images/he_image/s0"]
        print("reading H&E", im.shape, im.dtype, flush=True)
        arr = im[:]  # 3 x Y x X
        rgb = np.transpose(arr, (1, 2, 0))
        print("saving H&E", rgb.shape, flush=True)
        tifffile.imwrite(he_path, rgb, photometric="rgb", compression=None)
    print("H&E saved", he_path, os.path.getsize(he_path), flush=True)

    # measured table
    t = g["tables/table"]
    var_names = np.array([str(x) for x in t["var/_index/values"][:]])
    feature_types = np.array([str(x) for x in t["var/feature_types/values"][:]])
    # sparse X
    shape = tuple(t["X"].attrs["shape"])
    print("X shape", shape, flush=True)
    data = t["X/data"][:]
    indices = t["X/indices"][:]
    indptr = t["X/indptr"][:]
    X = csr_matrix((data, indices, indptr), shape=shape)
    print("X built", X.shape, X.nnz, flush=True)
    obs_names = np.array([str(x) for x in t["obs/_index/values"][:]])
    obs = pd.DataFrame(index=pd.Index(obs_names, name="cell_id"))
    for k in ["cell_area", "nucleus_area", "total_counts", "transcript_counts",
              "region", "segmentation_method", "z_level"]:
        try:
            node = t[f"obs/{k}"]
            if hasattr(node, "attrs") and "values" in list(node.keys()):
                obs[k] = np.array([str(x) for x in node["values"][:]])
            else:
                obs[k] = node[:]
        except Exception as e:
            print("obs skip", k, repr(e)[:120], flush=True)
    var = pd.DataFrame(index=pd.Index(var_names, name="gene"))
    var["feature_type"] = feature_types
    spatial = t["obsm/spatial"][:]
    adata = ad.AnnData(X=X, obs=obs, var=var)
    adata.obsm["spatial"] = spatial
    out = os.path.join(DATA, f"{SAMPLE}_measured.h5ad")
    adata.write_h5ad(out, compression="gzip")
    print("wrote", out, os.path.getsize(out), flush=True)
    pd.DataFrame(spatial, index=obs_names, columns=["x_um", "y_um"]).to_csv(
        os.path.join(DATA, f"{SAMPLE}_cell_coords.csv"))
    meta = {
        "sample": SAMPLE,
        "store": STORE,
        "he_path": he_path,
        "h5ad": out,
        "n_cells": int(shape[0]),
        "n_genes": int(shape[1]),
        "he_affine_cyx_to_global": root_attrs.get("ome", {}).get("multiscales", [{}])[0].get("coordinateTransformations", [{}])[0],
        "sddb_he_crop": root_attrs.get("sddb_he_crop"),
        "sddb_he_registration": root_attrs.get("sddb_he_registration"),
    }
    with open(os.path.join(DATA, "atera_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2)[:2000], flush=True)

if __name__ == "__main__":
    main()
