#!/usr/bin/env python3
"""Download an Atera sample from the public SpatialData-DB Zarr store.

Writes H&E TIFF, measured AnnData (cells x genes, spatial in um), and a
metadata JSON with the image-pixel -> global-unit affine.  Global units are
converted to um with GLOBAL_UM = 0.2125 (constant of the SpatialData frame);
the effective pixel size is sqrt(|det A|) * GLOBAL_UM and is stored as MPP.
"""
import argparse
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

GLOBAL_UM = 0.2125
BUCKET = "scverse-spatial-eu-central-1"
PREFIX = ".lamindb"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--store", required=True, help="Lamin zarr store id")
    p.add_argument("--sample", required=True, help="sample name / output prefix")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.data_dir, exist_ok=True)
    store = f"{BUCKET}/{PREFIX}/{args.store}.zarr"
    fs = s3fs.S3FileSystem(anon=True, asynchronous=True)
    g = zarr.open_group(store=zarr.storage.FsspecStore(fs, path=store), mode="r")
    root_attrs = dict(g.attrs)

    he_path = os.path.join(args.data_dir, f"{args.sample}_he_image.tif")
    if args.force or not os.path.exists(he_path):
        im = g["images/he_image/s0"]
        print("reading H&E", im.shape, im.dtype, flush=True)
        arr = im[:]
        rgb = np.transpose(arr, (1, 2, 0))
        print("saving H&E", rgb.shape, flush=True)
        tifffile.imwrite(he_path, rgb, photometric="rgb", compression=None)
    print("H&E", he_path, os.path.getsize(he_path), flush=True)

    h5ad_path = os.path.join(args.data_dir, f"{args.sample}_measured.h5ad")
    if args.force or not os.path.exists(h5ad_path):
        t = g["tables/table"]
        var_names = np.array([str(x) for x in t["var/_index/values"][:]])
        try:
            feature_types = np.array([str(x) for x in t["var/feature_types/values"][:]])
        except Exception:
            feature_types = np.array(["Gene Expression"] * len(var_names))
        shape = tuple(t["X"].attrs["shape"])
        print("X shape", shape, "nnz", int(t["X/indptr"][-1]), flush=True)
        X = csr_matrix((t["X/data"][:], t["X/indices"][:], t["X/indptr"][:]),
                       shape=shape)
        print("X built", X.shape, X.nnz, X.dtype, flush=True)
        try:
            obs_names = np.array([str(x) for x in t["obs/_index/values"][:]])
        except KeyError:
            if "cell_id" in t["obs"]:
                obs_names = np.array([str(x) for x in t["obs/cell_id"][:]])
            else:
                obs_names = np.array([str(x) for x in t["obs/barcode/values"][:]])
        obs = pd.DataFrame(index=pd.Index(obs_names, name="cell_id"))
        for k in ["cell_area", "nucleus_area", "total_counts", "transcript_counts",
                  "region", "segmentation_method", "z_level"]:
            try:
                node = t[f"obs/{k}"]
                if hasattr(node, "attrs") and "values" in list(node.keys()):
                    obs[k] = np.array([str(x) for x in node["values"][:]])
                else:
                    obs[k] = node[:]
            except Exception:
                pass
        var = pd.DataFrame(index=pd.Index(var_names, name="gene"))
        var["feature_type"] = feature_types
        spatial = t["obsm/spatial"][:]
        adata = ad.AnnData(X=X, obs=obs, var=var)
        adata.obsm["spatial"] = spatial
        print("writing h5ad", flush=True)
        adata.write_h5ad(h5ad_path, compression="gzip")
        print("wrote", h5ad_path, os.path.getsize(h5ad_path), flush=True)
        pd.DataFrame(spatial, index=obs_names, columns=["x_um", "y_um"]).to_csv(
            os.path.join(args.data_dir, f"{args.sample}_cell_coords.csv"))
        del X, adata
    else:
        print("h5ad exists", h5ad_path, flush=True)

    ome = root_attrs.get("ome")
    if ome is None:
        ome = g["images/he_image"].attrs.get("ome")
    aff = np.array(ome["multiscales"][0]
                   ["coordinateTransformations"][0]["affine"])
    # rows are (c, x, y); columns are (c, y, x).  Input coords are (x, y).
    A = np.array([[aff[1, 2], aff[1, 1]], [aff[2, 2], aff[2, 1]]])
    T = np.array([aff[1, 3], aff[2, 3]])
    mpp = float(np.sqrt(abs(np.linalg.det(A))) * GLOBAL_UM)
    meta = {
        "sample": args.sample,
        "store": store,
        "he_path": he_path,
        "h5ad": h5ad_path,
        "affine_A_xy": A.tolist(),
        "affine_T": T.tolist(),
        "global_um": GLOBAL_UM,
        "mpp_um": mpp,
        "he_shape_cyx": list(g["images/he_image/s0"].shape),
        "n_cells": int(root_attrs.get("metadata_general", {}).get("cell_count", 0))
        or None,
        "tissue": root_attrs.get("metadata_general", {}).get("Tissue"),
        "disease": root_attrs.get("metadata_general", {}).get("Disease"),
        "chemistry": root_attrs.get("metadata_general", {}).get("Chemistry Version"),
        "sddb_he_crop": root_attrs.get("sddb_he_crop"),
        "sddb_he_registration": root_attrs.get("sddb_he_registration"),
    }
    with open(os.path.join(args.data_dir, f"{args.sample}_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
