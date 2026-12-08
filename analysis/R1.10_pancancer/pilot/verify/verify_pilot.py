#!/usr/bin/env python
"""Verify the R1.10 pan-cancer 2-slide technical pilot.

Checks, per slide:
  crops   TIFF + mask exist, dimensions/mpp match crop_meta.json, crop pixels
          reproduce block-averaged source level-0 pixels (coordinate mapping)
  stpath  spot count, gene count, no NaN/Inf, spot coordinates in crop and in
          source level-0 bounds, level0 = crop_x0 + crop_x * downsample + 0.5,
          h5ad shape/varnames, spot pixel alignment back to the source WSI
  rosie   patch count, 50 protein channels, no NaN/Inf, grid shape and dense
          NaN bookkeeping, coordinates and pixel alignment back to the source

Also checks STPath organ/tech tokens for all 8 pan-cancer organs (via the
`stpath` conda env) and writes JSON to --out-json.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import openslide
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

PROTEINS = [
    "DAPI", "CD45", "CD68", "CD14", "PD1", "FoxP3", "CD8", "HLA-DR", "PanCK",
    "CD3e", "CD4", "aSMA", "CD31", "Vimentin", "CD45RO", "Ki67", "CD20",
    "CD11c", "Podoplanin", "PDL1", "GranzymeB", "CD38", "CD141", "CD21",
    "CD163", "BCL2", "LAG3", "EpCAM", "CD44", "ICOS", "GATA3", "Gal3",
    "CD39", "CD34", "TIGIT", "ECad", "CD40", "VISTA", "HLA-A", "MPO",
    "PCNA", "ATM", "TP63", "IFNg", "Keratin8/18", "IDO1", "CD79a", "HLA-E",
    "CollagenIV", "CD66",
]


def block_mean(arr, k):
    h, w = arr.shape[:2]
    h = (h // k) * k
    w = (w // k) * k
    return arr[:h, :w].reshape(h // k, k, w // k, k, -1).mean(axis=(1, 3))


def tiff_info(path):
    with tifffile.TiffFile(str(path)) as tf:
        page = tf.pages[0]
        info = dict(shape=list(page.shape), is_tiled=bool(page.is_tiled))
        try:
            xres = page.tags["XResolution"].value
            num, den = xres
            info["xres_px_per_cm"] = float(num) / float(den)
            info["mpp_from_tag"] = 10000.0 / info["xres_px_per_cm"]
            info["resolution_unit"] = int(page.tags["ResolutionUnit"].value)
        except Exception as exc:  # noqa: BLE001
            info["resolution_error"] = f"{type(exc).__name__}: {exc}"
    return info


def sample_positions(saved_w, saved_h, size, n=3):
    """Deterministic interior positions for a size x size window."""
    fx = [0.2, 0.5, 0.8][:n]
    fy = [0.25, 0.55, 0.8][:n]
    xs = [int(f * (saved_w - size - 1)) for f in fx]
    ys = [int(f * (saved_h - size - 1)) for f in fy]
    return list(zip(xs, ys))


def compare_crop_to_source(svs, tif, entry, crop, size, regions):
    """Compare TIFF regions to source level-0 block means at mapped coords."""
    out = []
    k = int(crop["downsample_from_level0"])
    for (rx, ry) in regions:
        crop_img = np.asarray(
            tif.read_region((rx, ry), 0, (size, size)).convert("RGB"),
            dtype=np.float32)
        src = np.asarray(
            svs.read_region((crop["x0"] + rx * k, crop["y0"] + ry * k), 0,
                            (size * k, size * k)).convert("RGB"), dtype=np.float32)
        src = block_mean(src, k)
        diff = np.abs(crop_img - src)
        out.append(dict(region=[int(rx), int(ry)], size=int(size),
                        mean_abs_diff=float(diff.mean()),
                        p99_abs_diff=float(np.percentile(diff, 99)),
                        max_abs_diff=float(diff.max())))
    return out


def check_crops(root, slide_sample):
    meta = json.load(open(Path(root) / "crop_meta_all.json"))
    checks = []
    for s in meta:
        svs_path = s["source_path"]
        sres = dict(slide_submitter_id=s["slide_submitter_id"],
                    project=s["project"], n_crops=len(s["crops"]),
                    n_components_total=s["n_components_total"],
                    n_components_major=s["n_components_major"],
                    keep_rule=s["keep_rule"],
                    slide_dimensions=s["slide_dimensions"])
        with openslide.OpenSlide(svs_path) as svs:
            sres["source_readable"] = True
            sres["source_dimensions_match"] = list(svs.dimensions) == list(s["slide_dimensions"])
            sres["source_mpp"] = [float(svs.properties.get("openslide.mpp-x", "nan")),
                                  float(svs.properties.get("openslide.mpp-y", "nan"))]
            crops = []
            for c in s["crops"]:
                tif = Path(root) / c["file"]
                mask = Path(root) / c["mask_file"]
                ti = tiff_info(tif)
                cro = dict(component_id=int(c["component_id"]),
                           tif=os.path.abspath(tif),
                           tif_bytes=int(tif.stat().st_size),
                           tif_shape=ti["shape"],
                           tif_is_tiled=ti["is_tiled"],
                           tif_mpp_tag=ti.get("mpp_from_tag"),
                           meta_mpp=c["microns_per_pixel"],
                           saved_width=c["saved_width"], saved_height=c["saved_height"],
                           width_height_match=(ti["shape"][1] == c["saved_width"]
                                               and ti["shape"][0] == c["saved_height"]),
                           mpp_match=(ti.get("mpp_from_tag") is not None
                                      and abs(ti["mpp_from_tag"] - c["microns_per_pixel"]) < 1e-3),
                           downsample=int(c["downsample_from_level0"]),
                           level0_mpp=c["level0_microns_per_pixel"],
                           expected_crop_mpp=float(c["level0_microns_per_pixel"]) * int(c["downsample_from_level0"]),
                           tif_exists=tif.exists(),
                           mask_exists=mask.exists(),
                           tissue_fraction=c["tissue_fraction"],
                           tissue_area_mm2=c["tissue_area_mm2"])
                if mask.exists():
                    with Image.open(mask) as mi:
                        cro["mask_size"] = list(mi.size)
                    cro["mask_pixels"] = int(np.count_nonzero(np.asarray(Image.open(mask).convert("L"))))
                if tif.exists() and mask.exists():
                    size = 256
                    regions = sample_positions(c["saved_width"], c["saved_height"], size, 3)
                    try:
                        with openslide.OpenSlide(str(tif)) as tif_slide:
                            cro["source_vs_tiff"] = compare_crop_to_source(
                                svs, tif_slide, s, c, size, regions)
                        cro["max_mean_abs_diff"] = max(r["mean_abs_diff"] for r in cro["source_vs_tiff"])
                        cro["pixel_alignment_ok"] = cro["max_mean_abs_diff"] < 2.0
                    except Exception as exc:  # noqa: BLE001
                        cro["pixel_alignment_error"] = f"{type(exc).__name__}: {exc}"
                        cro["pixel_alignment_ok"] = False
                crops.append(cro)
        sres["crops"] = crops
        checks.append(sres)
    return checks


def check_stpath(result_dir, crop_entry, slide_entry):
    d = Path(result_dir)
    m = json.load(open(d / "metrics.json"))
    z = np.load(d / "pred_gene_expression.npz", allow_pickle=False)
    X = z["X"]
    genes = z["genes"]
    coords = z["coords_crop"]
    coords_l0 = z["coords_level0"]
    spots = pd.read_csv(d / "spots.csv")
    feats = np.load(d / "img_features.npy", mmap_mode="r")
    k = int(crop_entry["downsample_from_level0"])
    expect_l0 = np.column_stack([crop_entry["x0"] + coords[:, 0] * k + 0.5,
                                 crop_entry["y0"] + coords[:, 1] * k + 0.5]).astype(np.float32)
    out = dict(
        result_dir=str(d), slide_id=m["slide_id"], component_id=int(m["component_id"]),
        project=m["project"], organ=m["organ"], tech=m["tech"],
        cancer_type_metadata=m.get("cancer_type"),
        cancer_type_metadata_ok=(m.get("cancer_type") ==
                                 {"TCGA-BRCA": "BRCA", "TCGA-KIRC": "KIRC"}.get(m["project"])),
        n_spots=int(X.shape[0]), n_genes=int(X.shape[1]),
        shape_matches_metrics=list(X.shape) == m["shape"],
        n_nonfinite=int((~np.isfinite(X)).sum()),
        nan_count=int(np.isnan(X).sum()), inf_count=int(np.isinf(X).sum()),
        value_min=float(np.nanmin(X)), value_max=float(np.nanmax(X)),
        genes_unique=bool(len(set(genes.tolist())) == len(genes)),
        spots_csv_rows=int(len(spots)),
        spots_rows_match=int(len(spots)) == int(X.shape[0]),
        features_shape=list(feats.shape),
        features_finite=bool(np.isfinite(np.asarray(feats[:200])).all()),
        coords_in_crop=bool(coords[:, 0].min() >= 0 and coords[:, 0].max() <= crop_entry["saved_width"]
                            and coords[:, 1].min() >= 0 and coords[:, 1].max() <= crop_entry["saved_height"]),
        coords_level0_in_slide=bool(coords_l0[:, 0].min() >= 0
                                    and coords_l0[:, 0].max() <= slide_entry["slide_dimensions"][0]
                                    and coords_l0[:, 1].min() >= 0
                                    and coords_l0[:, 1].max() <= slide_entry["slide_dimensions"][1]),
        coords_level0_formula_max_abs_diff=float(np.abs(expect_l0 - coords_l0).max()),
        stages_s=m["stages_s"], total_wall_s=m["total_wall_s"],
        peak_rss_gb=m["peak_rss_gb"], peak_gpu_alloc_gb=m.get("peak_gpu_alloc_gb"),
        gigapath_tiles_per_s=m.get("gigapath_tiles_per_s"),
    )
    out["coords_level0_formula_ok"] = out["coords_level0_formula_max_abs_diff"] < 1e-3
    # h5ad (read via h5py; base env has no anndata)
    try:
        import h5py
        with h5py.File(d / "pred_gene_expression.h5ad", "r") as f:
            out["h5ad_shape"] = list(f["X"].shape)
            if isinstance(f["var"], h5py.Group) and "_index" in f["var"]:
                out["h5ad_var_names_match"] = [x.decode() if isinstance(x, bytes) else str(x)
                                               for x in f["var"]["_index"][:]] == [str(g) for g in genes]
            out["h5ad_obsm_keys"] = list(f["obsm"].keys())
    except Exception as exc:  # noqa: BLE001
        out["h5ad_error"] = f"{type(exc).__name__}: {exc}"
    # pixel alignment of 2 spots back to the source WSI
    try:
        size = 224
        idx = [0, len(coords) // 2, len(coords) - 1]
        regions = []
        for i in idx:
            x0 = int(spots.loc[i, "crop_x0"])
            y0 = int(spots.loc[i, "crop_y0"])
            x0 = min(max(0, x0), crop_entry["saved_width"] - size)
            y0 = min(max(0, y0), crop_entry["saved_height"] - size)
            regions.append((x0, y0))
        pilot_root = Path(result_dir).parents[3]
        with openslide.OpenSlide(str(pilot_root / "tissue_crops" /
                                      crop_entry["file"])) as tif, \
                openslide.OpenSlide(slide_entry["source_path"]) as svs:
            al = []
            for (rx, ry) in regions:
                ci = np.asarray(tif.read_region((rx, ry), 0, (size, size)).convert("RGB"), dtype=np.float32)
                sr = np.asarray(svs.read_region((crop_entry["x0"] + rx * k,
                                                 crop_entry["y0"] + ry * k), 0,
                                                (size * k, size * k)).convert("RGB"), dtype=np.float32)
                al.append(float(np.abs(ci - block_mean(sr, k)).mean()))
        out["spot_pixel_mean_abs_diff"] = al
        out["spot_pixel_alignment_ok"] = max(al) < 2.0
    except Exception as exc:  # noqa: BLE001
        out["spot_pixel_alignment_error"] = f"{type(exc).__name__}: {exc}"
        out["spot_pixel_alignment_ok"] = False
    return out


def check_rosie(result_dir, crop_entry, slide_entry):
    d = Path(result_dir)
    m = json.load(open(d / "metrics.json"))
    z = np.load(d / "protein_predictions.npz", allow_pickle=False)
    X = z["X"]
    centers = z["centers_crop"]
    centers_l0 = z["centers_level0"]
    grid_row = z["grid_row"]
    grid_col = z["grid_col"]
    df = pd.read_csv(d / "protein_predictions.csv", nrows=5)
    dense = np.load(d / "protein_grid.npy", mmap_mode="r")
    k = int(crop_entry["downsample_from_level0"])
    expect_l0 = np.column_stack([crop_entry["x0"] + centers[:, 0] * k + 0.5,
                                 crop_entry["y0"] + centers[:, 1] * k + 0.5]).astype(np.float32)
    n_cells = int(np.prod(m["grid_shape"]))
    nan_ch0 = int(np.isnan(np.asarray(dense[:, :, 0])).sum())
    out = dict(
        result_dir=str(d), slide_id=m["slide_id"], component_id=int(m["component_id"]),
        project=m["project"], expected_project=slide_entry["project"],
        project_metadata_ok=(m["project"] == slide_entry["project"]),
        cancer_type_metadata=m.get("cancer_type"),
        cancer_type_metadata_ok=(m.get("cancer_type") ==
                                 {"TCGA-BRCA": "BRCA", "TCGA-KIRC": "KIRC"}.get(slide_entry["project"])),
        model=m.get("model"),
        n_patches=int(X.shape[0]), n_proteins=int(X.shape[1]),
        shape_matches_metrics=list(X.shape) == m["shape"],
        proteins_50=(int(X.shape[1]) == 50 and len(m.get("per_channel", [])) == 50),
        protein_names_match=all(p in df.columns for p in PROTEINS),
        n_nonfinite=int((~np.isfinite(X)).sum()),
        nan_count=int(np.isnan(X).sum()), inf_count=int(np.isinf(X).sum()),
        per_channel_nonfinite=int(sum(p["n_nonfinite"] for p in m["per_channel"])),
        zero_variance_channels=[p["protein"] for p in m["per_channel"] if p["max"] - p["min"] == 0],
        value_min=float(np.nanmin(X)), value_max=float(np.nanmax(X)),
        value_mean=float(np.nanmean(X)),
        grid_shape=list(m["grid_shape"]),
        dense_shape=list(dense.shape),
        dense_shape_ok=(list(dense.shape) == list(m["grid_shape"]) + [50]),
        dense_nan_ch0=nan_ch0,
        dense_nan_expected=n_cells - int(X.shape[0]),
        dense_nan_ok=(nan_ch0 == n_cells - int(X.shape[0])),
        grid_cells_used=int(len(set(zip(grid_row.tolist(), grid_col.tolist())))),
        coords_in_crop=bool(centers[:, 0].min() >= 0 and centers[:, 0].max() <= crop_entry["saved_width"]
                            and centers[:, 1].min() >= 0 and centers[:, 1].max() <= crop_entry["saved_height"]),
        coords_level0_in_slide=bool(centers_l0[:, 0].min() >= 0
                                    and centers_l0[:, 0].max() <= slide_entry["slide_dimensions"][0]
                                    and centers_l0[:, 1].min() >= 0
                                    and centers_l0[:, 1].max() <= slide_entry["slide_dimensions"][1]),
        coords_level0_formula_max_abs_diff=float(np.abs(expect_l0 - centers_l0).max()),
        patch_um=m["patch_um"], stride_um=m["stride_um"],
        tissue_coverage_fraction=m.get("tissue_coverage_fraction"),
        stages_s=m["stages_s"], total_wall_s=m["total_wall_s"],
        peak_rss_gb=m["peak_rss_gb"], peak_gpu_alloc_gb=m.get("peak_gpu_alloc_gb"),
    )
    out["coords_level0_formula_ok"] = out["coords_level0_formula_max_abs_diff"] < 1e-3
    try:
        size = 128
        idx = [0, len(centers) // 2, len(centers) - 1]
        regions = []
        for i in idx:
            ph = size // 2
            x0 = int(centers[i, 0]) - ph
            y0 = int(centers[i, 1]) - ph
            x0 = min(max(0, x0), crop_entry["saved_width"] - size)
            y0 = min(max(0, y0), crop_entry["saved_height"] - size)
            regions.append((x0, y0))
        pilot_root = Path(result_dir).parents[3]
        with openslide.OpenSlide(str(pilot_root / "tissue_crops" /
                                      crop_entry["file"])) as tif, \
                openslide.OpenSlide(slide_entry["source_path"]) as svs:
            al = []
            for (rx, ry) in regions:
                ci = np.asarray(tif.read_region((rx, ry), 0, (size, size)).convert("RGB"), dtype=np.float32)
                sr = np.asarray(svs.read_region((crop_entry["x0"] + rx * k,
                                                 crop_entry["y0"] + ry * k), 0,
                                                (size * k, size * k)).convert("RGB"), dtype=np.float32)
                al.append(float(np.abs(ci - block_mean(sr, k)).mean()))
        out["spot_pixel_mean_abs_diff"] = al
        out["spot_pixel_alignment_ok"] = max(al) < 2.0
    except Exception as exc:  # noqa: BLE001
        out["spot_pixel_alignment_error"] = f"{type(exc).__name__}: {exc}"
        out["spot_pixel_alignment_ok"] = False
    return out


TOKEN_CHECK_CODE = r"""
import json, sys
sys.path.insert(0, "/path/to/histoviriomics/analysis/R2.5_validation/production_200/scripts/_stubs")
sys.path.insert(0, "/path/to/models/STPath-main")
import stpath
from stpath.utils import constants as C
from stpath.tokenization import IDTokenizer

org = IDTokenizer(id_type="organ")
tech = IDTokenizer(id_type="tech")
names = ["Breast", "Kidney", "Brain", "Uterus", "Colon", "Stomach", "Lung", "Skin"]
lower_alias = {"Colon": "colon", "Stomach": "stomach"}
out = {"organ_voc": list(C.organ_voc), "tech_voc": list(C.tech_voc), "organs": {}, "tech": {}}
for n in names:
    a = org.align(n)
    tid = int(org.encode(n, align_first=True))
    rec = {"aligned": a, "token_id": tid, "decoded": org.decode(tid),
           "accepted": a != "<pad>" and org.decode(tid) != "<unk>"}
    if n in lower_alias:
        la = lower_alias[n]
        al = org.align(la)
        lid = int(org.encode(la, align_first=True))
        rec["lower_alias"] = la
        rec["lower_alias_aligned"] = al
        rec["lower_alias_token_id"] = lid
        rec["lower_alias_accepted"] = al != "<pad>" and org.decode(lid) != "<unk>"
    out["organs"][n] = rec
t = tech.align("Visium")
tid = int(tech.encode("Visium", align_first=True))
out["tech"]["Visium"] = {"aligned": t, "token_id": tid, "decoded": tech.decode(tid),
                         "accepted": t != "<pad>" and tech.decode(tid) != "<unk>"}
print("TOKEN_CHECK_JSON=" + json.dumps(out))
"""


def check_tokens(stpath_python):
    try:
        proc = subprocess.run([stpath_python, "-c", TOKEN_CHECK_CODE],
                              capture_output=True, text=True, timeout=300)
        for line in proc.stdout.splitlines():
            if line.startswith("TOKEN_CHECK_JSON="):
                return json.loads(line.split("=", 1)[1])
        return {"error": f"no marker; rc={proc.returncode}",
                "stdout": proc.stdout[-2000:], "stderr": proc.stderr[-2000:]}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot-root", default="/path/to/histoviriomics/analysis/R1.10_pancancer/pilot")
    ap.add_argument("--stpath-python", default="/path/to/software/anaconda3/envs/stpath/bin/python")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()
    root = Path(args.pilot_root)
    crops_root = root / "tissue_crops"
    meta = json.load(open(crops_root / "crop_meta_all.json"))
    by_slide = {s["slide_submitter_id"]: s for s in meta}

    results = {"crops": check_crops(crops_root, None), "stpath": [], "rosie": [],
               "organ_tokens": check_tokens(args.stpath_python)}
    for sub, kind in (("stpath", "stpath"), ("rosie", "rosie")):
        rdir = root / sub / "results"
        if not rdir.exists():
            continue
        for d in sorted(rdir.iterdir()):
            if not d.is_dir():
                continue
            for comp in sorted(d.iterdir()):
                if not comp.is_dir() or not comp.name.startswith("comp"):
                    continue
                cid = int(comp.name.replace("comp", ""))
                slide = by_slide[d.name]
                crop = next(c for c in slide["crops"] if int(c["component_id"]) == cid)
                if kind == "stpath" and (comp / "pred_gene_expression.npz").exists():
                    results["stpath"].append(check_stpath(comp, crop, slide))
                elif kind == "rosie" and (comp / "protein_predictions.npz").exists():
                    results["rosie"].append(check_rosie(comp, crop, slide))

    crops_ok = len(results["crops"]) == 2 and all(
        c["tif_exists"] and c["mask_exists"] and c["width_height_match"] and c["mpp_match"]
        and c.get("pixel_alignment_ok", False)
        for s in results["crops"] for c in s["crops"])
    st_ok = len(results["stpath"]) == 2 and all(
        r["n_nonfinite"] == 0 and r["shape_matches_metrics"] and r["spots_rows_match"]
        and r["coords_in_crop"] and r["coords_level0_in_slide"]
        and r["coords_level0_formula_ok"] and r.get("spot_pixel_alignment_ok", False)
        for r in results["stpath"])
    ro_ok = len(results["rosie"]) == 2 and all(
        r["n_nonfinite"] == 0 and r["proteins_50"] and r["protein_names_match"]
        and r["shape_matches_metrics"] and r["dense_shape_ok"] and r["dense_nan_ok"]
        and r["coords_in_crop"] and r["coords_level0_in_slide"]
        and r["coords_level0_formula_ok"] and r.get("spot_pixel_alignment_ok", False)
        for r in results["rosie"])
    tokens = results["organ_tokens"]
    organs = tokens.get("organs", {})
    pilot_tok_ok = ("error" not in tokens
                    and organs.get("Breast", {}).get("accepted", False)
                    and organs.get("Kidney", {}).get("accepted", False)
                    and tokens.get("tech", {}).get("Visium", {}).get("accepted", False))
    eight_ok = ("error" not in tokens and len(organs) == 8
                and all(v.get("accepted", False) or v.get("lower_alias_accepted", False)
                        for v in organs.values()))
    results["summary"] = {
        "n_crop_slides": len(results["crops"]),
        "n_stpath_runs": len(results["stpath"]),
        "n_rosie_runs": len(results["rosie"]),
        "crops_ok": crops_ok,
        "stpath_ok": st_ok,
        "rosie_ok": ro_ok,
        "pilot_organ_tech_tokens_ok": pilot_tok_ok,
        "eight_organ_token_ready": eight_ok,
        "all_ok": bool(crops_ok and st_ok and ro_ok and pilot_tok_ok),
    }
    out_json = Path(args.out_json) if args.out_json else root / "verify" / "VERIFY.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2))
    print("wrote", out_json)
    return 0 if results["summary"]["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
