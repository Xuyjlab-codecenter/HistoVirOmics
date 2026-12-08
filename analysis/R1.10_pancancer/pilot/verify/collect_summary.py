#!/usr/bin/env python
"""Collect pilot metrics and project the 80-slide run from the two pilot slides."""
import json
from pathlib import Path

import pandas as pd


def dir_bytes(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())

PILOT = Path("/path/to/histoviriomics/analysis/R1.10_pancancer/pilot")
COHORT = Path("/path/to/histoviriomics/analysis/R1.10_pancancer/cohort/cohort_80_pancancer.csv")


def main():
    meta = json.load(open(PILOT / "tissue_crops/crop_meta_all.json"))
    cohort = pd.read_csv(COHORT)
    rows = []
    for s in meta:
        sid = s["slide_submitter_id"]
        c = s["crops"][0]
        crop_area = (c["saved_width"] * c["microns_per_pixel"] / 1000.0) * \
                    (c["saved_height"] * c["microns_per_pixel"] / 1000.0)
        tissue = crop_area * c["tissue_fraction"]
        st_dir = PILOT / f"stpath/results/{sid}/comp{c['component_id']}"
        ro_dir = PILOT / f"rosie/results/{sid}/comp{c['component_id']}"
        st = json.load(open(st_dir / "metrics.json"))
        ro = json.load(open(ro_dir / "metrics.json"))
        st_bytes = dir_bytes(st_dir)
        ro_bytes = dir_bytes(ro_dir) if ro_dir.exists() else 0
        rows.append(dict(
            slide=sid, project=s["project"], component=c["component_id"],
            level0_box=[c["x0"], c["y0"], c["width"], c["height"]],
            saved=[c["saved_width"], c["saved_height"]],
            mpp=c["microns_per_pixel"], downsample=c["downsample_from_level0"],
            crop_area_mm2=round(crop_area, 1), tissue_fraction=c["tissue_fraction"],
            tissue_area_mm2=round(tissue, 1), crop_bytes=c["file_bytes"],
            crop_GB=round(c["file_bytes"] / 1e9, 3),
            MB_per_tissue_mm2=round(c["file_bytes"] / 1e6 / tissue, 2),
            crop_runtime_s=s["runtime_seconds"],
            crop_s_per_mm2=round(s["runtime_seconds"] / tissue, 3),
            stpath=dict(n_spots=st["n_spots"], n_genes=st["n_genes"],
                        nonfinite=st["n_nonfinite"], organ=st["organ"], tech=st["tech"],
                        total_s=st["total_wall_s"], stages=st["stages_s"],
                        peak_rss_gb=st["peak_rss_gb"], peak_gpu_gb=st["peak_gpu_alloc_gb"],
                        spots_per_mm2=round(st["n_spots"] / tissue, 2),
                        spots_per_wall_s=round(st["n_spots"] / st["total_wall_s"], 1),
                        output_bytes=st_bytes,
                        bytes_per_spot=round(st_bytes / st["n_spots"], 1),
                        cancer_type_metadata=st.get("cancer_type")),
            rosie=dict(n_patches=ro["n_patches"], n_proteins=ro["n_proteins"],
                       nonfinite=ro["n_nonfinite"], total_s=ro["total_wall_s"],
                       stages=ro["stages_s"], peak_rss_gb=ro["peak_rss_gb"],
                       peak_gpu_gb=ro["peak_gpu_alloc_gb"],
                       patches_per_mm2=round(ro["n_patches"] / tissue, 1),
                       patches_per_wall_s=round(ro["n_patches"] / ro["total_wall_s"], 1),
                       output_bytes=ro_bytes,
                       bytes_per_patch=round(ro_bytes / ro["n_patches"], 1),
                       project_metadata=ro.get("project")),
        ))
    total_tissue = float(cohort.tissue_area_mm2.sum())
    mean_mb_mm2 = sum(r["MB_per_tissue_mm2"] for r in rows) / len(rows)
    mean_sp_mm2 = sum(r["stpath"]["spots_per_mm2"] for r in rows) / len(rows)
    mean_pa_mm2 = sum(r["rosie"]["patches_per_mm2"] for r in rows) / len(rows)
    mean_crop_s_mm2_2w = sum(r["crop_s_per_mm2"] for r in rows) / len(rows)
    # projections
    proj = dict(
        cohort_total_tissue_mm2=round(total_tissue, 1),
        cohort_n=len(cohort),
        crop_storage_GB=round(total_tissue * mean_mb_mm2 / 1e3, 1),
        crop_storage_range_GB=[
            round(total_tissue * min(r["MB_per_tissue_mm2"] for r in rows) / 1e3, 1),
            round(total_tissue * max(r["MB_per_tissue_mm2"] for r in rows) / 1e3, 1)],
        crop_wall_h_2workers=round(total_tissue * mean_crop_s_mm2_2w / 3600, 1),
        crop_wall_h_7workers_ideal=round(total_tissue * mean_crop_s_mm2_2w / 3600 * 2 / 7, 1),
        stpath_spots_total=round(total_tissue * mean_sp_mm2 / 1e3, 0),
        rosie_patches_total=round(total_tissue * mean_pa_mm2 / 1e3, 0),
        stpath_gpu_h_2gpus_pilot_avg=round(sum(r["stpath"]["total_s"] for r in rows) /
                                           len(rows) * len(cohort) / 3600 / 2, 1),
        stpath_gpu_h_2gpus_area_scaled=round(
            total_tissue * (sum(r["stpath"]["total_s"] / r["tissue_area_mm2"] for r in rows) /
                            len(rows)) / 3600 / 2, 1),
        rosie_gpu_h_2gpus_pilot_avg=round(sum(r["rosie"]["total_s"] for r in rows) /
                                          len(rows) * len(cohort) / 3600 / 2, 1),
        rosie_gpu_h_2gpus_area_scaled=round(
            total_tissue * (sum(r["rosie"]["total_s"] / r["tissue_area_mm2"] for r in rows) /
                            len(rows)) / 3600 / 2, 1),
        stpath_storage_GB=round((total_tissue * mean_sp_mm2) *
                                (sum(r["stpath"]["bytes_per_spot"] for r in rows) / len(rows)) / 1e9, 1),
        rosie_storage_GB=round((total_tissue * mean_pa_mm2) *
                               (sum(r["rosie"]["bytes_per_patch"] for r in rows) / len(rows)) / 1e9, 1),
        notes=("Projections scale pilot per-mm2 rates to the cohort's GrandQC tissue "
               "area; pilot slides are the largest tissue per project, so small slides "
               "may have higher per-mm2 overhead and these are lower bounds."),
    )
    out = dict(pilot_slides=rows, projections=proj)
    with open(PILOT / "verify/SUMMARY.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
