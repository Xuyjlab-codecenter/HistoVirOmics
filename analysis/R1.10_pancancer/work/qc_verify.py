#!/usr/bin/env python3
"""Verify R1.10 pan-cancer 80-slide production: crops, STPath, ROSIE."""
import csv, json, os, glob, math, sys, time
import numpy as np

ROOT = "/path/to/histoviriomics/analysis/R1.10_pancancer"
CANON_CHANNELS = ['DAPI','CD45','CD68','CD14','PD1','FoxP3','CD8','HLA-DR','PanCK','CD3e',
 'CD4','aSMA','CD31','Vimentin','CD45RO','Ki67','CD20','CD11c','Podoplanin','PDL1',
 'GranzymeB','CD38','CD141','CD21','CD163','BCL2','LAG3','EpCAM','CD44','ICOS',
 'GATA3','Gal3','CD39','CD34','TIGIT','ECad','CD40','VISTA','HLA-A','MPO','PCNA',
 'ATM','TP63','IFNg','Keratin8/18','IDO1','CD79a','HLA-E','CollagenIV','CD66']
EXPECTED_GENES = 15414
MPP_LO, MPP_HI = 0.40, 0.60


def read_cohort():
    with open(os.path.join(ROOT, "cohort/cohort_80_adapter.csv")) as f:
        return list(csv.DictReader(f))


def add_issue(issues, sid, stage, check, detail=""):
    issues.append({"slide_submitter_id": sid, "stage": stage, "check": check, "detail": detail})


def add_warning(warnings, sid, stage, check, detail=""):
    warnings.append({"slide_submitter_id": sid, "stage": stage, "check": check, "detail": detail})


def main():
    t0 = time.time()
    calls = read_cohort()
    calls_by_slide = {r["slide_submitter_id"]: r for r in calls}
    crop_all = json.load(open(os.path.join(ROOT, "tissue_crops/crop_meta_all.json")))
    crop_all_by = {m["slide_submitter_id"]: m for m in crop_all}

    issues = []
    warnings = []
    slide_records = []
    stpath_gene_lists = {}
    canonical_genes = None

    # QC table
    qc_rows = list(csv.DictReader(open(os.path.join(ROOT, "qc_pancancer_80.csv"))))
    qc_by = {}
    for r in qc_rows:
        qc_by.setdefault(r["slide_submitter_id"], {})[r["stage"]] = r

    for r in calls:
        sid = r["slide_submitter_id"]
        project = r["project"]
        organ = r["organ"]
        exp_cancer = project.split("-")[-1]
        rec = {"slide_submitter_id": sid, "case_submitter_id": r["case_submitter_id"],
               "project": project, "organ": organ, "n_crops": 0, "n_stpath_spots": 0,
               "n_stpath_genes": 0, "n_rosie_patches": 0, "n_rosie_channels": 0,
               "comp_id": None, "stpath_ok": False, "rosie_ok": False, "crop_ok": False,
               "mpp": None, "status": "FAIL"}

        # ---------------- crop meta ----------------
        cpath = os.path.join(ROOT, "tissue_crops/crops", sid, "crop_meta.json")
        if not os.path.exists(cpath):
            add_issue(issues, sid, "crop", "meta_missing", cpath)
            slide_records.append(rec)
            continue
        cm = json.load(open(cpath))
        rec["n_crops"] = cm.get("n_crops", 0)
        # top-level identity
        for key, exp in [("slide_submitter_id", sid), ("case_submitter_id", r["case_submitter_id"]),
                         ("project", project), ("organ", organ)]:
            if cm.get(key) != exp:
                add_issue(issues, sid, "crop", f"meta_{key}", f"{cm.get(key)!r} != {exp!r}")
        # crop_meta_all consistency
        if sid not in crop_all_by:
            add_issue(issues, sid, "crop", "not_in_crop_meta_all")
        else:
            am = crop_all_by[sid]
            for key in ["project", "organ", "n_crops", "slide_dimensions", "level0_microns_per_pixel"]:
                if am.get(key) != cm.get(key):
                    add_issue(issues, sid, "crop", f"crop_meta_all_{key}", f"{am.get(key)!r} != {cm.get(key)!r}")
        if cm.get("n_crops", 0) < 1:
            add_issue(issues, sid, "crop", "n_crops_zero")
        crops = cm.get("crops", [])
        kept = [c for c in cm.get("components", []) if c.get("kept")]
        if cm.get("n_crops") != len(crops):
            add_issue(issues, sid, "crop", "n_crops_vs_crops", f"{cm.get('n_crops')} vs {len(crops)}")
        if cm.get("n_crops") != len(kept):
            add_issue(issues, sid, "crop", "n_crops_vs_kept_components", f"{cm.get('n_crops')} vs {len(kept)}")
        W, H = cm.get("slide_dimensions", [0, 0])
        l0mpp = cm.get("level0_microns_per_pixel", [None])[0]
        crop_ok = True
        cmpp = None
        for c in crops:
            cid = c.get("component_id")
            rec["mpp"] = c.get("microns_per_pixel")
            cmpp = c.get("microns_per_pixel")
            if not (MPP_LO <= c.get("microns_per_pixel", 0) <= MPP_HI):
                add_issue(issues, sid, "crop", "crop_mpp_out_of_range", f"comp{cid}={c.get('microns_per_pixel')}")
                crop_ok = False
            ds = c.get("downsample_from_level0")
            if ds and abs(c.get("microns_per_pixel", 0) - ds * l0mpp) > 1e-6:
                add_issue(issues, sid, "crop", "mpp_vs_downsample", f"comp{cid} mpp={c.get('microns_per_pixel')} ds={ds} l0={l0mpp}")
            if ds not in (1, 2):
                add_issue(issues, sid, "crop", "unexpected_downsample", f"comp{cid} ds={ds}")
            elif ds == 1:
                add_warning(warnings, sid, "crop", "downsample_1_native_mpp",
                            f"comp{cid} mpp={c.get('microns_per_pixel')} (level0)")
            x0, y0, w, h = c.get("x0"), c.get("y0"), c.get("width"), c.get("height")
            if min(x0, y0) < 0 or x0 + w > W or y0 + h > H:
                add_issue(issues, sid, "crop", "crop_bounds_level0",
                          f"comp{cid} box=({x0},{y0},{w},{h}) slide=({W},{H})")
                crop_ok = False
            sw, sh = c.get("saved_width"), c.get("saved_height")
            if sw != math.ceil(w / ds) or sh != math.ceil(h / ds):
                add_issue(issues, sid, "crop", "saved_dims_mismatch",
                          f"comp{cid} saved=({sw},{sh}) expected=({math.ceil(w/ds)},{math.ceil(h/ds)})")
                crop_ok = False
            for fkind in ["file", "preview", "mask_file"]:
                fp = c.get(fkind)
                if not fp or not os.path.exists(os.path.join(ROOT, "tissue_crops", fp)):
                    add_issue(issues, sid, "crop", f"{fkind}_missing", str(fp))
                    crop_ok = False
            tf = c.get("tissue_fraction", -1)
            if not (0 <= tf <= 1):
                add_issue(issues, sid, "crop", "tissue_fraction_range", str(tf))
        rec["crop_ok"] = crop_ok and cm.get("n_crops", 0) >= 1

        # ---------------- component selection ----------------
        sdirs = [d for d in glob.glob(os.path.join(ROOT, "stpath/results", sid, "comp*")) if os.path.isdir(d)]
        rdirs = [d for d in glob.glob(os.path.join(ROOT, "rosie/results", sid, "comp*")) if os.path.isdir(d)]
        if len(sdirs) != 1:
            add_issue(issues, sid, "stpath", "comp_dir_count", str(len(sdirs)))
        if len(rdirs) != 1:
            add_issue(issues, sid, "rosie", "comp_dir_count", str(len(rdirs)))
        if not sdirs or not rdirs:
            slide_records.append(rec)
            continue
        scomp = int(os.path.basename(sdirs[0])[4:])
        rcomp = int(os.path.basename(rdirs[0])[4:])
        rec["comp_id"] = scomp
        if scomp != rcomp:
            add_issue(issues, sid, "cross", "stpath_rosie_comp_mismatch", f"{scomp} vs {rcomp}")
        if crops:
            best = max(crops, key=lambda c: c.get("tissue_area_mm2", 0))
            if scomp != best.get("component_id"):
                add_issue(issues, sid, "cross", "comp_not_largest_tissue",
                          f"selected={scomp} largest_tissue={best.get('component_id')}")
            sel = [c for c in crops if c.get("component_id") == scomp]
            if not sel:
                add_issue(issues, sid, "cross", "selected_comp_not_a_crop", str(scomp))
                slide_records.append(rec)
                continue
            sel = sel[0]
        else:
            slide_records.append(rec)
            continue

        # ---------------- STPath ----------------
        sm_path = os.path.join(sdirs[0], "metrics.json")
        if not os.path.exists(sm_path):
            add_issue(issues, sid, "stpath", "metrics_missing")
        else:
            sm = json.load(open(sm_path))
            rec["n_stpath_spots"] = sm.get("n_spots", 0)
            rec["n_stpath_genes"] = sm.get("n_genes", 0)
            for key, exp in [("slide_id", sid), ("component_id", scomp), ("project", project),
                             ("cancer_type", exp_cancer)]:
                if sm.get(key) != exp:
                    add_issue(issues, sid, "stpath", f"meta_{key}", f"{sm.get(key)!r} != {exp!r}")
            if sm.get("organ") != organ:
                if str(sm.get("organ", "")).strip().lower() == organ.strip().lower():
                    add_warning(warnings, sid, "stpath", "meta_organ_case",
                                f"{sm.get('organ')!r} vs {organ!r}")
                else:
                    add_issue(issues, sid, "stpath", "meta_organ", f"{sm.get('organ')!r} != {organ!r}")
            if sm.get("n_spots", 0) <= 0:
                add_issue(issues, sid, "stpath", "n_spots_zero")
            if sm.get("n_genes") != EXPECTED_GENES:
                add_issue(issues, sid, "stpath", "n_genes", str(sm.get("n_genes")))
            if sm.get("shape") != [sm.get("n_spots"), sm.get("n_genes")]:
                add_issue(issues, sid, "stpath", "shape_mismatch", str(sm.get("shape")))
            for key in ["nan_count", "inf_count", "n_nonfinite"]:
                if sm.get(key, None) != 0:
                    add_issue(issues, sid, "stpath", key, str(sm.get(key)))
            if abs(sm.get("crop_mpp", -1) - sel.get("microns_per_pixel", -2)) > 1e-9:
                add_issue(issues, sid, "stpath", "crop_mpp_vs_crop_meta",
                          f"{sm.get('crop_mpp')} vs {sel.get('microns_per_pixel')}")
            if abs(sm.get("level0_mpp", -1) - l0mpp) > 1e-9:
                add_issue(issues, sid, "stpath", "level0_mpp_vs_crop_meta",
                          f"{sm.get('level0_mpp')} vs {l0mpp}")
            if sm.get("crop_size") != [sel.get("saved_width"), sel.get("saved_height")]:
                add_issue(issues, sid, "stpath", "crop_size_vs_crop_meta",
                          f"{sm.get('crop_size')} vs {[sel.get('saved_width'), sel.get('saved_height')]}")
            if sm.get("crop_level0_x0y0") != [sel.get("x0"), sel.get("y0")]:
                add_issue(issues, sid, "stpath", "crop_origin_vs_crop_meta",
                          f"{sm.get('crop_level0_x0y0')} vs {[sel.get('x0'), sel.get('y0')]}")
            # bounds from metrics (compared against npz below too)
            csz = sm.get("crop_size", [0, 0]); oxy = sm.get("crop_level0_x0y0", [0, 0])
            ds_sel = sel.get("downsample_from_level0", 2)
            cmin = sm.get("coords_crop_min", [-1, -1]); cmax = sm.get("coords_crop_max", [1e18, 1e18])
            if min(cmin) < 0 or cmax[0] > csz[0] or cmax[1] > csz[1]:
                add_issue(issues, sid, "stpath", "coords_crop_bounds", f"min={cmin} max={cmax} crop={csz}")
            lmin = sm.get("coords_level0_min", [-1, -1]); lmax = sm.get("coords_level0_max", [1e18, 1e18])
            if lmin[0] < oxy[0] or lmin[1] < oxy[1] or lmax[0] > oxy[0] + csz[0]*ds_sel or lmax[1] > oxy[1] + csz[1]*ds_sel:
                add_issue(issues, sid, "stpath", "coords_level0_bounds", f"min={lmin} max={lmax} origin={oxy} crop={csz}")
            if lmax[0] > W or lmax[1] > H:
                add_issue(issues, sid, "stpath", "coords_level0_vs_slide", f"max={lmax} slide=({W},{H})")

            npz_path = os.path.join(sdirs[0], "pred_gene_expression.npz")
            if not os.path.exists(npz_path):
                add_issue(issues, sid, "stpath", "npz_missing")
            else:
                z = np.load(npz_path, allow_pickle=False)
                X = z["X"]; genes = z["genes"]; cc = z["coords_crop"]; cl = z["coords_level0"]
                nz = z["spot_ids"]
                if X.shape != (sm.get("n_spots"), EXPECTED_GENES):
                    add_issue(issues, sid, "stpath", "npz_X_shape", str(X.shape))
                if len(genes) != EXPECTED_GENES or len(set(genes.tolist())) != EXPECTED_GENES:
                    add_issue(issues, sid, "stpath", "npz_genes", f"n={len(genes)} unique={len(set(genes.tolist()))}")
                bad = int(np.size(X) - np.count_nonzero(np.isfinite(X)))
                if bad:
                    add_issue(issues, sid, "stpath", "npz_nonfinite_values", str(bad))
                if len(nz) != sm.get("n_spots"):
                    add_issue(issues, sid, "stpath", "spot_ids_len", str(len(nz)))
                if cc.shape != (sm.get("n_spots"), 2) or cl.shape != (sm.get("n_spots"), 2):
                    add_issue(issues, sid, "stpath", "npz_coords_shape", f"{cc.shape},{cl.shape}")
                else:
                    if (cc < -1e-6).any() or (cc[:, 0] > csz[0] + 1e-6).any() or (cc[:, 1] > csz[1] + 1e-6).any():
                        add_issue(issues, sid, "stpath", "npz_coords_crop_bounds",
                                  f"min={cc.min(0).tolist()} max={cc.max(0).tolist()}")
                    pred_l0 = cc * ds_sel + np.array(oxy, dtype=cc.dtype)
                    dev = np.abs(pred_l0 - cl).max()
                    if dev > 1.0:
                        add_issue(issues, sid, "stpath", "npz_level0_relation", f"maxdev={dev}")
                    if (cl[:, 0] > W).any() or (cl[:, 1] > H).any() or (cl < 0).any():
                        add_issue(issues, sid, "stpath", "npz_coords_level0_vs_slide")
                gl = genes.tolist()
                if canonical_genes is None:
                    canonical_genes = gl
                elif gl != canonical_genes:
                    add_issue(issues, sid, "stpath", "gene_list_differs_from_first_slide")
                stpath_gene_lists[sid] = gl
            spots_csv = os.path.join(sdirs[0], "spots.csv")
            if os.path.exists(spots_csv):
                with open(spots_csv) as f:
                    n = sum(1 for _ in f) - 1
                if n != sm.get("n_spots"):
                    add_issue(issues, sid, "stpath", "spots_csv_rows", f"{n} vs {sm.get('n_spots')}")
            else:
                add_issue(issues, sid, "stpath", "spots_csv_missing")
            if not any(i["slide_submitter_id"] == sid and i["stage"] == "stpath" for i in issues):
                rec["stpath_ok"] = True

        # ---------------- ROSIE ----------------
        rm_path = os.path.join(rdirs[0], "metrics.json")
        if not os.path.exists(rm_path):
            add_issue(issues, sid, "rosie", "metrics_missing")
        else:
            rm = json.load(open(rm_path))
            rec["n_rosie_patches"] = rm.get("n_patches", 0)
            rec["n_rosie_channels"] = rm.get("n_proteins", 0)
            for key, exp in [("slide_id", sid), ("component_id", rcomp), ("project", project),
                             ("cancer_type", exp_cancer)]:
                if rm.get(key) != exp:
                    add_issue(issues, sid, "rosie", f"meta_{key}", f"{rm.get(key)!r} != {exp!r}")
            if rm.get("organ") != organ:
                if str(rm.get("organ", "")).strip().lower() == organ.strip().lower():
                    add_warning(warnings, sid, "rosie", "meta_organ_case",
                                f"{rm.get('organ')!r} vs {organ!r}")
                else:
                    add_issue(issues, sid, "rosie", "meta_organ", f"{rm.get('organ')!r} != {organ!r}")
            if rm.get("n_patches", 0) <= 0:
                add_issue(issues, sid, "rosie", "n_patches_zero")
            if rm.get("n_proteins") != 50:
                add_issue(issues, sid, "rosie", "n_proteins", str(rm.get("n_proteins")))
            if rm.get("shape") != [rm.get("n_patches"), rm.get("n_proteins")]:
                add_issue(issues, sid, "rosie", "shape_mismatch", str(rm.get("shape")))
            for key in ["nan_count", "inf_count", "n_nonfinite"]:
                if rm.get(key, None) != 0:
                    add_issue(issues, sid, "rosie", key, str(rm.get(key)))
            chans = [p.get("protein") for p in rm.get("per_channel", [])]
            if chans != CANON_CHANNELS:
                add_issue(issues, sid, "rosie", "channel_list", f"n={len(chans)}")
            if abs(rm.get("crop_mpp", -1) - sel.get("microns_per_pixel", -2)) > 1e-9:
                add_issue(issues, sid, "rosie", "crop_mpp_vs_crop_meta",
                          f"{rm.get('crop_mpp')} vs {sel.get('microns_per_pixel')}")
            if rm.get("crop_size") != [sel.get("saved_width"), sel.get("saved_height")]:
                add_issue(issues, sid, "rosie", "crop_size_vs_crop_meta",
                          f"{rm.get('crop_size')} vs {[sel.get('saved_width'), sel.get('saved_height')]}")
            if rm.get("crop_level0_x0y0") != [sel.get("x0"), sel.get("y0")]:
                add_issue(issues, sid, "rosie", "crop_origin_vs_crop_meta")
            csz = rm.get("crop_size", [0, 0]); oxy = rm.get("crop_level0_x0y0", [0, 0])
            ds_sel = sel.get("downsample_from_level0", 2)
            cmin = rm.get("coords_crop_min", [-1, -1]); cmax = rm.get("coords_crop_max", [1e18, 1e18])
            if min(cmin) < 0 or cmax[0] > csz[0] or cmax[1] > csz[1]:
                add_issue(issues, sid, "rosie", "coords_crop_bounds", f"min={cmin} max={cmax} crop={csz}")
            lmin = rm.get("coords_level0_min", [-1, -1]); lmax = rm.get("coords_level0_max", [1e18, 1e18])
            if lmax[0] > W or lmax[1] > H or lmin[0] < oxy[0] or lmin[1] < oxy[1]:
                add_issue(issues, sid, "rosie", "coords_level0_bounds", f"min={lmin} max={lmax}")
            npz_path = os.path.join(rdirs[0], "protein_predictions.npz")
            if not os.path.exists(npz_path):
                add_issue(issues, sid, "rosie", "npz_missing")
            else:
                z = np.load(npz_path, allow_pickle=False)
                X = z["X"]; prot = z["proteins"].tolist(); cc = z["centers_crop"]; cl = z["centers_level0"]
                rows = z["grid_row"]; cols = z["grid_col"]
                if X.shape != (rm.get("n_patches"), 50):
                    add_issue(issues, sid, "rosie", "npz_X_shape", str(X.shape))
                if prot != CANON_CHANNELS:
                    add_issue(issues, sid, "rosie", "npz_channel_list", f"n={len(prot)}")
                bad = int(np.size(X) - np.count_nonzero(np.isfinite(X)))
                if bad:
                    add_issue(issues, sid, "rosie", "npz_nonfinite_values", str(bad))
                if cc.shape != (rm.get("n_patches"), 2) or cl.shape != (rm.get("n_patches"), 2):
                    add_issue(issues, sid, "rosie", "npz_coords_shape")
                else:
                    if (cc < -1e-6).any() or (cc[:, 0] > csz[0] + 1e-6).any() or (cc[:, 1] > csz[1] + 1e-6).any():
                        add_issue(issues, sid, "rosie", "npz_coords_crop_bounds",
                                  f"min={cc.min(0).tolist()} max={cc.max(0).tolist()}")
                    pred_l0 = cc * ds_sel + np.array(oxy, dtype=cc.dtype)
                    dev = np.abs(pred_l0 - cl).max()
                    if dev > 1.0:
                        add_issue(issues, sid, "rosie", "npz_level0_relation", f"maxdev={dev}")
                    if (cl[:, 0] > W).any() or (cl[:, 1] > H).any() or (cl < 0).any():
                        add_issue(issues, sid, "rosie", "npz_coords_level0_vs_slide")
                gs = rm.get("grid_shape")
                if gs is not None:
                    if (rows >= gs[0]).any() or (cols >= gs[1]).any():
                        add_issue(issues, sid, "rosie", "grid_index_bounds")
                grid_path = os.path.join(rdirs[0], "protein_grid.npy")
                if os.path.exists(grid_path):
                    g = np.load(grid_path)
                    if list(g.shape) != [gs[0], gs[1], 50]:
                        add_issue(issues, sid, "rosie", "grid_shape_vs_metrics", str(g.shape))
                else:
                    add_issue(issues, sid, "rosie", "grid_missing")
            csv_path = os.path.join(rdirs[0], "protein_predictions.csv")
            if os.path.exists(csv_path):
                with open(csv_path) as f:
                    hdr = f.readline().rstrip("\n").split(",")
                    n = sum(1 for _ in f)
                if hdr[10:] != CANON_CHANNELS:
                    add_issue(issues, sid, "rosie", "csv_channel_header", str(len(hdr)))
                if n != rm.get("n_patches"):
                    add_issue(issues, sid, "rosie", "csv_rows", f"{n} vs {rm.get('n_patches')}")
            else:
                add_issue(issues, sid, "rosie", "csv_missing")
            if not any(i["slide_submitter_id"] == sid and i["stage"] == "rosie" for i in issues):
                rec["rosie_ok"] = True

        # ---------------- QC table ----------------
        q = qc_by.get(sid, {})
        for stage in ["crop", "stpath", "rosie"]:
            qr = q.get(stage)
            if qr is None:
                add_issue(issues, sid, "qc_table", f"{stage}_row_missing")
            else:
                if qr.get("status") != "ran" or qr.get("returncode") != "0":
                    add_issue(issues, sid, "qc_table", f"{stage}_status", f"{qr.get('status')}/{qr.get('returncode')}")
        if q.get("stpath"):
            for k, v in [("n_spots", rec["n_stpath_spots"]), ("n_genes", rec["n_stpath_genes"])]:
                if str(v) != q["stpath"].get(k):
                    add_issue(issues, sid, "qc_table", f"stpath_{k}", f"{q['stpath'].get(k)} vs {v}")
        if q.get("rosie"):
            for k, v in [("n_patches", rec["n_rosie_patches"]), ("n_proteins", rec["n_rosie_channels"])]:
                if str(v) != q["rosie"].get(k):
                    add_issue(issues, sid, "qc_table", f"rosie_{k}", f"{q['rosie'].get(k)} vs {v}")
        if q.get("crop"):
            if str(rec["n_crops"]) != q["crop"].get("n_crops"):
                add_issue(issues, sid, "qc_table", "crop_n_crops", f"{q['crop'].get('n_crops')} vs {rec['n_crops']}")

        rec["status"] = "PASS" if (rec["crop_ok"] and rec["stpath_ok"] and rec["rosie_ok"]) else "FAIL"
        slide_records.append(rec)

    # failures files
    fail_rows = list(csv.DictReader(open(os.path.join(ROOT, "failures_pancancer_80.csv"))))
    fail_txt = open(os.path.join(ROOT, "failures_pancancer_80.txt")).read().strip()

    summary = {
        "n_slides_cohort": len(calls),
        "n_slide_records": len(slide_records),
        "n_pass": sum(1 for x in slide_records if x["status"] == "PASS"),
        "n_fail": sum(1 for x in slide_records if x["status"] != "PASS"),
        "n_crops_total": sum(x["n_crops"] for x in slide_records),
        "slides_with_multiple_crops": sum(1 for x in slide_records if x["n_crops"] > 1),
        "n_issues": len(issues),
        "n_warnings": len(warnings),
        "warnings_by_check": {},
        "issues_by_stage": {},
        "failures_csv_rows": len(fail_rows),
        "failures_txt": fail_txt,
        "canonical_gene_list_n": len(canonical_genes) if canonical_genes else 0,
        "canonical_gene_list_md5": None,
        "qc_rows": len(qc_rows),
        "runtime_s": round(time.time() - t0, 1),
    }
    import collections
    summary["issues_by_stage"] = dict(collections.Counter(i["stage"] for i in issues))
    summary["warnings_by_check"] = dict(collections.Counter((w["stage"] + ":" + w["check"]) for w in warnings))
    import hashlib
    if canonical_genes:
        summary["canonical_gene_list_md5"] = hashlib.md5("\n".join(canonical_genes).encode()).hexdigest()
    summary["issues"] = issues
    summary["warnings"] = warnings
    summary["slides"] = slide_records

    out_json = os.path.join(ROOT, "work/qc_verify_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=1)
    # per-slide CSV
    cols = ["slide_submitter_id", "case_submitter_id", "project", "organ", "comp_id", "n_crops",
            "mpp", "n_stpath_spots", "n_stpath_genes", "n_rosie_patches", "n_rosie_channels",
            "crop_ok", "stpath_ok", "rosie_ok", "status"]
    with open(os.path.join(ROOT, "work/qc_verify_slides.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for x in slide_records:
            w.writerow(x)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("issues", "slides", "warnings")}, indent=1))
    print("ISSUES:")
    for i in issues[:80]:
        print(i)
    print("total issues", len(issues))


if __name__ == "__main__":
    main()
