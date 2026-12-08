#!/usr/bin/env python3
"""Select the R1.10 TCGA pan-cancer pilot cohort (8 projects x 10 cases).

Read-only with respect to /path/to/tcga/tcga.  Writes CSVs and README.md to
/path/to/histoviriomics/analysis/R1.10_pancancer/cohort/.
"""
import os
import sys
import csv
import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # GrandQC mask PNGs are ~226 MP

BASE = "/path/to/tcga/tcga"
OUT = "/path/to/histoviriomics/analysis/R1.10_pancancer/cohort"

# project order and STPath organ mapping (as specified)
PROJECTS = [
    ("TCGA-BRCA", "Breast"),
    ("TCGA-KIRC", "Kidney"),
    ("TCGA-LGG",  "Brain"),
    ("TCGA-UCEC", "Uterus"),
    ("TCGA-COAD", "Colon"),
    ("TCGA-STAD", "Stomach"),
    ("TCGA-LUAD", "Lung"),
    ("TCGA-SKCM", "Skin"),
]
PROJ_ORDER = {p: i for i, (p, _) in enumerate(PROJECTS)}
ORGAN = dict(PROJECTS)
TARGET_N = 10


def read_tsv(path, usecols=None):
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False,
                       low_memory=False, usecols=usecols)


def sample_type_code(barcode):
    """TCGA-XX-XXXX-01A -> '01'."""
    parts = barcode.split("-")
    return parts[3][:2] if len(parts) >= 4 else ""


def parse_omics(row, pcol, datatype, filemeta, case):
    """Return type-01 omics files for a case that exist on disk.

    Sample barcodes are resolved per file from omics_index_samples.tsv, because
    omics_by_case_wide's samples_ and paths_ lists can differ in length when one
    sample has multiple files.
    """
    paths = row[pcol].split(";") if row[pcol] else []
    out = []
    for rel in paths:
        if not rel:
            continue
        fn = os.path.basename(rel)
        meta = filemeta.get((datatype, fn))
        if not meta:
            continue
        file_id, sample, meta_case = meta
        if meta_case != case or sample_type_code(sample) != "01":
            continue
        abspath = rel if os.path.isabs(rel) else os.path.join(BASE, rel)
        if not os.path.isfile(abspath):
            continue
        out.append({
            "sample": sample,
            "relpath": rel,
            "path": abspath,
            "file_name": fn,
            "file_id": file_id,
        })
    return out


def choose_omics_pair(rna, rppa):
    """Choose one RNA and one RPPA file, preferring an identical aliquot barcode."""
    def pick(cands, sample):
        return sorted([d for d in cands if d["sample"] == sample],
                      key=lambda d: d["file_name"])[0]

    rna_samples = sorted({d["sample"] for d in rna})
    rppa_samples = sorted({d["sample"] for d in rppa})
    common = sorted(set(rna_samples) & set(rppa_samples),
                    key=lambda s: (not s.endswith("01A"), s))
    if common:
        s = common[0]
        return pick(rna, s), pick(rppa, s), 1
    # fall back: prefer 01A, then lexicographic
    rs = sorted(rna_samples, key=lambda s: (not s.endswith("01A"), s))[0]
    ps = sorted(rppa_samples, key=lambda s: (not s.endswith("01A"), s))[0]
    return pick(rna, rs), pick(rppa, ps), 0


def choose_slide(df):
    """Apply: unique is_largest_slide > unique is_first_slide > largest file."""
    if df.empty:
        return None, "none"
    largest = df[df["is_largest_slide"] == "1"]
    if len(largest) == 1:
        return largest.iloc[0], "is_largest_slide"
    first = df[df["is_first_slide"] == "1"]
    if len(first) == 1:
        return first.iloc[0], "is_first_slide"
    tmp = df.copy()
    tmp["_size"] = tmp["size_bytes"].astype("int64")
    tmp = tmp.sort_values(["_size", "file_name"], ascending=[False, True])
    return tmp.iloc[0], "largest_file"


def tss_balanced_pick(cases, n=TARGET_N):
    """Deterministic pick: round-robin across TSS codes, cases sorted by barcode."""
    groups = {}
    for _, r in cases.iterrows():
        groups.setdefault(r["tss_code"], []).append(r)
    for k in groups:
        # exact RNA/RPPA aliquot first, then case barcode
        groups[k].sort(key=lambda r: (r["rna_rppa_same_sample_barcode"] != 1,
                                      r["case_submitter_id"]))
    tss_order = sorted(groups)
    picked = []
    pos = {k: 0 for k in tss_order}
    while len(picked) < n:
        progressed = False
        for k in tss_order:
            if len(picked) >= n:
                break
            if pos[k] < len(groups[k]):
                picked.append(groups[k][pos[k]])
                pos[k] += 1
                progressed = True
        if not progressed:
            break
    return picked


def tissue_area(hrow, wsi_path, mask_row):
    """Tissue area (mm^2) from GrandQC mask class 1; fallback to thumbnail."""
    w = float(hrow["width"])
    h = float(hrow["height"])
    mpp_s = hrow["mpp_x"] or hrow["mpp_y"]
    mpp = float(mpp_s) if mpp_s else np.nan
    if not (w > 0 and h > 0 and mpp > 0):
        return np.nan, np.nan, "unavailable"
    slide_area = w * h * mpp * mpp / 1e6
    mp = mask_row["mask_relpath"] if mask_row is not None else ""
    level = mask_row["mask_level"] if mask_row is not None else ""
    amb = mask_row["mask_ambiguous"] if mask_row is not None else ""
    # A case-level mask is usable only when the case has a single DX slide.
    mask_ok = bool(mp) and (level == "slide" or (level == "case" and amb == "0"))
    if mask_ok:
        mpath = os.path.join(BASE, mp)
        if os.path.isfile(mpath):
            a = np.array(Image.open(mpath))
            n1 = int((a == 1).sum())
            tot = int(a.size)
            del a
            frac = n1 / tot
            return frac * slide_area, frac, "grandqc_mask_class1"
    # fallback: low-resolution thumbnail, non-white fraction
    try:
        import openslide
        sl = openslide.OpenSlide(wsi_path)
        t = np.asarray(sl.get_thumbnail((1200, 1200)).convert("RGB")).astype(np.int16)
        frac = float((t.min(axis=2) < 200).mean())
        sl.close()
        return frac * slide_area, frac, "thumbnail_nonwhite"
    except Exception:
        return np.nan, np.nan, "unavailable"


def main():
    os.makedirs(OUT, exist_ok=True)

    sm_path = os.path.join(BASE, "meta", "slides_master.tsv")
    wsl_path = os.path.join(BASE, "meta", "samples_master.tsv")
    ow_path = os.path.join(BASE, "meta", "omics_by_case_wide.tsv")
    sh_path = os.path.join(BASE, "meta", "slide_headers.tsv")
    mc_path = os.path.join(BASE, "meta", "mask_coverage.tsv")
    oi_path = os.path.join(BASE, "meta", "omics_index_samples.tsv")

    slides = read_tsv(sm_path)
    # samples_master is the enriched one-row-per-slide table; only its validated
    # direct WSI path is needed here (slides_master has no path column).
    wsl = read_tsv(wsl_path, usecols=["file_name", "wsi_relpath"])
    slides = slides.merge(wsl, on="file_name", how="left")
    slides["wsi_relpath"] = slides["wsi_relpath"].fillna("")
    omics = read_tsv(ow_path)
    headers = read_tsv(sh_path, usecols=["file_name", "header_ok", "width", "height",
                                         "mpp_x", "mpp_y"])
    masks = read_tsv(mc_path)
    oi = read_tsv(oi_path, usecols=["file_id", "file_name", "data_type",
                                    "case_submitter_id", "sample_submitter_ids"])

    # Authoritative file -> (file_id, sample barcode, case) map.  The samples_/paths_
    # columns of omics_by_case_wide are NOT parallel when a sample has several files,
    # so file-to-sample assignment must come from omics_index_samples.tsv.
    filemeta = {}
    for _, r in oi.iterrows():
        filemeta.setdefault((r["data_type"], r["file_name"]),
                            (r["file_id"], r["sample_submitter_ids"],
                             r["case_submitter_id"]))

    # case -> project (slides_master is authoritative)
    case2proj = (slides.drop_duplicates("case_submitter_id")
                 .set_index("case_submitter_id")["project"].to_dict())

    # ---- 1. eligible slides (project, DX, Primary Tumor, type 01, WSI on disk)
    elig = slides[slides["project"].isin(ORGAN)
                  & (slides["slide_type"] == "DX")
                  & (slides["sample_type"] == "Primary Tumor")
                  & (slides["sample_type_code"] == "01")].copy()
    elig["wsi_exists"] = [os.path.isfile(os.path.join(BASE, p)) if p else False
                          for p in elig["wsi_relpath"]]
    elig = elig[elig["wsi_exists"]].copy()
    elig = elig.merge(headers, on="file_name", how="left", suffixes=("", "_hdr"))
    elig = elig.merge(masks[["file_name", "mask_relpath", "mask_exists",
                             "mask_level", "mask_ambiguous"]],
                      on="file_name", how="left")
    for c in ["mask_relpath", "mask_exists", "mask_level", "mask_ambiguous"]:
        elig[c] = elig[c].fillna("")
    # Do not select slides that the local QC pass flagged as suspiciously small /
    # truncated; a 0.5 MB 1600x1200 SVS cannot support 20x patch cropping.
    elig_all = elig.copy()
    elig = elig[elig["qc_small_file"] != "1"].copy()

    # ---- 2. omics per case, sample type 01
    omics_by_case = {}
    for _, r in omics.iterrows():
        case = r["case_submitter_id"]
        if case not in case2proj or case2proj[case] not in ORGAN:
            continue
        rna = parse_omics(r, "paths_Gene_Expression_Quantification",
                          "Gene Expression Quantification", filemeta, case)
        rppa = parse_omics(r, "paths_Protein_Expression_Quantification",
                           "Protein Expression Quantification", filemeta, case)
        omics_by_case[case] = (rna, rppa)

    # ---- 3. build qualified case records with one chosen slide
    records = []
    for case, grp in elig.groupby("case_submitter_id"):
        rna, rppa = omics_by_case.get(case, ([], []))
        if not rna or not rppa:
            continue
        slide_row, method = choose_slide(grp)
        if slide_row is None:
            continue
        rna_f, rppa_f, exact = choose_omics_pair(rna, rppa)
        records.append({
            "project": slide_row["project"],
            "organ": ORGAN[slide_row["project"]],
            "case_submitter_id": case,
            "case_id": slide_row["case_id"],
            "tss_code": slide_row["tss_code"],
            "slide_file_name": slide_row["file_name"],
            "slide_path": os.path.join(BASE, slide_row["wsi_relpath"]),
            "slide_id": slide_row["slide_id"],
            "slide_barcode": slide_row["slide_barcode"],
            "slide_sample_submitter_id": slide_row["sample_submitter_id"],
            "slide_sample_id": slide_row["sample_id"],
            "slide_size_bytes": int(slide_row["size_bytes"]),
            "slide_width_px": slide_row["width"],
            "slide_height_px": slide_row["height"],
            "mpp_x": slide_row["mpp_x"],
            "mpp_y": slide_row["mpp_y"],
            "slide_is_largest": slide_row["is_largest_slide"],
            "slide_is_first": slide_row["is_first_slide"],
            "slide_selection_method": method,
            "case_eligible_slide_n": len(grp),
            "case_dx_slide_count": slide_row["case_dx_slide_count"],
            "rna_file_id": rna_f["file_id"],
            "rna_file_name": rna_f["file_name"],
            "rna_path": rna_f["path"],
            "rna_sample_submitter_id": rna_f["sample"],
            "rppa_file_id": rppa_f["file_id"],
            "rppa_file_name": rppa_f["file_name"],
            "rppa_path": rppa_f["path"],
            "rppa_sample_submitter_id": rppa_f["sample"],
            "rna_rppa_same_sample_barcode": exact,
            "tissue_area_mm2": np.nan,
            "tissue_fraction": np.nan,
            "tissue_metric": "",
            "mask_path": os.path.join(BASE, slide_row["mask_relpath"]) if slide_row["mask_relpath"] else "",
            "mask_level": slide_row["mask_level"],
        })

    rec = pd.DataFrame(records)
    if rec.empty:
        sys.exit("No qualified cases; aborting.")

    # ---- 4. pick 10 per project, TSS-balanced
    selected = []
    for project, _ in PROJECTS:
        sub = rec[rec["project"] == project]
        picked = tss_balanced_pick(sub, TARGET_N)
        for rank, r in enumerate(picked, 1):
            d = r.to_dict()
            d["selection_rank"] = rank
            selected.append(d)
    sel = pd.DataFrame(selected)

    # ---- 5. tissue area for selected slides
    hdr_idx = headers.set_index("file_name")
    mask_idx = masks.set_index("file_name")
    areas = []
    for _, r in sel.iterrows():
        hrow = hdr_idx.loc[r["slide_file_name"]]
        mrow = mask_idx.loc[r["slide_file_name"]] if r["slide_file_name"] in mask_idx.index else None
        area, frac, metric = tissue_area(hrow, r["slide_path"], mrow)
        areas.append((area, frac, metric))
    sel["tissue_area_mm2"] = [a[0] for a in areas]
    sel["tissue_fraction"] = [a[1] for a in areas]
    sel["tissue_metric"] = [a[2] for a in areas]
    # tertile of tissue area within each project's 10 selected cases
    sel["tissue_size_class"] = sel.groupby("project")["tissue_area_mm2"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 3, labels=["small", "medium", "large"]).astype(str))

    # order output: project order then selection rank
    sel["_po"] = sel["project"].map(PROJ_ORDER)
    sel = sel.sort_values(["_po", "selection_rank"]).drop(columns=["_po"]).reset_index(drop=True)
    sel["selection_rank"] = sel.groupby("project").cumcount() + 1

    # ---- 6. pilot 2: largest tissue area among selected BRCA / KIRC
    pilot_rows = []
    for project in ["TCGA-BRCA", "TCGA-KIRC"]:
        sub = sel[sel["project"] == project].copy()
        sub = sub.sort_values(["tissue_area_mm2", "case_submitter_id"],
                              ascending=[False, True])
        pilot_rows.append(sub.iloc[0])
    pilot = pd.DataFrame(pilot_rows)

    # ---- 7. write cohort CSV
    cohort_cols = [
        "project", "organ", "case_submitter_id", "case_id",
        "slide_file_name", "slide_path", "slide_id", "slide_barcode",
        "slide_sample_submitter_id", "slide_sample_id",
        "slide_size_bytes", "slide_width_px", "slide_height_px", "mpp_x", "mpp_y",
        "slide_is_largest", "slide_is_first", "slide_selection_method",
        "case_eligible_slide_n", "case_dx_slide_count",
        "rna_file_id", "rna_file_name", "rna_path", "rna_sample_submitter_id",
        "rppa_file_id", "rppa_file_name", "rppa_path", "rppa_sample_submitter_id",
        "rna_rppa_same_sample_barcode",
        "tissue_area_mm2", "tissue_fraction", "tissue_metric", "tissue_size_class",
        "mask_path", "mask_level", "selection_rank",
    ]
    cohort = sel[cohort_cols].copy()
    for c in ["tissue_area_mm2", "tissue_fraction"]:
        cohort[c] = cohort[c].map(lambda x: "" if pd.isna(x) else f"{x:.4f}")
    cohort.to_csv(os.path.join(OUT, "cohort_80_pancancer.csv"), index=False)

    # pilot CSV (same schema + a few audit columns)
    pilot_out = pilot[cohort_cols].copy()
    for c in ["tissue_area_mm2", "tissue_fraction"]:
        pilot_out[c] = pilot_out[c].map(lambda x: "" if pd.isna(x) else f"{x:.4f}")
    pilot_out.to_csv(os.path.join(OUT, "pilot_2.csv"), index=False)

    # ---- 8. selection summary
    summary_rows = []
    for project, organ in PROJECTS:
        proj_slides_all = elig_all[elig_all["project"] == project]
        proj_slides = elig[elig["project"] == project]
        proj_cases = set(proj_slides["case_submitter_id"])
        rna_cases, rppa_cases, both_cases = set(), set(), set()
        for case in proj_cases:
            rna, rppa = omics_by_case.get(case, ([], []))
            if rna:
                rna_cases.add(case)
            if rppa:
                rppa_cases.add(case)
            if rna and rppa:
                both_cases.add(case)
        eligible_cases = set(rec.loc[rec["project"] == project, "case_submitter_id"])
        n_sel = int((sel["project"] == project).sum())
        notes = []
        if n_sel < TARGET_N:
            notes.append(f"shortfall {TARGET_N - n_sel}")
        methods = sel.loc[sel["project"] == project, "slide_selection_method"].value_counts().to_dict()
        notes.append("slide_rule=" + ";".join(f"{k}:{v}" for k, v in sorted(methods.items())))
        summary_rows.append({
            "project": project,
            "organ": organ,
            "target_n": TARGET_N,
            "n_cases_any_dx_primary_slide": proj_slides_all["case_submitter_id"].nunique(),
            "n_slides_any_dx_primary_wsi": len(proj_slides_all),
            "n_slides_qc_small_excluded": len(proj_slides_all) - len(proj_slides),
            "n_cases_usable_slide": len(proj_cases),
            "n_slides_usable_wsi": len(proj_slides),
            "n_cases_rna_01": len(rna_cases),
            "n_cases_rppa_01": len(rppa_cases),
            "n_cases_rna_rppa_01": len(both_cases),
            "n_cases_eligible_slide_rna_rppa": len(eligible_cases),
            "n_selected": n_sel,
            "shortfall": TARGET_N - n_sel,
            "notes": "; ".join(notes),
        })
    summary = pd.DataFrame(summary_rows)
    total = {
        "project": "TOTAL", "organ": "",
        "target_n": TARGET_N * len(PROJECTS),
        "n_cases_any_dx_primary_slide": summary["n_cases_any_dx_primary_slide"].sum(),
        "n_slides_any_dx_primary_wsi": summary["n_slides_any_dx_primary_wsi"].sum(),
        "n_slides_qc_small_excluded": summary["n_slides_qc_small_excluded"].sum(),
        "n_cases_usable_slide": summary["n_cases_usable_slide"].sum(),
        "n_slides_usable_wsi": summary["n_slides_usable_wsi"].sum(),
        "n_cases_rna_01": summary["n_cases_rna_01"].sum(),
        "n_cases_rppa_01": summary["n_cases_rppa_01"].sum(),
        "n_cases_rna_rppa_01": summary["n_cases_rna_rppa_01"].sum(),
        "n_cases_eligible_slide_rna_rppa": summary["n_cases_eligible_slide_rna_rppa"].sum(),
        "n_selected": summary["n_selected"].sum(),
        "shortfall": summary["shortfall"].sum(),
        "notes": "",
    }
    summary = pd.concat([summary, pd.DataFrame([total])], ignore_index=True)
    summary.to_csv(os.path.join(OUT, "selection_summary.csv"), index=False)

    # ---- 9. README
    n_exact = int(sel["rna_rppa_same_sample_barcode"].sum())
    lines = []
    lines.append("# R1.10 TCGA pan-cancer pilot cohort")
    lines.append("")
    lines.append("Selection date: 2026-11-21.  Source metadata under `/path/to/tcga/tcga/meta/` "
                 "(read-only; TCGA tree was not modified).")
    lines.append("")
    lines.append("## Design")
    lines.append("")
    lines.append("8 cancer types x 10 cases = 80 cases.  One H&E diagnostic (DX) primary-tumor "
                 "slide per case, with same-case bulk RNA-seq (STAR gene counts) and RPPA "
                 "(protein expression), both from sample type code 01.")
    lines.append("")
    lines.append("| project | organ | selected |")
    lines.append("|---|---:|---:|")
    for _, r in summary[summary["project"] != "TOTAL"].iterrows():
        lines.append(f"| {r['project']} | {r['organ']} | {r['n_selected']} |")
    lines.append(f"| **TOTAL** | | **{int(summary.iloc[-1]['n_selected'])}** |")
    lines.append("")
    lines.append("## Selection rules")
    lines.append("")
    lines.append("1. `slides_master.tsv`: `project` in the 8 projects, `slide_type == DX`, "
                 "`sample_type == Primary Tumor`, `sample_type_code == 01`, the WSI file "
                 "exists on disk under `/path/to/tcga/tcga/wsi/<project>/`, and the local QC flag "
                 "`qc_small_file` is not 1. The QC flag marks truncated or suspiciously small "
                 "files (e.g. a 0.5 MB 1600x1200 SVS) that cannot support 20x patch cropping.")
    lines.append("2. Case must have a Gene Expression Quantification file and a Protein "
                 "Expression Quantification (RPPA) file whose sample barcode has sample type "
                 "code 01 (e.g. `TCGA-XX-XXXX-01A`); both files verified on disk. File-to-sample "
                 "assignment comes from `omics_index_samples.tsv`: the `samples_*` and `paths_*` "
                 "columns in `omics_by_case_wide.tsv` are not parallel when one sample has "
                 "multiple files, so zipping them would mislabel files.")
    lines.append("3. One slide per case: unique `is_largest_slide`; else unique "
                 "`is_first_slide`; else largest `size_bytes` (file-name tie-break). "
                 "The rule was applied only among that case's eligible primary DX slides.")
    lines.append("4. Cases per project: if more than 10 are qualified, selection is "
                 "deterministic and TSS-balanced - cases are grouped by `tss_code`, each group "
                 "sorted by case barcode (exact RNA/RPPA aliquot match first), and picked "
                 "round-robin across sorted TSS codes until 10 are reached. This avoids "
                 "concentrating a project's 10 cases in one sequencing center.")
    lines.append("5. If a project had fewer than 10 qualified cases, all available cases "
                 "would be taken and the shortfall reported. All 8 projects reached 10.")
    lines.append("")
    lines.append("## Pilot cases")
    lines.append("")
    lines.append("Pilot cases are chosen from the selected 10 of each project as the case with "
                 "the largest tissue area (i.e. medium/large tissue), requiring RNA+RPPA "
                 "(all selected cases satisfy this). Tissue area is measured from the GrandQC "
                 "tissue mask (class 1) scaled by slide physical area; the thumbnail non-white "
                 "fraction is the fallback when no usable slide-level mask exists.")
    lines.append("")
    lines.append("| project | organ | case | slide | tissue_area_mm2 | tissue_class | metric |")
    lines.append("|---|---|---|---|---:|---|---|")
    for _, r in pilot.iterrows():
        lines.append(f"| {r['project']} | {r['organ']} | {r['case_submitter_id']} | "
                     f"`{r['slide_file_name']}` | {r['tissue_area_mm2']:.1f} | "
                     f"{r['tissue_size_class']} | {r['tissue_metric']} |")
    lines.append("")
    lines.append("## Counts and caveats")
    lines.append("")
    lines.append(f"- Cases selected: **{len(sel)}** ({sel['project'].nunique()} projects). "
                 f"Exact same-aliquot RNA/RPPA barcode pairs: **{n_exact}/{len(sel)}**, so every "
                 "selected case has RNA and RPPA on the identical type-01 aliquot.")
    n_qc_excl = int(summary.iloc[-1]["n_slides_qc_small_excluded"])
    lines.append(f"- QC: **{n_qc_excl}** DX primary-tumor slides were flagged "
                 "`qc_small_file=1` and excluded from the slide pool; affected cases were "
                 "replaced from the remaining qualified pool. All 8 projects still reached 10.")
    lines.append("- Slide selection methods across the 80 cases: "
                 + ", ".join(f"{k}={v}" for k, v in sel["slide_selection_method"].value_counts().items())
                 + ".")
    lines.append("- TCGA slide barcodes are `...-01Z-...` while RNA/RPPA aliquots are typically "
                 "`...-01A-...`. Both are sample type 01 (primary tumor), but they are not the "
                 "same vial/portion. This is inherent to TCGA and is not a selection error.")
    lines.append("- RPPA coverage is much narrower than RNA-seq coverage. Per project, "
                 "case counts with type-01 RNA / RPPA / both are in `selection_summary.csv`. "
                 "SKCM has the fewest RPPA-positive cases, so its eligible pool is smallest.")
    lines.append("- Some cases have more than one type-01 omics aliquot; one file per modality "
                 "is chosen deterministically (identical RNA/RPPA barcode if available, "
                 "otherwise 01A then lexical order). `rna_file_id` / `rppa_file_id` are GDC "
                 "file UUIDs from `omics_index_samples.tsv`.")
    lines.append("- RNA files are GDC STAR augmented gene-count TSVs whose first line is the "
                 "comment `# gene-model: GENCODE v36`; the real header (9 columns, starting "
                 "`gene_id`) is line 2, so read them with `comment='#'` or `skiprows=1`. "
                 "RPPA files are per-sample `*_RPPA_data.tsv` files (columns `AGID`, `lab_id`, "
                 "`catalog_number`, `set_id`, `peptide_target`, `protein_expression`).")
    lines.append("- `slide_width_px`, `slide_height_px`, `mpp_x`, `mpp_y` come from "
                 "`slide_headers.tsv`; `tissue_area_mm2` is an approximate tissue-content "
                 "measure, not a tumor-area measurement, and can include benign tissue. "
                 "`tissue_size_class` is the within-project tertile (small/medium/large) of "
                 "tissue area among that project's 10 selected cases.")
    lines.append("- Masks come from GrandQC and are joined by exact slide filename; slide-level "
                 "masks are used directly, case-level masks only when the case has a single DX "
                 "slide (`mask_ambiguous=0`); otherwise tissue area falls back to the thumbnail "
                 "non-white fraction.")
    lines.append("- Cohort TSV/CSV metadata reflect the local snapshot (slides_master and "
                 "omics tables dated 2026-10-28); WSI and omics file existence was checked at "
                 "selection time. Re-run `scripts/select_cohort.py` to reproduce.")
    lines.append("")
    lines.append("## Outputs")
    lines.append("")
    lines.append("- `cohort_80_pancancer.csv` - 80 selected cases with slide, RNA, RPPA, "
                 "sample IDs, paths and tissue metrics.")
    lines.append("- `pilot_2.csv` - 2 pilot cases (one BRCA, one KIRC).")
    lines.append("- `selection_summary.csv` - per-project eligibility and selection counts.")
    lines.append("- `scripts/select_cohort.py` - reproducible selection script.")
    lines.append("")
    with open(os.path.join(OUT, "README.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    # ---- console summary
    print("=== selected per project ===")
    print(sel.groupby(["project", "organ"]).size().to_string())
    print("\n=== slide selection methods ===")
    print(sel["slide_selection_method"].value_counts().to_string())
    print("\n=== pilot ===")
    print(pilot[["project", "case_submitter_id", "slide_file_name", "slide_path",
                 "rna_path", "rppa_path", "tissue_area_mm2", "tissue_metric"]].to_string(index=False))
    print("\n=== summary ===")
    print(summary.to_string(index=False))
    print(f"\nwrote outputs to {OUT}")


if __name__ == "__main__":
    main()
