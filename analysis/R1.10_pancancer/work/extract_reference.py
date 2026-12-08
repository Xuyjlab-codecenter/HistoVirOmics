#!/usr/bin/env python3
"""Extract bulk RNA (STAR TPM) and RPPA reference matrices for the 80-case cohort.

Outputs under R1.10_pancancer/reference/:
  bulk_rna_80.csv, bulk_rna_80_long.csv, bulk_rna_80_qc.csv
  rppa_80.csv, rppa_80_long.csv, rppa_80_qc.csv
  overlap_summary.csv, overlap_rppa_targets.csv, overlap_rosie_channels.csv
  extraction_summary.json
"""
import csv, glob, json, math, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aliases import ROSIE_ALIASES, RPPA_ALIASES, RPPA_NON_GENE

ROOT = "/path/to/histoviriomics/analysis/R1.10_pancancer"
REF = os.path.join(ROOT, "reference")
os.makedirs(REF, exist_ok=True)
CANON_CHANNELS = ['DAPI','CD45','CD68','CD14','PD1','FoxP3','CD8','HLA-DR','PanCK','CD3e',
 'CD4','aSMA','CD31','Vimentin','CD45RO','Ki67','CD20','CD11c','Podoplanin','PDL1',
 'GranzymeB','CD38','CD141','CD21','CD163','BCL2','LAG3','EpCAM','CD44','ICOS',
 'GATA3','Gal3','CD39','CD34','TIGIT','ECad','CD40','VISTA','HLA-A','MPO','PCNA',
 'ATM','TP63','IFNg','Keratin8/18','IDO1','CD79a','HLA-E','CollagenIV','CD66']


def strip_phospho(t):
    # RPPA phospho targets encode sites as _pS473 / _pT308 / _pS4_S8 etc.
    if "_p" in t:
        return t.split("_p", 1)[0]
    return t


def read_star(path):
    """Return (gene_names, tpm_values, n_dup_rows, n_raw_rows, n_blank_rows)."""
    genes = []
    tpm = []
    n_raw = 0
    n_blank = 0
    with open(path) as f:
        header = None
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.rstrip('\n').split('\t')
            if header is None:
                header = parts
                gi = header.index('gene_name')
                ti = header.index('tpm_unstranded')
                continue
            if len(parts) <= max(gi, ti):
                continue
            n_raw += 1
            name = parts[gi]
            if not name:
                n_blank += 1
                continue
            try:
                v = float(parts[ti]) if parts[ti] not in ('', 'NA') else 0.0
            except ValueError:
                v = 0.0
            genes.append(name)
            tpm.append(v)
    # aggregate duplicate symbols by sum, preserving first-seen order
    order = []
    agg = {}
    n_dup_rows = 0
    for g, v in zip(genes, tpm):
        if g in agg:
            agg[g] += v
            n_dup_rows += 1
        else:
            agg[g] = v
            order.append(g)
    return order, [agg[g] for g in order], n_dup_rows, n_raw, n_blank


def read_rppa(path):
    """Return list of (peptide_target, value, set_id)."""
    out = []
    with open(path) as f:
        for r in csv.DictReader(f, delimiter='\t'):
            t = r['peptide_target'].strip()
            try:
                v = float(r['protein_expression']) if r['protein_expression'] not in ('', 'NA') else None
            except ValueError:
                v = None
            out.append((t, v, r.get('set_id', '')))
    return out


def main():
    with open(os.path.join(ROOT, "cohort/cohort_80_adapter.csv")) as f:
        cohort = list(csv.DictReader(f))
    assert len(cohort) == 80

    # ---------- bulk RNA ----------
    case_genes = []
    case_vals = []
    rna_qc = []
    gene_order = None
    for i, r in enumerate(cohort):
        order, vals, ndup, nraw, nblank = read_star(r['rna_path'])
        if gene_order is None:
            gene_order = order
        elif order != gene_order:
            missing = set(gene_order) - set(order)
            extra = set(order) - set(gene_order)
            raise SystemExit(f"gene list differs for {r['slide_submitter_id']}: missing={len(missing)} extra={len(extra)}")
        lv = [math.log2(v + 1.0) for v in vals]
        case_genes.append(order)
        case_vals.append(lv)
        nz = sum(1 for v in vals if v > 0)
        rna_qc.append({
            "case_submitter_id": r['case_submitter_id'],
            "slide_submitter_id": r['slide_submitter_id'],
            "project": r['project'],
            "rna_sample_submitter_id": r['rna_sample_submitter_id'],
            "rna_file_name": os.path.basename(r['rna_path']),
            "n_gene_rows_raw": nraw,
            "n_blank_name_rows_dropped": nblank,
            "n_unique_genes": len(order),
            "n_duplicate_symbol_rows_collapsed": ndup,
            "n_genes_detected_tpm_gt0": nz,
            "sum_tpm": round(sum(vals), 3),
            "mean_log2_tpm": round(sum(lv) / len(lv), 6),
            "max_log2_tpm": round(max(lv), 6),
            "rna_rppa_same_barcode": r['rna_rppa_same_sample_barcode'],
        })
        if (i + 1) % 10 == 0:
            print(f"RNA {i+1}/80", flush=True)

    genes = gene_order
    n_genes = len(genes)
    with open(os.path.join(REF, "bulk_rna_80.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_submitter_id", "slide_submitter_id", "project"] + genes)
        for r, vals in zip(cohort, case_vals):
            w.writerow([r['case_submitter_id'], r['slide_submitter_id'], r['project']] +
                       [f"{v:.6g}" for v in vals])
    print("wrote bulk_rna_80.csv", flush=True)

    with open(os.path.join(REF, "bulk_rna_80_long.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_submitter_id", "slide_submitter_id", "gene_name", "log2_tpm"])
        for r, vals in zip(cohort, case_vals):
            for g, v in zip(genes, vals):
                w.writerow([r['case_submitter_id'], r['slide_submitter_id'], g, f"{v:.6g}"])
    print("wrote bulk_rna_80_long.csv", flush=True)

    with open(os.path.join(REF, "bulk_rna_80_qc.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rna_qc[0].keys()))
        w.writeheader(); w.writerows(rna_qc)

    # ---------- RPPA ----------
    target_union = set()
    per_sample = []
    for r in cohort:
        rows = read_rppa(r['rppa_path'])
        per_sample.append(rows)
        target_union.update(t for t, _, _ in rows)
    targets = sorted(target_union)
    target_idx = {t: j for j, t in enumerate(targets)}
    rppa_qc = []
    rppa_vals = []
    for r, rows in zip(cohort, per_sample):
        vec = [None] * len(targets)
        set_ids = set()
        for t, v, sid in rows:
            vec[target_idx[t]] = v
            if sid:
                set_ids.add(sid)
        rppa_vals.append(vec)
        vals = [v for v in vec if v is not None]
        rppa_qc.append({
            "case_submitter_id": r['case_submitter_id'],
            "slide_submitter_id": r['slide_submitter_id'],
            "project": r['project'],
            "rppa_sample_submitter_id": r['rppa_sample_submitter_id'],
            "rppa_file_name": os.path.basename(r['rppa_path']),
            "n_targets_measured": len(vals),
            "n_targets_missing_of_union": len(targets) - len(vals),
            "set_ids": ";".join(sorted(set_ids)),
            "value_min": round(min(vals), 6) if vals else "",
            "value_max": round(max(vals), 6) if vals else "",
            "value_mean": round(sum(vals) / len(vals), 6) if vals else "",
            "n_nan": 0,
        })
    with open(os.path.join(REF, "rppa_80.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_submitter_id", "slide_submitter_id", "project"] + targets)
        for r, vec in zip(cohort, rppa_vals):
            w.writerow([r['case_submitter_id'], r['slide_submitter_id'], r['project']] +
                       [("NA" if v is None else f"{v:.6g}") for v in vec])
    with open(os.path.join(REF, "rppa_80_long.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_submitter_id", "slide_submitter_id", "peptide_target", "protein_expression", "set_id"])
        for r, rows in zip(cohort, per_sample):
            for t, v, sid in rows:
                w.writerow([r['case_submitter_id'], r['slide_submitter_id'], t,
                            ("" if v is None else f"{v:.6g}"), sid])
    with open(os.path.join(REF, "rppa_80_qc.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rppa_qc[0].keys()))
        w.writeheader(); w.writerows(rppa_qc)
    print("wrote rppa files", flush=True)

    # ---------- overlaps ----------
    first_sid = cohort[0]['slide_submitter_id']
    npz_file = glob.glob(os.path.join(ROOT, "stpath/results", first_sid, "comp*", "pred_gene_expression.npz"))[0]
    z = np.load(npz_file, allow_pickle=False)
    stpath_genes = z['genes'].tolist()
    stpath_set = set(stpath_genes)
    stpath_upper = {g.upper(): g for g in stpath_genes}
    rna_set = set(genes)
    rna_upper = {g.upper(): g for g in genes}

    # RNA vs STPath
    rna_in_stpath = sorted(rna_set & stpath_set)
    stpath_missing_in_rna = sorted(stpath_set - rna_set)

    # RPPA target mapping
    rppa_rows = []
    for t in targets:
        base = strip_phospho(t)
        mapped = []
        evidence = []
        # direct symbol match (raw or phospho-stripped)
        for cand in (t, base):
            hit = stpath_upper.get(cand.upper()) or rna_upper.get(cand.upper())
            if hit:
                mapped.append(hit)
                evidence.append("direct_symbol")
                break
        alias_hit = RPPA_ALIASES.get(base) or RPPA_ALIASES.get(t) or []
        if alias_hit:
            mapped.extend(alias_hit)
            evidence.append("alias")
        mapped_unique = sorted(set(mapped))
        in_st = [g for g in mapped_unique if g.upper() in stpath_upper]
        in_rna = [g for g in mapped_unique if g.upper() in rna_upper]
        if not mapped_unique and base in RPPA_NON_GENE:
            evidence = ["non_gene"]
        chan = []
        for ch in CANON_CHANNELS:
            chg = set(ROSIE_ALIASES.get(ch, [])) | ({ch} if ch.upper() in stpath_upper or ch.upper() in rna_upper else set())
            if t.upper() == ch.upper() or (mapped_unique and set(mapped_unique) & chg):
                chan.append(ch)
        rppa_rows.append({
            "peptide_target": t,
            "base": base,
            "n_samples": sum(1 for rows in per_sample if any(x[0] == t for x in rows)),
            "mapped_genes": ";".join(mapped_unique),
            "evidence": ";".join(sorted(set(evidence))),
            "in_stpath_gene_symbol": int(bool(in_st)),
            "in_stpath_genes": ";".join(in_st),
            "in_rna": int(bool(in_rna)),
            "rosie_channels": ";".join(chan),
        })
    with open(os.path.join(REF, "overlap_rppa_targets.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rppa_rows[0].keys()))
        w.writeheader(); w.writerows(rppa_rows)

    # ROSIE channel mapping
    chan_rows = []
    for ch in CANON_CHANNELS:
        alias = ROSIE_ALIASES.get(ch, [])
        direct = ch if (ch.upper() in stpath_upper or ch.upper() in rna_upper) else None
        cand = sorted(set(([direct] if direct else []) + alias))
        in_st = [g for g in cand if g.upper() in stpath_upper]
        in_rna = [g for g in cand if g.upper() in rna_upper]
        chan_rows.append({
            "channel": ch,
            "candidate_genes": ";".join(cand),
            "in_stpath": int(bool(in_st)),
            "stpath_genes": ";".join(in_st),
            "in_rna": int(bool(in_rna)),
            "rna_genes": ";".join(in_rna),
            "alias_used": int(bool(alias)),
            "n_rppa_targets_matching": sum(1 for x in rppa_rows if ch in x["rosie_channels"].split(";")),
        })
    with open(os.path.join(REF, "overlap_rosie_channels.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(chan_rows[0].keys()))
        w.writeheader(); w.writerows(chan_rows)

    n_direct = sum(1 for x in rppa_rows if "direct_symbol" in x["evidence"].split(";"))
    n_alias_only = sum(1 for x in rppa_rows if x["evidence"] == "alias")
    n_mapped = sum(1 for x in rppa_rows if x["mapped_genes"])
    n_mapped_st = sum(1 for x in rppa_rows if x["in_stpath_gene_symbol"])
    n_mapped_rna = sum(1 for x in rppa_rows if x["in_rna"])
    n_non_gene = sum(1 for x in rppa_rows if x["evidence"] == "non_gene")
    n_unmapped = sum(1 for x in rppa_rows if not x["mapped_genes"] and x["evidence"] != "non_gene")
    n_chan_st = sum(1 for x in chan_rows if x["in_stpath"])
    n_chan_rna = sum(1 for x in chan_rows if x["in_rna"])
    n_chan_rppa = sum(1 for x in chan_rows if x["n_rppa_targets_matching"] > 0)

    summary = {
        "cohort_n_cases": len(cohort),
        "bulk_rna": {
            "n_cases": len(cohort),
            "n_genes": n_genes,
            "n_genes_in_all_cases": n_genes,
            "n_detected_genes_min": min(x["n_genes_detected_tpm_gt0"] for x in rna_qc),
            "n_detected_genes_max": max(x["n_genes_detected_tpm_gt0"] for x in rna_qc),
            "total_duplicate_symbol_rows_collapsed": sum(x["n_duplicate_symbol_rows_collapsed"] for x in rna_qc),
        },
        "rppa": {
            "n_cases": len(cohort),
            "n_target_union": len(targets),
            "n_targets_in_all_80": sum(1 for x in rppa_rows if x["n_samples"] == 80),
            "n_targets_partial": sum(1 for x in rppa_rows if x["n_samples"] < 80),
            "n_targets_measured_min": min(x["n_targets_measured"] for x in rppa_qc),
            "n_targets_measured_max": max(x["n_targets_measured"] for x in rppa_qc),
        },
        "overlap": {
            "rna_genes_in_stpath": len(rna_in_stpath),
            "stpath_genes_missing_in_rna": len(stpath_missing_in_rna),
            "stpath_gene_md5_first_slide": None,
            "rppa_targets_total": len(targets),
            "rppa_direct_symbol_matches_stpath": n_direct,
            "rppa_alias_only_matches": n_alias_only,
            "rppa_targets_mapped_to_any_gene": n_mapped,
            "rppa_targets_mapped_present_in_stpath": n_mapped_st,
            "rppa_targets_mapped_present_in_rna": n_mapped_rna,
            "rppa_non_gene_targets": n_non_gene,
            "rppa_unmapped_targets": n_unmapped,
            "rosie_channels_total": len(CANON_CHANNELS),
            "rosie_channels_gene_mappable": len(CANON_CHANNELS) - sum(1 for x in chan_rows if not x["candidate_genes"]),
            "rosie_channels_present_in_stpath": n_chan_st,
            "rosie_channels_present_in_rna": n_chan_rna,
            "rosie_channels_with_rppa_target": n_chan_rppa,
        },
        "rppa_unmapped_target_names": [x["peptide_target"] for x in rppa_rows if not x["mapped_genes"] and x["evidence"] != "non_gene"],
        "rppa_non_gene_target_names": [x["peptide_target"] for x in rppa_rows if x["evidence"] == "non_gene"],
        "rosie_channels_unmapped": [x["channel"] for x in chan_rows if not x["candidate_genes"]],
        "rosie_channels_missing_in_stpath": [x["channel"] for x in chan_rows if x["candidate_genes"] and not x["in_stpath"]],
        "rosie_channels_missing_in_rna": [x["channel"] for x in chan_rows if x["candidate_genes"] and not x["in_rna"]],
        "stpath_genes_missing_in_rna_names": stpath_missing_in_rna[:50],
    }
    import hashlib
    summary["overlap"]["stpath_gene_md5_first_slide"] = hashlib.md5("\n".join(stpath_genes).encode()).hexdigest()
    with open(os.path.join(REF, "extraction_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    with open(os.path.join(REF, "overlap_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in summary["overlap"].items():
            if isinstance(v, list):
                v = len(v)
            w.writerow([k, v])

    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
