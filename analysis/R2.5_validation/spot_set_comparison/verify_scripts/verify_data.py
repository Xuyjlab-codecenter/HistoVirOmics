#!/usr/bin/env python3 -I
"""Independent verification of R2.5 tumor-vs-all-vs-bulk comparison.
Checks data completeness, counts, coverage, correlations. Prints JSON summary.
"""
import json
import os
import hashlib
import numpy as np
import pandas as pd
from scipy import stats

BASE = "/path/to/histoviriomics/analysis/R2.5_validation"
OUT = {}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

tum = pd.read_csv(f"{BASE}/production_200/scores/patient_scores_all.csv")
allt = pd.read_csv(f"{BASE}/production_200/scores_all/patient_scores_all.csv")
inp = pd.read_csv(f"{BASE}/stats/input_200.csv")
b200 = pd.read_csv(f"{BASE}/bulk_rna/bulk_scores_200.csv")
b37 = pd.read_csv(f"{BASE}/bulk_rna/bulk_scores_1037.csv")
coh = pd.read_csv(f"{BASE}/tcga_pilot/cohort_200_all_eligible.csv")
status_all = pd.read_csv(f"{BASE}/production_200/scores_all/scoring_status.csv")

# ---------------- Check 1: all-tissue scores ----------------
c1 = {}
c1["n_rows_all"] = int(len(allt))
c1["n_rows_tumor"] = int(len(tum))
c1["status_all_ok"] = int((allt.status == "ok").sum())
c1["spot_set_all_count"] = int((allt.spot_set == "all").sum())
c1["all_scores_finite"] = bool(np.isfinite(allt[["S0", "S1", "S2"]].values).all())
c1["tumor_scores_finite"] = bool(np.isfinite(tum[["S0", "S1", "S2"]].values).all())
c1["unique_slides_all"] = int(allt.slide_submitter_id.nunique())
c1["duplicate_slides_all"] = int(allt.slide_submitter_id.duplicated().sum())
c1["case_sets_match"] = bool(set(tum.case_submitter_id) == set(allt.case_submitter_id) == set(inp.case_submitter_id))
m = tum.merge(allt, on="slide_submitter_id", suffixes=("_t", "_a"), validate="one_to_one")
c1["matched_slides"] = int(len(m))
d_used_spots = m["n_spots_used"] - m["n_tumor_spots_t"]
c1["n_slides_spots_used_all_ge_tumor_spots"] = int((d_used_spots >= 0).sum())
c1["min_spots_used_all_minus_tumor_spots"] = float(d_used_spots.min())
c1["median_spots_used_all_minus_tumor_spots"] = float(d_used_spots.median())
c1["sum_diff_spots"] = int(d_used_spots.sum())
d_tot_spots = m["n_spots_a"] - m["n_spots_t"]
c1["n_slides_total_spots_all_ge_tumor_file_n_spots"] = int((d_tot_spots >= 0).sum())
c1["min_total_spots_diff"] = float(d_tot_spots.min())
c1["sum_spots_used_all"] = int(allt.n_spots_used.sum())
c1["sum_tumor_spots_tumor_mode"] = int(tum.n_tumor_spots.sum())
c1["sum_patches_used_all"] = int(allt.n_patches_used.sum())
c1["sum_tumor_patches_union"] = int(allt.n_tumor_patches_union.sum())
d_used_pat = m["n_patches_used"] - m["n_tumor_patches_union"]
c1["n_slides_patches_used_all_ge_tumor_union"] = int((d_used_pat >= 0).sum())
c1["min_patches_used_all_minus_tumor_union"] = float(d_used_pat.min())
c1["status_file_rows"] = int(len(status_all))
c1["status_file_ok"] = int((status_all.status == "ok").sum())

# per-slide JSON consistency
n_json_bad = 0
n_json_missing = 0
for _, r in allt.iterrows():
    sid = r["slide_submitter_id"]
    pj = f"{BASE}/production_200/scores_all/{sid}/patient_scores.json"
    qj = f"{BASE}/production_200/scores_all/{sid}/qc.json"
    if not (os.path.exists(pj) and os.path.exists(qj)):
        n_json_missing += 1
        continue
    with open(pj) as f:
        p = json.load(f)
    with open(qj) as f:
        q = json.load(f)
    ok = (p.get("status") == "ok" and p.get("spot_set") == "all"
          and abs(p["S0"] - r["S0"]) < 1e-12 and abs(p["S1"] - r["S1"]) < 1e-12
          and abs(p["S2"] - r["S2"]) < 1e-12
          and p["n_spots_used"] == r["n_spots_used"]
          and p["n_patches_used"] == r["n_patches_used"]
          and q["counts"]["n_spots_used"] == r["n_spots_used"]
          and q["counts"]["n_tumor_spots"] == r["n_tumor_spots"]
          and q["counts"]["n_patches_used"] == r["n_patches_used"]
          and q["checks"].get("all_present_scores_finite") is True
          and q["checks"].get("warnings_count") == 0
          and q["checks"].get("errors_count") == 0)
    if not ok:
        n_json_bad += 1
c1["json_missing"] = n_json_missing
c1["json_inconsistent"] = n_json_bad
c1["PASS"] = bool(
    c1["n_rows_all"] == 200 and c1["status_all_ok"] == 200
    and c1["spot_set_all_count"] == 200 and c1["all_scores_finite"]
    and c1["unique_slides_all"] == 200 and c1["duplicate_slides_all"] == 0
    and c1["case_sets_match"] and c1["matched_slides"] == 200
    and c1["n_slides_spots_used_all_ge_tumor_spots"] == 200
    and c1["n_slides_patches_used_all_ge_tumor_union"] == 200
    and n_json_missing == 0 and n_json_bad == 0)
OUT["check1_all_tissue_scores"] = c1

# ---------------- Check 2: bulk coverage ----------------
c2 = {}
e200 = set(inp.case_submitter_id)
e37 = set(coh.case_submitter_id)
c2["expected_200"] = len(e200)
c2["bulk200_rows"] = int(len(b200))
c2["bulk200_unique"] = int(b200.case_submitter_id.nunique())
c2["bulk200_missing"] = sorted(e200 - set(b200.case_submitter_id))
c2["bulk200_extra"] = sorted(set(b200.case_submitter_id) - e200)
c2["expected_1037"] = len(e37)
c2["bulk1037_rows"] = int(len(b37))
c2["bulk1037_unique"] = int(b37.case_submitter_id.nunique())
c2["bulk1037_missing"] = sorted(e37 - set(b37.case_submitter_id))
c2["bulk1037_extra"] = sorted(set(b37.case_submitter_id) - e37)
c2["cohort200_subset_1037"] = bool(e200 <= set(b37.case_submitter_id))
c2["in_casecohort_200_flag_sum"] = int(b37.in_casecohort_200.sum())
score_cols = ["MKI67_log2TPM", "G2M_z", "S1_steroid_z", "S1_nitrogen_z", "S1_z"]
c2["bulk200_finite"] = bool(np.isfinite(b200[score_cols].values).all())
c2["bulk1037_finite"] = bool(np.isfinite(b37[score_cols].values).all())
mm = b200.merge(b37, on="case_submitter_id", suffixes=("_200", "_37"))
c2["max_crossfile_score_diff"] = float(max(
    np.max(np.abs(mm[c + "_200"] - mm[c + "_37"])) for c in score_cols))
c2["mapping_rule_1037"] = b37.mapping_rule.value_counts().to_dict()
c2["mapping_rule_200"] = b200.mapping_rule.value_counts().to_dict()
c2["rna_file_name_unique_1037"] = int(b37.rna_file_name.nunique())
c2["rna_file_name_null"] = int(b37.rna_file_name.isna().sum())
c2["all_sample_ids_01"] = bool(b37.rna_sample_submitter_id.str.contains("-01").all())
c2["PASS"] = bool(
    len(b200) == 200 and b200.case_submitter_id.nunique() == 200
    and not c2["bulk200_missing"] and not c2["bulk200_extra"]
    and len(b37) == 1037 and b37.case_submitter_id.nunique() == 1037
    and not c2["bulk1037_missing"] and not c2["bulk1037_extra"]
    and c2["cohort200_subset_1037"]
    and c2["bulk200_finite"] and c2["bulk1037_finite"]
    and c2["max_crossfile_score_diff"] == 0.0
    and c2["rna_file_name_unique_1037"] == 1037
    and c2["rna_file_name_null"] == 0
    and c2["all_sample_ids_01"])
OUT["check2_bulk_coverage"] = c2

# ---------------- Check 3: correlations ----------------
t2 = tum[["case_submitter_id", "S0", "S1", "S2"]].rename(
    columns={"S0": "S0_tumor", "S1": "S1_tumor", "S2": "S2_tumor"})
a2 = allt[["case_submitter_id", "S0", "S1", "S2"]].rename(
    columns={"S0": "S0_all", "S1": "S1_all", "S2": "S2_all"})
b2 = b200[["case_submitter_id", "MKI67_log2TPM", "G2M_z", "S1_z"]]
d = t2.merge(a2, on="case_submitter_id", validate="one_to_one").merge(
    b2, on="case_submitter_id", validate="one_to_one")
assert len(d) == 200
pairs = [
    ("S0: tumor-only vs whole-tissue", "S0_tumor", "S0_all"),
    ("S1: tumor-only vs whole-tissue", "S1_tumor", "S1_all"),
    ("S2: tumor-only vs whole-tissue", "S2_tumor", "S2_all"),
    ("S2 tumor-only vs bulk MKI67", "S2_tumor", "MKI67_log2TPM"),
    ("S2 whole-tissue vs bulk MKI67", "S2_all", "MKI67_log2TPM"),
    ("S0 tumor-only vs bulk G2M", "S0_tumor", "G2M_z"),
    ("S0 whole-tissue vs bulk G2M", "S0_all", "G2M_z"),
    ("S1 tumor-only vs bulk S1", "S1_tumor", "S1_z"),
    ("S1 whole-tissue vs bulk S1", "S1_all", "S1_z"),
]
rows = []
for label, x, y in pairs:
    pr = stats.pearsonr(d[x], d[y])
    sp = stats.spearmanr(d[x], d[y])
    rows.append({
        "comparison": label, "n": len(d),
        "pearson_r": float(pr.statistic), "pearson_p": float(pr.pvalue),
        "spearman_rho": float(sp.statistic), "spearman_p": float(sp.pvalue),
    })
OUT["check3_correlations_python"] = rows

# compare 3 key correlations to REPORT.md values
report = {
    "S2 tumor-only vs bulk MKI67": {"spearman_rho": 0.114, "pearson_r": 0.053, "spearman_p": 0.1075},
    "S2 whole-tissue vs bulk MKI67": {"spearman_rho": 0.075, "pearson_r": -0.010, "spearman_p": 0.2942},
    "S0 tumor-only vs bulk G2M": {"spearman_rho": 0.201, "pearson_r": 0.227, "spearman_p": 0.0042},
}
comp = []
for r in rows:
    if r["comparison"] in report:
        rep = report[r["comparison"]]
        comp.append({
            "comparison": r["comparison"],
            "spearman_rho_recomputed": r["spearman_rho"],
            "spearman_rho_report_3dp": rep["spearman_rho"],
            "abs_diff_vs_report_rounded": abs(r["spearman_rho"] - rep["spearman_rho"]),
            "pearson_r_recomputed": r["pearson_r"],
            "pearson_r_report_3dp": rep["pearson_r"],
            "spearman_p_recomputed": r["spearman_p"],
            "spearman_p_report": rep["spearman_p"],
        })
OUT["check3_key_correlation_comparison"] = comp

# score shifts
shift = {}
for s in ["S0", "S1", "S2"]:
    dd = d[s + "_all"] - d[s + "_tumor"]
    shift[s] = {"median": float(dd.median()), "q25": float(dd.quantile(.25)),
                "q75": float(dd.quantile(.75))}
OUT["score_shifts_all_minus_tumor"] = shift

# ---------------- Check 4: primary tumor-only untouched ----------------
c4 = {}
c4["sha256_tumor_scores"] = sha256(f"{BASE}/production_200/scores/patient_scores_all.csv")
c4["report_sha256_tumor_scores"] = "09dffe4f6b63ed9567f38b300691f700329067903d2a3b3c7a19aebd674eac55"
c4["sha256_all_scores"] = sha256(f"{BASE}/production_200/scores_all/patient_scores_all.csv")
c4["report_sha256_all_scores"] = "859fa2c66ac5c0b67439c9ad768b666426f497638680ae7493ce1bd3cffd2376"
c4["sha256_bulk200"] = sha256(f"{BASE}/bulk_rna/bulk_scores_200.csv")
c4["report_sha256_bulk200"] = "bb55b94a21c090d79952dd6391b295fda8f1b13fb759e914f1eb4047aaba55c0"
c4["sha256_bulk1037"] = sha256(f"{BASE}/bulk_rna/bulk_scores_1037.csv")
c4["report_sha256_bulk1037"] = "84e796f596213f9d4e924654cd5e31f1127283238f4973fde5cf7c40576c34ad"
c4["sha256_input200"] = sha256(f"{BASE}/stats/input_200.csv")
c4["report_sha256_input200"] = "5de6a142f42245c555d91177727776929f139e423d0811406cdbe55c1e23b399"
c4["sha256_tumor_only_script"] = sha256(f"{BASE}/production_200/scripts/score_patient_tumor_only.py")
c4["report_sha256_tumor_only_script"] = "ade305f657d4f450088849006757c0bac0422fe476471e493a6eb721fdb4ba72"
mi = tum.merge(inp[["case_submitter_id", "S0", "S1", "S2"]], on="case_submitter_id",
               suffixes=("_score", "_input"))
c4["max_tumor_vs_input200_absdiff"] = float(np.max(np.abs(
    mi[["S0_score", "S1_score", "S2_score"]].values -
    mi[["S0_input", "S1_input", "S2_input"]].values)))
# mtimes
c4["mtime_tumor_scores"] = pd.Timestamp(os.path.getmtime(
    f"{BASE}/production_200/scores/patient_scores_all.csv"), unit="s", tz="Asia/Shanghai").isoformat()
c4["mtime_input200"] = pd.Timestamp(os.path.getmtime(
    f"{BASE}/stats/input_200.csv"), unit="s", tz="Asia/Shanghai").isoformat()
c4["mtime_primary_results"] = pd.Timestamp(os.path.getmtime(
    f"{BASE}/stats/results_200/model_results.csv"), unit="s", tz="Asia/Shanghai").isoformat()
c4["mtime_modified_scoring_script"] = pd.Timestamp(os.path.getmtime(
    f"{BASE}/production_200/scripts/score_patient.py"), unit="s", tz="Asia/Shanghai").isoformat()
# any score file newer than 2026-11-20 03:00?
cut = pd.Timestamp("2026-11-20 03:00:00", tz="Asia/Shanghai").timestamp()
newer = []
for root, dirs, files in os.walk(f"{BASE}/production_200/scores"):
    for fn in files:
        p = os.path.join(root, fn)
        if os.path.getmtime(p) > cut:
            newer.append(p)
c4["score_files_modified_after_0300"] = newer
# locked primary values from model_results.csv
prim = pd.read_csv(f"{BASE}/stats/results_200/model_results.csv")
prim = prim[(prim.analysis == "prentice_weighted")
            & (prim.covariate_set == "age+sex+stage+chemotherapy")
            & (prim.score.isin(["S0", "S1", "S2"]))]
c4["primary_model_values"] = prim[["score", "beta", "hr_per_sd", "se_robust",
                                   "ci_low", "ci_high", "p_wald", "c_index"]].to_dict("records")
c4["PASS"] = bool(
    c4["sha256_tumor_scores"] == c4["report_sha256_tumor_scores"]
    and c4["sha256_all_scores"] == c4["report_sha256_all_scores"]
    and c4["sha256_bulk200"] == c4["report_sha256_bulk200"]
    and c4["sha256_bulk1037"] == c4["report_sha256_bulk1037"]
    and c4["sha256_input200"] == c4["report_sha256_input200"]
    and c4["sha256_tumor_only_script"] == c4["report_sha256_tumor_only_script"]
    and c4["max_tumor_vs_input200_absdiff"] < 1e-12
    and not newer)
OUT["check4_primary_untouched"] = c4

# OS use in scoring script text
with open(f"{BASE}/production_200/scripts/score_patient.py") as f:
    src = f.read()
OUT["scoring_script_os_references"] = [
    (i + 1, line.strip()) for i, line in enumerate(src.splitlines())
    if ("os_event" in line or "os_time" in line or "Surv(" in line)
]
OUT["scoring_script_survival_import"] = bool(
    "import lifelines" in src or "library(survival)" in src)

os.makedirs("/tmp/verify_spot_set", exist_ok=True)
with open("/tmp/verify_spot_set/python_results.json", "w") as f:
    json.dump(OUT, f, indent=2)
print(json.dumps(OUT, indent=2))
