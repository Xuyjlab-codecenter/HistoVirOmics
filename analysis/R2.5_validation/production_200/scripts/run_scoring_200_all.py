#!/usr/bin/env python3
"""Run whole-tissue (--spot-set all) R2.5 patient scoring for the 200-case cohort.

Copy of run_scoring_200.py for the whole-tissue sensitivity mode:
  * score_patient.py is called with --spot-set all
  * per-slide outputs go to production_200/scores_all (the tumour-only
    primary directory production_200/scores is never touched)
  * S0/S1 use all STPath spots and S2 uses all ROSIE patches of the selected
    component (no Loki tumour filter)

Reads the leftmost selection table and calls score_patient.py per slide with
--component-id = selected_component_id.  Skips slides with an existing
all-mode patient_scores.json.  Runs at most N subprocesses in parallel; each
writes its own slide directory, so there is no shared-state race.

No clinical outcome variable is used by the scoring script; the cohort columns
are carried through only as identifiers/metadata for downstream joining.
"""
import concurrent.futures as cf
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/path/to/histoviriomics/analysis/R2.5_validation/production_200")
SEL = ROOT / "leftmost_crops/leftmost_selection.csv"
COHORT = Path("/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot/cohort_200_casecohort.csv")
PY = "/path/to/software/anaconda3/envs/CEFCON/bin/python"
SCORE = ROOT / "scripts/score_patient.py"
OUT = ROOT / "scores_all"
LOGS = ROOT / "logs/scoring_all"
N_WORKERS = 4

OUT.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def run_one(row):
    sid = row["slide_submitter_id"]
    case = row.get("case_submitter_id", "")
    cid = int(row["selected_component_id"])
    outdir = OUT / sid
    done = outdir / "patient_scores.json"
    if done.exists():
        try:
            d = json.load(open(done))
            if (d.get("spot_set") == "all"
                    and d.get("status") in ("ok", "insufficient")):
                return dict(row, cid=cid, status="skipped", returncode=0,
                            runtime_s=0, message=f"existing {d.get('status')}")
        except Exception:
            pass
    log = LOGS / f"{sid}.log"
    cmd = [
        PY, str(SCORE),
        "--slide-id", sid,
        "--stpath-root", str(ROOT / "stpath"),
        "--loki-root", str(ROOT / "loki"),
        "--rosie-root", str(ROOT / "rosie"),
        "--outdir", str(OUT),
        "--component-id", str(cid),
        "--spot-set", "all",
        "--quiet",
    ]
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                              cwd=str(ROOT))
    dt = time.time() - t0
    status = "failed"
    msg = f"rc={proc.returncode}"
    if proc.returncode == 0 and done.exists():
        try:
            d = json.load(open(done))
            status = d.get("status", "unknown")
            msg = (f"S0={d.get('S0')} S1={d.get('S1')} S2={d.get('S2')} "
                   f"n_spots_used={d.get('n_spots_used')} "
                   f"n_patches_used={d.get('n_patches_used')} "
                   f"n_components={d.get('n_components')}")
        except Exception as exc:
            msg = f"json error: {exc}"
    return dict(row, cid=cid, status=status, returncode=proc.returncode,
                runtime_s=round(dt, 1), message=msg)


def main():
    sel = read_csv(SEL)
    cohort = {r["slide_submitter_id"]: r for r in read_csv(COHORT)}
    for r in sel:
        c = cohort.get(r["slide_submitter_id"], {})
        for k in ("cohort_order", "os_event", "os_time_days"):
            r[k] = c.get(k, "")
    print(f"slides={len(sel)} workers={N_WORKERS} spot_set=all out={OUT}",
          flush=True)

    results = []
    with cf.ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(run_one, r): r for r in sel}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            r = fut.result()
            results.append(r)
            print(f"[{i}/{len(sel)}] {r['slide_submitter_id']} "
                  f"comp{r['cid']} {r['status']} {r['runtime_s']}s",
                  flush=True)

    results.sort(key=lambda r: int(r.get("cohort_order") or 0))
    fields = list(results[0].keys())
    with open(OUT / "scoring_status.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(results)

    # aggregate patient_scores.json
    rows = []
    for r in results:
        d = OUT / r["slide_submitter_id"] / "patient_scores.json"
        if not d.exists():
            continue
        try:
            j = json.load(open(d))
        except Exception:
            continue
        rows.append({
            "slide_submitter_id": r["slide_submitter_id"],
            "case_submitter_id": r["case_submitter_id"],
            "cohort_order": r.get("cohort_order", ""),
            "os_event": r.get("os_event", ""),
            "os_time_days": r.get("os_time_days", ""),
            "selected_component_id": r["cid"],
            "status": j.get("status", ""),
            "spot_set": j.get("spot_set", ""),
            "S0": j.get("S0", ""),
            "S1": j.get("S1", ""),
            "S2": j.get("S2", ""),
            "n_spots": j.get("n_spots", j.get("n_stpath_spots", "")),
            "n_spots_used": j.get("n_spots_used", ""),
            "n_tumor_spots": j.get("n_tumor_spots", ""),
            "fraction_tumor": j.get("fraction_tumor", ""),
            "n_rosie_patches": j.get("n_rosie_patches", ""),
            "n_patches_used": j.get("n_patches_used", ""),
            "n_tumor_patches_union": j.get("n_tumor_patches_union", ""),
            "n_components": j.get("n_components", ""),
            "runtime_s": j.get("runtime_s", ""),
        })
    if rows:
        with open(OUT / "patient_scores_all.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    bad = [r for r in results if r["status"] == "failed"]
    print(f"done ok={sum(1 for r in results if r['status'] in ('ok','skipped','insufficient'))} "
          f"failed={len(bad)}", flush=True)
    if bad:
        print("FAILED:", [r["slide_submitter_id"] for r in bad], flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
