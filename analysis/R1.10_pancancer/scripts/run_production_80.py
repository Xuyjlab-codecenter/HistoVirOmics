#!/usr/bin/env python3
"""R1.10 pan-cancer production driver: 8 projects x 10 cases = 80 slides.

Stages (selectable with --stages):
  crop   -> crop_tissue.py (per-slide subprocesses, --crop-workers concurrent)
  stpath -> run_stpath_pilot.py (per-project organ token; GPU 0 by default)
  rosie  -> run_rosie_pilot.py (GPU 0 by default)
  loki   -> run_loki_pilot.py (optional; not used by the R1.10 pan-cancer run)

Design:
  * Every stage resumes: an output is skipped when its files already exist and
    pass a validity check (crop TIFF sizes, Loki summary+weights, STPath
    metrics+npz+h5ad, ROSIE metrics+npz+grid). --force-<stage> recomputes.
    STPath and ROSIE run once per crop component (component_id from
    crop_meta.json), write to results/<slide>/comp<component_id>/, and are
    skipped/checked per component.  Pre-multicrop results/<slide>/ outputs
    are accepted as the single component on one-crop slides.
  * STPath is passed the per-project organ token from PROJECT_ORGAN_TOKEN
    (Colon -> "colon", Stomach -> "stomach"; the other six organs keep their
    capitalized token) and tech "Visium" for every slide.
  * One log per slide per stage under <out-root>/logs/<stage>/<slide>.log.
  * <out-root>/qc_production.csv   one row per stage x slide (ran/skipped/failed)
  * <out-root>/failures.csv        failure list with log path and log tail
  * <out-root>/scores/             per-model score indexes

Nothing under /data4 (TCGA) or any database is written. Crop stage writes only
under --crop-root; if --crop-root is outside --out-root the driver refuses to
crop missing slides unless --allow-external-crop-write is given, so pilot
outputs are never modified accidentally.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

ROOT_DEFAULT = "/path/to/histoviriomics/analysis/R1.10_pancancer"
COHORT_DEFAULT = "/path/to/histoviriomics/analysis/R1.10_pancancer/cohort/cohort_80_adapter.csv"

PY_CROP_DEFAULT = "/path/to/software/anaconda3/bin/python"
PY_LOKI_DEFAULT = "/path/to/software/anaconda3/envs/loki_env/bin/python"
PY_STPATH_DEFAULT = "/path/to/software/anaconda3/envs/stpath/bin/python"
PY_ROSIE_DEFAULT = "/path/to/software/anaconda3/envs/ROSIE/bin/python"

LOKI_CKPT = "/path/to/models/Loki-main/pretrained_weights/checkpoint.pt"
LOKI_CKPT_MD5 = "9e3fa4a626a7b7065dfda4208325d25b"

# Cohort project -> STPath organ token.  The two colorectal organs must be
# lowercase because STPath's organ_align_mapping only maps "colon"/"stomach";
# capitalized forms silently encode to <pad> (id 0).  The other six labels are
# already valid keys in capitalized form.
PROJECT_ORGAN_TOKEN = {
    "TCGA-BRCA": "Breast",
    "TCGA-KIRC": "Kidney",
    "TCGA-LGG": "Brain",
    "TCGA-UCEC": "Uterus",
    "TCGA-COAD": "colon",
    "TCGA-STAD": "stomach",
    "TCGA-LUAD": "Lung",
    "TCGA-SKCM": "Skin",
}
ORGAN_TOKEN_ALIASES = {"Colon": "colon", "Stomach": "stomach"}
STPATH_TECH_DEFAULT = "Visium"


def organ_token_for_row(row):
    """Return the STPath organ token for one cohort row ('' if unknown)."""
    project = (row.get("project") or "").strip()
    if project in PROJECT_ORGAN_TOKEN:
        return PROJECT_ORGAN_TOKEN[project]
    organ = (row.get("organ") or "").strip()
    if organ in ORGAN_TOKEN_ALIASES:
        return ORGAN_TOKEN_ALIASES[organ]
    if organ.lower() in ("colon", "stomach"):
        return organ.lower()
    return organ


ALL_STAGES = ("crop", "loki", "stpath", "rosie")
QC_FIELDS = ["stage", "slide_submitter_id", "case_submitter_id", "component_id",
             "status", "action", "started_at", "finished_at", "runtime_s",
             "returncode", "n_crops", "n_components", "n_spots", "n_genes",
             "n_patches", "n_proteins", "output", "log", "message"]
FAIL_FIELDS = ["stage", "slide_submitter_id", "component_id", "returncode", "log", "error"]


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def now_iso():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def is_within(path, parent):
    path = os.path.abspath(path)
    parent = os.path.abspath(parent)
    try:
        return os.path.commonpath([path, parent]) == parent
    except ValueError:
        return False


def atomic_write_json(path, obj):
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def atomic_write_csv(path, rows, fieldnames):
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    os.replace(tmp, path)


def tail_log(path, n=40, limit=4000):
    if not path or not os.path.exists(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
        text = "".join(lines[-n:]).strip()
        return text[-limit:]
    except Exception as exc:
        return f"<could not read log: {exc}>"


def md5_file(path, chunk=64 * 1024 * 1024):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def read_cohort(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"cohort CSV is empty: {path}")
    for r in rows:
        if not r.get("slide_submitter_id") or not r.get("absolute_path"):
            raise SystemExit(f"cohort CSV missing slide_submitter_id/absolute_path: {path}")
    return rows


def read_id_list(spec):
    """--only-slides: comma list, or a .txt (one id/line) / .csv (slide_submitter_id column)."""
    if os.path.isfile(spec):
        if spec.lower().endswith(".csv"):
            with open(spec, newline="", encoding="utf-8-sig") as fh:
                ids = [r.get("slide_submitter_id", "").strip() for r in csv.DictReader(fh)]
        else:
            with open(spec, encoding="utf-8") as fh:
                ids = [ln.strip().split(",")[0] for ln in fh]
        return [i for i in ids if i]
    return [x.strip() for x in spec.split(",") if x.strip()]


def select_rows(rows, only_spec):
    if not only_spec:
        return rows, []
    ids = read_id_list(only_spec)
    by_id = {r["slide_submitter_id"]: r for r in rows}
    selected = [by_id[i] for i in ids if i in by_id]
    missing = [i for i in ids if i not in by_id]
    return selected, missing


# ---------------------------------------------------------------------------
# output checks
# ---------------------------------------------------------------------------
def load_crop_meta(sid, crop_root):
    """Return (meta, message). meta is None unless crops are complete."""
    meta_path = os.path.join(crop_root, "crops", sid, "crop_meta.json")
    if not os.path.exists(meta_path):
        return None, "missing crop_meta.json"
    try:
        with open(meta_path, encoding="utf-8") as fh:
            meta = json.load(fh)
    except Exception as exc:
        return None, f"unreadable crop_meta.json: {exc}"
    if meta.get("error"):
        return None, "crop_meta.json contains error"
    crops = meta.get("crops") or []
    if not crops:
        return None, "no crops in crop_meta.json"
    for c in crops:
        p = os.path.join(crop_root, c["file"])
        if not os.path.exists(p):
            return None, f"missing crop file {c['file']}"
        expected = c.get("file_bytes")
        if expected and os.path.getsize(p) != int(expected):
            return None, f"size mismatch for {c['file']}"
    return meta, f"{len(crops)} crop(s)"


def _as_roots(roots):
    return [roots] if isinstance(roots, str) else list(roots)


def loki_component_status(sid, comp, roots):
    """Return (ok, why, summary_path, root)."""
    name = f"{sid}.comp{comp:02d}"
    why = "missing summary/weights"
    for root in _as_roots(roots):
        d = os.path.join(root, "per_component", name)
        sp = os.path.join(d, "summary.json")
        wp = os.path.join(d, "multi_region_spot_weight.csv")
        if not (os.path.exists(sp) and os.path.exists(wp)):
            continue
        try:
            with open(sp, encoding="utf-8") as fh:
                s = json.load(fh)
        except Exception as exc:
            why = f"bad summary: {exc}"
            continue
        if s.get("n_spots_scored", 0) > 0 and not s.get("debug_max_bands"):
            return True, f"{s.get('n_spots_scored')} spots", sp, root
        why = "invalid summary"
    return False, why, None, None


def loki_missing_components(sid, meta, roots):
    missing = []
    for c in meta.get("crops", []):
        comp = int(c["component_id"])
        ok, why, _sp, _root = loki_component_status(sid, comp, roots)
        if not ok:
            missing.append((comp, why))
    return missing


def _result_dir(root, sid, comp):
    return os.path.join(root, "results", sid, f"comp{comp}")


def stpath_component_status(sid, comp, roots, allow_legacy=False):
    """Return (ok, why, metrics, root, result_dir) for one STPath component."""
    why = "missing outputs"
    for root in _as_roots(roots):
        d = _result_dir(root, sid, comp)
        missing = [f for f in ("metrics.json", "pred_gene_expression.npz",
                               "pred_gene_expression.h5ad", "spots.csv")
                   if not os.path.exists(os.path.join(d, f))]
        legacy = False
        if missing and allow_legacy:
            # Pre-multicrop layout: results/<slide>/ held the only component.
            d_legacy = os.path.join(root, "results", sid)
            missing_legacy = [f for f in ("metrics.json", "pred_gene_expression.npz",
                                          "pred_gene_expression.h5ad", "spots.csv")
                              if not os.path.exists(os.path.join(d_legacy, f))]
            if not missing_legacy:
                d, missing, legacy = d_legacy, [], True
        if missing:
            why = f"missing {missing[0]}"
            continue
        try:
            with open(os.path.join(d, "metrics.json"), encoding="utf-8") as fh:
                m = json.load(fh)
        except Exception as exc:
            why = f"bad metrics.json: {exc}"
            continue
        if m.get("slide_id") != sid:
            why = "metrics slide_id mismatch"
            continue
        if m.get("component_id") is not None and int(m["component_id"]) != int(comp):
            why = f"metrics component_id={m['component_id']} != {comp}"
            continue
        if not legacy and m.get("component_id") is None:
            why = "metrics missing component_id"
            continue
        if m.get("n_spots", 0) <= 0:
            why = "n_spots <= 0"
            continue
        if m.get("n_nonfinite", 0):
            why = f"n_nonfinite={m.get('n_nonfinite')}"
            continue
        return True, f"comp{comp}: {m['n_spots']} spots x {m.get('n_genes')} genes", m, root, d
    return False, why, {}, None, None


def rosie_component_status(sid, comp, roots, allow_legacy=False):
    """Return (ok, why, metrics, root, result_dir) for one ROSIE component."""
    why = "missing outputs"
    for root in _as_roots(roots):
        d = _result_dir(root, sid, comp)
        missing = [f for f in ("metrics.json", "protein_predictions.npz",
                               "protein_predictions.csv", "protein_grid.npy")
                   if not os.path.exists(os.path.join(d, f))]
        legacy = False
        if missing and allow_legacy:
            d_legacy = os.path.join(root, "results", sid)
            missing_legacy = [f for f in ("metrics.json", "protein_predictions.npz",
                                          "protein_predictions.csv", "protein_grid.npy")
                              if not os.path.exists(os.path.join(d_legacy, f))]
            if not missing_legacy:
                d, missing, legacy = d_legacy, [], True
        if missing:
            why = f"missing {missing[0]}"
            continue
        try:
            with open(os.path.join(d, "metrics.json"), encoding="utf-8") as fh:
                m = json.load(fh)
        except Exception as exc:
            why = f"bad metrics.json: {exc}"
            continue
        if m.get("slide_id") != sid:
            why = "metrics slide_id mismatch"
            continue
        if m.get("component_id") is not None and int(m["component_id"]) != int(comp):
            why = f"metrics component_id={m['component_id']} != {comp}"
            continue
        if not legacy and m.get("component_id") is None:
            why = "metrics missing component_id"
            continue
        if m.get("n_patches", 0) <= 0:
            why = "n_patches <= 0"
            continue
        if m.get("n_nonfinite", 0):
            why = f"n_nonfinite={m.get('n_nonfinite')}"
            continue
        return True, f"comp{comp}: {m['n_patches']} patches x {m.get('n_proteins')} proteins", m, root, d
    return False, why, {}, None, None


def _missing_model_components(stage, sid, meta, roots):
    """Return [(component_id, why)] for missing/invalid per-component outputs."""
    status = stpath_component_status if stage == "stpath" else rosie_component_status
    comps = meta.get("crops") or []
    allow_legacy = len(comps) == 1
    missing = []
    for c in comps:
        cid = int(c["component_id"])
        ok, why, _m, _root, _d = status(sid, cid, roots, allow_legacy=allow_legacy)
        if not ok:
            missing.append((cid, why))
    return missing


def stpath_missing_components(sid, meta, roots):
    return _missing_model_components("stpath", sid, meta, roots)


def rosie_missing_components(sid, meta, roots):
    return _missing_model_components("rosie", sid, meta, roots)


# ---------------------------------------------------------------------------
# process execution
# ---------------------------------------------------------------------------
def run_cmd(cmd, log_path, env_extra, cwd):
    ensure_dir(os.path.dirname(os.path.abspath(log_path)))
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.update({k: str(v) for k, v in env_extra.items()})
    started, t0 = now_iso(), time.time()
    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write(f"# started: {started}\n")
        lf.write(f"# cwd: {cwd}\n")
        lf.write(f"# env: {env_extra}\n")
        lf.write(f"# cmd: {shlex.join(cmd)}\n\n")
        lf.flush()
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                              env=env, cwd=cwd)
    return dict(returncode=int(proc.returncode), runtime_s=round(time.time() - t0, 1),
                started_at=started, finished_at=now_iso(), cmd=cmd,
                log=log_path)


class Ctx:
    def __init__(self, args):
        self.args = args
        self.out_root = os.path.abspath(args.out_root)
        self.crop_root = os.path.abspath(args.crop_root)
        self.scripts = os.path.abspath(args.scripts_dir)
        self.logs = os.path.join(self.out_root, "logs")
        self.loki_root = os.path.join(self.out_root, "loki")
        self.stpath_root = os.path.join(self.out_root, "stpath")
        self.rosie_root = os.path.join(self.out_root, "rosie")
        # Optional pre-existing output roots (read-only reuse, e.g. pilot runs).
        # New work is always written under out_root; the reuse root is checked
        # second so freshly produced outputs win.
        def _roots(primary, reuse):
            roots = [os.path.abspath(primary)]
            if reuse:
                r = os.path.abspath(reuse)
                if r not in roots:
                    roots.append(r)
            return roots
        self.loki_roots = _roots(self.loki_root, args.loki_source_root)
        self.stpath_roots = _roots(self.stpath_root, args.stpath_source_root)
        self.rosie_roots = _roots(self.rosie_root, args.rosie_source_root)
        self.scores_root = os.path.join(self.out_root, "scores")
        self.meta_json = os.path.join(self.crop_root, "crop_meta_all.json")
        self.lock = __import__("threading").Lock()
        self.qc_rows = []
        self.failures = []
        self.commands = []
        for d in (self.logs, self.loki_root, self.stpath_root,
                  self.rosie_root, self.scores_root):
            ensure_dir(d)
        for stage in ALL_STAGES:
            ensure_dir(os.path.join(self.logs, stage))

    def add_qc(self, row, failure=None):
        with self.lock:
            self.qc_rows.append(row)
            if failure:
                self.failures.append(failure)
        self.flush()

    def flush(self):
        with self.lock:
            rows = list(self.qc_rows)
            fails = list(self.failures)
        atomic_write_csv(os.path.join(self.out_root, "qc_production.csv"), rows, QC_FIELDS)
        atomic_write_csv(os.path.join(self.out_root, "failures.csv"), fails, FAIL_FIELDS)

    def log_command(self, stage, sid, cmd, env_extra):
        line = f"{now_iso()}\t{stage}\t{sid}\t{env_extra}\t{shlex.join(cmd)}"
        with self.lock:
            self.commands.append(line)
            with open(os.path.join(self.logs, "commands.log"), "a", encoding="utf-8") as fh:
                fh.write(line + "\n")


def qc_base(stage, row):
    return dict(stage=stage,
                slide_submitter_id=row.get("slide_submitter_id", ""),
                case_submitter_id=row.get("case_submitter_id", ""),
                component_id="",
                status="", action="", started_at="", finished_at="",
                runtime_s="", returncode="", n_crops="", n_components="",
                n_spots="", n_genes="", n_patches="", n_proteins="",
                output="", log="", message="")


def add_failure(ctx, stage, sid, rc, log, error, component_id=""):
    """Append a failure record without creating a QC row (the caller owns it)."""
    with ctx.lock:
        ctx.failures.append(dict(stage=stage, slide_submitter_id=sid,
                                 component_id=component_id,
                                 returncode=rc, log=log, error=error))


def record_failure(ctx, stage, sid, rc, log, error, component_id=""):
    """Append a generic failed QC row plus its failure record."""
    ctx.add_qc(dict(qc_base(stage, {"slide_submitter_id": sid}),
                    component_id=component_id,
                    status="failed", returncode=rc, log=log, message=error[:500]),
               failure=dict(stage=stage, slide_submitter_id=sid,
                            component_id=component_id, returncode=rc,
                            log=log, error=error))


# ---------------------------------------------------------------------------
# stage: crop
# ---------------------------------------------------------------------------
def task_crop(row, ctx):
    args = ctx.args
    sid = row["slide_submitter_id"]
    log = os.path.join(ctx.logs, "crop", sid + ".log")
    result_json = os.path.join(ctx.logs, "crop", sid + ".result.json")
    cmd = [args.python_crop, os.path.join(ctx.scripts, "crop_tissue.py"),
           "--cohort-csv", os.path.abspath(args.cohort_csv),
           "--out-dir", ctx.crop_root,
           "--only", sid,
           "--workers", "1",
           "--no-aggregate",
           "--result-json", result_json]
    ctx.log_command("crop", sid, cmd, {})
    r = run_cmd(cmd, log, {}, ctx.out_root)
    meta, why = load_crop_meta(sid, ctx.crop_root)
    ok = r["returncode"] == 0 and meta is not None
    status = "ran" if ok else "failed"
    q = qc_base("crop", row)
    q.update(status=status, action="crop",
             started_at=r["started_at"], finished_at=r["finished_at"],
             runtime_s=r["runtime_s"], returncode=r["returncode"],
             output=os.path.join(ctx.crop_root, "crops", sid),
             log=log, message=why)
    if ok:
        q["n_crops"] = len(meta.get("crops", []))
        q["n_components"] = len(meta.get("crops", []))
        q["n_spots"] = ""
        ctx.add_qc(q)
    else:
        err = tail_log(log) or why
        q["message"] = err[:500]
        ctx.add_qc(q, failure=dict(stage="crop", slide_submitter_id=sid,
                                   returncode=r["returncode"], log=log, error=err))
    return ok


def rebuild_crop_aggregates(crop_root, slide_ids=None):
    """Rebuild crop_meta_all.json + crop_stats.csv + slide_summary.csv from per-slide metas.

    slide_ids=None scans crop_root/crops/* so resumed/subset runs never shrink
    the aggregate.
    """
    if slide_ids is None:
        crops_dir = os.path.join(crop_root, "crops")
        if os.path.isdir(crops_dir):
            slide_ids = sorted(d for d in os.listdir(crops_dir)
                               if os.path.isdir(os.path.join(crops_dir, d)))
        else:
            slide_ids = []
    metas = []
    for sid in slide_ids:
        m, _why = load_crop_meta(sid, crop_root)
        if m is not None:
            metas.append(m)
    atomic_write_json(os.path.join(crop_root, "crop_meta_all.json"), metas)

    crop_rows, slide_rows = [], []
    for r in metas:
        slide_rows.append(dict(
            slide_submitter_id=r["slide_submitter_id"], case_submitter_id=r["case_submitter_id"],
            project=r["project"], width=r["slide_dimensions"][0], height=r["slide_dimensions"][1],
            mpp_x=r["level0_microns_per_pixel"][0], mpp_y=r["level0_microns_per_pixel"][1],
            objective_power=r["objective_power"],
            thumbnail_px=f"{r['thumbnail_px'][0]}x{r['thumbnail_px'][1]}",
            thumbnail_downsample=round(r["thumbnail_downsample"], 4),
            tissue_fraction_slide=r["tissue_fraction_slide"],
            grandqc_tissue_fraction=r["grandqc_tissue_fraction"],
            iou_vs_grandqc=r["mask_agreement_vs_grandqc"]["iou"],
            precision_vs_grandqc=r["mask_agreement_vs_grandqc"]["precision"],
            recall_vs_grandqc=r["mask_agreement_vs_grandqc"]["recall"],
            pen_fraction_slide=r["pen_fraction_slide"],
            n_components_total=r["n_components_total"],
            n_components_major=r["n_components_major"],
            keep_rule=r["keep_rule"], n_crops=r["n_crops"],
            tissue_area_after_crop_mm2=r["tissue_area_after_crop_mm2"],
            crop_union_area_mm2=r["crop_union_area_mm2"],
            tissue_fraction_after_crop=r["tissue_fraction_after_crop"],
            blank_fraction_after_crop=r["blank_fraction_after_crop"],
            runtime_seconds=r["runtime_seconds"],
        ))
        for c in r["crops"]:
            crop_rows.append(dict(
                slide_submitter_id=r["slide_submitter_id"], component_id=c["component_id"],
                x0=c["x0"], y0=c["y0"], width=c["width"], height=c["height"],
                level=c["level"], microns_per_pixel=c["microns_per_pixel"],
                downsample_from_level0=c["downsample_from_level0"],
                saved_width=c["saved_width"], saved_height=c["saved_height"],
                margin_x=c["margin_px"][0], margin_y=c["margin_px"][1],
                tissue_fraction=c["tissue_fraction"], blank_fraction=c["blank_fraction"],
                tissue_area_mm2=c["tissue_area_mm2"], crop_area_mm2=c["crop_area_mm2"],
                file=c["file"], file_bytes=c["file_bytes"],
            ))
    if crop_rows:
        atomic_write_csv(os.path.join(crop_root, "crop_stats.csv"), crop_rows,
                         list(crop_rows[0].keys()))
    if slide_rows:
        keys = sorted({k for r in slide_rows for k in r})
        atomic_write_csv(os.path.join(crop_root, "slide_summary.csv"), slide_rows, keys)
    return len(metas)


def run_crop_stage(ctx, rows):
    args = ctx.args
    missing = [r for r in rows if load_crop_meta(r["slide_submitter_id"], ctx.crop_root)[0] is None]
    if args.force_crop:
        missing = list(rows)
    if not missing:
        print(f"[crop] all {len(rows)} crop sets exist; nothing to do")
        for r in rows:
            meta, why = load_crop_meta(r["slide_submitter_id"], ctx.crop_root)
            q = qc_base("crop", r)
            q.update(status="skipped", action="crop-existing",
                     output=os.path.join(ctx.crop_root, "crops", r["slide_submitter_id"]),
                     message=why, n_crops=len(meta.get("crops", [])) if meta else "")
            ctx.add_qc(q)
        if is_within(ctx.crop_root, ctx.out_root):
            n = rebuild_crop_aggregates(ctx.crop_root)
            print(f"[crop] aggregate metadata refreshed for {n} slides -> {ctx.meta_json}")
        return
    if not is_within(ctx.crop_root, ctx.out_root) and not args.allow_external_crop_write:
        raise SystemExit(
            f"refusing to crop into external root {ctx.crop_root} (outside {ctx.out_root}); "
            "pass --allow-external-crop-write if this is intended. Existing crops are still usable.")
    print(f"[crop] {len(missing)}/{len(rows)} slides need crops; workers={args.crop_workers}")
    with ThreadPoolExecutor(max_workers=max(1, args.crop_workers)) as ex:
        futs = {ex.submit(task_crop, r, ctx): r for r in missing}
        for fut in as_completed(futs):
            r = futs[fut]
            try:
                fut.result()
            except Exception:
                record_failure(ctx, "crop", r["slide_submitter_id"], -1,
                               os.path.join(ctx.logs, "crop", r["slide_submitter_id"] + ".log"),
                               traceback.format_exc())
    n = rebuild_crop_aggregates(ctx.crop_root)
    print(f"[crop] aggregate metadata rebuilt for {n} slides -> {ctx.meta_json}")
    ctx.flush()


# ---------------------------------------------------------------------------
# stage: loki
# ---------------------------------------------------------------------------
def task_loki(row, meta, ctx):
    args = ctx.args
    sid = row["slide_submitter_id"]
    log = os.path.join(ctx.logs, "loki", sid + ".log")
    cmd = [args.python_loki, os.path.join(ctx.scripts, "run_loki_pilot.py"),
           "--crop-root", ctx.crop_root,
           "--out-root", ctx.loki_root,
           "--meta-json", ctx.meta_json,
           "--only-slide", sid,
           "--batch-size", str(args.loki_batch_size),
           "--run-tag", sid]
    if args.loki_skip_hash:
        cmd.append("--skip-hash")
    if args.force_loki:
        cmd.append("--force")
    env = {"CUDA_VISIBLE_DEVICES": str(args.loki_gpu)}
    ctx.log_command("loki", sid, cmd, env)
    r = run_cmd(cmd, log, env, ctx.out_root)

    missing = loki_missing_components(sid, meta, ctx.loki_roots)
    ok = r["returncode"] == 0 and not missing
    n_spots = 0
    used_root = None
    for c in meta.get("crops", []):
        okc, _why, sp, root = loki_component_status(sid, int(c["component_id"]), ctx.loki_roots)
        if okc:
            used_root = used_root or root
            try:
                n_spots += int(json.load(open(sp)).get("n_spots_scored", 0))
            except Exception:
                pass
    q = qc_base("loki", row)
    q.update(status="ran" if ok else "failed", action="loki",
             started_at=r["started_at"], finished_at=r["finished_at"],
             runtime_s=r["runtime_s"], returncode=r["returncode"],
             n_components=len(meta.get("crops", [])), n_spots=n_spots,
             output=os.path.join(used_root or ctx.loki_root, "per_component"), log=log,
             message="ok" if ok else f"missing components: {missing}")
    if ok:
        ctx.add_qc(q)
    else:
        err = tail_log(log) or f"missing components: {missing}"
        q["message"] = err[:500]
        ctx.add_qc(q, failure=dict(stage="loki", slide_submitter_id=sid,
                                   returncode=r["returncode"], log=log, error=err))
    return ok


def run_loki_stage(ctx, rows, metas):
    todo = []
    for r in rows:
        sid = r["slide_submitter_id"]
        meta = metas.get(sid)
        if meta is None:
            record_failure(ctx, "loki", sid, -1, "", "no valid crop metadata")
            continue
        missing = loki_missing_components(sid, meta, ctx.loki_roots)
        if missing or ctx.args.force_loki:
            todo.append((r, meta, missing))
        else:
            q = qc_base("loki", r)
            n_spots = 0
            used_root = None
            for c in meta.get("crops", []):
                okc, _why, sp, root = loki_component_status(sid, int(c["component_id"]),
                                                            ctx.loki_roots)
                if okc:
                    used_root = used_root or root
                    try:
                        n_spots += int(json.load(open(sp)).get("n_spots_scored", 0))
                    except Exception:
                        pass
            q.update(status="skipped", action="loki-existing", n_spots=n_spots,
                     n_components=len(meta.get("crops", [])),
                     output=os.path.join(used_root or ctx.loki_root, "per_component"),
                     message="existing outputs valid")
            ctx.add_qc(q)
    if not todo:
        print(f"[loki] all {len(rows)} slides already scored; nothing to do")
        ctx.flush()
        return
    print(f"[loki] {len(todo)} slides to score on GPU {ctx.args.loki_gpu}")
    for r, meta, missing in todo:
        print(f"[loki]   {r['slide_submitter_id']} (need components: "
              f"{[m[0] for m in missing] or 'forced'})")
        try:
            task_loki(r, meta, ctx)
        except Exception:
            record_failure(ctx, "loki", r["slide_submitter_id"], -1,
                           os.path.join(ctx.logs, "loki", r["slide_submitter_id"] + ".log"),
                           traceback.format_exc())
    ctx.flush()


# ---------------------------------------------------------------------------
# stages: stpath / rosie
# ---------------------------------------------------------------------------
def task_stpath(row, comp, ctx):
    args = ctx.args
    sid = row["slide_submitter_id"]
    log = os.path.join(ctx.logs, "stpath", f"{sid}.comp{comp}.log")
    organ = organ_token_for_row(row)
    if not organ:
        record_failure(ctx, "stpath", sid, -1, log,
                       f"no STPath organ token for project={row.get('project')!r} "
                       f"organ={row.get('organ')!r}", component_id=comp)
        return False
    cmd = [args.python_stpath, os.path.join(ctx.scripts, "run_stpath_pilot.py"),
           "--slide-id", sid,
           "--component-id", str(comp),
           "--crops-root", ctx.crop_root,
           "--out-root", ctx.stpath_root,
           "--meta-json", ctx.meta_json,
           "--gpu", str(args.other_gpu),
           "--batch", str(args.stpath_batch),
           "--organ", organ,
           "--tech", STPATH_TECH_DEFAULT]
    env = {"CUDA_VISIBLE_DEVICES": str(args.other_gpu)}
    ctx.log_command("stpath", sid, cmd, {"organ_token": organ})
    r = run_cmd(cmd, log, env, ctx.out_root)
    ok, why, m, found_root, out_dir = stpath_component_status(
        sid, comp, ctx.stpath_roots)
    ok = ok and r["returncode"] == 0
    q = qc_base("stpath", row)
    q.update(component_id=comp, status="ran" if ok else "failed", action="stpath",
             started_at=r["started_at"], finished_at=r["finished_at"],
             runtime_s=r["runtime_s"], returncode=r["returncode"],
             n_components=1,
             n_spots=m.get("n_spots", ""), n_genes=m.get("n_genes", ""),
             output=out_dir or os.path.join(ctx.stpath_root, "results", sid, f"comp{comp}"),
             log=log, message=why if ok else (tail_log(log) or why))
    if ok:
        ctx.add_qc(q)
    else:
        err = tail_log(log) or why
        q["message"] = err[:500]
        ctx.add_qc(q, failure=dict(stage="stpath", slide_submitter_id=sid,
                                   component_id=comp, returncode=r["returncode"],
                                   log=log, error=err))
    return ok


def task_rosie(row, comp, ctx):
    args = ctx.args
    sid = row["slide_submitter_id"]
    log = os.path.join(ctx.logs, "rosie", f"{sid}.comp{comp}.log")
    cmd = [args.python_rosie, os.path.join(ctx.scripts, "run_rosie_pilot.py"),
           "--slide-id", sid,
           "--component-id", str(comp),
           "--crops-root", ctx.crop_root,
           "--out-root", ctx.rosie_root,
           "--meta-json", ctx.meta_json,
           "--gpu", str(args.other_gpu),
           "--batch", str(args.rosie_batch)]
    env = {"CUDA_VISIBLE_DEVICES": str(args.other_gpu)}
    ctx.log_command("rosie", sid, cmd, env)
    r = run_cmd(cmd, log, env, ctx.out_root)
    ok, why, m, found_root, out_dir = rosie_component_status(
        sid, comp, ctx.rosie_roots)
    ok = ok and r["returncode"] == 0
    q = qc_base("rosie", row)
    q.update(component_id=comp, status="ran" if ok else "failed", action="rosie",
             started_at=r["started_at"], finished_at=r["finished_at"],
             runtime_s=r["runtime_s"], returncode=r["returncode"],
             n_components=1,
             n_patches=m.get("n_patches", ""), n_proteins=m.get("n_proteins", ""),
             output=out_dir or os.path.join(ctx.rosie_root, "results", sid, f"comp{comp}"),
             log=log, message=why if ok else (tail_log(log) or why))
    if ok:
        ctx.add_qc(q)
    else:
        err = tail_log(log) or why
        q["message"] = err[:500]
        ctx.add_qc(q, failure=dict(stage="rosie", slide_submitter_id=sid,
                                   component_id=comp, returncode=r["returncode"],
                                   log=log, error=err))
    return ok


def run_gpu0_stage(ctx, rows, metas):
    """STPath then ROSIE per slide, one subprocess per crop component."""
    args = ctx.args
    do_stpath = "stpath" in args.stage_set
    do_rosie = "rosie" in args.stage_set
    for r in rows:
        sid = r["slide_submitter_id"]
        meta = metas.get(sid)
        if meta is None:
            if do_stpath:
                record_failure(ctx, "stpath", sid, -1, "", "no usable crop metadata")
            if do_rosie:
                record_failure(ctx, "rosie", sid, -1, "", "no usable crop metadata")
            continue
        comps = [int(c["component_id"]) for c in meta.get("crops") or []]
        allow_legacy = len(comps) == 1
        if do_stpath:
            for comp in comps:
                ok, why, m, _root, found_dir = stpath_component_status(
                    sid, comp, ctx.stpath_roots, allow_legacy=allow_legacy)
                if ok and not args.force_stpath:
                    q = qc_base("stpath", r)
                    q.update(component_id=comp, status="skipped",
                             action="stpath-existing", n_components=1,
                             n_spots=m.get("n_spots", ""),
                             n_genes=m.get("n_genes", ""),
                             output=found_dir,
                             message=why)
                    ctx.add_qc(q)
                else:
                    print(f"[stpath] {sid} comp{comp} on GPU {args.other_gpu}")
                    try:
                        task_stpath(r, comp, ctx)
                    except Exception:
                        record_failure(ctx, "stpath", sid, -1,
                                       os.path.join(ctx.logs, "stpath",
                                                    f"{sid}.comp{comp}.log"),
                                       traceback.format_exc(), component_id=comp)
        if do_rosie:
            for comp in comps:
                ok, why, m, _root, found_dir = rosie_component_status(
                    sid, comp, ctx.rosie_roots, allow_legacy=allow_legacy)
                if ok and not args.force_rosie:
                    q = qc_base("rosie", r)
                    q.update(component_id=comp, status="skipped",
                             action="rosie-existing", n_components=1,
                             n_patches=m.get("n_patches", ""),
                             n_proteins=m.get("n_proteins", ""),
                             output=found_dir,
                             message=why)
                    ctx.add_qc(q)
                else:
                    print(f"[rosie] {sid} comp{comp} on GPU {args.other_gpu}")
                    try:
                        task_rosie(r, comp, ctx)
                    except Exception:
                        record_failure(ctx, "rosie", sid, -1,
                                       os.path.join(ctx.logs, "rosie",
                                                    f"{sid}.comp{comp}.log"),
                                       traceback.format_exc(), component_id=comp)
    ctx.flush()


# ---------------------------------------------------------------------------
# score indexes
# ---------------------------------------------------------------------------
def write_score_indexes(ctx, rows, metas):
    loki_rows = []
    for r in rows:
        sid = r["slide_submitter_id"]
        seen = set()
        for root in ctx.loki_roots:
            for d in sorted(glob.glob(os.path.join(root, "per_component", sid + ".comp*"))):
                name = os.path.basename(d)
                if name in seen:
                    continue
                sp = os.path.join(d, "summary.json")
                wp = os.path.join(d, "multi_region_spot_weight.csv")
                if not os.path.exists(sp):
                    continue
                try:
                    s = json.load(open(sp))
                except Exception:
                    continue
                seen.add(name)
                loki_rows.append(dict(
                    slide_submitter_id=sid, case_submitter_id=r.get("case_submitter_id", ""),
                    component_id=s.get("component_id", ""),
                    n_spots=s.get("n_spots_scored", ""),
                    tumor_median=s.get("tumor_score_median", ""),
                    immunity_median=s.get("immunity_score_median", ""),
                    mesenchyme_median=s.get("mesenchyme_score_median", ""),
                    spot_weight_csv=wp if os.path.exists(wp) else "",
                    summary_json=sp))
    if loki_rows:
        atomic_write_csv(os.path.join(ctx.scores_root, "loki_component_index.csv"),
                         loki_rows, list(loki_rows[0].keys()))

    st_rows = []
    for r in rows:
        sid = r["slide_submitter_id"]
        meta = metas.get(sid)
        if meta is None:
            continue
        allow_legacy = len(meta.get("crops") or []) == 1
        for c in meta.get("crops") or []:
            comp = int(c["component_id"])
            ok, _why, m, _root, d = stpath_component_status(
                sid, comp, ctx.stpath_roots, allow_legacy=allow_legacy)
            if ok:
                st_rows.append(dict(
                    slide_submitter_id=sid, case_submitter_id=r.get("case_submitter_id", ""),
                    component_id=comp,
                    n_spots=m.get("n_spots"), n_genes=m.get("n_genes"),
                    npz=os.path.join(d, "pred_gene_expression.npz"),
                    h5ad=os.path.join(d, "pred_gene_expression.h5ad"),
                    metrics_json=os.path.join(d, "metrics.json")))
    if st_rows:
        atomic_write_csv(os.path.join(ctx.scores_root, "stpath_index.csv"),
                         st_rows, list(st_rows[0].keys()))

    ro_rows = []
    for r in rows:
        sid = r["slide_submitter_id"]
        meta = metas.get(sid)
        if meta is None:
            continue
        allow_legacy = len(meta.get("crops") or []) == 1
        for c in meta.get("crops") or []:
            comp = int(c["component_id"])
            ok, _why, m, _root, d = rosie_component_status(
                sid, comp, ctx.rosie_roots, allow_legacy=allow_legacy)
            if ok:
                ro_rows.append(dict(
                    slide_submitter_id=sid, case_submitter_id=r.get("case_submitter_id", ""),
                    component_id=comp,
                    n_patches=m.get("n_patches"), n_proteins=m.get("n_proteins"),
                    npz=os.path.join(d, "protein_predictions.npz"),
                    csv=os.path.join(d, "protein_predictions.csv"),
                    metrics_json=os.path.join(d, "metrics.json")))
    if ro_rows:
        atomic_write_csv(os.path.join(ctx.scores_root, "rosie_index.csv"),
                         ro_rows, list(ro_rows[0].keys()))


# ---------------------------------------------------------------------------
# planning / main
# ---------------------------------------------------------------------------
def build_plan(ctx, rows):
    plan = {"crop": {"need": [], "skip": []},
            "loki": {"need": [], "skip": []},
            "stpath": {"need": [], "skip": [], "need_components": {}},
            "rosie": {"need": [], "skip": [], "need_components": {}}}
    for r in rows:
        sid = r["slide_submitter_id"]
        meta, why = load_crop_meta(sid, ctx.crop_root)
        if meta is None or ctx.args.force_crop:
            plan["crop"]["need"].append(sid)
        else:
            plan["crop"]["skip"].append(sid)
        if meta is None:
            # Stage 1 will create the crops; all downstream stages will need this slide.
            for st in ("loki", "stpath", "rosie"):
                if st in ctx.args.stage_set:
                    plan[st]["need"].append(sid)
            continue
        miss = loki_missing_components(sid, meta, ctx.loki_roots)
        if miss or ctx.args.force_loki:
            plan["loki"]["need"].append(sid)
        else:
            plan["loki"]["skip"].append(sid)
        miss_st = stpath_missing_components(sid, meta, ctx.stpath_roots)
        if miss_st or ctx.args.force_stpath:
            plan["stpath"]["need"].append(sid)
            plan["stpath"]["need_components"][sid] = (
                [c for c in (int(x["component_id"]) for x in meta.get("crops") or [])]
                if ctx.args.force_stpath else [c for c, _w in miss_st])
        else:
            plan["stpath"]["skip"].append(sid)
        miss_ro = rosie_missing_components(sid, meta, ctx.rosie_roots)
        if miss_ro or ctx.args.force_rosie:
            plan["rosie"]["need"].append(sid)
            plan["rosie"]["need_components"][sid] = (
                [c for c in (int(x["component_id"]) for x in meta.get("crops") or [])]
                if ctx.args.force_rosie else [c for c, _w in miss_ro])
        else:
            plan["rosie"]["skip"].append(sid)
    return plan


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort-csv", default=COHORT_DEFAULT)
    ap.add_argument("--crop-root", default=os.path.join(ROOT_DEFAULT, "tissue_crops"),
                    help="root that holds crops/<slide>/ (read by all models; crop stage writes here)")
    ap.add_argument("--out-root", default=ROOT_DEFAULT,
                    help="root for loki/, stpath/, rosie/, scores/, logs/, qc_production.csv, failures.csv")
    ap.add_argument("--scripts-dir", default=os.path.join(ROOT_DEFAULT, "scripts"))
    ap.add_argument("--stages", default="crop,stpath,rosie",
                    help="comma-separated subset of crop,loki,stpath,rosie "
                         "(R1.10 pan-cancer default: crop,stpath,rosie)")
    ap.add_argument("--only-slides", default=None,
                    help="comma-separated slide ids, or a .txt/.csv file (test subset)")
    ap.add_argument("--limit", type=int, default=0, help="first N selected slides (0 = all)")
    ap.add_argument("--crop-workers", type=int, default=7)
    ap.add_argument("--loki-gpu", type=int, default=1)
    ap.add_argument("--other-gpu", type=int, default=0, help="STPath and ROSIE GPU")
    ap.add_argument("--loki-batch-size", type=int, default=256)
    ap.add_argument("--stpath-batch", type=int, default=64)
    ap.add_argument("--rosie-batch", type=int, default=128)
    ap.add_argument("--loki-source-root", default=None,
                    help="optional pre-existing Loki output root to reuse/skip "
                         "(e.g. pilot loki_pilot); default: <out-root>/loki")
    ap.add_argument("--stpath-source-root", default=None,
                    help="optional pre-existing STPath output root to reuse/skip")
    ap.add_argument("--rosie-source-root", default=None,
                    help="optional pre-existing ROSIE output root to reuse/skip")
    ap.add_argument("--force", action="store_true", help="force all selected stages")
    ap.add_argument("--force-crop", action="store_true")
    ap.add_argument("--force-loki", action="store_true")
    ap.add_argument("--force-stpath", action="store_true")
    ap.add_argument("--force-rosie", action="store_true")
    ap.add_argument("--no-overlap", action="store_true",
                    help="run Loki fully before STPath/ROSIE (default: Loki on GPU1 overlaps GPU0 chain)")
    ap.add_argument("--loki-full-hash", action="store_true",
                    help="do not pass --skip-hash to Loki (hashes 7.6 GB checkpoint per slide)")
    ap.add_argument("--no-checkpoint-hash", action="store_true",
                    help="skip the driver's one-time checkpoint md5 verification")
    ap.add_argument("--allow-checkpoint-change", action="store_true")
    ap.add_argument("--allow-external-crop-write", action="store_true",
                    help="allow the crop stage to write into a --crop-root outside --out-root")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the resume plan and exit without running anything")
    ap.add_argument("--python-crop", default=PY_CROP_DEFAULT)
    ap.add_argument("--python-loki", default=PY_LOKI_DEFAULT)
    ap.add_argument("--python-stpath", default=PY_STPATH_DEFAULT)
    ap.add_argument("--python-rosie", default=PY_ROSIE_DEFAULT)
    return ap.parse_args()


def main():
    try:  # keep the console log live even when stdout is redirected
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass
    args = parse_args()
    args.stage_set = [s.strip() for s in args.stages.split(",") if s.strip()]
    bad = [s for s in args.stage_set if s not in ALL_STAGES]
    if bad:
        raise SystemExit(f"unknown stage(s): {bad}; choose from {ALL_STAGES}")
    if args.force:
        args.force_crop = args.force_loki = args.force_stpath = args.force_rosie = True
    args.loki_skip_hash = not args.loki_full_hash

    rows, missing_ids = select_rows(read_cohort(args.cohort_csv), args.only_slides)
    if missing_ids:
        print(f"[warn] {len(missing_ids)} requested slide(s) not in cohort: {missing_ids}")
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise SystemExit("no slides selected")

    ctx = Ctx(args)
    t_start, started = time.time(), now_iso()
    print(f"[run] out_root={ctx.out_root}")
    print(f"[run] crop_root={ctx.crop_root} ({'inside' if is_within(ctx.crop_root, ctx.out_root) else 'EXTERNAL'} out_root)")
    print(f"[run] cohort={args.cohort_csv} slides={len(rows)} stages={args.stage_set}")
    print(f"[run] gpus: loki={args.loki_gpu} stpath/rosie={args.other_gpu} "
          f"overlap={'no' if args.no_overlap else 'yes'} crop_workers={args.crop_workers}")

    # one-time checkpoint identity check (only when the Loki stage is selected)
    ckpt_md5 = None
    if "loki" in args.stage_set and not args.no_checkpoint_hash:
        if not os.path.exists(LOKI_CKPT):
            raise SystemExit(f"Loki checkpoint not found: {LOKI_CKPT}")
        print(f"[run] hashing Loki checkpoint (one-time): {LOKI_CKPT}")
        ckpt_md5 = md5_file(LOKI_CKPT)
        print(f"[run] checkpoint md5={ckpt_md5}")
        if ckpt_md5 != LOKI_CKPT_MD5 and not args.allow_checkpoint_change:
            raise SystemExit(
                f"Loki checkpoint md5 changed: {ckpt_md5} != {LOKI_CKPT_MD5}; "
                "pass --allow-checkpoint-change if intentional")

    plan = build_plan(ctx, rows)
    if args.dry_run:
        print(json.dumps(dict(cohort=args.cohort_csv, out_root=ctx.out_root,
                              crop_root=ctx.crop_root, stages=args.stage_set,
                              checkpoint_md5=ckpt_md5, plan=plan,
                              n_slides=len(rows)), indent=2, ensure_ascii=False))
        return

    manifest = dict(
        started_at=started, host=platform.node(), platform=platform.platform(),
        python=sys.version, argv=sys.argv, cwd=os.getcwd(),
        out_root=ctx.out_root, crop_root=ctx.crop_root,
        reuse_roots=dict(loki=ctx.loki_roots, stpath=ctx.stpath_roots,
                         rosie=ctx.rosie_roots),
        cohort_csv=os.path.abspath(args.cohort_csv), n_slides=len(rows),
        stages=args.stage_set, plan=plan,
        gpus=dict(loki=args.loki_gpu, stpath_rosie=args.other_gpu),
        overlap=not args.no_overlap, crop_workers=args.crop_workers,
        loki_checkpoint_md5=ckpt_md5,
        envs=dict(crop=args.python_crop, loki=args.python_loki,
                  stpath=args.python_stpath, rosie=args.python_rosie),
    )

    # ---- crop ------------------------------------------------------------
    if "crop" in args.stage_set:
        run_crop_stage(ctx, rows)
    else:
        print("[crop] stage not selected")

    # crop metadata for model stages (never trust a stale aggregate)
    metas = {}
    for r in rows:
        sid = r["slide_submitter_id"]
        meta, why = load_crop_meta(sid, ctx.crop_root)
        if meta is not None:
            metas[sid] = meta
        else:
            print(f"[warn] {sid}: no usable crop ({why})")
    if not os.path.exists(ctx.meta_json) and is_within(ctx.crop_root, ctx.out_root):
        n = rebuild_crop_aggregates(ctx.crop_root)
        print(f"[crop] aggregate metadata rebuilt on demand for {n} slides")
    if not os.path.exists(ctx.meta_json):
        raise SystemExit(f"crop metadata aggregate missing: {ctx.meta_json}")
    multi_crop = sorted(sid for sid, m in metas.items() if len(m.get("crops", [])) > 1)
    if multi_crop:
        print(f"[run] {len(multi_crop)} slide(s) have >1 kept crop; STPath/ROSIE "
              f"will process every component: {multi_crop}")
        with open(os.path.join(ctx.logs, "multi_crop_slides.txt"), "w", encoding="utf-8") as fh:
            for sid in multi_crop:
                comps = [int(c["component_id"]) for c in metas[sid]["crops"]]
                fh.write(f"{sid}\t{len(comps)}\t{comps}\n")

    # ---- loki + gpu0 chain ----------------------------------------------
    do_loki = "loki" in args.stage_set
    do_gpu0 = bool({"stpath", "rosie"} & set(args.stage_set))
    if do_loki and do_gpu0 and not args.no_overlap:
        print("[run] overlapping Loki (GPU%d) with STPath->ROSIE (GPU%d)"
              % (args.loki_gpu, args.other_gpu))
        with ThreadPoolExecutor(max_workers=2) as ex:
            f1 = ex.submit(run_loki_stage, ctx, rows, metas)
            f2 = ex.submit(run_gpu0_stage, ctx, rows, metas)
            for f in (f1, f2):
                f.result()
    else:
        if do_loki:
            run_loki_stage(ctx, rows, metas)
        else:
            print("[loki] stage not selected")
        if do_gpu0:
            run_gpu0_stage(ctx, rows, metas)
        else:
            print("[stpath/rosie] stages not selected")

    ctx.flush()
    write_score_indexes(ctx, rows, metas)

    # ---- summaries -------------------------------------------------------
    total = round(time.time() - t_start, 1)
    n_fail = len(ctx.failures)
    by_stage = {}
    for q in ctx.qc_rows:
        s = by_stage.setdefault(q["stage"], {"ran": 0, "skipped": 0, "failed": 0})
        if q["status"] in s:
            s[q["status"]] += 1
    manifest.update(finished_at=now_iso(), runtime_s=total,
                    qc_rows=len(ctx.qc_rows), failures=len(ctx.failures),
                    by_stage=by_stage,
                    multi_crop_slides=multi_crop,
                    qc_csv=os.path.join(ctx.out_root, "qc_production.csv"),
                    failures_csv=os.path.join(ctx.out_root, "failures.csv"),
                    commands_log=os.path.join(ctx.logs, "commands.log"),
                    score_indexes=dict(
                        loki=os.path.join(ctx.scores_root, "loki_component_index.csv"),
                        stpath=os.path.join(ctx.scores_root, "stpath_index.csv"),
                        rosie=os.path.join(ctx.scores_root, "rosie_index.csv")))
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest_path = os.path.join(ctx.logs, f"run_manifest_{ts}.json")
    atomic_write_json(manifest_path, manifest)

    # human-readable failure list
    with open(os.path.join(ctx.out_root, "failures.txt"), "w", encoding="utf-8") as fh:
        if not ctx.failures:
            fh.write("no failures\n")
        for f in ctx.failures:
            fh.write(f"{f['stage']}\t{f['slide_submitter_id']}\trc={f['returncode']}\t{f['log']}\n")
            fh.write((f.get("error") or "") + "\n" + "-" * 70 + "\n")

    print("\n[summary] stages=" + ", ".join(f"{k}:{v}" for k, v in by_stage.items()))
    print(f"[summary] qc={manifest['qc_csv']}")
    print(f"[summary] failures={n_fail} -> {manifest['failures_csv']}")
    print(f"[summary] manifest={manifest_path}")
    print(f"[summary] total wall time {total/60:.1f} min")
    if n_fail:
        print("[summary] FAILED: see failures.csv", file=sys.stderr)
        return 1
    print("[summary] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
