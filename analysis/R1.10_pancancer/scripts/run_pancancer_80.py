#!/usr/bin/env python3
"""R1.10 pan-cancer 80-slide runner: crop -> STPath -> ROSIE.

One slide per invocation of each model, always on the slide's FIRST (largest)
crop component from ``crops/<slide>/crop_meta.json``:

  crop   -> crop_tissue.py, one subprocess per missing slide (resumable)
  stpath -> run_stpath_pilot.py --component-id <largest> on --stpath-gpu
  rosie  -> run_rosie_pilot.py  --component-id <largest> on --rosie-gpu

Outputs (all under --out-root unless noted):
  tissue_crops/crops/<slide>/                  crop TIFF + crop_meta.json (--crop-root)
  stpath/results/<slide>/comp<id>/             STPath h5ad/npz/spots/metrics
  rosie/results/<slide>/comp<id>/              ROSIE csv/npz/grid/metrics
  logs/crop/<slide>.log                        per-slide log, one per stage
  logs/stpath/<slide>.log
  logs/rosie/<slide>.log
  logs/meta/<slide>.json                       per-slide crop_meta passed to the models
  logs/commands.log                            every subprocess command
  qc_pancancer_80.csv                          one row per stage x slide
  failures_pancancer_80.csv                    failures with log path / tail
  logs/run_manifest_<timestamp>.json           run provenance + summary

Resume: a stage is skipped for a slide when its outputs already exist and pass
a structural/numerical check (crop TIFF sizes + mask; STPath metrics+npz+h5ad+
spots; ROSIE metrics+npz+csv+grid).  --force-<stage> recomputes.  A
--crop-source-root lets a dry run / test reuse crops that live in another tree
(e.g. pilot/tissue_crops) without writing into it.  --stpath-source-root and
--rosie-source-root do the same for model outputs.  Fresh outputs under
--out-root always win over a reuse root.

STPath organ tokens come from the cohort ``organ`` column with the two
tokenizer aliases applied (Colon -> colon, Stomach -> stomach); every slide is
passed ``--tech Visium``.  The two models run concurrently by default on
--stpath-gpu (0) and --rosie-gpu (1); use --serial-models to run them one after
the other.

Nothing under /data4 (TCGA) is written.  Crop writes are refused when
--crop-root is outside --out-root unless --allow-external-crop-write is set.
"""
import argparse
import csv
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

ROOT_DEFAULT = "/path/to/histoviriomics/analysis/R1.10_pancancer"
COHORT_DEFAULT = os.path.join(ROOT_DEFAULT, "cohort/cohort_80_adapter.csv")

PY_CROP_DEFAULT = "/path/to/software/anaconda3/bin/python"
PY_STPATH_DEFAULT = "/path/to/software/anaconda3/envs/stpath/bin/python"
PY_ROSIE_DEFAULT = "/path/to/software/anaconda3/envs/ROSIE/bin/python"

STPATH_ROOT = "/path/to/models/STPath-main"
STPATH_ASSETS = [
    os.path.join(STPATH_ROOT, "pretrained_weights/gigapath/pytorch_model.bin"),
    os.path.join(STPATH_ROOT, "pretrained_weights/stpath/stfm.pth"),
    os.path.join(STPATH_ROOT, "utils_data/symbol2ensembl.json"),
    os.path.join(STPATH_ROOT, "gene_st.csv"),
]
ROSIE_MODEL = "/path/to/data/raw_data/CZ/rosie-main/rosie-main/best_model_single.pth"

# Cohort project -> STPath organ token.  The two colorectal organs MUST be
# lowercase: STPath's organ_align_mapping only contains "colon"/"stomach" and
# silently encodes capitalized forms to <pad> (id 0).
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
KNOWN_ORGAN_TOKENS = {"Breast", "Kidney", "Brain", "Uterus", "colon",
                      "stomach", "Lung", "Skin"}
STPATH_TECH = "Visium"

STAGES = ("crop", "stpath", "rosie")
QC_FIELDS = ["stage", "slide_submitter_id", "project", "organ", "organ_token",
             "component_id", "status", "action", "started_at", "finished_at",
             "runtime_s", "returncode", "n_crops", "n_components", "n_spots",
             "n_genes", "n_patches", "n_proteins", "output", "log", "message"]
FAIL_FIELDS = ["stage", "slide_submitter_id", "project", "component_id",
               "returncode", "log", "error"]

STPATH_FILES = ("metrics.json", "pred_gene_expression.npz",
                "pred_gene_expression.h5ad", "spots.csv")
ROSIE_FILES = ("metrics.json", "protein_predictions.npz",
               "protein_predictions.csv", "protein_grid.npy")


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def now_iso():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def is_within(path, parent):
    path, parent = os.path.abspath(path), os.path.abspath(parent)
    try:
        return os.path.commonpath([path, parent]) == parent
    except ValueError:
        return False


def atomic_write_json(path, obj):
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def atomic_write_csv(path, rows, fieldnames):
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    # Unique temp name: crop workers and the two model threads flush concurrently.
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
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
        return "".join(lines[-n:]).strip()[-limit:]
    except Exception as exc:  # pragma: no cover - defensive
        return f"<could not read log: {exc}>"


def nearest_existing_dir(path):
    p = os.path.abspath(path)
    while not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            return "/"
        p = parent
    return p


def disk_free_gb(path):
    try:
        return round(shutil.disk_usage(nearest_existing_dir(path)).free / 1e9, 1)
    except Exception:
        return None


def read_cohort(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"cohort CSV is empty: {path}")
    required = ("slide_submitter_id", "absolute_path", "file_name",
                "project", "organ")
    for i, r in enumerate(rows, start=2):
        for key in required:
            if not (r.get(key) or "").strip():
                raise SystemExit(f"cohort row {i} missing {key}: {path}")
    return rows


def read_id_list(spec):
    """Comma list, or .txt (one per line) / .csv (slide_submitter_id column)."""
    if os.path.isfile(spec):
        if spec.lower().endswith(".csv"):
            with open(spec, newline="", encoding="utf-8-sig") as fh:
                ids = [(r.get("slide_submitter_id")
                        or r.get("slide_barcode")
                        or r.get("slide_id") or "").strip()
                       for r in csv.DictReader(fh)]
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


def organ_token_for_row(row):
    """STPath token from the cohort organ, with Colon/Stomach normalized."""
    organ = (row.get("organ") or "").strip()
    if organ in ORGAN_TOKEN_ALIASES:
        return ORGAN_TOKEN_ALIASES[organ]
    if organ.lower() in ("colon", "stomach"):
        return organ.lower()
    if organ:
        return organ
    return PROJECT_ORGAN_TOKEN.get((row.get("project") or "").strip(), "")


def project_cancer_type(row):
    project = (row.get("project") or "").strip()
    if project.startswith("TCGA-") and "-" in project:
        return project.split("-", 1)[1]
    return project


# ---------------------------------------------------------------------------
# crop metadata / output checks
# ---------------------------------------------------------------------------
def inspect_crop(root, sid):
    """Return (meta, message); meta is None unless crops are structurally valid."""
    meta_path = os.path.join(root, "crops", sid, "crop_meta.json")
    if not os.path.exists(meta_path):
        return None, "missing crop_meta.json"
    try:
        with open(meta_path, encoding="utf-8") as fh:
            meta = json.load(fh)
    except Exception as exc:
        return None, f"unreadable crop_meta.json: {exc}"
    if meta.get("error"):
        return None, "crop_meta.json contains error"
    if meta.get("slide_submitter_id") != sid:
        return None, "crop_meta.json slide_submitter_id mismatch"
    crops = meta.get("crops") or []
    if not crops:
        return None, "no crops in crop_meta.json"
    for c in crops:
        for key in ("component_id", "file", "mask_file",
                    "saved_width", "saved_height"):
            if key not in c:
                return None, f"crop entry missing {key}"
        p = os.path.join(root, c["file"])
        if not os.path.exists(p):
            return None, f"missing crop file {c['file']}"
        expected = c.get("file_bytes")
        if expected and os.path.getsize(p) != int(expected):
            return None, f"size mismatch for {c['file']}"
        m = os.path.join(root, c["mask_file"])
        if not os.path.exists(m) or os.path.getsize(m) == 0:
            return None, f"missing/empty crop mask {c['mask_file']}"
    return meta, f"{len(crops)} crop(s)"


def find_crop(ctx, sid):
    """Return (meta, root, message) from the first root that has valid crops."""
    reasons = []
    for root in ctx.crop_roots:
        meta, msg = inspect_crop(root, sid)
        if meta is not None:
            return meta, root, msg
        reasons.append(f"{root}: {msg}")
    return None, None, "; ".join(reasons)


def crop_area(c):
    try:
        return float(c.get("tissue_area_mm2") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def select_crop(meta):
    """First/largest kept crop: crop_tissue.py sorts components by tissue area.

    We still compare tissue_area_mm2 explicitly so the choice is stable if a
    hand-edited crop_meta.json is out of order; ties keep the first entry.
    """
    crops = meta.get("crops") or []
    if not crops:
        return None
    return max(crops, key=crop_area)


def crop_mtime(crop_root, crop):
    """mtime of the selected crop TIFF, used to reject model outputs older than it."""
    try:
        return os.path.getmtime(os.path.join(crop_root, crop["file"]))
    except OSError:
        return None


def crop_selection_message(meta, crop):
    n = len(meta.get("crops") or [])
    return (f"selected comp{int(crop['component_id'])} "
            f"(tissue_area_mm2={crop_area(crop):.1f}; largest/first of {n})")


def write_slide_meta(ctx, sid, meta):
    path = os.path.join(ctx.meta_dir, sid + ".json")
    atomic_write_json(path, [meta])
    return path


def rebuild_primary_crop_meta_all(ctx):
    """Refresh <crop-root>/crop_meta_all.json from per-slide metas (primary only)."""
    root = ctx.crop_root
    if not is_within(root, ctx.out_root):
        return None
    crops_dir = os.path.join(root, "crops")
    if not os.path.isdir(crops_dir):
        return None
    metas = []
    for sid in sorted(os.listdir(crops_dir)):
        if os.path.isdir(os.path.join(crops_dir, sid)):
            meta, _why = inspect_crop(root, sid)
            if meta is not None:
                metas.append(meta)
    if not metas:
        return None
    path = os.path.join(root, "crop_meta_all.json")
    atomic_write_json(path, metas)
    return path


def provenance_note(stage, metrics, row):
    """Non-fatal note when reused metrics disagree with the cohort row."""
    notes = []
    project = (row.get("project") or "").strip()
    m_project = (metrics.get("project") or "").strip()
    if m_project and project and m_project != project:
        notes.append(f"metrics project={m_project} != cohort {project}")
    m_ct = (metrics.get("cancer_type") or "").strip()
    expected_ct = project_cancer_type(row)
    if m_ct and expected_ct and m_ct != expected_ct:
        notes.append(f"metrics cancer_type={m_ct} != cohort {expected_ct}")
    if stage == "stpath":
        m_organ = (metrics.get("organ") or "").strip()
        token = organ_token_for_row(row)
        if m_organ and token and m_organ != token:
            notes.append(f"metrics organ={m_organ} != token {token}")
    return "; ".join(notes)


def check_model_output(stage, roots, sid, comp, row, strict_provenance=False,
                       crop_mtime_value=None):
    """Return (ok, why, metrics, result_dir, provenance_note)."""
    files = STPATH_FILES if stage == "stpath" else ROSIE_FILES
    why = "missing outputs"
    note = ""
    for root in roots:
        d = os.path.join(root, "results", sid, f"comp{comp}")
        missing = [f for f in files
                   if not os.path.exists(os.path.join(d, f))]
        if missing:
            why = f"missing {missing[0]} in {d}"
            continue
        empty = [f for f in files
                 if os.path.getsize(os.path.join(d, f)) == 0]
        if empty:
            why = f"empty {empty[0]} in {d}"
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
        if m.get("component_id") is None or int(m["component_id"]) != int(comp):
            why = f"metrics component_id={m.get('component_id')} != {comp}"
            continue
        if stage == "stpath":
            if int(m.get("n_spots", 0) or 0) <= 0:
                why = "n_spots <= 0"
                continue
            if int(m.get("n_genes", 0) or 0) <= 0:
                why = "n_genes <= 0"
                continue
        else:
            if int(m.get("n_patches", 0) or 0) <= 0:
                why = "n_patches <= 0"
                continue
            if int(m.get("n_proteins", 0) or 0) <= 0:
                why = "n_proteins <= 0"
                continue
        if int(m.get("n_nonfinite", 0) or 0):
            why = f"n_nonfinite={m.get('n_nonfinite')}"
            continue
        if crop_mtime_value is not None:
            try:
                out_mtime = os.path.getmtime(os.path.join(d, "metrics.json"))
            except OSError:
                out_mtime = None
            if out_mtime is not None and out_mtime < crop_mtime_value - 2.0:
                why = "model outputs older than the selected crop"
                continue
        note = provenance_note(stage, m, row)
        if strict_provenance and note:
            why = f"stale provenance: {note}"
            continue
        detail = (f"comp{comp}: {m.get('n_spots')} spots x {m.get('n_genes')} genes"
                  if stage == "stpath" else
                  f"comp{comp}: {m.get('n_patches')} patches x {m.get('n_proteins')} proteins")
        return True, detail, m, d, note
    return False, why, {}, None, note


# ---------------------------------------------------------------------------
# process execution / context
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
    return dict(returncode=int(proc.returncode),
                runtime_s=round(time.time() - t0, 1),
                started_at=started, finished_at=now_iso(),
                cmd=cmd, log=log_path)


class Ctx:
    def __init__(self, args, create=True):
        self.args = args
        self.out_root = os.path.abspath(args.out_root)
        self.crop_root = os.path.abspath(args.crop_root)
        self.scripts = os.path.abspath(args.scripts_dir)
        self.logs = os.path.join(self.out_root, "logs")
        self.meta_dir = os.path.join(self.logs, "meta")
        self.stpath_root = os.path.join(self.out_root, "stpath")
        self.rosie_root = os.path.join(self.out_root, "rosie")
        self.crop_roots = [self.crop_root]
        if args.crop_source_root:
            r = os.path.abspath(args.crop_source_root)
            if r not in self.crop_roots:
                self.crop_roots.append(r)

        def _roots(primary, reuse):
            roots = [os.path.abspath(primary)]
            if reuse:
                r = os.path.abspath(reuse)
                if r not in roots:
                    roots.append(r)
            return roots
        self.stpath_roots = _roots(self.stpath_root, args.stpath_source_root)
        self.rosie_roots = _roots(self.rosie_root, args.rosie_source_root)
        self.stages = args.stage_set
        # --force-crop only has a meaning when the crop stage actually runs.
        self.force_crop = args.force_crop and "crop" in args.stage_set
        self.lock = threading.Lock()
        self.io_lock = threading.Lock()
        self.qc_rows = []
        self.failures = []
        self.slide_crops = {}
        if create:
            for d in (self.logs, self.meta_dir, self.stpath_root,
                      self.rosie_root):
                ensure_dir(d)
            for stage in STAGES:
                ensure_dir(os.path.join(self.logs, stage))

    def add_qc(self, row, failure=None):
        with self.lock:
            self.qc_rows.append(row)
            if failure:
                self.failures.append(failure)
        self.flush()

    def add_failure(self, failure):
        with self.lock:
            self.failures.append(failure)
        self.flush()

    def flush(self):
        order = {s: i for i, s in enumerate(STAGES)}
        # io_lock serializes the two QC/failure file rewrites; the snapshot
        # itself needs the data lock.
        with self.io_lock:
            with self.lock:
                rows = sorted(self.qc_rows,
                              key=lambda q: (order.get(q["stage"], 9),
                                             q["slide_submitter_id"],
                                             str(q["component_id"])))
                fails = sorted(self.failures,
                               key=lambda f: (order.get(f["stage"], 9),
                                              f["slide_submitter_id"],
                                              str(f["component_id"])))
            atomic_write_csv(os.path.join(self.out_root,
                                          "qc_pancancer_80.csv"),
                             rows, QC_FIELDS)
            atomic_write_csv(os.path.join(self.out_root,
                                          "failures_pancancer_80.csv"),
                             fails, FAIL_FIELDS)

    def log_command(self, stage, sid, cmd, env_extra):
        line = f"{now_iso()}\t{stage}\t{sid}\t{env_extra}\t{shlex.join(cmd)}"
        with self.lock:
            with open(os.path.join(self.logs, "commands.log"), "a",
                      encoding="utf-8") as fh:
                fh.write(line + "\n")


def qc_base(stage, row):
    return dict(stage=stage,
                slide_submitter_id=row.get("slide_submitter_id", ""),
                project=row.get("project", ""),
                organ=row.get("organ", ""),
                organ_token=organ_token_for_row(row),
                component_id="", status="", action="",
                started_at="", finished_at="", runtime_s="", returncode="",
                n_crops="", n_components="", n_spots="", n_genes="",
                n_patches="", n_proteins="", output="", log="", message="")


def record_failure(ctx, stage, row, rc, log, error, component_id=""):
    ctx.add_qc(dict(qc_base(stage, row), component_id=component_id,
                    status="failed", returncode=rc, log=log,
                    message=(error or "")[:500]),
               failure=dict(stage=stage,
                            slide_submitter_id=row.get("slide_submitter_id", ""),
                            project=row.get("project", ""),
                            component_id=component_id, returncode=rc,
                            log=log, error=error))


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def build_crop_cmd(ctx, row):
    args = ctx.args
    sid = row["slide_submitter_id"]
    return [args.python_crop,
            os.path.join(ctx.scripts, "crop_tissue.py"),
            "--cohort-csv", os.path.abspath(args.cohort_csv),
            "--out-dir", ctx.crop_root,
            "--only", sid,
            "--workers", str(args.crop_workers),
            "--skip-existing",
            "--no-aggregate",
            "--result-json", os.path.join(ctx.logs, "crop",
                                          sid + ".result.json")]


def build_model_cmd(ctx, row, stage, comp, crop_root, meta_path):
    args = ctx.args
    sid = row["slide_submitter_id"]
    if stage == "stpath":
        return [args.python_stpath,
                os.path.join(ctx.scripts, "run_stpath_pilot.py"),
                "--slide-id", sid,
                "--component-id", str(comp),
                "--crops-root", crop_root,
                "--out-root", ctx.stpath_root,
                "--meta-json", meta_path,
                "--gpu", str(args.stpath_gpu),
                "--batch", str(args.stpath_batch),
                "--organ", organ_token_for_row(row),
                "--tech", STPATH_TECH]
    return [args.python_rosie,
            os.path.join(ctx.scripts, "run_rosie_pilot.py"),
            "--slide-id", sid,
            "--component-id", str(comp),
            "--crops-root", crop_root,
            "--out-root", ctx.rosie_root,
            "--meta-json", meta_path,
            "--gpu", str(args.rosie_gpu),
            "--batch", str(args.rosie_batch)]


# ---------------------------------------------------------------------------
# stage: crop
# ---------------------------------------------------------------------------
def task_crop(row, ctx):
    sid = row["slide_submitter_id"]
    log = os.path.join(ctx.logs, "crop", sid + ".log")
    cmd = build_crop_cmd(ctx, row)
    ctx.log_command("crop", sid, cmd, {})
    r = run_cmd(cmd, log, {}, ctx.out_root)
    meta, why = inspect_crop(ctx.crop_root, sid)
    ok = r["returncode"] == 0 and meta is not None
    q = qc_base("crop", row)
    q.update(status="ran" if ok else "failed", action="crop-new",
             started_at=r["started_at"], finished_at=r["finished_at"],
             runtime_s=r["runtime_s"], returncode=r["returncode"],
             output=os.path.join(ctx.crop_root, "crops", sid),
             log=log, message=why)
    if ok:
        q["n_crops"] = len(meta.get("crops") or [])
        q["n_components"] = len(meta.get("crops") or [])
        ctx.add_qc(q)
    else:
        err = tail_log(log) or why
        q["message"] = err[:500]
        ctx.add_qc(q, failure=dict(stage="crop",
                                   slide_submitter_id=sid,
                                   project=row.get("project", ""),
                                   component_id="",
                                   returncode=r["returncode"],
                                   log=log, error=err))
    return ok


def run_crop_stage(ctx, rows):
    args = ctx.args
    todo = []
    for row in rows:
        sid = row["slide_submitter_id"]
        meta, root, why = find_crop(ctx, sid)
        if meta is not None and not ctx.force_crop:
            q = qc_base("crop", row)
            q.update(status="skipped", action="crop-existing",
                     n_crops=len(meta.get("crops") or []),
                     n_components=len(meta.get("crops") or []),
                     output=os.path.join(root, "crops", sid),
                     message=f"{why} in {root}")
            ctx.add_qc(q)
        else:
            todo.append(row)
    if not todo:
        print(f"[crop] all {len(rows)} slides already have valid crops; nothing to do")
        rebuilt = rebuild_primary_crop_meta_all(ctx)
        if rebuilt:
            print(f"[crop] refreshed aggregate -> {rebuilt}")
        ctx.flush()
        return
    if not is_within(ctx.crop_root, ctx.out_root) and not args.allow_external_crop_write:
        raise SystemExit(
            f"refusing to crop into external root {ctx.crop_root} (outside "
            f"{ctx.out_root}); pass --allow-external-crop-write if intended. "
            "Existing crops in --crop-source-root are still reused.")
    print(f"[crop] {len(todo)}/{len(rows)} slides need crops; "
          f"{args.crop_workers} crop_tissue.py processes "
          f"(each --workers {args.crop_workers}, one slide per process)")
    with ThreadPoolExecutor(max_workers=max(1, args.crop_workers)) as ex:
        futs = {ex.submit(task_crop, r, ctx): r for r in todo}
        for fut in as_completed(futs):
            row = futs[fut]
            try:
                fut.result()
            except Exception:
                record_failure(ctx, "crop", row, -1,
                               os.path.join(ctx.logs, "crop",
                                            row["slide_submitter_id"] + ".log"),
                               traceback.format_exc())
    rebuilt = rebuild_primary_crop_meta_all(ctx)
    if rebuilt:
        print(f"[crop] aggregate metadata -> {rebuilt}")
    ctx.flush()


# ---------------------------------------------------------------------------
# stage: stpath / rosie
# ---------------------------------------------------------------------------
def task_model(ctx, row, stage, meta, crop_root, comp):
    args = ctx.args
    sid = row["slide_submitter_id"]
    log = os.path.join(ctx.logs, stage, sid + ".log")
    meta_path = write_slide_meta(ctx, sid, meta)
    cmd = build_model_cmd(ctx, row, stage, comp, crop_root, meta_path)
    gpu = args.stpath_gpu if stage == "stpath" else args.rosie_gpu
    env_extra = {"CUDA_VISIBLE_DEVICES": str(gpu)}
    ctx.log_command(stage, sid, cmd,
                    {"organ_token": organ_token_for_row(row),
                     "component_id": comp, "gpu": gpu})
    r = run_cmd(cmd, log, env_extra, ctx.out_root)
    roots = ctx.stpath_roots if stage == "stpath" else ctx.rosie_roots
    crop = next((c for c in meta.get("crops") or []
                 if int(c["component_id"]) == int(comp)), None)
    ok, why, m, d, note = check_model_output(
        stage, roots, sid, comp, row,
        strict_provenance=args.strict_provenance,
        crop_mtime_value=crop_mtime(crop_root, crop) if crop else None)
    ok = ok and r["returncode"] == 0
    q = qc_base(stage, row)
    q.update(component_id=comp, status="ran" if ok else "failed",
             action=f"{stage}-new",
             started_at=r["started_at"], finished_at=r["finished_at"],
             runtime_s=r["runtime_s"], returncode=r["returncode"],
             n_crops=len(meta.get("crops") or []),
             n_components=len(meta.get("crops") or []),
             output=d or os.path.join(
                 ctx.stpath_root if stage == "stpath" else ctx.rosie_root,
                 "results", sid, f"comp{comp}"),
             log=log, message=why + (f" [{note}]" if note else ""))
    if stage == "stpath":
        q["n_spots"] = m.get("n_spots", "")
        q["n_genes"] = m.get("n_genes", "")
    else:
        q["n_patches"] = m.get("n_patches", "")
        q["n_proteins"] = m.get("n_proteins", "")
    if ok:
        ctx.add_qc(q)
    else:
        err = tail_log(log) or why
        q["message"] = err[:500]
        ctx.add_qc(q, failure=dict(stage=stage, slide_submitter_id=sid,
                                   project=row.get("project", ""),
                                   component_id=comp,
                                   returncode=r["returncode"],
                                   log=log, error=err))
    return ok


def run_model_stage(ctx, rows, stage):
    args = ctx.args
    force = (args.force_stpath if stage == "stpath" else args.force_rosie) \
        or ctx.force_crop
    roots = ctx.stpath_roots if stage == "stpath" else ctx.rosie_roots
    gpu = args.stpath_gpu if stage == "stpath" else args.rosie_gpu
    skipped = ran = failed = 0
    for row in rows:
        sid = row["slide_submitter_id"]
        info = ctx.slide_crops.get(sid)
        if info is None:
            record_failure(ctx, stage, row, -1, "",
                           "no valid crop metadata for slide")
            failed += 1
            continue
        meta, crop_root = info
        crop = select_crop(meta)
        if crop is None:
            record_failure(ctx, stage, row, -1, "",
                           "crop_meta.json has no crops", component_id="")
            failed += 1
            continue
        comp = int(crop["component_id"])
        ok, why, m, d, note = check_model_output(
            stage, roots, sid, comp, row,
            strict_provenance=args.strict_provenance,
            crop_mtime_value=crop_mtime(crop_root, crop))
        if ok and not force:
            q = qc_base(stage, row)
            q.update(component_id=comp, status="skipped",
                     action=f"{stage}-existing",
                     n_crops=len(meta.get("crops") or []),
                     n_components=len(meta.get("crops") or []),
                     output=d, message=why + (f" [{note}]" if note else ""))
            if stage == "stpath":
                q["n_spots"] = m.get("n_spots", "")
                q["n_genes"] = m.get("n_genes", "")
            else:
                q["n_patches"] = m.get("n_patches", "")
                q["n_proteins"] = m.get("n_proteins", "")
            ctx.add_qc(q)
            skipped += 1
            continue
        print(f"[{stage}] {sid} comp{comp} on GPU {gpu} "
              f"({crop_selection_message(meta, crop)})")
        try:
            if task_model(ctx, row, stage, meta, crop_root, comp):
                ran += 1
            else:
                failed += 1
        except Exception:
            record_failure(ctx, stage, row, -1,
                           os.path.join(ctx.logs, stage, sid + ".log"),
                           traceback.format_exc(), component_id=comp)
            failed += 1
    ctx.flush()
    print(f"[{stage}] ran={ran} skipped={skipped} failed={failed}")


def run_model_stages(ctx, rows):
    stages = [s for s in ("stpath", "rosie") if s in ctx.stages]
    if not stages:
        print("[stpath/rosie] stages not selected")
        return
    gpus = {"stpath": ctx.args.stpath_gpu, "rosie": ctx.args.rosie_gpu}
    concurrent = (len(stages) == 2 and not ctx.args.serial_models
                  and gpus["stpath"] != gpus["rosie"])
    if concurrent:
        print(f"[run] running STPath (GPU {gpus['stpath']}) and ROSIE "
              f"(GPU {gpus['rosie']}) concurrently")
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = {ex.submit(run_model_stage, ctx, rows, s): s
                    for s in stages}
            for fut in as_completed(futs):
                fut.result()
    else:
        for s in stages:
            run_model_stage(ctx, rows, s)


# ---------------------------------------------------------------------------
# planning / preflight
# ---------------------------------------------------------------------------
def plan_stage(ctx, row, stage, meta, crop_root):
    """Return ('need'|'skip'|'no-crop'|'not-selected', component, detail)."""
    if stage not in ctx.stages:
        return "not-selected", None, ""
    if meta is None:
        return "no-crop", None, "no valid crop"
    crop = select_crop(meta)
    comp = int(crop["component_id"])
    if stage == "crop":
        return "skip", comp, crop_selection_message(meta, crop)
    if ctx.force_crop:
        return "need", comp, "crop is forced; model outputs are stale"
    roots = ctx.stpath_roots if stage == "stpath" else ctx.rosie_roots
    force = ctx.args.force_stpath if stage == "stpath" else ctx.args.force_rosie
    ok, why, _m, _d, note = check_model_output(
        stage, roots, row["slide_submitter_id"], comp, row,
        strict_provenance=ctx.args.strict_provenance,
        crop_mtime_value=crop_mtime(crop_root, crop))
    if ok and not force:
        return "skip", comp, why + (f" [{note}]" if note else "")
    return "need", comp, why + (f" [{note}]" if note else "")


def build_plan(ctx, rows):
    slides = []
    summary = {s: {"need": 0, "skip": 0, "no-crop": 0, "not-selected": 0}
               for s in STAGES}
    organ_tokens = {}
    projects = {}
    for row in rows:
        sid = row["slide_submitter_id"]
        project = (row.get("project") or "").strip()
        token = organ_token_for_row(row)
        projects[project] = projects.get(project, 0) + 1
        organ_tokens[project] = token
        meta, root, crop_why = find_crop(ctx, sid)
        if "crop" in ctx.stages:
            crop_state = "need" if (meta is None or ctx.force_crop) else "skip"
        else:
            crop_state = "not-selected"
        rec = dict(slide_submitter_id=sid, project=project,
                   organ=row.get("organ", ""), organ_token=token,
                   crop_root=root, component_id=None,
                   crop=crop_state, stpath="", rosie="")
        if meta is not None:
            crop = select_crop(meta)
            rec["component_id"] = int(crop["component_id"])
            rec["n_crops"] = len(meta.get("crops") or [])
            rec["crop_detail"] = crop_selection_message(meta, crop)
        else:
            rec["crop_detail"] = crop_why
        for stage in ("stpath", "rosie"):
            status, comp, detail = plan_stage(ctx, row, stage, meta, root or ctx.crop_root)
            rec[stage] = status
            rec[stage + "_detail"] = detail
        if crop_state == "need":
            summary["crop"]["need"] += 1
            statuses = {}
            for stage in ("stpath", "rosie"):
                if stage in ctx.stages:
                    # Crop stage will create the crop before the models run.
                    rec[stage] = "need"
                    rec[stage + "_detail"] = "crop produced by crop stage first"
                    statuses[stage] = "need"
                else:
                    rec[stage] = "not-selected"
                    statuses[stage] = "not-selected"
        else:
            summary["crop"][crop_state] += 1
            statuses = {"stpath": rec["stpath"], "rosie": rec["rosie"]}
        for stage in ("stpath", "rosie"):
            summary[stage][statuses[stage]] += 1
        slides.append(rec)

    # Command templates (placeholders for slides whose crops do not exist yet).
    placeholder_crop_root = ctx.crop_root
    placeholder_meta = os.path.join(ctx.meta_dir, "<slide_submitter_id>.json")
    cmd_templates = {}
    if "crop" in ctx.stages:
        first = next((r for r in rows), rows[0])
        cmd_templates["crop"] = build_crop_cmd(ctx, first)
        cmd_templates["crop"][cmd_templates["crop"].index("--only") + 1] = "<slide_submitter_id>"
        result_i = cmd_templates["crop"].index("--result-json") + 1
        cmd_templates["crop"][result_i] = "<logs>/crop/<slide_submitter_id>.result.json"
    for stage in ("stpath", "rosie"):
        if stage in ctx.stages:
            first = next((r for r in rows), rows[0])
            cmd_templates[stage] = build_model_cmd(
                ctx, first, stage, "<component_id>",
                placeholder_crop_root, placeholder_meta)
    examples = {}
    for stage in ("stpath", "rosie"):
        if stage not in ctx.stages:
            continue
        rec = next((r for r in slides
                    if r[stage] == "need" and r["component_id"] is not None), None)
        if rec:
            row = next(r for r in rows
                       if r["slide_submitter_id"] == rec["slide_submitter_id"])
            _meta, found_root, _why = find_crop(ctx, rec["slide_submitter_id"])
            crop_root = found_root or ctx.crop_root
            examples[stage] = build_model_cmd(
                ctx, row, stage, rec["component_id"], crop_root,
                os.path.join(ctx.meta_dir, row["slide_submitter_id"] + ".json"))
    return dict(slides=slides, summary=summary, projects=projects,
                organ_tokens=organ_tokens, command_templates=cmd_templates,
                command_examples=examples)


def preflight(ctx, rows, plan):
    args = ctx.args
    checks = dict(scripts={}, interpreters={}, model_assets={},
                  cohort_inputs_missing=[], unknown_organ_tokens=[],
                  disk_free_gb=disk_free_gb(ctx.out_root))
    for name in ("crop_tissue.py", "run_stpath_pilot.py",
                 "run_rosie_pilot.py"):
        p = os.path.join(ctx.scripts, name)
        checks["scripts"][p] = os.path.exists(p)
    for key in ("python_crop", "python_stpath", "python_rosie"):
        p = getattr(args, key)
        checks["interpreters"][p] = os.path.exists(p)
    checks["model_assets"][ROSIE_MODEL] = os.path.exists(ROSIE_MODEL)
    for p in STPATH_ASSETS:
        checks["model_assets"][p] = os.path.exists(p)
    for row in rows:
        p = row.get("absolute_path") or ""
        if not os.path.exists(p):
            checks["cohort_inputs_missing"].append(
                row.get("slide_submitter_id", p))
        token = organ_token_for_row(row)
        if token not in KNOWN_ORGAN_TOKENS:
            checks["unknown_organ_tokens"].append(
                f"{row.get('slide_submitter_id')}: project="
                f"{row.get('project')} organ={row.get('organ')} -> {token!r}")
    return checks


def preflight_errors(checks, ctx):
    errors = []
    for group in ("scripts", "interpreters", "model_assets"):
        for path, ok in checks[group].items():
            if not ok:
                errors.append(f"missing {group[:-1]}: {path}")
    if checks["cohort_inputs_missing"]:
        errors.append(f"{len(checks['cohort_inputs_missing'])} cohort input "
                      f"file(s) missing, e.g. "
                      f"{checks['cohort_inputs_missing'][:3]}")
    if checks["unknown_organ_tokens"]:
        errors.append("unknown STPath organ token(s): "
                      f"{checks['unknown_organ_tokens'][:3]}")
    free = checks["disk_free_gb"]
    if free is not None and free < ctx.args.min_free_gb:
        errors.append(f"only {free} GB free on the out-root filesystem; "
                      f"--min-free-gb={ctx.args.min_free_gb}")
    return errors


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort-csv", default=COHORT_DEFAULT,
                    help="adapter cohort with slide_submitter_id, absolute_path, "
                         "file_name, project, organ")
    ap.add_argument("--crop-root", default=os.path.join(ROOT_DEFAULT,
                                                        "tissue_crops"))
    ap.add_argument("--out-root", default=ROOT_DEFAULT)
    ap.add_argument("--scripts-dir", default=os.path.join(ROOT_DEFAULT,
                                                          "scripts"))
    ap.add_argument("--stages", default="crop,stpath,rosie",
                    help="comma-separated subset of crop,stpath,rosie")
    ap.add_argument("--only-slides", default=None,
                    help="comma list, or .txt/.csv of slide_submitter_id")
    ap.add_argument("--limit", type=int, default=0,
                    help="first N selected slides (0 = all)")
    ap.add_argument("--crop-workers", type=int, default=7,
                    help="concurrent crop_tissue.py processes (default 7)")
    ap.add_argument("--stpath-gpu", type=int, default=0)
    ap.add_argument("--rosie-gpu", type=int, default=1)
    ap.add_argument("--stpath-batch", type=int, default=64)
    ap.add_argument("--rosie-batch", type=int, default=128)
    ap.add_argument("--crop-source-root", default=None,
                    help="read-only crop tree to reuse (e.g. pilot/tissue_crops)")
    ap.add_argument("--stpath-source-root", default=None,
                    help="read-only STPath results tree to reuse/skip")
    ap.add_argument("--rosie-source-root", default=None,
                    help="read-only ROSIE results tree to reuse/skip")
    ap.add_argument("--force", action="store_true",
                    help="force all selected stages")
    ap.add_argument("--force-crop", action="store_true")
    ap.add_argument("--force-stpath", action="store_true")
    ap.add_argument("--force-rosie", action="store_true")
    ap.add_argument("--serial-models", action="store_true",
                    help="run STPath then ROSIE instead of concurrently")
    ap.add_argument("--strict-provenance", action="store_true",
                    help="reject reused metrics whose project/cancer_type/organ "
                         "disagree with the cohort row")
    ap.add_argument("--allow-external-crop-write", action="store_true")
    ap.add_argument("--min-free-gb", type=float, default=400.0,
                    help="refuse to start when the out-root filesystem has less "
                         "free space (default 400 GB)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the resume plan and command preview as JSON, "
                         "then exit without running anything")
    ap.add_argument("--python-crop", default=PY_CROP_DEFAULT)
    ap.add_argument("--python-stpath", default=PY_STPATH_DEFAULT)
    ap.add_argument("--python-rosie", default=PY_ROSIE_DEFAULT)
    return ap.parse_args()


def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass
    args = parse_args()
    args.stage_set = [s.strip() for s in args.stages.split(",") if s.strip()]
    bad = [s for s in args.stage_set if s not in STAGES]
    if bad:
        raise SystemExit(f"unknown stage(s): {bad}; choose from {STAGES}")
    if args.force:
        args.force_crop = args.force_stpath = args.force_rosie = True

    all_rows = read_cohort(args.cohort_csv)
    rows, missing_ids = select_rows(all_rows, args.only_slides)
    if missing_ids:
        print(f"[warn] {len(missing_ids)} requested slide(s) not in cohort: "
              f"{missing_ids}")
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise SystemExit("no slides selected")

    ctx = Ctx(args, create=not args.dry_run)
    plan = build_plan(ctx, rows)
    checks = preflight(ctx, rows, plan)
    errors = preflight_errors(checks, ctx)

    # Keep stdout pure JSON for --dry-run; progress goes to stderr.
    progress = sys.stderr if args.dry_run else sys.stdout
    print(f"[run] cohort={args.cohort_csv} slides={len(rows)} "
          f"stages={args.stage_set}", file=progress)
    print(f"[run] out_root={ctx.out_root}", file=progress)
    print(f"[run] crop_root={ctx.crop_root} "
          f"({'inside' if is_within(ctx.crop_root, ctx.out_root) else 'EXTERNAL'} out_root)",
          file=progress)
    print(f"[run] gpus: stpath={args.stpath_gpu} rosie={args.rosie_gpu} "
          f"crop_workers={args.crop_workers}", file=progress)

    if args.dry_run:
        print(json.dumps(dict(
            mode="dry-run",
            cohort=os.path.abspath(args.cohort_csv),
            out_root=ctx.out_root,
            crop_root=ctx.crop_root,
            crop_roots=ctx.crop_roots,
            stpath_roots=ctx.stpath_roots,
            rosie_roots=ctx.rosie_roots,
            stages=args.stage_set,
            n_slides=len(rows),
            gpus={"stpath": args.stpath_gpu, "rosie": args.rosie_gpu},
            crop_workers=args.crop_workers,
            summary=plan["summary"],
            projects=plan["projects"],
            organ_tokens=plan["organ_tokens"],
            preflight=checks,
            preflight_errors=errors,
            command_templates=plan["command_templates"],
            command_examples=plan["command_examples"],
            slides=plan["slides"],
        ), indent=2, ensure_ascii=False))
        return 0 if not errors else 1

    if errors:
        for e in errors:
            print(f"[preflight] ERROR: {e}", file=sys.stderr)
        raise SystemExit("preflight failed; nothing was run")

    t_start, started = time.time(), now_iso()
    manifest = dict(
        started_at=started, host=platform.node(),
        platform=platform.platform(), python=sys.version,
        argv=sys.argv, cwd=os.getcwd(),
        cohort_csv=os.path.abspath(args.cohort_csv), n_slides=len(rows),
        stages=args.stage_set, out_root=ctx.out_root,
        crop_root=ctx.crop_root, crop_roots=ctx.crop_roots,
        stpath_roots=ctx.stpath_roots, rosie_roots=ctx.rosie_roots,
        gpus={"stpath": args.stpath_gpu, "rosie": args.rosie_gpu},
        crop_workers=args.crop_workers,
        plan_summary=plan["summary"], preflight=checks,
        envs=dict(crop=args.python_crop, stpath=args.python_stpath,
                  rosie=args.python_rosie),
    )

    if "crop" in args.stage_set:
        run_crop_stage(ctx, rows)
    else:
        print("[crop] stage not selected")

    # Per-slide crop metadata handed to the models.
    for row in rows:
        sid = row["slide_submitter_id"]
        meta, root, why = find_crop(ctx, sid)
        if meta is not None:
            write_slide_meta(ctx, sid, meta)
            ctx.slide_crops[sid] = (meta, root)
        else:
            print(f"[warn] {sid}: no usable crop ({why})")
    multi = [sid for sid, (m, _r) in ctx.slide_crops.items()
             if len(m.get("crops") or []) > 1]
    if multi:
        print(f"[run] {len(multi)} slide(s) have >1 kept crop; only the "
              f"largest/first is processed: {multi}")
        with open(os.path.join(ctx.logs, "multi_crop_slides.txt"), "w",
                  encoding="utf-8") as fh:
            for sid in sorted(multi):
                meta, root = ctx.slide_crops[sid]
                crop = select_crop(meta)
                fh.write(f"{sid}\t{root}\t{len(meta['crops'])}\t"
                         f"selected=comp{crop['component_id']}\t"
                         f"all={[int(c['component_id']) for c in meta['crops']]}\n")

    run_model_stages(ctx, rows)
    ctx.flush()

    total = round(time.time() - t_start, 1)
    by_stage = {}
    for q in ctx.qc_rows:
        s = by_stage.setdefault(q["stage"],
                                {"ran": 0, "skipped": 0, "failed": 0})
        if q["status"] in s:
            s[q["status"]] += 1
    manifest.update(
        finished_at=now_iso(), runtime_s=total,
        qc_rows=len(ctx.qc_rows), failures=len(ctx.failures),
        by_stage=by_stage, multi_crop_slides=multi,
        qc_csv=os.path.join(ctx.out_root, "qc_pancancer_80.csv"),
        failures_csv=os.path.join(ctx.out_root,
                                  "failures_pancancer_80.csv"),
        commands_log=os.path.join(ctx.logs, "commands.log"))
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest_path = os.path.join(ctx.logs, f"run_manifest_{ts}.json")
    atomic_write_json(manifest_path, manifest)

    with open(os.path.join(ctx.out_root, "failures_pancancer_80.txt"), "w",
              encoding="utf-8") as fh:
        if not ctx.failures:
            fh.write("no failures\n")
        for f in ctx.failures:
            fh.write(f"{f['stage']}\t{f['slide_submitter_id']}\t"
                     f"rc={f['returncode']}\t{f['log']}\n")
            fh.write((f.get("error") or "") + "\n" + "-" * 70 + "\n")

    print("\n[summary] " + ", ".join(f"{k}:{v}" for k, v in by_stage.items()))
    print(f"[summary] qc={manifest['qc_csv']}")
    print(f"[summary] failures={len(ctx.failures)} -> {manifest['failures_csv']}")
    print(f"[summary] manifest={manifest_path}")
    print(f"[summary] total wall time {total/60:.1f} min")
    if ctx.failures:
        print("[summary] FAILED: see failures_pancancer_80.csv", file=sys.stderr)
        return 1
    print("[summary] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
