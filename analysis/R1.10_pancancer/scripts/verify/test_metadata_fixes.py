#!/usr/bin/env python
"""Unit checks for the R1.10 metadata fixes (no model inference, no WSI reads).

1. crop_tissue.write_crop writes the actual cohort project into the TIFF
   ImageDescription instead of the old hard-coded TCGA-BRCA string.
2. run_rosie_pilot.save_outputs derives project / cancer_type / organ from the
   slide entry in crop_meta_all.json instead of the old TCGA-BRCA/BRCA defaults.

Run with the crop-env Python (needs numpy/PIL/tifffile/pandas):
  /path/to/software/anaconda3/bin/python test_metadata_fixes.py \
      --scripts-dir /path/to/histoviriomics/analysis/R1.10_pancancer/scripts \
      --out-json /path/to/histoviriomics/analysis/R1.10_pancancer/scripts/verify/metadata_fixes.json
"""
import argparse
import importlib.util
import json
import os
import sys
import tempfile
import time

import numpy as np
import tifffile
from PIL import Image


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeSlide:
    dimensions = (1000, 1000)

    def read_region(self, location, level, size):
        return Image.new("RGB", size, (200, 210, 220))


class DummyLog:
    def warning(self, *a, **k):
        pass

    def info(self, *a, **k):
        pass


class DummyStats:
    t0 = time.time()
    stages = {}
    peak_rss_gb = 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripts-dir", required=True)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    crop_mod = load_module(os.path.join(args.scripts_dir, "crop_tissue.py"),
                           "r110_crop_tissue")
    rosie_mod = load_module(os.path.join(args.scripts_dir, "run_rosie_pilot.py"),
                            "r110_run_rosie_pilot")
    errors = []
    result = {}

    with tempfile.TemporaryDirectory(prefix="r110_meta_test_") as td:
        # ---- crop TIFF ImageDescription ----
        tif = os.path.join(td, "crop.tif")
        prev = os.path.join(td, "crop.preview.png")
        crop_mod.write_crop(FakeSlide(), (0, 0, 100, 100), tif, prev, 0.25,
                            project="TCGA-KIRC")
        desc = json.loads(tifffile.TiffFile(tif).pages[0].description)
        result["crop_description"] = desc
        if desc.get("source") != "TCGA-KIRC WSI crop":
            errors.append(f"crop source={desc.get('source')!r}")
        if desc.get("project") != "TCGA-KIRC":
            errors.append(f"crop project={desc.get('project')!r}")

        # ---- ROSIE metrics provenance ----
        recs = np.array([
            [0, 0, 64.0, 64.0, 0.9, 200.0, 5.0],
            [0, 1, 192.0, 64.0, 0.8, 201.0, 5.0],
            [1, 0, 64.0, 192.0, 0.7, 202.0, 5.0],
            [1, 1, 192.0, 192.0, 0.6, 203.0, 5.0],
        ])
        X = np.arange(4 * 50, dtype=np.float32).reshape(4, 50) / 1000.0
        crop = {"downsample_from_level0": 2, "x0": 1000, "y0": 2000,
                "microns_per_pixel": 0.505, "level0_microns_per_pixel": 0.2525,
                "saved_width": 512, "saved_height": 512}
        entry = {"project": "TCGA-KIRC", "organ": "Kidney"}
        out_dir = os.path.join(td, "rosie")
        os.makedirs(out_dir)
        ns = type("Args", (), {"patch": 128, "stride": 64})()
        metrics = rosie_mod.save_outputs(
            type("P", (), {"__truediv__": lambda self, x: os.path.join(out_dir, x)})(),
            recs, X, 2, 2, crop, entry, ns, "TEST-SLIDE", 1,
            {"checkpoint_keys": 0}, DummyStats(), DummyLog())
        result["rosie_metrics"] = {k: metrics[k] for k in
                                   ("project", "cancer_type", "organ", "slide_id")}
        if metrics.get("project") != "TCGA-KIRC":
            errors.append(f"rosie project={metrics.get('project')!r}")
        if metrics.get("cancer_type") != "KIRC":
            errors.append(f"rosie cancer_type={metrics.get('cancer_type')!r}")
        if metrics.get("organ") != "Kidney":
            errors.append(f"rosie organ={metrics.get('organ')!r}")

    # ---- STPath / ROSIE cancer-type helper ----
    stpath_mod = load_module(os.path.join(args.scripts_dir, "run_stpath_pilot.py"),
                             "r110_run_stpath_pilot")
    helpers = {}
    for project, organ in (("TCGA-KIRC", "Kidney"), ("TCGA-COAD", "Colon"),
                           ("TCGA-STAD", "Stomach"), ("TCGA-BRCA", "Breast")):
        helpers[project] = stpath_mod.cancer_type_from_project(project, organ)
    result["cancer_type_helpers"] = helpers
    expected = {"TCGA-KIRC": "KIRC", "TCGA-COAD": "COAD",
                "TCGA-STAD": "STAD", "TCGA-BRCA": "BRCA"}
    for project, want in expected.items():
        if helpers[project] != want:
            errors.append(f"{project}: cancer_type {helpers[project]!r} != {want!r}")

    # ---- driver passes the normalized organ token to run_stpath_pilot.py ----
    driver_mod = load_module(os.path.join(args.scripts_dir, "run_production_80.py"),
                             "r110_run_production_80")

    class FakeCtx:
        def __init__(self):
            self.args = type("Args", (), {
                "python_stpath": "python", "other_gpu": 0, "stpath_batch": 64})()
            self.scripts = args.scripts_dir
            self.logs = "/tmp/r110_fake_logs"
            self.crop_root = "/tmp/r110_fake_crops"
            self.stpath_root = "/tmp/r110_fake_stpath"
            self.meta_json = "/tmp/r110_fake_crops/crop_meta_all.json"
            self.stpath_roots = [self.stpath_root]
            self.out_root = "/tmp/r110_fake_out"
            self.commands = []
            self.qc = []
            self.failures = []

        def log_command(self, stage, sid, cmd, env_extra):
            self.commands.append(list(cmd))

        def add_qc(self, row, failure=None):
            self.qc.append(row)
            if failure:
                self.failures.append(failure)

    def fake_run_cmd(cmd, log_path, env_extra, cwd):
        return {"returncode": 0, "runtime_s": 0.0,
                "started_at": "", "finished_at": ""}

    driver_mod.run_cmd = fake_run_cmd
    driver_mod.stpath_component_status = lambda sid, comp, roots: (
        True, "ok", {"n_spots": 1, "n_genes": 1}, "/tmp", "/tmp")
    driver_commands = {}
    for project, organ, want in (("TCGA-COAD", "Colon", "colon"),
                                 ("TCGA-STAD", "Stomach", "stomach"),
                                 ("TCGA-KIRC", "Kidney", "Kidney")):
        ctx = FakeCtx()
        row = {"slide_submitter_id": "TEST-SLIDE", "case_submitter_id": "TEST-CASE",
               "project": project, "organ": organ}
        ok = driver_mod.task_stpath(row, 1, ctx)
        cmd = ctx.commands[-1] if ctx.commands else []
        got = cmd[cmd.index("--organ") + 1] if "--organ" in cmd else None
        tech = cmd[cmd.index("--tech") + 1] if "--tech" in cmd else None
        driver_commands[project] = {"organ_token": got, "tech": tech, "ran": bool(ok)}
        if not ok or got != want or tech != "Visium":
            errors.append(f"{project}: driver organ={got!r} tech={tech!r} ok={ok}")
    result["driver_stpath_commands"] = driver_commands

    result["all_ok"] = not errors
    result["errors"] = errors
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
