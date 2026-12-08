#!/usr/bin/env python3
"""Create crop_manifest.csv with absolute paths, sizes and checksums (sha256)."""
import csv, glob, hashlib, json, os

BASE = "/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot/tissue_crops"
rows = []
for meta_path in sorted(glob.glob(os.path.join(BASE, "crops", "*", "crop_meta.json"))):
    m = json.load(open(meta_path))
    for c in m["crops"]:
        p = os.path.join(BASE, c["file"])
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        rows.append(dict(
            slide_submitter_id=m["slide_submitter_id"],
            component_id=c["component_id"],
            absolute_path=os.path.abspath(p),
            file_bytes=os.path.getsize(p),
            sha256=h.hexdigest(),
            saved_width=c["saved_width"], saved_height=c["saved_height"],
            microns_per_pixel=c["microns_per_pixel"],
            level0_box=f"{c['x0']},{c['y0']},{c['width']},{c['height']}",
            tissue_fraction=c["tissue_fraction"],
            blank_fraction=c["blank_fraction"],
        ))
with open(os.path.join(BASE, "crop_manifest.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print("wrote", os.path.join(BASE, "crop_manifest.csv"), "rows", len(rows))
