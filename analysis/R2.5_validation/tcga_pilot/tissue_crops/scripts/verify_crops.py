#!/usr/bin/env python3
"""Verify crop TIFFs: dimensions, mpp, content vs source level-0 region."""
import json, glob, os
import numpy as np
import openslide
import tifffile

BASE = "/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot/tissue_crops"
ok = True
for meta_path in sorted(glob.glob(os.path.join(BASE, "crops", "*", "crop_meta.json"))):
    m = json.load(open(meta_path))
    src = openslide.OpenSlide(m["source_path"])
    for c in m["crops"]:
        p = os.path.join(BASE, c["file"])
        cr = openslide.OpenSlide(p)
        w, h = cr.dimensions
        mpp = float(cr.properties.get("openslide.mpp-x", -1))
        dim_ok = (w == c["saved_width"] and h == c["saved_height"])
        mpp_ok = abs(mpp - c["microns_per_pixel"]) < 1e-3
        # content check: sample a tissue-ish patch in the middle
        k = c["downsample_from_level0"]
        cx = c["x0"] + (w // 2) * k
        cy = c["y0"] + (h // 2) * k
        sw, sh = 256, 256
        reg = np.asarray(src.read_region((cx, cy), 0, (sw * k, sh * k)).convert("RGB"), np.float32)
        ref = reg.reshape(sh, k, sw, k, 3).mean(axis=(1, 3))
        got = np.asarray(cr.read_region((w // 2, h // 2), 0, (sw, sh)).convert("RGB"), np.float32)
        diff = np.abs(ref - got)
        # tolerance accounts for 2x2 block alignment (center offsets)
        mean_abs = float(diff.mean())
        p99 = float(np.percentile(diff, 99))
        status = "OK" if (dim_ok and mpp_ok and mean_abs < 12) else "CHECK"
        if status != "OK":
            ok = False
        print(f"{m['slide_submitter_id']} comp{c['component_id']}: dims {w}x{h} {dim_ok}, "
              f"mpp={mpp:.4f} {mpp_ok}, content meanabs={mean_abs:.2f} p99={p99:.1f} -> {status}")
        cr.close()
    src.close()
print("ALL_OK" if ok else "SOME_CHECK")
