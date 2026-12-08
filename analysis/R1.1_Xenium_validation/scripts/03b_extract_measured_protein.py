#!/usr/bin/env python3
"""R1.1 step 3b: extract measured protein from the 35 Xenium morphology
channels at the same mapped spot centres. The predicted spot spacing is
61.4 um; we average a 289x289 full-resolution pixel square (144 px half-side),
which matches the 112x112 H&E-pixel ROSIE window (0.54754 um/px).
Reads JPEG2000 OME-TIFFs; run with the histoplexer conda env.
"""
import glob
import json
import os
import numpy as np
import pandas as pd
import tifffile
import cv2

ROOT = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
DATA = os.path.join(ROOT, "data")
MORPH = "/path/to/data/dierpi/test/zhenshi/morphology_focus"
UM_PER_PX = 0.2125
DS = 4                       # downsample factor -> 0.85 um/px
HALF_FULL = 144              # full-res half-window (289 px square)
HALF_DS = HALF_FULL // DS    # 36 px in ds4

def main():
    spots = pd.read_csv(os.path.join(DATA, "spots_mapped.csv"))
    xpx = spots.x_um.to_numpy() / UM_PER_PX
    ypx = spots.y_um.to_numpy() / UM_PER_PX
    files = sorted(glob.glob(os.path.join(MORPH, "ch*.ome.tif")))
    print("channels", len(files), flush=True)
    names = []
    mats = []
    for k, f in enumerate(files):
        base = os.path.basename(f)
        name = base.split("_", 2)[-1].replace(".ome.tif", "") if "_" in base else base
        names.append(name)
        with tifffile.TiffFile(f) as t:
            arr = t.pages[0].asarray()
        small = arr[::DS, ::DS].astype(np.float64)
        del arr
        integ = cv2.integral(small)
        H, W = small.shape
        vals = np.empty(len(xpx), dtype=np.float32)
        for i, (x, y) in enumerate(zip(xpx, ypx)):
            cx = int(round(x / DS)); cy = int(round(y / DS))
            if cx < 0 or cy < 0 or cx >= W or cy >= H:
                vals[i] = np.nan
                continue
            x0 = max(0, cx - HALF_DS); x1 = min(W, cx + HALF_DS + 1)
            y0 = max(0, cy - HALF_DS); y1 = min(H, cy + HALF_DS + 1)
            s = integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0]
            vals[i] = s / max(1, (x1 - x0) * (y1 - y0))
        mats.append(vals)
        print(f"channel {k+1}/{len(files)} {name} done", flush=True)
        del small, integ
    out = np.vstack(mats).astype(np.float32)
    np.savez_compressed(os.path.join(DATA, "measured_protein_morphology.npz"),
                        channels=np.array(names), spot_ids=spots.spot_id.to_numpy(),
                        raw=out)
    norm = np.zeros_like(out)
    for c in range(out.shape[0]):
        lo, hi = np.nanmin(out[c]), np.nanmax(out[c])
        norm[c] = (out[c] - lo) / (hi - lo) if hi > lo else 0.0
    np.save(os.path.join(DATA, "measured_protein_morphology_norm.npy"), norm)
    with open(os.path.join(DATA, "measured_protein_meta.json"), "w") as fh:
        json.dump({"channels": names, "ds": DS, "half_full_px": HALF_FULL,
                   "half_ds_px": HALF_DS, "um_per_px": UM_PER_PX,
                   "n_spots": len(xpx)}, fh, indent=2)
    print("saved", out.shape, flush=True)

if __name__ == "__main__":
    main()
