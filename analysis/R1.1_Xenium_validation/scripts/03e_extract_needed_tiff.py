#!/usr/bin/env python3
"""Extract only the ROSIE channels with a measured counterpart (22 channels)
from the uncompressed 50-page float32 TIFF. Saves a 50-channel array with NaN
for unneeded channels, incrementally after each channel.
"""
import json
import os
import numpy as np
import pandas as pd
import tifffile
import cv2

ROOT = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
DATA = os.path.join(ROOT, "data")
PRED = "/path/to/models/cz_test1/out/stpath/Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_image"
TIFF = "/path/to/data/dierpi/test/Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_image_ROSIE.tiff"
HALF = 56
CHANNELS = ["DAPI", "CD45", "CD68", "CD14", "PD1", "FoxP3", "CD8", "HLA-DR", "PanCK", "CD3e",
            "CD4", "aSMA", "CD31", "Vimentin", "CD45RO", "Ki67", "CD20", "CD11c", "Podoplanin", "PDL1",
            "GranzymeB", "CD38", "CD141", "CD21", "CD163", "BCL2", "LAG3", "EpCAM", "CD44", "ICOS",
            "GATA3", "Gal3", "CD39", "CD34", "TIGIT", "ECad", "CD40", "VISTA", "HLA-A", "MPO",
            "PCNA", "ATM", "TP63", "IFNg", "Keratin8/18", "IDO1", "CD79a", "HLA-E", "CollagenIV", "CD66"]
NEEDED = [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 24, 26, 35, 37, 40]

def main():
    coords = pd.read_csv(os.path.join(PRED, "pred_coords.csv"), index_col=0)
    xs = coords["x"].round().astype(int).to_numpy()
    ys = coords["y"].round().astype(int).to_numpy()
    t = tifffile.TiffFile(TIFF)
    H, W = t.pages[0].shape
    out = np.full((50, len(xs)), np.nan, dtype=np.float32)
    for c in NEEDED:
        arr = t.pages[c].asarray().astype(np.float64)
        integ = cv2.integral(arr)
        vals = np.empty(len(xs), dtype=np.float32)
        for i, (x, y) in enumerate(zip(xs, ys)):
            x0 = max(0, x - HALF); x1 = min(W, x + HALF + 1)
            y0 = max(0, y - HALF); y1 = min(H, y + HALF + 1)
            s = integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0]
            vals[i] = s / max(1, (x1 - x0) * (y1 - y0))
        out[c] = vals
        np.savez_compressed(os.path.join(DATA, "predicted_protein_rosie.npz"),
                            channels=np.array(CHANNELS), spot_ids=coords.index.to_numpy(),
                            raw=out)
        print(f"channel {c} {CHANNELS[c]} done", flush=True)
        del arr, integ
    t.close()
    with open(os.path.join(DATA, "predicted_protein_meta.json"), "w") as f:
        json.dump({"channels": CHANNELS, "source": TIFF, "window_px": 2 * HALF + 1,
                   "needed_channels": NEEDED, "n_spots": len(xs)}, f, indent=2)
    print("saved", out.shape, flush=True)

if __name__ == "__main__":
    main()
