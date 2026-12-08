#!/usr/bin/env python3
"""Alignment QC for the Atera CRC sample: H&E + spot grid + example genes."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
ROOT = "/path/to/histoviriomics/analysis/Atera_validation"
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")

z = np.load(os.path.join(RES, "Atera_CRC_plot_arrays.npz"), allow_pickle=True)
genes = z["genes"].astype(str)
xy = z["xy"]
yt, yp = z["y_true"], z["y_pred"]
meta = __import__("json").load(open(os.path.join(DATA, "Atera_CRC_meta.json")))
A = np.array(meta["affine_A_xy"]); T = np.array(meta["affine_T"])
um_per_px = np.sqrt(abs(np.linalg.det(A))) * meta["global_um"]

img = Image.open(os.path.join(DATA, "Atera_CRC_he_image.tif"))
scale = 12
thumb = img.resize((img.width // scale, img.height // scale))
arr = np.asarray(thumb)

# image pixel -> um; then um -> thumbnail pixel
def um_to_thumb_px(xy_um):
    g = xy_um / meta["global_um"]
    p = (g - T) @ np.linalg.inv(A).T
    return p / scale

fig, axes = plt.subplots(2, 3, figsize=(12, 8), dpi=200)
for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

ax = axes[0, 0]
ax.imshow(arr)
p = um_to_thumb_px(xy)
ax.scatter(p[:, 0], p[:, 1], s=0.4, c="cyan", linewidths=0, alpha=0.6)
ax.set_title("H&E + predicted spot grid", fontsize=9)

for col, g in enumerate(["COL6A2", "CEACAM5"], start=1):
    idx = int(np.where(genes == g)[0][0])
    for row, (mat, lab) in enumerate([(yt, "measured"), (yp, "predicted")]):
        ax = axes[row, col]
        v = mat[:, idx]; zz = (v - v.mean()) / (v.std() + 1e-9)
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=zz, s=1.2, cmap="magma",
                        vmin=-2, vmax=2, linewidths=0, rasterized=True)
        ax.set_aspect("equal"); ax.invert_yaxis()
        ax.set_title(f"{g} {lab}", fontsize=9)
        if col == 2 and row == 1:
            cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
            cb.ax.tick_params(labelsize=5)

fig.tight_layout()
fig.savefig(os.path.join(FIG, "Atera_CRC_alignment_QC.png"), bbox_inches="tight")
print("saved")
