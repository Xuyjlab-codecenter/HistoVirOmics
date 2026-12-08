#!/usr/bin/env python3
"""Standalone visual: official 10x annotation classes vs the four comparison classes."""
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

ROOT="/path/to/histoviriomics/analysis/R1.6_annotation_validation"
FIG=os.path.join(ROOT,"figures")
HE_TIF="/path/to/models/cz_test1/slice/Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_image.tif"
GEOJSON=os.path.join(ROOT,"data/kidney_10x_annotation.geojson")
AREAS=os.path.join(ROOT,"results/class_areas.csv")
W,H=12048,30340

plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Liberation Sans","DejaVu Sans"],
                     "font.size":7,"pdf.fonttype":42,"ps.fonttype":42,"axes.linewidth":0.55})
Image.MAX_IMAGE_PIXELS=None
he=Image.open(HE_TIF).convert("RGB")
tw=1400; he_s=he.resize((tw,int(H*tw/W)))

g=json.load(open(GEOJSON))
def resolve(props):
    cls=props.get("classification")
    if isinstance(cls,dict) and cls.get("name"): return cls["name"]
    return props.get("name")
polys=[]
for f in g["features"]:
    name=resolve(f["properties"]); geom=f["geometry"]
    rings=geom["coordinates"] if geom["type"]=="Polygon" else [p for mp in geom["coordinates"] for p in mp]
    for ring in rings:
        polys.append((name,np.array(ring,dtype=float)*0.5))

DISPLAY={"Tumor":"Tumor","Necrosis":None,"Immune cells":"Immune","Immune infiltration":"Immune",
         "Hemorrhage":"Vessels","Adipose tissue":"Adipose","Blood vessels":"Vessels"}
C6={"Tumor":"#C00000","Necrosis":"#555555","Immune infiltration":"#6A3D9A",
    "Immune cells":"#6A3D9A","Hemorrhage":"#8B1A1A","Adipose tissue":"#E6AB02","Blood vessels":"#2E7D32"}
L6={"Tumor":"Tumor (3 polygons)","Necrosis":"Necrosis (1)","Immune infiltration":"Immune infiltration / Immune cells (2)",
    "Immune cells":"Immune infiltration / Immune cells (2)","Hemorrhage":"Hemorrhage (1)",
    "Adipose tissue":"Adipose tissue (1)","Blood vessels":"Blood vessels (1)"}
C4={"Tumor":"#C00000","Immune":"#6A3D9A","Adipose":"#E6AB02","Vessels":"#2E7D32"}

fig=plt.figure(figsize=(180/25.4,160/25.4))
axA=fig.add_axes([0.02,0.10,0.30,0.82])
axB=fig.add_axes([0.35,0.10,0.30,0.82])
for ax,title in [(axA,"Official 10x annotation: 6 names"),(axB,"Comparison classes: 4")]:
    ax.imshow(he_s,extent=[0,W,H,0],aspect="equal"); ax.axis("off"); ax.set_title(title,fontsize=8,pad=4)

for name,pts in polys:
    axA.plot(np.r_[pts[:,0],pts[0,0]],np.r_[pts[:,1],pts[0,1]],color=C6.get(name,"white"),lw=1.0)
for name,pts in polys:
    disp=DISPLAY.get(name,name)
    if disp is None:
        continue
    axB.plot(np.r_[pts[:,0],pts[0,0]],np.r_[pts[:,1],pts[0,1]],color=C4.get(disp,"white"),lw=1.0)

hA=[Line2D([0],[0],color=C6[k],lw=1.6,label=L6[k]) for k in ["Tumor","Necrosis","Immune infiltration","Hemorrhage","Adipose tissue","Blood vessels"]]
axA.legend(handles=hA,loc="upper left",fontsize=5.2,frameon=True,framealpha=0.9,borderpad=0.3,handlelength=1.1,labelspacing=0.25)
hB=[Line2D([0],[0],color=C4[k],lw=1.6,label=k) for k in ["Tumor","Immune","Adipose","Vessels"]]
axB.legend(handles=hB,loc="upper left",fontsize=5.6,frameon=True,framealpha=0.9,borderpad=0.35,handlelength=1.1,labelspacing=0.3)

# table
axT=fig.add_axes([0.68,0.10,0.30,0.82]); axT.axis("off")
axT.text(0.0,0.97,"Mapping and counts",fontsize=8,fontweight="bold",va="top")
rows=[("Tumor (3)","Tumor","55,751"),
      ("Necrosis (1)","not displayed",""),
      ("Immune infiltration /\nImmune cells (2)","Immune","8,426"),
      ("Hemorrhage (1)","Vessels",""),
      ("Adipose tissue (1)","Adipose",""),
      ("Blood vessels (1)","Vessels","")]
axT.text(0.0,0.90,"Official 10x name",fontsize=5.6,fontweight="bold",va="top")
axT.text(0.66,0.90,"Collapse",fontsize=5.2,fontweight="bold",va="top")
axT.text(0.99,0.90,"Patches",fontsize=5.2,fontweight="bold",va="top",ha="right")
y=0.84
for a,b,c in rows:
    axT.text(0.0,y,a,fontsize=5.2,va="top")
    axT.text(0.66,y,b,fontsize=5.2,va="top")
    if c: axT.text(0.99,y,c,fontsize=5.2,va="top",ha="right")
    y-=0.075
axT.text(0.0,0.35,"Three-class metrics (Tumor / Immune / Stroma)\nexclude Necrosis because Loki has no necrosis score.\nStroma (Adipose + Vessels + Hemorrhage) = 4,403 patches.",fontsize=5.4,va="top")
axT.text(0.0,0.24,"The four-class map is for display; the official\nGeoJSON names are listed on the left.",fontsize=5.4,va="top")
axT.add_patch(Rectangle((0.0,0.16),0.95,0.005,facecolor="#cccccc",edgecolor="none"))
axT.text(0.0,0.10,"Source: Xenium_V1_Human_Kidney_FFPE_Protein\nupdated_annotation.geojson (9 polygons).",fontsize=5.0,va="top",color="#555555")

fig.savefig(os.path.join(FIG,"annotation_class_mapping.png"),dpi=600,facecolor="white")
fig.savefig(os.path.join(FIG,"annotation_class_mapping.pdf"),facecolor="white")
print("saved")
