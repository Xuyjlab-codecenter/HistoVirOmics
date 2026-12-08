import os, json
import numpy as np, pandas as pd, anndata as ad
from scipy.spatial import cKDTree

ROOT = "/path/to/histoviriomics/analysis/Atera_validation"
SAMPLES = {
 "WTA_Preview_FFPE_Breast_Cancer": dict(meta=None,
   A=np.array([[0.012629412318247074,1.2883796127033547],[-1.2884365525468615,0.015321689877289097]]),
   T=np.array([-2675.253648818707,30398.146727691565]), um=0.2125),
 "WTA_Preview_FFPE_Cervical_Cancer": dict(meta=f"{ROOT}/data/WTA_Preview_FFPE_Cervical_Cancer_meta.json"),
 "Atera_CRC": dict(meta=f"{ROOT}/data/Atera_CRC_meta.json"),
}
for s, cfg in SAMPLES.items():
    print("="*20, s, flush=True)
    pred = ad.read_h5ad(f"{ROOT}/stpath/{s}/pred_gene_expression.h5ad", backed='r')
    coords = pd.read_csv(f"{ROOT}/stpath/{s}/pred_coords.csv", index_col=0)
    meas = ad.read_h5ad(f"{ROOT}/data/{s}_measured.h5ad", backed='r')
    if cfg.get("meta"):
        m = json.load(open(cfg["meta"]))
        A = np.array(m["affine_A_xy"]); T = np.array(m["affine_T"]); um = float(m["global_um"])
    else:
        A, T, um = cfg["A"], cfg["T"], cfg["um"]
    xy = (coords[["x","y"]].to_numpy() @ A.T + T) * um
    dnn,_ = cKDTree(xy).query(xy, k=2)
    sp = float(np.median(dnn[:,1]))
    print("pred", pred.shape, "meas", meas.shape, "xy um", xy.min(0), xy.max(0), "spacing", sp, flush=True)
    pv = np.array(pred.var_names.astype(str)); mv = np.array(meas.var_names.astype(str))
    common = np.intersect1d(pv, mv)
    print("pred genes", len(pv), "meas genes", len(mv), "common", len(common), flush=True)
    # membership for first 2000 spots estimate
    rad = sp/2.0
    lists = cKDTree(meas.obsm["spatial"]).query_ball_point(xy[:3000], r=rad)
    nc = np.array([len(x) for x in lists])
    print("cells/spot first3000: median", np.median(nc), "mean", nc.mean().round(2),
          "frac>=5", (nc>=5).mean().round(3), "max", nc.max(), flush=True)
    del pred, meas
