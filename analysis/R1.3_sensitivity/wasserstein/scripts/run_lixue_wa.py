#!/usr/bin/env python
"""lixue_wa: mechanical-pressure score with a Wasserstein neighbourhood.

Adapted from /path/to/data/chenzhe/lixue_gaosipinghua.py.  Everything outside the
neighbourhood definition is kept identical (cell->spot assignment, nine
features, min-max normalisation, /9 averaging, CSV, zarr, HTML).

Modes
-----
--neighbor-metric wasserstein (default): Plan A.
--neighbor-metric euclid: verbatim original Euclidean k=9 pipeline, used to
  validate that this reimplementation reproduces the production store.

Outputs (out_root/<sample>/lixue_wa/):
  lixue_wa.zarr, mechanical_pressure_scores.csv,
  mechanical_pressure_3d_original.html, mechanical_pressure_3d_gaussian.html,
  run_stats.json
"""
import argparse
import glob
import json
import os
import resource
import shutil
import time
import warnings

warnings.filterwarnings("ignore")

import anndata as ad
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import zarr
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter
from scipy.spatial import KDTree

import wa_common as wc

SLICES = "/path/to/histoviriomics/slices"


def circle_polygon(center_x, center_y, radius, num_points=36):
    angles = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    x = center_x + radius * np.cos(angles)
    y = center_y + radius * np.sin(angles)
    return np.column_stack([x, y])


def gaussian_spatial_smooth_uint16(spatial_coords, feature_values, sigma=40, max_distance=224):
    """Verbatim original: note uint16 coordinate subtraction wraps modulo 65536."""
    kdt = KDTree(spatial_coords)
    smoothed = np.zeros_like(feature_values, dtype=np.float32)
    for i in range(len(spatial_coords)):
        idx_in_range = kdt.query_ball_point(spatial_coords[i], r=max_distance)
        coords_neigh = spatial_coords[idx_in_range]
        vals_neigh = feature_values[idx_in_range]
        dist = np.linalg.norm(coords_neigh - spatial_coords[i], axis=1)
        weights = np.exp(-(dist ** 2) / (2 * sigma ** 2))
        weights = weights / weights.sum()
        smoothed[i] = np.sum(vals_neigh * weights)
    return smoothed


def normalize(s):
    s = np.nan_to_num(s)
    min_val = s.min()
    max_val = s.max()
    if max_val - min_val < 1e-8:
        return np.zeros_like(s)
    return (s - min_val) / (max_val - min_val)


def draw_original_html(spatial, values, save_path):
    x_min, x_max = spatial[:, 0].min(), spatial[:, 0].max()
    y_min, y_max = spatial[:, 1].min(), spatial[:, 1].max()
    x_pad = (x_max - x_min) * 0.05
    y_pad = (y_max - y_min) * 0.05
    x_min -= x_pad
    x_max += x_pad
    y_min -= y_pad
    y_max += y_pad

    grid_size = 200
    grid_x = np.linspace(x_min, x_max, grid_size)
    grid_y = np.linspace(y_min, y_max, grid_size)
    X_grid, Y_grid = np.meshgrid(grid_x, grid_y)

    points = spatial
    values_ravel = values.ravel()
    Z_grid = griddata(points, values_ravel, (X_grid, Y_grid), method="linear", fill_value=np.nan)
    if np.any(np.isnan(Z_grid)):
        Z_grid = griddata(points, values_ravel, (X_grid, Y_grid), method="nearest")
    Z_grid = gaussian_filter(Z_grid, sigma=1.0)

    fig = go.Figure(data=[
        go.Surface(z=Z_grid, x=X_grid, y=Y_grid, colorscale="Cividis",
                   opacity=0.85, showscale=False)
    ])
    fig.update_layout(
        title=None,
        scene=dict(
            xaxis=dict(showgrid=False, zeroline=False, visible=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, visible=False, showticklabels=False),
            zaxis=dict(showgrid=False, zeroline=False, visible=False, showticklabels=False),
            camera=dict(eye=dict(x=1.8, y=1.8, z=1.8)),
            aspectratio=dict(x=1, y=1, z=0.7),
            bgcolor="rgba(0,0,0,0)",
        ),
        width=1000, height=800,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    pio.write_html(fig, save_path, auto_open=False, config={
        "displayModeBar": True, "displaylogo": False, "scrollZoom": True,
        "modeBarButtonsToAdd": ["drawline", "drawopenpath", "drawcircle", "drawrect", "eraseshape"],
    })


def process_sample(sample, out_root, metric, k, radius, pad, timings):
    t0 = time.perf_counter()
    sample_path = os.path.join(SLICES, sample)
    zarr_gene = os.path.join(sample_path, "gene_daixiepathway", "output_adata.zarr")
    cell_dir = os.path.join(sample_path, "cell")
    protein_csv = os.path.join(sample_path, "MIF", "MIF_expression_dynamic_radius.csv")
    output_dir = os.path.join(out_root, sample, "lixue_wa")
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    csv_out = os.path.join(output_dir, "mechanical_pressure_scores.csv")
    zarr_out = os.path.join(output_dir, "lixue_wa.zarr")
    html_original = os.path.join(output_dir, "mechanical_pressure_3d_original.html")
    html_gaussian = os.path.join(output_dir, "mechanical_pressure_3d_gaussian.html")

    cell_measure = glob.glob(os.path.join(cell_dir, "*_measurements.txt"))[0]

    # ---- read inputs ----
    t = time.perf_counter()
    adata_gene = ad.read_zarr(zarr_gene)
    gene_list_lower = [g.lower().strip() for g in adata_gene.var_names.tolist()]
    target_genes = {"piezo1": None, "yap1": None, "wwtr1": None}
    for g in target_genes:
        if g in gene_list_lower:
            target_genes[g] = adata_gene.var_names[gene_list_lower.index(g)]

    spot_coords = adata_gene.obsm["spatial"]
    spot_names = adata_gene.obs_names.tolist()

    df_cell = wc.read_cell_measures(cell_measure)
    df_prot = pd.read_csv(protein_csv, index_col=0).T
    core_mech_proteins = ["Vimentin", "aSMA", "CollagenIV"]
    df_prot = df_prot[[p for p in core_mech_proteins if p in df_prot.columns]]
    timings["read_inputs"] = time.perf_counter() - t

    # ---- cell -> spot (identical to lixue) ----
    t = time.perf_counter()
    df_cell = wc.assign_cells_to_spots(df_cell, spot_coords, spot_names)
    df_spot = df_cell.groupby("spot").agg(
        cell_count=("cell_area", "count"),
        area_mean=("cell_area", "mean"),
        perim_mean=("cell_perim", "mean"),
        ecc_mean=("cell_ecc", "mean"),
    )
    common_spots = adata_gene.obs_names.intersection(df_spot.index).intersection(df_prot.index)
    if len(common_spots) == 0:
        raise RuntimeError("no common spots")
    adata_gene = adata_gene[common_spots].copy()
    df_spot = df_spot.loc[common_spots].copy()
    df_prot = df_prot.loc[common_spots].copy()
    spatial = adata_gene.obsm["spatial"]
    timings["assign_cells"] = time.perf_counter() - t

    # ---- nine features (identical to lixue) ----
    t = time.perf_counter()
    df_score = pd.DataFrame(index=common_spots)
    df_score["cell_density"] = df_spot["cell_count"] / df_spot["area_mean"]
    df_score["compactness"] = df_spot["area_mean"] / (df_spot["perim_mean"] ** 2)
    df_score["eccentricity"] = df_spot["ecc_mean"]
    for g_key, g_name in target_genes.items():
        col_name = g_key.capitalize()
        df_score[col_name] = adata_gene[:, g_name].X.ravel() if g_name else 0
    for p in df_prot.columns:
        df_score[p] = df_prot[p]
    df_score = df_score.fillna(0)
    all_features = ["cell_density", "eccentricity", "compactness", "Piezo1", "Yap1", "Wwtr1"] + list(df_prot.columns)
    timings["features"] = time.perf_counter() - t

    # ---- neighbourhood ----
    t = time.perf_counter()
    stats = {"sample": sample, "metric": metric, "k": k, "radius": radius,
             "n_spots": int(len(common_spots))}
    coords_f = np.asarray(spatial, dtype=np.float64)
    if metric == "euclid":
        kdtree = KDTree(spatial)  # original: uint16 input converted by scipy
        distances, indices = kdtree.query(spatial, k=k)
        neighbours = [(indices[i].astype(np.int64), distances[i].astype(np.float64))
                      for i in range(len(common_spots))]
        stats["n_padded"] = 0
        stats["k_eff_lt_k"] = 0
    else:
        dists_by_spot = wc.build_distributions(df_cell, spot_names)
        distributions = [dists_by_spot[str(s)] for s in common_spots]
        i_idx, j_idx, d, _ = wc.wasserstein_pairs(coords_f, distributions, radius=radius, log=stats)
        neighbours = wc.knn_from_pairs(len(common_spots), i_idx, j_idx, d, k=k)
        k_eff = np.array([len(n[0]) for n in neighbours])
        stats["k_eff_lt_k"] = int((k_eff < k).sum())
        stats["k_eff_min"] = int(k_eff.min())
        stats["k_eff_median"] = float(np.median(k_eff))
        stats["n_padded"] = None
        stats["sigma_w"] = wc.sigma_from_pairs(d)
        if pad and stats["k_eff_lt_k"] > 0:
            # optional: fill truncated rows with nearest Euclidean spots outside radius
            euc = wc.euclid_knn(coords_f, k=k)
            padded = 0
            for i, (idx, dd) in enumerate(neighbours):
                if len(idx) >= k:
                    continue
                have = set(idx.tolist())
                extra = [(j, dij) for j, dij in zip(euc[i][0], euc[i][1]) if int(j) not in have]
                need = k - len(idx)
                add = extra[:need]
                if add:
                    padded += 1
                neighbours[i] = (
                    np.concatenate([idx, np.array([a[0] for a in add], dtype=np.int64)]),
                    np.concatenate([dd, np.array([a[1] for a in add], dtype=np.float64)]),
                )
            stats["n_padded"] = padded
    timings["neighbourhood"] = time.perf_counter() - t

    # ---- neighbourhood averages and scores ----
    t = time.perf_counter()
    for col in all_features:
        vals = df_score[col].to_numpy()
        df_score[f"spatial_{col}"] = wc.neighbor_mean(vals, neighbours)

    if metric == "euclid":
        for col in all_features:
            df_score[f"gauss_spatial_{col}"] = gaussian_spatial_smooth_uint16(
                spatial, df_score[col].values, sigma=40, max_distance=224
            )
    else:
        sigma_w = stats["sigma_w"]
        for col in all_features:
            vals = df_score[col].to_numpy()
            df_score[f"gauss_spatial_{col}"] = wc.wasserstein_weighted_mean(vals, neighbours, sigma_w)

    density = normalize(df_score["spatial_cell_density"])
    ecc = normalize(df_score["spatial_eccentricity"])
    compact = 1 - normalize(df_score["spatial_compactness"])
    piezo1 = normalize(df_score["spatial_Piezo1"])
    yap1 = normalize(df_score["spatial_Yap1"])
    wwtr1 = normalize(df_score["spatial_Wwtr1"])
    vimentin = normalize(df_score["spatial_Vimentin"]) if "Vimentin" in df_prot.columns else 0
    asma = normalize(df_score["spatial_aSMA"]) if "aSMA" in df_prot.columns else 0
    collagen4 = normalize(df_score["spatial_CollagenIV"]) if "CollagenIV" in df_prot.columns else 0
    original_score = (density + ecc + compact + piezo1 + yap1 + wwtr1 + vimentin + asma + collagen4) / 9
    original_score = original_score.reshape(-1, 1)

    g_density = normalize(df_score["gauss_spatial_cell_density"])
    g_ecc = normalize(df_score["gauss_spatial_eccentricity"])
    g_compact = 1 - normalize(df_score["gauss_spatial_compactness"])
    g_piezo1 = normalize(df_score["gauss_spatial_Piezo1"])
    g_yap1 = normalize(df_score["gauss_spatial_Yap1"])
    g_wwtr1 = normalize(df_score["gauss_spatial_Wwtr1"])
    g_vimentin = normalize(df_score["gauss_spatial_Vimentin"]) if "Vimentin" in df_prot.columns else 0
    g_asma = normalize(df_score["gauss_spatial_aSMA"]) if "aSMA" in df_prot.columns else 0
    g_collagen4 = normalize(df_score["gauss_spatial_CollagenIV"]) if "CollagenIV" in df_prot.columns else 0
    gaussian_score = (g_density + g_ecc + g_compact + g_piezo1 + g_yap1 + g_wwtr1 + g_vimentin + g_asma + g_collagen4) / 9
    gaussian_score = gaussian_score.reshape(-1, 1)
    timings["scoring"] = time.perf_counter() - t

    # ---- CSV ----
    t = time.perf_counter()
    df_csv = pd.DataFrame({
        "spot": common_spots,
        "Average_pressure": original_score.ravel(),
        "Gauss_pressure": gaussian_score.ravel(),
    })
    df_csv.to_csv(csv_out, index=False, encoding="utf-8-sig")
    timings["csv"] = time.perf_counter() - t

    # ---- zarr ----
    t = time.perf_counter()
    X_combined = np.hstack([original_score, gaussian_score]).astype(np.float32)
    adata_out = ad.AnnData(X=X_combined, var=pd.DataFrame(index=["Average_pressure", "Gauss_pressure"]))
    adata_out.obs_names = common_spots
    adata_out.obsm["spatial"] = spatial
    segmentations = np.zeros((len(common_spots), 36, 2), dtype=np.float32)
    for i, (cx, cy) in enumerate(spatial):
        segmentations[i] = circle_polygon(cx, cy, 50, 36)
    adata_out.obsm["segmentations"] = segmentations
    adata_out.write_zarr(zarr_out, chunks=(adata_out.n_obs, 2))
    # Production lixue stores carry an orphan float64 obs dataset
    # `mechanical_pressure_score` (not registered in obs/.zattrs column-order,
    # so AnnData does not expose it).  Reproduce it for schema parity.
    root = zarr.open_group(zarr_out, mode="a")
    obs_group = root["obs"]
    if "mechanical_pressure_score" not in obs_group:
        ds = obs_group.create_dataset("mechanical_pressure_score",
                                      data=original_score.ravel().astype(np.float64),
                                      chunks=(len(common_spots),))
        ds.attrs.update({"encoding-type": "array", "encoding-version": "0.2.0"})
    timings["zarr"] = time.perf_counter() - t

    # ---- HTML ----
    t = time.perf_counter()
    draw_original_html(np.asarray(spatial, dtype=np.float64), original_score, html_original)
    draw_original_html(np.asarray(spatial, dtype=np.float64), gaussian_score, html_gaussian)
    timings["html"] = time.perf_counter() - t

    stats["score_summary"] = {
        "average": [float(np.min(original_score)), float(np.median(original_score)), float(np.max(original_score))],
        "gauss": [float(np.min(gaussian_score)), float(np.median(gaussian_score)), float(np.max(gaussian_score))],
    }
    stats["timings"] = timings
    stats["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    with open(os.path.join(output_dir, "run_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k != "timings"}, indent=1))
    print(json.dumps(timings, indent=1))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample")
    ap.add_argument("--out-root", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pilot"))
    ap.add_argument("--neighbor-metric", choices=["wasserstein", "euclid"], default="wasserstein")
    ap.add_argument("--k", type=int, default=wc.K)
    ap.add_argument("--radius", type=float, default=wc.RADIUS)
    ap.add_argument("--pad", action="store_true", help="pad truncated neighbourhoods with nearest Euclidean spots")
    args = ap.parse_args()
    timings = {}
    t0 = time.perf_counter()
    process_sample(args.sample, args.out_root, args.neighbor_metric, args.k, args.radius, args.pad, timings)
    print(f"TOTAL {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
