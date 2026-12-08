#!/usr/bin/env python
"""Validate Loki pilot spot tables and emit production-compatible histo/ files.

For every per_component/<slide>.compNN/ directory:
  * validate row counts, score ranges, unique spots, coordinate bounds
  * write db_compat/multi_region_spot_weight.csv  (spot,tumor,immunity,mesenchye)
  * write db_compat/multi_region_spot_coords.csv  (spot,X,Y)  X,Y = crop pixels
    spot ids are local 'patch_%06d' as used by the production histo/ layout
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = '/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot/loki_pilot'
CROP_ROOT = '/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot/tissue_crops'
META = os.path.join(CROP_ROOT, 'crop_meta_all.json')


def main():
    with open(META, encoding='utf-8') as fh:
        slides = json.load(fh)
    crop_info = {}
    for s in slides:
        for c in s['crops']:
            key = f"{s['slide_submitter_id']}.comp{int(c['component_id']):02d}"
            crop_info[key] = c

    checks = []
    for comp_name in sorted(os.listdir(os.path.join(ROOT, 'per_component'))):
        d = os.path.join(ROOT, 'per_component', comp_name)
        if not os.path.isdir(d):
            continue
        with open(os.path.join(d, 'summary.json'), encoding='utf-8') as fh:
            summary = json.load(fh)
        full = pd.read_csv(os.path.join(d, 'spots_with_coords.csv'))
        w = pd.read_csv(os.path.join(d, 'multi_region_spot_weight.csv'))
        c = pd.read_csv(os.path.join(d, 'spot_coords.csv'))
        info = crop_info[comp_name]

        errs = []
        if list(w.columns) != ['spot', 'tumor', 'immunity', 'mesenchyme']:
            errs.append(f'weight columns {list(w.columns)}')
        if list(c.columns[:4]) != ['spot', 'slide_submitter_id', 'case_submitter_id', 'project']:
            errs.append(f'coord columns {list(c.columns)}')
        if len(w) != summary['n_spots_scored'] or len(c) != len(w) or len(full) != len(w):
            errs.append(f'row count mismatch {len(w)}/{len(c)}/{len(full)} vs {summary["n_spots_scored"]}')
        if w['spot'].duplicated().any() or c['spot'].duplicated().any():
            errs.append('duplicate spot ids')
        if w[['tumor', 'immunity', 'mesenchyme']].isna().any().any():
            errs.append('NaN scores')
        if not ((w[['tumor', 'immunity', 'mesenchyme']] >= 0).all().all()
                and (w[['tumor', 'immunity', 'mesenchyme']] <= 1 + 1e-9).all().all()):
            errs.append('scores outside [0,1]')
        if (c['x_crop_px'] < 0).any() or (c['y_crop_px'] < 0).any():
            errs.append('negative crop coords')
        if (c['x_crop_px'] >= info['saved_width']).any() or (c['y_crop_px'] >= info['saved_height']).any():
            errs.append('crop coords outside crop')
        x_max = c['x_wsi_l0_px'].max()
        y_max = c['y_wsi_l0_px'].max()
        if x_max >= info['x0'] + info['width'] or y_max >= info['y0'] + info['height']:
            errs.append('wsi coords outside crop box')
        # spot id suffix numeric ordering matches rows
        nums = full['spot'].str.extract(r'patch_(\d+)$')[0].astype(int).to_numpy()
        if not np.array_equal(nums, np.arange(len(full))):
            errs.append('spot numeric suffix is not 0..N-1')

        # DB-compatible files (production histo schema, including legacy typo)
        dbdir = os.path.join(d, 'db_compat')
        os.makedirs(dbdir, exist_ok=True)
        pd.DataFrame({
            'spot': [f'patch_{i:06d}' for i in range(len(w))],
            'tumor': w['tumor'].to_numpy(),
            'immunity': w['immunity'].to_numpy(),
            'mesenchye': w['mesenchyme'].to_numpy(),
        }).to_csv(os.path.join(dbdir, 'multi_region_spot_weight.csv'),
                  index=False, float_format='%.6f')
        pd.DataFrame({
            'spot': [f'patch_{i:06d}' for i in range(len(c))],
            'X': c['x_crop_px'].to_numpy(),
            'Y': c['y_crop_px'].to_numpy(),
        }).to_csv(os.path.join(dbdir, 'multi_region_spot_coords.csv'), index=False)

        checks.append({
            'component': comp_name,
            'n_spots': int(summary['n_spots_scored']),
            'n_grid': int(summary['n_grid_spots']),
            'scored_fraction': float(summary['scored_fraction']),
            'tumor_gt_0_5': int(summary['n_tumor_gt_0_5']),
            'frac_tumor_gt_0_5': float(summary['frac_tumor_gt_0_5']),
            'x_wsi_l0_range': [int(c['x_wsi_l0_px'].min()), int(x_max)],
            'y_wsi_l0_range': [int(c['y_wsi_l0_px'].min()), int(y_max)],
            'errors': errs,
        })
        print(f'{comp_name}: {len(w)} spots; errors={errs if errs else "none"}')

    out = os.path.join(ROOT, 'validation_checks.json')
    with open(out, 'w', encoding='utf-8') as fh:
        json.dump(checks, fh, indent=2)
    print(f'wrote {out}')
    if any(x['errors'] for x in checks):
        sys.exit(1)


if __name__ == '__main__':
    main()
