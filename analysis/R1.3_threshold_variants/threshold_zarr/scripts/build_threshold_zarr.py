#!/usr/bin/env python3
"""Build threshold-specific geneXprotein zarr stores (batch-ready).

For each sample and each threshold t the script:
  1. copies the existing gene_protein_correlations.zarr (reflink when possible);
  2. recomputes the 53 per-pair obs label columns from X (float64) using
       r >  t + 1e-6  -> "Positive correlation"
       r < -t - 1e-6  -> direction taken from the old t=0.1 label
                         ("mRNA+ protein-", "mRNA- protein+",
                          "Negative correlation (other)")
       otherwise      -> "Null correlation"
  3. recomputes `majority_class` as the per-spot mode of the 53 labels,
     with the same tie-breaking as `pandas.Series.value_counts().idxmax()`
     (this reproduces the old t=0.1 majority_class exactly);
  4. writes only those obs arrays; X/PCA/UMAP/obsp/var/uns stay untouched.

Layout:
  <out-root>/<sample>/geneXprotein/gene_protein_correlations_0.1.zarr
  ... (0.3, 0.5, 0.7)

Usage:
  python build_threshold_zarr.py --sample <uuid> --out-root <dir>
  python build_threshold_zarr.py --sample <uuid1> --sample <uuid2> --out-root <dir>
  python build_threshold_zarr.py --sample-list samples.txt --out-root <dir>

The source root defaults to /path/to/histoviriomics/slices and is only ever read.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import numcodecs
import pandas as pd
import zarr

DEFAULT_SOURCE_ROOT = "/path/to/histoviriomics/slices"
SOURCE_SUBDIR = "geneXprotein"
SOURCE_STORE = "gene_protein_correlations.zarr"
STORE_STEM = "gene_protein_correlations"
DEFAULT_THRESHOLDS = (0.1, 0.3, 0.5, 0.7)
TOL = 1e-6

CLASS_POS = "Positive correlation"
CLASS_NULL = "Null correlation"
CLASS_NEG_OTHER = "Negative correlation (other)"
CLASS_NEG_MP = "mRNA+ protein-"   # mRNA positive, protein negative
CLASS_NEG_PM = "mRNA- protein+"   # mRNA negative, protein positive
NEG_CLASSES = (CLASS_NEG_MP, CLASS_NEG_PM, CLASS_NEG_OTHER)
LABEL_CLASSES = (CLASS_POS, CLASS_NEG_MP, CLASS_NEG_PM, CLASS_NEG_OTHER, CLASS_NULL)


def t_name(t: float) -> str:
    return f"{float(t):.1f}"


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def du_bytes(path: str) -> int:
    """Apparent size (du -sb), fast and comparable between stores."""
    out = subprocess.run(["du", "-sb", path], check=True, capture_output=True, text=True)
    return int(out.stdout.split()[0])


def du_allocated(path: str) -> int:
    """Allocated blocks (du -s --block-size=1), includes shared reflink extents."""
    out = subprocess.run(
        ["du", "-s", "--block-size=1", path], check=True, capture_output=True, text=True
    )
    return int(out.stdout.split()[0])


def count_files(path: str) -> int:
    n = 0
    for _root, _dirs, files in os.walk(path):
        n += len(files)
    return n


def copy_store(src: str, tmp: str) -> float:
    """Copy a zarr directory, using XFS reflinks when available."""
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    t0 = time.perf_counter()
    subprocess.run(["cp", "-a", "--reflink=auto", src, tmp], check=True)
    return time.perf_counter() - t0


def read_source(src_store: str):
    g = zarr.open_group(src_store, mode="r")
    obs = g["obs"]
    col_order = list(obs.attrs["column-order"])
    label_cols = [c for c in col_order if c not in ("majority_class", "clusters")]
    if len(label_cols) != 53:
        raise RuntimeError(f"expected 53 label columns, found {len(label_cols)}")
    X = np.asarray(g["X"][:], dtype=np.float64)
    if X.shape[1] != len(label_cols):
        raise RuntimeError(f"X has {X.shape[1]} columns but {len(label_cols)} labels")
    old_labels = np.empty((X.shape[0], len(label_cols)), dtype="<U29")
    for j, col in enumerate(label_cols):
        arr = np.asarray(obs[col][:])
        if arr.shape != (X.shape[0],):
            raise RuntimeError(f"bad shape for obs/{col}: {arr.shape}")
        old_labels[:, j] = arr.astype("<U29", copy=False)
    old_majority = np.asarray(obs["majority_class"][:]).astype("<U29", copy=False)
    return {
        "group": g,
        "label_cols": label_cols,
        "x": X,
        "old_labels": old_labels,
        "old_majority": old_majority,
    }


def threshold_labels(x64: np.ndarray, old_labels: np.ndarray, t: float):
    """Return (labels n x 53 <U29, stats dict)."""
    pos = x64 > (t + TOL)
    neg = x64 < (-t - TOL)
    if pos.sum() + neg.sum() > x64.size:
        raise RuntimeError("positive and negative masks overlap")

    labels = np.full(x64.shape, CLASS_NULL, dtype="<U29")
    labels[pos] = CLASS_POS

    neg_lab = old_labels[neg]
    valid = np.isin(neg_lab, NEG_CLASSES)
    n_invalid = int((~valid).sum())
    if n_invalid:
        # Should never happen: r < -t - 1e-6 with t >= 0.1 implies the old
        # t=0.1 label was already a negative subclass. Fall back to "other"
        # rather than writing a non-negative label into a negative call.
        neg_lab = np.where(valid, neg_lab, CLASS_NEG_OTHER).astype("<U29")
    labels[neg] = neg_lab

    stats = {
        "threshold": float(t),
        "n_positive": int(pos.sum()),
        "n_negative": int(neg.sum()),
        "n_null": int((~pos & ~neg).sum()),
        "n_negative_direction_invalid": n_invalid,
    }
    return labels, stats


def majority_class(labels: np.ndarray) -> np.ndarray:
    """Per-row mode of the 53 labels using pandas value_counts().idxmax().

    This is exactly how the old majority_class was derived (verified to
    reproduce the old t=0.1 labels 941/941 and 5063/5063 on the pilot).
    """
    df = pd.DataFrame(labels, copy=False)
    mc = df.apply(lambda row: row.value_counts().idxmax(), axis=1)
    return np.asarray(mc, dtype="<U29")


def _chunk_codec(zmeta: dict):
    """Codec for one zarr v2 array, matching zarr's own blosc encoding.

    zarr's FixedLengthUTF32 path compresses with Blosc using
    typesize == dtype.itemsize (116 for <U29); setting it explicitly makes
    the chunk bytes byte-identical to zarr's writer.
    """
    codec = numcodecs.get_codec(zmeta["compressor"])
    if isinstance(codec, numcodecs.Blosc):
        itemsize = np.dtype(zmeta["dtype"]).itemsize
        codec = numcodecs.Blosc(
            cname=codec.cname,
            clevel=codec.clevel,
            shuffle=codec.shuffle,
            blocksize=codec.blocksize,
            typesize=itemsize,
        )
    return codec


def _write_array_chunks(store_path: str, node: str, values: np.ndarray) -> None:
    """Write a 1-D zarr v2 array's chunks directly (metadata untouched).

    Only chunk files are replaced; .zarray/.zattrs keep their original bytes.
    This avoids zarr-3's in-place write path, which can alias buffers under
    slow I/O and leave several arrays holding the same column's data.
    """
    arr_dir = os.path.join(store_path, node)
    zpath = os.path.join(arr_dir, ".zarray")
    with open(zpath) as fh:
        zmeta = json.load(fh)
    dtype = np.dtype(zmeta["dtype"])
    if dtype.kind != "U":
        raise RuntimeError(f"{node}: expected unicode dtype, got {dtype}")
    if zmeta.get("filters"):
        raise RuntimeError(f"{node}: filters not supported: {zmeta['filters']}")
    if len(zmeta["shape"]) != 1 or zmeta["shape"][0] != values.shape[0]:
        raise RuntimeError(f"{node}: shape mismatch {zmeta['shape']} vs {values.shape}")
    chunk_len = int(zmeta["chunks"][0])
    codec = _chunk_codec(zmeta)
    buf = np.ascontiguousarray(values, dtype=dtype)
    n = buf.shape[0]
    nchunks = (n + chunk_len - 1) // chunk_len
    fill = zmeta.get("fill_value", "")
    if fill is None:
        fill = ""
    for ci in range(nchunks):
        chunk = buf[ci * chunk_len:(ci + 1) * chunk_len]
        if chunk.shape[0] < chunk_len:
            # zarr v2 chunks are always full-size; pad the tail chunk.
            padded = np.full(chunk_len, fill, dtype=dtype)
            padded[: chunk.shape[0]] = chunk
            chunk = padded
        encoded = codec.encode(np.ascontiguousarray(chunk).view(np.uint8))
        target = os.path.join(arr_dir, str(ci))
        tmp = target + f".tmp.{os.getpid()}"
        with open(tmp, "wb") as fh:
            fh.write(encoded)
        os.replace(tmp, target)
    # drop stale chunks if the old array had a different chunk count
    for fn in os.listdir(arr_dir):
        if fn[0].isdigit():
            try:
                idx = int(fn)
            except ValueError:
                continue
            if idx >= nchunks:
                os.unlink(os.path.join(arr_dir, fn))


def write_labels(store_path: str, label_cols, labels: np.ndarray, mc: np.ndarray) -> float:
    """Write the 54 patched obs arrays and verify the read-back."""
    t0 = time.perf_counter()
    for j, col in enumerate(label_cols):
        _write_array_chunks(store_path, f"obs/{col}", labels[:, j])
    _write_array_chunks(store_path, "obs/majority_class", mc)

    # Fail loudly rather than renaming a store with silently corrupted labels.
    g = zarr.open_group(store_path, mode="r")
    for j, col in enumerate(label_cols):
        got = np.asarray(g["obs"][col][:]).astype("<U29", copy=False)
        if not np.array_equal(got, labels[:, j]):
            raise RuntimeError(f"read-back mismatch after writing obs/{col}")
    got = np.asarray(g["obs/majority_class"][:]).astype("<U29", copy=False)
    if not np.array_equal(got, mc):
        raise RuntimeError("read-back mismatch after writing obs/majority_class")
    store = getattr(g, "store", None)
    if store is not None and hasattr(store, "close"):
        try:
            store.close()
        except Exception:
            pass
    return time.perf_counter() - t0


def class_counts(arr: np.ndarray) -> dict:
    u, c = np.unique(arr, return_counts=True)
    return {str(k): int(v) for k, v in zip(u, c)}


def close_group(g) -> None:
    store = getattr(g, "store", None)
    if store is not None and hasattr(store, "close"):
        try:
            store.close()
        except Exception:
            pass


def build_sample(sample: str, args) -> dict:
    src_store = os.path.join(args.source_root, sample, SOURCE_SUBDIR, SOURCE_STORE)
    if not os.path.isdir(src_store):
        raise FileNotFoundError(src_store)

    out_dir = os.path.join(args.out_root, sample, SOURCE_SUBDIR)
    os.makedirs(out_dir, exist_ok=True)

    sample_t0 = time.perf_counter()
    log(f"{sample}: reading source {src_store}")
    read_t0 = time.perf_counter()
    src = read_source(src_store)
    read_seconds = time.perf_counter() - read_t0
    close_group(src["group"])
    n_obs = src["x"].shape[0]
    log(f"{sample}: n_obs={n_obs} pairs={len(src['label_cols'])} read={read_seconds:.2f}s")

    manifest = {
        "sample": sample,
        "source_store": src_store,
        "n_obs": int(n_obs),
        "n_pairs": len(src["label_cols"]),
        "label_columns": src["label_cols"],
        "tolerance": TOL,
        "pandas_version": pd.__version__,
        "zarr_version": zarr.__version__,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "read_source_seconds": round(read_seconds, 3),
        "thresholds": [],
    }

    for t in args.thresholds:
        t = float(t)
        name = t_name(t)
        final = os.path.join(out_dir, f"{STORE_STEM}_{name}.zarr")
        tmp = final + f".tmp.{os.getpid()}"

        if os.path.exists(final) and not args.force:
            log(f"{sample} t={name}: exists, skipping (use --force to rebuild)")
            manifest["thresholds"].append({"threshold": t, "path": final, "skipped": True})
            continue

        log(f"{sample} t={name}: copying")
        copy_s = copy_store(src_store, tmp)

        try:
            log(f"{sample} t={name}: computing labels")
            comp_t0 = time.perf_counter()
            labels, lstats = threshold_labels(src["x"], src["old_labels"], t)
            mc = majority_class(labels)
            compute_s = time.perf_counter() - comp_t0

            log(f"{sample} t={name}: writing obs labels")
            write_s = write_labels(tmp, src["label_cols"], labels, mc)

            if os.path.exists(final):
                shutil.rmtree(final)
            os.replace(tmp, final)
        except Exception:
            if os.path.isdir(tmp):
                shutil.rmtree(tmp, ignore_errors=True)
            raise

        entry = dict(lstats)
        entry.update(
            {
                "path": final,
                "copy_seconds": round(copy_s, 3),
                "compute_seconds": round(compute_s, 3),
                "write_seconds": round(write_s, 3),
                "total_seconds": round(copy_s + compute_s + write_s, 3),
                "apparent_bytes": du_bytes(final),
                "allocated_bytes": du_allocated(final),
                "files": count_files(final),
                "label_class_counts": class_counts(labels.ravel()),
                "majority_class_counts": class_counts(mc),
            }
        )
        manifest["thresholds"].append(entry)
        log(
            f"{sample} t={name}: done copy={copy_s:.2f}s compute={compute_s:.2f}s "
            f"write={write_s:.2f}s size={entry['apparent_bytes'] / 1e6:.2f}MB "
            f"non_null={int(labels.size - lstats['n_null'])}"
        )

    manifest["total_seconds"] = round(time.perf_counter() - sample_t0, 3)
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()

    built = [e for e in manifest["thresholds"] if not e.get("skipped")]
    manifest["four_store_apparent_bytes"] = int(sum(e["apparent_bytes"] for e in built))
    manifest["four_store_allocated_bytes"] = int(sum(e["allocated_bytes"] for e in built))

    if not args.no_manifest:
        mdir = os.path.join(args.out_root, "_manifests")
        os.makedirs(mdir, exist_ok=True)
        mpath = os.path.join(mdir, f"{sample}.json")
        with open(mpath, "w") as fh:
            json.dump(manifest, fh, indent=2)
        manifest["manifest_path"] = mpath
        log(f"{sample}: manifest -> {mpath}")

    return manifest


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", action="append", default=[], help="sample id (repeatable)")
    ap.add_argument("--sample-list", help="file with one sample id per line")
    ap.add_argument("--source-root", default=DEFAULT_SOURCE_ROOT)
    ap.add_argument("--out-root", required=True)
    ap.add_argument(
        "--thresholds", nargs="+", type=float, default=list(DEFAULT_THRESHOLDS)
    )
    ap.add_argument("--force", action="store_true", help="rebuild stores that already exist")
    ap.add_argument("--no-manifest", action="store_true")
    ap.add_argument("--summary-json", help="write run summary JSON here")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    samples = list(args.sample)
    if args.sample_list:
        with open(args.sample_list) as fh:
            samples += [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]
    # de-duplicate, preserve order
    seen = set()
    samples = [s for s in samples if not (s in seen or seen.add(s))]
    if not samples:
        print("ERROR: pass --sample and/or --sample-list", file=sys.stderr)
        return 2

    log(f"samples={len(samples)} thresholds={args.thresholds} out_root={args.out_root}")
    results = []
    failures = []
    run_t0 = time.perf_counter()
    for i, sample in enumerate(samples, 1):
        log(f"=== [{i}/{len(samples)}] {sample} ===")
        try:
            results.append(build_sample(sample, args))
        except Exception as exc:  # keep batch going, report at the end
            import traceback

            traceback.print_exc()
            failures.append({"sample": sample, "error": str(exc)})
            log(f"{sample}: FAILED: {exc}")
    run_seconds = time.perf_counter() - run_t0

    summary = {
        "out_root": args.out_root,
        "source_root": args.source_root,
        "thresholds": args.thresholds,
        "n_samples_requested": len(samples),
        "n_samples_ok": len(results),
        "n_samples_failed": len(failures),
        "failures": failures,
        "run_seconds": round(run_seconds, 3),
        "samples": results,
    }
    if args.summary_json:
        os.makedirs(os.path.dirname(args.summary_json), exist_ok=True)
        with open(args.summary_json, "w") as fh:
            json.dump(summary, fh, indent=2)
    log(
        f"run finished: ok={len(results)} failed={len(failures)} "
        f"elapsed={run_seconds / 60:.2f} min"
    )
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
