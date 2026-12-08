#!/usr/bin/env python3
"""Per-slide resource-scale density figure for HistoVirOmics.

Three panels (a: spots, b: cells, c: pixels), each a log10 density histogram
with a Gaussian KDE overlay. Nature-style typography:
180 mm double-column width, 8 pt bold lowercase panel letters, 5.5-6.8 pt text,
Type 42 font embedding, vector PDF + 600 dpi PNG.

Input  : data/per_slide_counts.csv  (read-only)
Outputs: figures/HistoVirOmics_spots_cells_pixels_density.pdf/.png
         data/summary_stats.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import gaussian_kde

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator

MM = 1.0 / 25.4  # millimetres -> inches

# Okabe-Ito colours, one per panel (validated: all six dataviz checks pass).
METRICS = [
    ("spots", "Spots per slide (log10)", "#0072B2", "a"),
    ("cells", "Cells per slide (log10)", "#D55E00", "b"),
    ("pixels", "Pixels per slide (log10)", "#009E73", "c"),
]

BASE_PT = 6.8
TICK_PT = 5.8
ANNOT_PT = 5.5
PANEL_PT = 8.0
INK = "#1A1A1A"


def nature_rcparams() -> dict:
    """rcParams fixed to the Nature figure guide constraints."""
    return {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Liberation Sans",
            "Nimbus Sans",
            "Arial",
            "Helvetica",
            "DejaVu Sans",
        ],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
        "mathtext.cal": "Liberation Sans",
        "mathtext.default": "regular",
        "font.size": BASE_PT,
        "axes.labelsize": BASE_PT,
        "axes.titlesize": BASE_PT,
        "xtick.labelsize": TICK_PT,
        "ytick.labelsize": TICK_PT,
        "legend.fontsize": TICK_PT,
        "axes.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": True,
    }


def load_counts(path: Path) -> tuple[dict[str, np.ndarray], list[str]]:
    """Read per-slide counts, keeping slides with all three values present."""
    rows: list[dict[str, str]] = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        required = {"slide_id", "spots", "cells", "pixels"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"input CSV missing columns: {sorted(missing)}")
        for row in reader:
            if str(row.get("complete", "TRUE")).strip().upper() not in {"TRUE", "1", "YES"}:
                continue
            try:
                vals = {k: float(row[k]) for k in ("spots", "cells", "pixels")}
            except (TypeError, ValueError):
                continue
            if all(np.isfinite(v) and v > 0 for v in vals.values()):
                rows.append(row)

    if not rows:
        raise ValueError("no complete slides with positive spots/cells/pixels")

    return {
        k: np.array([float(r[k]) for r in rows], dtype=float)
        for k in ("spots", "cells", "pixels")
    }, [r["slide_id"] for r in rows]


def summarize(values: np.ndarray) -> dict[str, float]:
    """Raw-scale summary statistics (linear-interpolation quartiles, R type 7)."""
    return {
        "n": int(values.size),
        "median": float(np.median(values)),
        "q1": float(np.percentile(values, 25)),
        "q3": float(np.percentile(values, 75)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def write_summary(path: Path, summaries: dict[str, dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["metric", "n", "median", "q1", "q3", "min", "max"])
        for metric, _label, _colour, _letter in METRICS:
            s = summaries[metric]
            writer.writerow(
                [
                    metric,
                    s["n"],
                    f"{s['median']:.10g}",
                    f"{s['q1']:.10g}",
                    f"{s['q3']:.10g}",
                    f"{s['min']:.10g}",
                    f"{s['max']:.10g}",
                ]
            )


def _mantissa_exp(value: float, decimals: int = 2) -> tuple[float, int]:
    exp = int(np.floor(np.log10(value)))
    mant = value / (10.0**exp)
    if round(mant, decimals) >= 10.0:  # e.g. 9.999 -> 10.00
        exp += 1
        mant = value / (10.0**exp)
    return mant, exp


def _times10(exp: int) -> str:
    return rf"$\times 10^{{{exp}}}$"


def annotation_text(s: dict[str, float]) -> str:
    """Two-line 'median = ...' / 'IQR = ...; n = ...' annotation in sci notation."""
    m_mant, m_exp = _mantissa_exp(s["median"])
    q1_mant, q1_exp = _mantissa_exp(s["q1"])
    q3_mant, q3_exp = _mantissa_exp(s["q3"])

    first = f"median = {m_mant:.2f} {_times10(m_exp)}"
    if q1_exp == q3_exp:
        second = f"IQR = {q1_mant:.2f}–{q3_mant:.2f} {_times10(q1_exp)}; n = {s['n']}"
    else:
        second = (
            f"IQR = {q1_mant:.2f} {_times10(q1_exp)}–"
            f"{q3_mant:.2f} {_times10(q3_exp)}; n = {s['n']}"
        )
    return first + "\n" + second


def _bins_freedman_diaconis(log_values: np.ndarray) -> np.ndarray:
    """Histogram edges over the data range; FD width, clamped to 24-40 bins."""
    lo, hi = float(np.min(log_values)), float(np.max(log_values))
    span = hi - lo
    q1, q3 = np.percentile(log_values, [25, 75])
    width = 2.0 * (q3 - q1) * log_values.size ** (-1.0 / 3.0)
    n_bins = 30 if width <= 0 else int(np.ceil(span / width))
    n_bins = int(np.clip(n_bins, 24, 40))
    return np.linspace(lo, hi, n_bins + 1)


def draw_panel(
    ax: plt.Axes,
    values: np.ndarray,
    stats: dict[str, float],
    colour: str,
    xlabel: str,
    letter: str,
) -> None:
    log_values = np.log10(values)

    lo, hi = float(log_values.min()), float(log_values.max())
    pad = 0.05 * (hi - lo)
    xlim = (lo - pad, hi + pad)
    ax.set_xlim(*xlim)

    # Histogram (density over log10 counts).
    edges = _bins_freedman_diaconis(log_values)
    hist_density, _ = np.histogram(log_values, bins=edges, density=True)
    ax.hist(
        log_values,
        bins=edges,
        density=True,
        facecolor=to_rgba(colour, 0.30),
        edgecolor=colour,
        linewidth=0.35,
        zorder=2,
    )

    # Gaussian KDE overlay.
    kde = gaussian_kde(log_values)
    grid = np.linspace(xlim[0], xlim[1], 512)
    kde_y = kde(grid)
    ax.plot(grid, kde_y, color=colour, lw=1.15, zorder=3, solid_capstyle="round")

    # Axes cosmetics.
    ax.set_xlabel(xlabel, labelpad=2.0)
    ax.set_ylabel("Density", labelpad=2.0)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune=None))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    ax.yaxis.grid(True, color="#ECECEC", lw=0.3, zorder=0)
    ax.set_axisbelow(True)

    # Human-readable log10 tick labels (10^3, 10^4, ...).
    exps = list(range(int(np.ceil(xlim[0])), int(np.floor(xlim[1])) + 1))
    ax.xaxis.set_major_locator(FixedLocator(exps))
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda v, _p: rf"$10^{{{int(round(v))}}}$")
    )

    top = 1.10 * max(float(hist_density.max()), float(kde_y.max()))
    ax.set_ylim(0.0, top)

    ax.tick_params(axis="both", which="major", labelsize=TICK_PT, pad=1.4)

    # Panel letter: 8 pt, bold, upright, lowercase, top-left of plot area.
    ax.text(
        -0.012,
        1.018,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=PANEL_PT,
        fontweight="bold",
        color="black",
        zorder=7,
    )


def build_figure(
    data: dict[str, np.ndarray],
    summaries: dict[str, dict[str, float]],
    pdf_path: Path,
    png_path: Path,
) -> None:
    mpl.rcParams.update(nature_rcparams())

    width_mm, height_mm = 180.0, 68.0
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(width_mm * MM, height_mm * MM),
        facecolor="white",
    )
    fig.subplots_adjust(left=0.078, right=0.985, bottom=0.185, top=0.895, wspace=0.34)

    for ax, (metric, xlabel, colour, letter) in zip(axes, METRICS):
        draw_panel(ax, data[metric], summaries[metric], colour, xlabel, letter)

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, format="pdf", facecolor="white")
    fig.savefig(png_path, format="png", dpi=600, facecolor="white")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    root = Path("/path/to/histoviriomics/analysis/resource_scale_density")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=root / "data" / "per_slide_counts.csv")
    parser.add_argument("--summary", type=Path, default=root / "data" / "summary_stats.csv")
    parser.add_argument(
        "--pdf",
        type=Path,
        default=root / "figures" / "HistoVirOmics_spots_cells_pixels_density.pdf",
    )
    parser.add_argument(
        "--png",
        type=Path,
        default=root / "figures" / "HistoVirOmics_spots_cells_pixels_density.png",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data, slide_ids = load_counts(args.input)
    summaries = {metric: summarize(data[metric]) for metric, *_ in METRICS}

    print(f"slides used: {len(slide_ids)}")
    for metric, *_ in METRICS:
        s = summaries[metric]
        print(
            f"  {metric}: n={s['n']} median={s['median']:.6g} "
            f"q1={s['q1']:.6g} q3={s['q3']:.6g} "
            f"min={s['min']:.6g} max={s['max']:.6g}"
        )

    write_summary(args.summary, summaries)
    build_figure(data, summaries, args.pdf, args.png)
    print(f"summary: {args.summary}")
    print(f"pdf    : {args.pdf}")
    print(f"png    : {args.png}")


if __name__ == "__main__":
    main()
