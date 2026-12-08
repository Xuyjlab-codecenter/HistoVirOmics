"""Minimal scanpy stub for STPath inference (only import compatibility).

STPath modules import scanpy at module load but the inference path used here
(STPathInference + rescale_coords) never calls scanpy. Keeping this stub on
PYTHONPATH avoids loading scanpy 1.9.8, which is incompatible with the
NumPy 2.x installed in the `stpath` conda env (np.float_ was removed).
"""
import numpy as np
from anndata import AnnData, read_h5ad  # noqa: F401


class pp:
    @staticmethod
    def log1p(adata, *a, **k):
        if hasattr(adata.X, "data"):
            adata.X.data = np.log1p(adata.X.data)
        else:
            adata.X = np.log1p(adata.X)
        return adata

    @staticmethod
    def normalize_total(adata, *a, **k):
        return adata

    @staticmethod
    def filter_genes(adata, *a, **k):
        return adata

    @staticmethod
    def highly_variable_genes(adata, *a, **k):
        return adata


class tl:
    pass
