#!/usr/bin/env python3
"""Export the source RNA UMAP without relabelling it as batch corrected.

``pbmc_gene.h5ad`` was converted from a Seurat-processed PBMC object and
contains the conventional Seurat reduction names ``X_umap``, ``X_aumap`` and
``X_wnn.umap``.  It does not contain an integrated assay, anchor set, command
history, or enough metadata to establish that ``X_umap`` is the result of a
donor-aware Seurat anchor-integration run.  This exporter therefore uses the
deliberately narrow label "Seurat-derived source RNA UMAP".

The output is a small, valid H5AD containing observations and the saved RNA
UMAP coordinates only.  No neighbours or UMAP coordinates are recomputed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np


HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=HERE.parents[2] / "pbmc_gene.h5ad",
        help="Source H5AD converted from the Seurat PBMC object.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE / "seurat_derived_source_rna_umap.h5ad",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")

    source = ad.read_h5ad(source_path, backed="r")
    try:
        if "X_umap" not in source.obsm:
            raise KeyError(f"{source_path} does not contain obsm['X_umap']")
        coordinates = np.asarray(source.obsm["X_umap"], dtype=np.float64).copy()
        observations = source.obs.copy()
    finally:
        source.file.close()

    result = ad.AnnData(obs=observations)
    result.obsm["X_umap"] = coordinates
    result.uns["coordinate_provenance"] = {
        "display_name": "Seurat-derived source RNA UMAP",
        "source_file": str(source_path),
        "source_obsm_key": "X_umap",
        "operation": "verbatim coordinate export; no recomputation",
        "is_donor_aware_seurat_anchor_integration": False,
        "limitation": (
            "The source H5AD has Seurat-style reductions but no integrated assay, "
            "anchors, or Seurat command history. These coordinates must not be "
            "reported as an exact Seurat batch-correction baseline."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.write_h5ad(output_path)
    print(f"Wrote {output_path} ({result.n_obs:,} cells; saved obsm['X_umap'] verbatim)")


if __name__ == "__main__":
    main()
