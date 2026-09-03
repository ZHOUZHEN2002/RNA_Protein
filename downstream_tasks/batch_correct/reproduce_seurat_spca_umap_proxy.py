#!/usr/bin/env python3
"""Build a visual Seurat-derived SPCA/UMAP proxy from the saved source reduction.

This is not a donor-aware Seurat anchor-integration result.  It takes the
first 30 dimensions of the Seurat-style ``X_spca`` reduction already present
in ``pbmc_gene.h5ad`` and deterministically computes a Scanpy neighbour graph
and UMAP.  The output exists only as a transparent visual proxy for the old
Seurat panel when native R/Seurat outputs are unavailable.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import os
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/rna_protein-numba-cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/rna_protein-matplotlib-cache")

import anndata as ad
import numpy as np
import scanpy as sc


HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=HERE / "seurat_derived_spca_umap_proxy.h5ad"
    )
    parser.add_argument("--n-components", type=int, default=30)
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--metric", default="cosine")
    parser.add_argument("--min-dist", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.input = args.input.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.output}")

    source = ad.read_h5ad(args.input, backed="r")
    try:
        if "X_spca" not in source.obsm:
            raise KeyError(f"{args.input} does not contain obsm['X_spca']")
        available = source.obsm["X_spca"].shape[1]
        if not 1 <= args.n_components <= available:
            raise ValueError(
                f"--n-components must be within [1, {available}], got {args.n_components}"
            )
        representation = np.asarray(
            source.obsm["X_spca"][:, : args.n_components], dtype=np.float32
        ).copy()
        observations = source.obs.copy()
        observation_names = source.obs_names.copy()
    finally:
        source.file.close()

    result = ad.AnnData(X=representation, obs=observations)
    result.obs_names = observation_names
    result.var_names = [f"SPCA_{index + 1}" for index in range(args.n_components)]
    result.obsm["X_spca"] = representation.copy()
    sc.pp.neighbors(
        result,
        n_neighbors=args.n_neighbors,
        use_rep="X_spca",
        metric=args.metric,
        method="umap",
        random_state=args.seed,
    )
    sc.tl.umap(
        result,
        min_dist=args.min_dist,
        spread=1.0,
        init_pos="spectral",
        random_state=args.seed,
    )
    result.uns["coordinate_provenance"] = {
        "display_name": "Seurat-derived SPCA/UMAP visual proxy",
        "status": "proxy; not donor-aware Seurat anchor integration",
        "source_file": str(args.input),
        "source_obsm_key": "X_spca",
        "n_components": args.n_components,
        "neighbors": {
            "n_neighbors": args.n_neighbors,
            "metric": args.metric,
            "method": "umap",
            "random_state": args.seed,
        },
        "umap": {
            "min_dist": args.min_dist,
            "spread": 1.0,
            "init_pos": "spectral",
            "random_state": args.seed,
        },
        "package_versions": {
            "anndata": importlib.metadata.version("anndata"),
            "scanpy": importlib.metadata.version("scanpy"),
            "umap-learn": importlib.metadata.version("umap-learn"),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.write_h5ad(args.output)
    print(f"Wrote {args.output} ({result.n_obs:,} cells; {args.n_components} SPCA dimensions)")


if __name__ == "__main__":
    main()
