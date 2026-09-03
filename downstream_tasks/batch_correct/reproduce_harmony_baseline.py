#!/usr/bin/env python3
"""Reproduce a Harmony-on-PCA PBMC batch-correction baseline.

The script never changes its input.  It records both Harmony and Scanpy
settings in ``adata.uns['harmony_reproduction']`` in the output H5AD.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import os
from pathlib import Path

# Scanpy/Numba and Matplotlib otherwise try to cache below an unwritable home
# in the supplied RNA_Protein environment.
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/rna_protein-numba-cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/rna_protein-matplotlib-cache")

import harmonypy as hm
import numpy as np
import scanpy as sc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--min-dist", type=float, default=0.5)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    args.input = args.input.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.output}")

    np.random.seed(args.seed)
    adata = sc.read_h5ad(args.input)
    if "donor" not in adata.obs or "X_pca" not in adata.obsm:
        raise KeyError("Input must contain obs['donor'] and obsm['X_pca']")

    harmony = hm.run_harmony(
        data_mat=adata.obsm["X_pca"],
        meta_data=adata.obs,
        vars_use=["donor"],
        random_state=args.seed,
        verbose=False,
    )
    adata.obsm["X_harmony"] = harmony.Z_corr.T.astype(np.float32, copy=False)

    sc.pp.neighbors(
        adata,
        n_neighbors=args.n_neighbors,
        use_rep="X_harmony",
        metric="euclidean",
        method="umap",
        random_state=args.seed,
    )
    sc.tl.umap(
        adata,
        min_dist=args.min_dist,
        spread=1.0,
        init_pos="spectral",
        random_state=args.seed,
    )

    adata.uns["harmony_reproduction"] = {
        "method": "harmonypy.run_harmony",
        "status": "local reconstruction; historical preprocessing and random seed unknown",
        "input_file": str(args.input),
        "input_sha256": sha256(args.input),
        "input_representation": "X_pca",
        "input_representation_shape": list(adata.obsm["X_pca"].shape),
        "batch_key": "donor",
        "output_representation": "X_harmony",
        "package_versions": {
            "harmonypy": importlib.metadata.version("harmonypy"),
            "scanpy": importlib.metadata.version("scanpy"),
            "umap-learn": importlib.metadata.version("umap-learn"),
        },
        "harmony_random_state": args.seed,
        "harmony_defaults": {
            "theta": 2.0,
            "lamb": 1.0,
            "sigma": 0.1,
            "nclust": "automatic (None)",
            "tau": 0.0,
            "block_size": 0.05,
            "max_iter_harmony": 10,
            "max_iter_kmeans": 20,
            "epsilon_cluster": 1e-5,
            "epsilon_harmony": 1e-4,
        },
        "neighbors": {
            "use_rep": "X_harmony",
            "n_neighbors": args.n_neighbors,
            "metric": "euclidean",
            "method": "umap",
            "random_state": args.seed,
        },
        "umap": {
            "min_dist": args.min_dist,
            "spread": 1.0,
            "init_pos": "spectral",
            "random_state": args.seed,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(args.output)
    print(f"Wrote {args.output} ({adata.n_obs} cells; {adata.n_vars} genes)")


if __name__ == "__main__":
    main()
