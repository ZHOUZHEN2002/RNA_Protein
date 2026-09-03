#!/usr/bin/env python3
"""Compute the batch-correction notebook's AvgBIO metric reproducibly.

AvgBIO is defined in ``Tutorial_Batch_Correct.ipynb`` as the arithmetic
mean of optimized-clustering NMI, optimized-clustering ARI, and the scaled
cell-type silhouette score.  This script applies that exact scIB definition
to the saved representation for each plotted method.
"""

from __future__ import annotations

import argparse
import json
import platform
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scib

from reproduce_umap_figure import _read_index, _read_obs_column


HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class MethodSpec:
    label: str
    filename: str
    representation: str
    provenance: str


METHODS = (
    MethodSpec(
        "Our method",
        "PBMC_integrated_result.h5ad",
        "X",
        "saved 512-dimensional embedding from our method",
    ),
    MethodSpec(
        "scGPT",
        "PBMC_scGPT_zero_shot_proxy_truncated256.h5ad",
        "obsm/X_scGPT",
        "zero-shot truncated-256 proxy; not the paper's PBMC-fine-tuned baseline",
    ),
    MethodSpec(
        "Seurat",
        "seurat_derived_spca_umap_proxy.h5ad",
        "obsm/X_spca",
        "Seurat-derived SPCA proxy; not verified donor-anchor integration",
    ),
    MethodSpec(
        "Harmony",
        "harmony_reproduced_documented.h5ad",
        "obsm/X_harmony",
        "locally reproduced Harmony embedding",
    ),
)


def _load_method(spec: MethodSpec) -> tuple[ad.AnnData, tuple[int, int]]:
    path = HERE / spec.filename
    with h5py.File(path, "r") as handle:
        embedding = np.asarray(handle[spec.representation][()], dtype=np.float32)
        cell_index = _read_index(handle)
        donors = _read_obs_column(handle, "donor")
        cell_types = _read_obs_column(handle, "celltype.l2")

    if embedding.ndim != 2 or embedding.shape[0] != len(cell_index):
        raise ValueError(f"{path}: invalid representation shape {embedding.shape}")
    if not np.isfinite(embedding).all():
        raise ValueError(f"{path}: representation contains NaN or infinity")

    obs = pd.DataFrame(
        {
            "donor": pd.Categorical(donors),
            "celltype.l2": pd.Categorical(cell_types),
        },
        index=pd.Index(cell_index, name="cell_id"),
    )
    # AvgBIO uses only the integrated representation.  A one-column placeholder
    # avoids loading an unrelated expression matrix while satisfying AnnData's
    # shape contract.
    adata = ad.AnnData(
        X=np.zeros((len(cell_index), 1), dtype=np.float32),
        obs=obs,
    )
    adata.obsm["X_metric"] = embedding
    return adata, embedding.shape


def compute(spec: MethodSpec) -> dict[str, object]:
    adata, shape = _load_method(spec)
    np.random.seed(0)
    results = scib.metrics.metrics(
        adata,
        adata_int=adata,
        batch_key="donor",
        label_key="celltype.l2",
        embed="X_metric",
        isolated_labels_asw_=False,
        silhouette_=True,
        hvg_score_=False,
        graph_conn_=False,
        pcr_=False,
        isolated_labels_f1_=False,
        trajectory_=False,
        nmi_=True,
        ari_=True,
        cell_cycle_=False,
        kBET_=False,
        ilisi_=False,
        clisi_=False,
        n_cores=1,
        verbose=False,
    )[0].to_dict()

    nmi = float(results["NMI_cluster/label"])
    ari = float(results["ARI_cluster/label"])
    asw = float(results["ASW_label"])
    avg_bio = float(np.mean([nmi, ari, asw]))
    return {
        "method": spec.label,
        "file": str((HERE / spec.filename).resolve()),
        "representation": spec.representation,
        "representation_shape": list(shape),
        "provenance": spec.provenance,
        "NMI_cluster/label": nmi,
        "ARI_cluster/label": ari,
        "ASW_label": asw,
        "AvgBIO": avg_bio,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        action="append",
        choices=[spec.label for spec in METHODS],
        help="Compute only the named method; repeat as needed. Defaults to all methods.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE / "avgbio_current_reproductions.json",
    )
    args = parser.parse_args()

    selected = [spec for spec in METHODS if not args.method or spec.label in args.method]
    payload = {
        "definition": "mean(NMI_cluster/label, ARI_cluster/label, ASW_label)",
        "label_key": "celltype.l2",
        "batch_key": "donor",
        "random_seed": 0,
        "software": {
            "python": platform.python_version(),
            "scanpy": sc.__version__,
            "scib": scib.__version__,
        },
        "results": [],
    }
    for spec in selected:
        print(f"Computing AvgBIO for {spec.label} ...", flush=True)
        result = compute(spec)
        payload["results"].append(result)
        print(
            f"{spec.label}: NMI={result['NMI_cluster/label']:.6f}, "
            f"ARI={result['ARI_cluster/label']:.6f}, "
            f"ASW={result['ASW_label']:.6f}, AvgBIO={result['AvgBIO']:.6f}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
