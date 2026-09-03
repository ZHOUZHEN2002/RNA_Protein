#!/usr/bin/env python3
"""Compare saved PBMC embeddings with the raster target's UMAP panels.

The lower row of the supplied target image uses eight known cell-type colours.
For each panel this script assigns coloured pixels to the nearest alpha-blended
palette ray, calculates darkness-weighted cluster centroids, and compares their
geometry with cell-type centroids in H5AD embeddings.  Comparisons use a
centred, unit-Frobenius-norm orthogonal Procrustes fit; reflections are reported
explicitly rather than silently treated as rotations.

The result is a diagnostic of coarse cluster geometry, not cell-level proof of
method identity: a raster image does not preserve cell identifiers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageColor
from scipy.linalg import orthogonal_procrustes
from scipy.spatial.distance import pdist


CELL_ORDER = (
    "B naive",
    "CD4 Naive",
    "CD4 TCM",
    "CD8 Naive",
    "CD8 TEM",
    "CD14 Mono",
    "CD16 Mono",
    "NK",
)
CELL_COLORS = (
    "#D7CDB6",
    "#376F9A",
    "#28355B",
    "#D2B3AA",
    "#F19C6A",
    "#8C8E92",
    "#73A7BF",
    "#625893",
)
DEFAULT_BOUNDS = ((0, 190), (190, 410), (410, 610), (610, 805))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--integrated", type=Path)
    parser.add_argument("--scgpt", type=Path)
    parser.add_argument("--seurat-proxy", type=Path)
    parser.add_argument("--harmony", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--row-start", type=int, default=180)
    parser.add_argument("--row-stop", type=int, default=360)
    parser.add_argument("--darkness-threshold", type=float, default=10.0)
    parser.add_argument("--palette-error-threshold", type=float, default=8.0)
    return parser.parse_args()


def extract_centroids(
    image: np.ndarray,
    x_start: int,
    x_stop: int,
    row_start: int,
    row_stop: int,
    darkness_threshold: float,
    error_threshold: float,
) -> tuple[np.ndarray, list[int]]:
    crop = image[row_start:row_stop, x_start:x_stop].astype(np.float64)
    observed = crop.reshape(-1, 3)
    deficit = 255.0 - observed
    bases = np.asarray([ImageColor.getrgb(color) for color in CELL_COLORS], dtype=float)
    rays = 255.0 - bases
    ray_norms = np.einsum("ij,ij->i", rays, rays)

    alpha = np.clip(deficit @ rays.T / ray_norms, 0.0, 1.0)
    residual = deficit[:, None, :] - alpha[:, :, None] * rays[None, :, :]
    squared_error = np.einsum("ijk,ijk->ij", residual, residual)
    assignments = squared_error.argmin(axis=1)
    errors = np.sqrt(squared_error.min(axis=1))
    darkness = np.linalg.norm(deficit, axis=1)
    yy, xx = np.indices(crop.shape[:2])
    xx = xx.ravel().astype(float) + x_start
    # Negation makes image y coordinates point upward like plotting coordinates.
    yy = -(yy.ravel().astype(float) + row_start)

    centroids: list[list[float]] = []
    counts: list[int] = []
    for category in range(len(CELL_ORDER)):
        selected = (
            (assignments == category)
            & (darkness > darkness_threshold)
            & (errors < error_threshold)
        )
        if not np.any(selected):
            raise RuntimeError(f"No pixels classified as {CELL_ORDER[category]!r}")
        weights = darkness[selected]
        centroids.append(
            [
                float(np.average(xx[selected], weights=weights)),
                float(np.average(yy[selected], weights=weights)),
            ]
        )
        counts.append(int(selected.sum()))
    return np.asarray(centroids), counts


def read_categories(group: h5py.Group, column: str) -> tuple[np.ndarray, np.ndarray]:
    node = group[column]
    categories = np.asarray(
        [item.decode() if isinstance(item, bytes) else str(item) for item in node["categories"][:]]
    )
    return categories, np.asarray(node["codes"][:])


def embedding_centroids(path: Path, key: str) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        coordinates = np.asarray(handle[f"obsm/{key}"][:, :2], dtype=float)
        categories, codes = read_categories(handle["obs"], "celltype.l2")
    result = []
    for label in CELL_ORDER:
        matches = np.flatnonzero(categories == label)
        if len(matches) != 1:
            raise ValueError(f"Expected one category named {label!r} in {path}")
        result.append(coordinates[codes == matches[0]].mean(axis=0))
    return np.asarray(result)


def compare(source: np.ndarray, target: np.ndarray) -> dict[str, float | bool]:
    source = source - source.mean(axis=0)
    target = target - target.mean(axis=0)
    source = source / np.linalg.norm(source)
    target = target / np.linalg.norm(target)
    transform, scale = orthogonal_procrustes(source, target)
    fitted = source @ transform * scale
    determinant = float(np.linalg.det(transform))
    return {
        "coordinate_correlation": float(np.corrcoef(fitted.ravel(), target.ravel())[0, 1]),
        "pairwise_distance_correlation": float(
            np.corrcoef(pdist(source), pdist(target))[0, 1]
        ),
        "normalized_procrustes_residual": float(np.linalg.norm(fitted - target)),
        "reflection": determinant < 0.0,
        "determinant": determinant,
        "angle_degrees_row_vector_convention": float(
            np.degrees(np.arctan2(transform[0, 1], transform[0, 0]))
        ),
        "procrustes_scale": float(scale),
    }


def main() -> None:
    args = parse_args()
    image = np.asarray(Image.open(args.image).convert("RGB"))
    targets = []
    counts = []
    for bounds in DEFAULT_BOUNDS:
        centroid, count = extract_centroids(
            image,
            *bounds,
            args.row_start,
            args.row_stop,
            args.darkness_threshold,
            args.palette_error_threshold,
        )
        targets.append(centroid)
        counts.append(count)

    report: dict[str, object] = {
        "method": "darkness-weighted 8-cell-type centroid orthogonal Procrustes",
        "warning": "Raster centroid geometry is not cell-level method identification.",
        "target_pixel_counts": counts,
        "comparisons": {},
    }
    comparisons: dict[str, object] = report["comparisons"]  # type: ignore[assignment]

    with h5py.File(args.source, "r") as handle:
        source_keys = [
            key
            for key in ("X_pca", "X_spca", "X_apca", "X_umap", "X_aumap", "X_wnn.umap")
            if f"obsm/{key}" in handle
        ]
    for key in source_keys:
        centroids = embedding_centroids(args.source, key)
        comparisons[f"source::{key}"] = {
            f"target_panel_{panel + 1}": compare(centroids, target)
            for panel, target in enumerate(targets)
        }

    for label, path in (
        ("our_method_saved", args.integrated),
        ("scgpt_zero_shot_proxy", args.scgpt),
        ("seurat_derived_spca_proxy", args.seurat_proxy),
    ):
        if path is not None:
            with h5py.File(path, "r") as handle:
                if "obsm/X_umap" not in handle:
                    raise KeyError(f"{path} does not contain obsm['X_umap']")
            centroids = embedding_centroids(path, "X_umap")
            comparisons[f"{label}::X_umap"] = {
                f"target_panel_{panel + 1}": compare(centroids, target)
                for panel, target in enumerate(targets)
            }

    if args.harmony is not None:
        for key in ("X_harmony", "X_umap"):
            with h5py.File(args.harmony, "r") as handle:
                present = f"obsm/{key}" in handle
            if present:
                centroids = embedding_centroids(args.harmony, key)
                comparisons[f"harmony_reproduction::{key}"] = {
                    f"target_panel_{panel + 1}": compare(centroids, target)
                    for panel, target in enumerate(targets)
                }

    comparisons["target_panel_3::target_panel_4"] = compare(targets[2], targets[3])
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
