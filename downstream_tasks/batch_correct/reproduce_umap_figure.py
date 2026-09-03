#!/usr/bin/env python3
"""Reproduce the two-row batch-correction UMAP figure.

The repository can use the coordinates produced by our method for the first
panel in ``PBMC_integrated_result.h5ad``. Additional panels can be supplied
as H5AD files (or N x 2 NumPy arrays) for scGPT, Seurat and Harmony.  Saved
coordinates are used verbatim by default; this script never recomputes
neighbors or UMAP.  An optional target-image orientation applies only a rigid
rotation/reflection, which preserves every within-panel pairwise distance.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402


HERE = Path(__file__).resolve().parent
DEFAULT_RESULT = HERE / "PBMC_integrated_result.h5ad"

DONOR_ORDER = ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8")
DONOR_COLORS = {
    "P1": "#4172A7",
    "P2": "#CE7759",
    "P3": "#826BA4",
    "P4": "#897672",
    "P5": "#52535A",
    "P6": "#94C3E1",
    "P7": "#DAAD75",
    "P8": "#C5C5C5",
}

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
CELL_COLORS = {
    "B naive": "#DDCFB7",
    "CD4 Naive": "#3475AF",
    "CD4 TCM": "#283869",
    "CD8 Naive": "#D7B5AA",
    "CD8 TEM": "#F59E6A",
    "CD14 Mono": "#919296",
    "CD16 Mono": "#71AFCF",
    "NK": "#6559A7",
}
CELL_DISPLAY = {
    "B naive": "B naive",
    "CD4 Naive": r"CD4$^{+}$ Naive",
    "CD4 TCM": r"CD4$^{+}$ T$_{CM}$",
    "CD8 Naive": r"CD8$^{+}$ Naive",
    "CD8 TEM": r"CD8$^{+}$ T$_{EM}$",
    "CD14 Mono": r"CD14$^{+}$ Mono",
    "CD16 Mono": r"CD16$^{+}$ Mono",
    "NK": "NK",
}


@dataclass
class Panel:
    label: str
    coordinates: np.ndarray
    cell_index: np.ndarray | None


def _decode(values: np.ndarray) -> np.ndarray:
    return np.asarray(
        [value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in values],
        dtype=object,
    )


def _read_obs_column(handle: h5py.File, column: str) -> np.ndarray:
    node = handle[f"obs/{column}"]
    if isinstance(node, h5py.Group) and {"categories", "codes"} <= set(node.keys()):
        categories = _decode(node["categories"][()])
        codes = node["codes"][()]
        if np.any(codes < 0):
            raise ValueError(f"obs[{column!r}] contains missing values")
        return categories[codes]
    return _decode(node[()])


def _read_index(handle: h5py.File) -> np.ndarray:
    index_name = handle["obs"].attrs.get("_index", "_index")
    if isinstance(index_name, bytes):
        index_name = index_name.decode("utf-8")
    return _decode(handle[f"obs/{index_name}"][()])


def _load_panel(label: str, path: Path, key: str) -> Panel:
    suffix = path.suffix.lower()
    if suffix == ".h5ad":
        with h5py.File(path, "r") as handle:
            dataset = f"obsm/{key}"
            if dataset not in handle:
                available = ", ".join(handle["obsm"].keys())
                raise KeyError(f"{path}: missing {dataset}; available obsm keys: {available}")
            coordinates = np.asarray(handle[dataset][()])
            cell_index = _read_index(handle)
    elif suffix == ".npy":
        coordinates = np.asarray(np.load(path))
        cell_index = None
    else:
        raise ValueError(f"Unsupported panel file {path}; use .h5ad or .npy")

    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError(f"{path}: expected N x 2 coordinates, got {coordinates.shape}")
    if cell_index is not None and len(cell_index) != coordinates.shape[0]:
        raise ValueError(
            f"{path}: {len(cell_index)} cell identifiers but {coordinates.shape[0]} rows"
        )
    if not np.isfinite(coordinates).all():
        raise ValueError(f"{path}: coordinates contain NaN or infinity")
    return Panel(label, coordinates.astype(np.float64, copy=False), cell_index)


def _parse_panel_spec(spec: str) -> tuple[str, Path, str]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError("panel must be LABEL=FILE[::OBSM_KEY]")
    label, source = spec.split("=", 1)
    if "::" in source:
        filename, key = source.rsplit("::", 1)
    else:
        filename, key = source, "X_umap"
    if not label.strip() or not filename.strip() or not key.strip():
        raise argparse.ArgumentTypeError("panel must be LABEL=FILE[::OBSM_KEY]")
    return label.strip(), Path(filename).expanduser().resolve(), key.strip()


def _align_panel(panel: Panel, reference_index: np.ndarray) -> Panel:
    if panel.coordinates.shape[0] != len(reference_index):
        raise ValueError(
            f"{panel.label}: {panel.coordinates.shape[0]} cells; expected {len(reference_index)}"
        )
    if panel.cell_index is None or np.array_equal(panel.cell_index, reference_index):
        return panel
    if len(np.unique(panel.cell_index)) != len(panel.cell_index):
        raise ValueError(f"{panel.label}: duplicate cell identifiers prevent alignment")
    lookup = {name: position for position, name in enumerate(panel.cell_index)}
    try:
        order = np.fromiter((lookup[name] for name in reference_index), dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"{panel.label}: reference cell {exc.args[0]!r} is absent") from exc
    return Panel(panel.label, panel.coordinates[order], reference_index)


def _orient_panels_to_target_image(
    panels: Sequence[Panel], cell_types: np.ndarray, image_path: Path
) -> list[Panel]:
    """Match arbitrary UMAP axis orientation to the four target raster panels."""
    if len(panels) != 4:
        raise ValueError("--orient-to-image requires exactly four panels")
    from PIL import Image

    from analyze_target_panel_geometry import DEFAULT_BOUNDS, extract_centroids

    image = np.asarray(Image.open(image_path).convert("RGB"))
    if image.shape[0] < 360 or image.shape[1] < 805:
        raise ValueError(
            f"Orientation reference must cover at least 805 x 360 pixels, got "
            f"{image.shape[1]} x {image.shape[0]}"
        )

    oriented: list[Panel] = []
    for column, (panel, bounds) in enumerate(zip(panels, DEFAULT_BOUNDS, strict=True)):
        target_centroids, _ = extract_centroids(
            image,
            *bounds,
            180,
            360,
            darkness_threshold=10.0,
            error_threshold=8.0,
        )
        source_centroids = np.asarray(
            [panel.coordinates[cell_types == label].mean(axis=0) for label in CELL_ORDER]
        )
        source_centered = source_centroids - source_centroids.mean(axis=0)
        target_centered = target_centroids - target_centroids.mean(axis=0)
        source_centered /= np.linalg.norm(source_centered)
        target_centered /= np.linalg.norm(target_centered)
        left, _, right_t = np.linalg.svd(source_centered.T @ target_centered)
        transform = left @ right_t
        coordinates = (panel.coordinates - source_centroids.mean(axis=0)) @ transform
        determinant = np.linalg.det(transform)
        print(
            f"Oriented panel {column + 1} ({panel.label}) to target raster; "
            f"det={determinant:+.1f} (pairwise distances preserved up to plotting scale)."
        )
        oriented.append(Panel(panel.label, coordinates, panel.cell_index))
    return oriented


def _legend_handles(order: Sequence[str], colors: dict[str, str]) -> list[Line2D]:
    return [
        Line2D(
            [0],
            [0],
            linestyle="none",
            marker="o",
            markersize=5.2,
            markerfacecolor=colors[name],
            markeredgecolor="none",
        )
        for name in order
    ]


def _scatter(
    ax: plt.Axes,
    coordinates: np.ndarray,
    labels: np.ndarray,
    order: Sequence[str],
    colors: dict[str, str],
    point_size: float,
    alpha: float,
    seed: int,
) -> None:
    unknown = sorted(set(labels) - set(order))
    if unknown:
        raise ValueError(f"Unexpected labels: {unknown}")
    rng = np.random.default_rng(seed)
    draw_order = rng.permutation(len(coordinates))
    point_colors = np.asarray([colors[name] for name in labels], dtype=object)
    ax.scatter(
        coordinates[draw_order, 0],
        coordinates[draw_order, 1],
        c=point_colors[draw_order],
        s=point_size,
        alpha=alpha,
        linewidths=0,
        edgecolors="none",
        rasterized=True,
    )
    ax.margins(0.03)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_axis_off()


def render(
    panels: Sequence[Panel],
    donors: np.ndarray,
    cell_types: np.ndarray,
    output: Path,
    dpi: int,
    point_size: float,
    alpha: float,
    show_titles: bool,
    top_row_label: str | None,
    bottom_row_label: str | None,
    methods_as_rows: bool,
    avg_bio: Sequence[float] | None,
) -> tuple[Path, Path]:
    if methods_as_rows:
        return _render_methods_as_rows(
            panels,
            donors,
            cell_types,
            output,
            dpi,
            point_size,
            alpha,
            avg_bio,
        )

    panel_count = len(panels)
    figure_width = 2.08 * panel_count + 1.38
    fig, axes = plt.subplots(2, panel_count, figsize=(figure_width, 3.72), squeeze=False)

    for column, panel in enumerate(panels):
        _scatter(
            axes[0, column], panel.coordinates, donors, DONOR_ORDER, DONOR_COLORS,
            point_size, alpha, seed=column,
        )
        _scatter(
            axes[1, column], panel.coordinates, cell_types, CELL_ORDER, CELL_COLORS,
            point_size, alpha, seed=100 + column,
        )
        if show_titles:
            axes[0, column].set_title(panel.label, fontsize=9, pad=2)

    legend_axis_top = axes[0, -1]
    legend_axis_bottom = axes[1, -1]
    legend_axis_top.legend(
        _legend_handles(DONOR_ORDER, DONOR_COLORS),
        DONOR_ORDER,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        borderaxespad=0,
        handlelength=0.6,
        handletextpad=0.35,
        labelspacing=0.25,
        fontsize=7.4,
    )
    legend_axis_bottom.legend(
        _legend_handles(CELL_ORDER, CELL_COLORS),
        [CELL_DISPLAY[name] for name in CELL_ORDER],
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        borderaxespad=0,
        handlelength=0.6,
        handletextpad=0.35,
        labelspacing=0.22,
        fontsize=7.2,
    )

    has_row_labels = bool(top_row_label or bottom_row_label)
    left = 0.043 if has_row_labels else 0.008
    if top_row_label:
        fig.text(
            0.014,
            0.735,
            top_row_label,
            rotation=90,
            ha="center",
            va="center",
            fontsize=8.5,
        )
    if bottom_row_label:
        fig.text(
            0.014,
            0.255,
            bottom_row_label,
            rotation=90,
            ha="center",
            va="center",
            fontsize=8.5,
        )

    right = 1.0 - 1.28 / figure_width
    fig.subplots_adjust(left=left, right=right, bottom=0.015, top=0.975, wspace=0.04, hspace=0.04)

    output.parent.mkdir(parents=True, exist_ok=True)
    pdf_output = output.with_suffix(".pdf")
    fig.savefig(output, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(pdf_output, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return output, pdf_output


def _render_methods_as_rows(
    panels: Sequence[Panel],
    donors: np.ndarray,
    cell_types: np.ndarray,
    output: Path,
    dpi: int,
    point_size: float,
    alpha: float,
    avg_bio: Sequence[float] | None,
) -> tuple[Path, Path]:
    """Render one method per row and donor/cell-type results as two columns."""
    panel_count = len(panels)
    if panel_count == 0:
        raise ValueError("At least one panel is required")
    if avg_bio is not None and len(avg_bio) != panel_count:
        raise ValueError("AvgBIO values must match the number of rendered panels")
    if avg_bio is not None and panel_count != 1:
        raise ValueError(
            "Per-method AvgBIO legend titles require one selected panel; "
            "render panels separately and stack the resulting subfigures."
        )

    figure_width = 8.2
    figure_height = 2.10 * panel_count + 0.45
    fig, axes = plt.subplots(
        panel_count,
        2,
        figsize=(figure_width, figure_height),
        squeeze=False,
    )

    for row, panel in enumerate(panels):
        _scatter(
            axes[row, 0],
            panel.coordinates,
            donors,
            DONOR_ORDER,
            DONOR_COLORS,
            point_size,
            alpha,
            seed=row,
        )
        _scatter(
            axes[row, 1],
            panel.coordinates,
            cell_types,
            CELL_ORDER,
            CELL_COLORS,
            point_size,
            alpha,
            seed=100 + row,
        )

    axes[0, 0].set_title("Colored by batch (donor)", fontsize=12, pad=8)
    axes[0, 1].set_title("Colored by reference cell type", fontsize=12, pad=8)

    # The central gap belongs to the experimental-results legend; the right
    # margin belongs to the ground-truth legend.  Each legend is shared by all
    # four method rows so the data panels remain uncluttered.
    fig.legend(
        _legend_handles(DONOR_ORDER, DONOR_COLORS),
        DONOR_ORDER,
        loc="center left",
        bbox_to_anchor=(0.478, 0.50),
        frameon=False,
        borderaxespad=0,
        handlelength=0.6,
        handletextpad=0.35,
        labelspacing=0.25,
        fontsize=8.0,
    )
    cell_type_legend = fig.legend(
        _legend_handles(CELL_ORDER, CELL_COLORS),
        [CELL_DISPLAY[name] for name in CELL_ORDER],
        loc="center left",
        bbox_to_anchor=(0.855, 0.50),
        title=f"AvgBIO = {avg_bio[0]:.3f}" if avg_bio is not None else None,
        title_fontsize=8.2,
        frameon=False,
        borderaxespad=0,
        handlelength=0.6,
        handletextpad=0.35,
        labelspacing=0.22,
        fontsize=7.8,
        alignment="left",
    )
    if avg_bio is not None:
        cell_type_legend.get_title().set_fontweight("bold")

    fig.subplots_adjust(
        left=0.135,
        right=0.835,
        bottom=0.018,
        top=0.965,
        wspace=0.52,
        hspace=0.07,
    )
    # Place method names horizontally in the left margin, centered on their
    # corresponding rows.
    for row, panel in enumerate(panels):
        position = axes[row, 0].get_position()
        fig.text(
            0.012,
            position.y0 + position.height / 2,
            panel.label,
            ha="left",
            va="center",
            fontsize=10.5,
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    pdf_output = output.with_suffix(".pdf")
    fig.savefig(output, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(pdf_output, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return output, pdf_output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render donor/cell-type UMAP rows from saved batch-correction coordinates."
    )
    parser.add_argument(
        "--panel",
        action="append",
        default=[],
        metavar="LABEL=FILE[::OBSM_KEY]",
        help="Add a panel in display order. Repeat for Our method, scGPT, Seurat and Harmony.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE / "batch_correct_umap_reproduced.png",
        help="PNG output path; a PDF with the same stem is also written.",
    )
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--point-size", type=float, default=0.48)
    parser.add_argument("--alpha", type=float, default=0.58)
    parser.add_argument("--titles", action="store_true", help="Show model names above the top row.")
    parser.add_argument("--top-row-label", help="Optional label printed to the left of the top row.")
    parser.add_argument("--bottom-row-label", help="Optional label printed to the left of the bottom row.")
    parser.add_argument(
        "--methods-as-rows",
        action="store_true",
        help=(
            "Render one method per row, colored by donor on the left and by "
            "reference cell type on the right."
        ),
    )
    parser.add_argument(
        "--avg-bio",
        help=(
            "Comma-separated AvgBIO values, one per selected panel. In the "
            "one-method layout the value is printed above the cell-type legend."
        ),
    )
    parser.add_argument(
        "--select-panels",
        help=(
            "Optional comma-separated, one-based panel indices to render after "
            "alignment/orientation, for example 2,3,4."
        ),
    )
    parser.add_argument(
        "--row-prefixes",
        help=(
            "Optional comma-separated prefixes for the selected method labels, "
            "for example '(c),(d),(e)'."
        ),
    )
    parser.add_argument(
        "--orient-to-image",
        type=Path,
        help=(
            "Cosmetically rotate/reflect four UMAPs to the corresponding panels "
            "of the supplied 906x377 raster. Pairwise distances are unchanged."
        ),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    specs = args.panel or [f"Our method (fine-tuned)={DEFAULT_RESULT}::X_umap"]
    parsed = [_parse_panel_spec(spec) for spec in specs]
    panels = [_load_panel(label, path, key) for label, path, key in parsed]

    reference_path = parsed[0][1]
    if reference_path.suffix.lower() != ".h5ad":
        raise ValueError("The first panel must be an H5AD file containing obs annotations")
    with h5py.File(reference_path, "r") as handle:
        reference_index = _read_index(handle)
        donors = _read_obs_column(handle, "donor")
        cell_types = _read_obs_column(handle, "celltype.l2")
    if len(np.unique(reference_index)) != len(reference_index):
        raise ValueError("The reference panel contains duplicate cell identifiers")

    panels = [_align_panel(panel, reference_index) for panel in panels]
    if args.orient_to_image is not None:
        panels = _orient_panels_to_target_image(
            panels, cell_types, args.orient_to_image.expanduser().resolve()
        )

    if args.select_panels:
        requested = [value.strip() for value in args.select_panels.split(",")]
        try:
            indices = [int(value) - 1 for value in requested]
        except ValueError as exc:
            raise ValueError("--select-panels must contain comma-separated integers") from exc
        if not indices or any(index < 0 or index >= len(panels) for index in indices):
            raise ValueError(
                f"--select-panels indices must be between 1 and {len(panels)}"
            )
        if len(set(indices)) != len(indices):
            raise ValueError("--select-panels must not contain duplicate indices")
        panels = [panels[index] for index in indices]

    if args.row_prefixes:
        prefixes = [value.strip() for value in args.row_prefixes.split(",")]
        if len(prefixes) != len(panels):
            raise ValueError(
                f"--row-prefixes supplied {len(prefixes)} value(s) for "
                f"{len(panels)} selected panel(s)"
            )
        panels = [
            Panel(f"{prefix} {panel.label}".strip(), panel.coordinates, panel.cell_index)
            for prefix, panel in zip(prefixes, panels, strict=True)
        ]

    avg_bio = None
    if args.avg_bio:
        try:
            avg_bio = [float(value.strip()) for value in args.avg_bio.split(",")]
        except ValueError as exc:
            raise ValueError("--avg-bio must contain comma-separated numbers") from exc
        if len(avg_bio) != len(panels):
            raise ValueError(
                f"--avg-bio supplied {len(avg_bio)} value(s) for "
                f"{len(panels)} selected panel(s)"
            )

    outputs = render(
        panels,
        donors,
        cell_types,
        args.output.resolve(),
        args.dpi,
        args.point_size,
        args.alpha,
        args.titles,
        args.top_row_label,
        args.bottom_row_label,
        args.methods_as_rows,
        avg_bio,
    )
    print(f"Rendered {len(reference_index):,} cells in {len(panels)} panel(s).")
    for path in outputs:
        print(path)
    if not args.panel:
        print(
            "Note: no comparison panels were supplied. "
            "The old four-panel figure also needs scGPT, Seurat and Harmony coordinates."
        )


if __name__ == "__main__":
    main()
