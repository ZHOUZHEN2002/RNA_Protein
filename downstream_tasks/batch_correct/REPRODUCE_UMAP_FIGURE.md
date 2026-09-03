# Batch-correction UMAP reproduction

The declared order of the four panels in the supplied older figure is:

1. Our method (fine-tuned)
2. scGPT
3. Seurat
4. Harmony

The upper row is coloured by donor (`P1`-`P8`), and the lower row shows the
same coordinates coloured by `celltype.l2`. The final Nature Communications
article replaced this older UMAP comparison with PCA projections during
revision.

## Reproduction status

Only the first column can be reproduced exactly from a historical saved
coordinate. The other outputs below are independently reproducible local
reconstructions or proxies, not the unpublished cell-level coordinates used
to make the raster image.

| Panel | Local file | Status |
|---|---|---|
| Our method | `PBMC_integrated_result.h5ad` | Exact saved `X_umap` |
| scGPT | `PBMC_scGPT_zero_shot_proxy_truncated256.h5ad` | Pretrained-checkpoint zero-shot proxy; not PBMC fine-tuned integration |
| Seurat | `seurat_derived_spca_umap_proxy.h5ad` | Deterministic UMAP of the saved Seurat-style SPCA; visual proxy, not donor-aware anchor integration |
| Harmony | `harmony_reproduced_documented.h5ad` | Local Harmony-on-PCA reconstruction with fixed settings and recorded provenance |

All four files use the same 12,872 unique cell identifiers in the same order.
Every plotted coordinate array is finite and has shape `12872 x 2`.

## Build each local result

Run commands from this directory with the supplied Python environment:

```bash
cd ./downstream_tasks/batch_correct
export NUMBA_CACHE_DIR=/tmp/integration-numba-cache
export MPLCONFIGDIR=/tmp/integration-matplotlib-cache
PYTHON=python
```

The result from our method is already present and its saved `obsm['X_umap']`
is used verbatim.

The scGPT proxy is generated from `../../scgpt/best_model.pt`, `args.json`, and
`vocab.json`:

```bash
$PYTHON reproduce_scgpt_embedding.py \
  --input ./pbmc_gene.h5ad \
  --model-dir ../../scgpt \
  --output PBMC_scGPT_zero_shot_proxy_truncated256.h5ad \
  --max-length 256 --batch-size 32 --threads 64 --seed 0
```

The supplied checkpoint was saved with FlashMHA keys. The script explicitly
maps all 24 `Wqkv` attention tensors to PyTorch `in_proj` tensors and aborts if
any transformer attention weight is skipped. It loads 170/172 target tensors;
the two intentionally missing tensors are the unused 177-class annotation
head. A 256-token cap is used because the faithful 1200-token CPU run was
measured at about 2.2 cells/s (about 96 minutes for this dataset), whereas the
documented proxy runs at about 24 cells/s. The script leaves resumable
`*.partial.npy` and `*.partial.json` checkpoints while running.

This is not the paper's fine-tuned scGPT integration. The local directory has
the general pretrained checkpoint, not the PBMC-specific fine-tuned scGPT
checkpoint or its historical UMAP. The reported target configuration also
requires a 15-epoch integration fine-tune (3,000 HVGs, batch size 16, initial
learning rate `1e-3` with `0.9` epoch decay, mask ratio `0.4`, and ECS
coefficient `0.6`), which is not recoverable exactly from the available files
and is impractical to rerun faithfully on this CPU-only host.

Export the available Seurat-derived source coordinate without recomputation:

```bash
$PYTHON export_seurat_derived_source_umap.py \
  --input ./pbmc_gene.h5ad \
  --output seurat_derived_source_rna_umap.h5ad
```

`pbmc_gene.h5ad` has Seurat-style reductions (`X_pca`, `X_spca`, `X_apca`,
`X_umap`, `X_aumap`, and `X_wnn.umap`) but has an empty `uns`, no integrated
assay, no anchors, and no Seurat command history. R/Seurat is not installed
on this host. Consequently, the exported RNA UMAP must not be described as
an exact donor-aware Seurat batch-correction result.

For a closer, still explicitly non-native visual proxy, recompute neighbours
and UMAP from the first 30 dimensions of the saved Seurat-style `X_spca`:

```bash
$PYTHON reproduce_seurat_spca_umap_proxy.py \
  --input ./pbmc_gene.h5ad \
  --output seurat_derived_spca_umap_proxy.h5ad \
  --n-components 30 --n-neighbors 15 --metric cosine --min-dist 0.3 --seed 0
```

This proxy is used in the best-effort four-panel figure because its coarse
cluster geometry is closer to target column 3. It still does not execute
`FindIntegrationAnchors`/`IntegrateData` and must not be labelled as an exact
Seurat batch-correction result.

Rebuild Harmony from the existing RNA PCA and donor labels:

```bash
$PYTHON reproduce_harmony_baseline.py \
  --input ./pbmc_gene.h5ad \
  --output harmony_reproduced_documented.h5ad \
  --seed 0 --n-neighbors 15 --min-dist 0.5
```

This applies `harmonypy 0.0.10` to all 50 dimensions of `X_pca` using
`obs['donor']`, followed by Scanpy neighbours and UMAP with explicit fixed
settings. The output stores the 50-dimensional result as `X_harmony` and the
plot coordinate as `X_umap`. It is a local reconstruction because the old
figure's exact PCA preprocessing, Harmony implementation/version, parameters,
and random state were not published with cell-level outputs.

## Render the two-by-four figure

```bash
$PYTHON reproduce_umap_figure.py \
  --panel 'Our method (saved)=PBMC_integrated_result.h5ad::X_umap' \
  --panel 'scGPT (zero-shot proxy)=PBMC_scGPT_zero_shot_proxy_truncated256.h5ad::X_umap' \
  --panel 'Seurat (SPCA/UMAP proxy)=seurat_derived_spca_umap_proxy.h5ad::X_umap' \
  --panel 'Harmony (local reconstruction)=harmony_reproduced_documented.h5ad::X_umap' \
  --output batch_correct_four_methods_local_reconstruction.png \
  --titles
```

The renderer also writes a PDF with the same stem. Omit `--titles` to match
the supplied crop more closely. H5AD panels are aligned and verified by cell
identifier. A raw `.npy` panel has no identifiers, so its rows are assumed to
already follow the reference order and only its shape can be checked.

Because UMAP axes have no intrinsic orientation, a screenshot-oriented copy
can be made by first placing the comparison image at
`./reference_figure.png`, then adding:

```bash
  --orient-to-image ./reference_figure.png \
  --output batch_correct_four_methods_image_oriented.png
```

This fits only a two-dimensional orthogonal transform (rotation or
reflection) from the eight cell-type centroids. It does not move clusters
relative to one another and preserves all pairwise distances. The native-axis
figure remains the preferable version for method reporting; the oriented copy
exists only to compare appearance with the supplied raster.

## Raster geometry diagnostic

The uploaded image contains no cell identifiers, so it cannot establish
cell-level equality. `analyze_target_panel_geometry.py` instead compares the
eight lower-row cell-type centroids after an orthogonal Procrustes fit:

```bash
$PYTHON analyze_target_panel_geometry.py \
  --image ./reference_figure.png \
  --source ./pbmc_gene.h5ad \
  --integrated PBMC_integrated_result.h5ad \
  --scgpt PBMC_scGPT_zero_shot_proxy_truncated256.h5ad \
  --seurat-proxy seurat_derived_spca_umap_proxy.h5ad \
  --harmony harmony_reproduced_documented.h5ad \
  --output-json target_panel_geometry_match.json
```

At the coarse eight-centroid level, the saved coordinate from our method matches
target column 1 at `0.9675` coordinate / `0.8817` pairwise-distance
correlation; the scGPT proxy matches column 2 at `0.9078` / `0.7775`; and the
local Harmony UMAP matches column 4 at `0.8177` / `0.6497`. The available
Seurat-derived SPCA/UMAP proxy matches column 3 at `0.8015` / `0.5913`, while
the verbatim source RNA coordinate reaches only `0.5322` / `0.3925`. Both
remain proxies rather than a native Seurat reconstruction. Target columns 3 and 4
are themselves nearly identical up to an approximately 177-degree rotation
(`0.9782` coordinate and `0.9253` distance correlation), which means geometry
alone cannot identify their methods. The full diagnostic and its limitations
are recorded in `SEURAT_SOURCE_AND_GEOMETRY_NOTES.md` and
`target_panel_geometry_match.json`.

Sources used to identify the historical context: the associated bioRxiv preprint
`10.1101/2025.07.07.663366`, final Nature Communications article
`10.1038/s41467-026-72882-y`, and its peer-review history.
