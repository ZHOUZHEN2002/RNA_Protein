# Seurat-derived source coordinate and target-panel geometry

## What can be established from `pbmc_gene.h5ad`

The source object has Seurat-style observation fields and the reductions
`X_pca`, `X_spca`, `X_apca`, `X_umap`, `X_aumap`, and `X_wnn.umap`.  However,
its `uns` is empty and it has no integrated assay, anchor set, neighbour graph,
or Seurat command history.  Consequently, `X_umap` can be described as a
**Seurat-derived source RNA UMAP**, but not as a verified donor-aware Seurat
anchor-integration/batch-correction result.

`seurat_derived_source_rna_umap.h5ad` is a lightweight export containing all
12,872 observations and a bit-for-bit copy of source `obsm['X_umap']`.  Its
`uns['coordinate_provenance']` records this limitation.  Rebuild it with:

```bash
python \
  export_seurat_derived_source_umap.py \
  --input ./pbmc_gene.h5ad \
  --output seurat_derived_source_rna_umap.h5ad
```

## Raster-geometry comparison

`analyze_target_panel_geometry.py` assigns lower-row raster pixels to the
eight known cell-type palette rays, computes darkness-weighted centroids, and
uses centred/unit-norm orthogonal Procrustes fits.  The following numbers use
the uploaded 906 x 377 image, lower row `y=[180,360)`, and horizontal panel
bounds `[0,190)`, `[190,410)`, `[410,610)`, and `[610,805)`.

| Comparison | Coordinate r | Pairwise-distance r | Reflection | Angle* |
|---|---:|---:|:---:|---:|
| source RNA `X_umap` -> target column 2 | 0.5167 | 0.3070 | no | +3.0 deg |
| source RNA `X_umap` -> target column 3 | 0.5322 | 0.3925 | yes | +49.4 deg |
| source RNA `X_umap` -> target column 4 | 0.5708 | 0.5271 | yes | -133.3 deg |
| saved UMAP from our method -> target column 1 | 0.9675 | 0.8817 | no | -2.0 deg |
| scGPT zero-shot proxy -> target column 2 | 0.9078 | 0.7775 | yes | +179.6 deg |
| Seurat-derived SPCA/UMAP proxy -> target column 3 | 0.8015 | 0.5913 | yes | -147.5 deg |
| reproduced Harmony UMAP -> target column 3 | 0.7969 | 0.6171 | yes | -150.7 deg |
| reproduced Harmony UMAP -> target column 4 | 0.8177 | 0.6497 | yes | +31.6 deg |
| target column 3 -> target column 4 | 0.9782 | 0.9253 | no | -177.2 deg |

\* The angle is `atan2(R[0,1], R[0,0])` for the reported row-vector
Procrustes matrix.  When reflection is `yes`, it is a reflection parameter,
not a standalone physical rotation angle.

The source RNA UMAP is only weakly closer to target column 4 than column 3 and
does not match either closely.  The reproduced Harmony UMAP is substantially
closer to column 4 than the source coordinate (coordinate r +0.2468;
pairwise-distance r +0.1226), but this still does not prove the historical
pipeline or random seed.  Columns 3 and 4 themselves are nearly the same
eight-cluster geometry after an approximately 177-degree rotation, so their
method identities cannot be inferred reliably from geometry alone.  If the
declared order is Our method, scGPT, Seurat, Harmony, then column 3 should be
labelled Seurat because of that declared order—not because the local source
coordinate reproduces it.

The source RNA UMAP also does not resemble column 2 more strongly.  `X_spca`
has a higher coarse match to column 2 (coordinate r 0.8807, distance r 0.6994),
but it is a source principal-component representation and is not evidence that
the target column is a saved scGPT output.

To reproduce the complete diagnostic JSON, place the comparison image at
`./reference_figure.png`, then run:

```bash
python \
  analyze_target_panel_geometry.py \
  --image ./reference_figure.png \
  --source ./pbmc_gene.h5ad \
  --integrated PBMC_integrated_result.h5ad \
  --scgpt PBMC_scGPT_zero_shot_proxy_truncated256.h5ad \
  --seurat-proxy seurat_derived_spca_umap_proxy.h5ad \
  --harmony harmony_reproduced_documented.h5ad \
  --output-json target_panel_geometry_match.json
```

This is an eight-centroid raster diagnostic, not a cell-level comparison:
the PNG does not retain cell identifiers.
