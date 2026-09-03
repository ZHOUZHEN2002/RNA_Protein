# scGPT panel reproduction status

## Outcome

The workspace now contains a complete, cell-aligned scGPT **zero-shot proxy**
for all 12,872 PBMC cells:

- coordinates and 512-dimensional embedding:
  `PBMC_scGPT_zero_shot_proxy_truncated256.h5ad`
- two-row donor/cell-type preview:
  `batch_correct_scgpt_zero_shot_proxy_umap.png` and `.pdf`
- reproducible and resumable generator:
  `reproduce_scgpt_embedding.py`

This output is deliberately labelled
`zero-shot proxy, truncated 256 (not PBMC fine-tuned batch integration)` in
both its filename and `adata.uns["scgpt_reproduction"]["mode"]`.  It must not
be reported as the exact fine-tuned scGPT baseline from the paper.

## What is and is not available locally

Available:

- raw-count PBMC matrix: `./pbmc_gene.h5ad`
  (`12,872 x 20,729`), with `donor` (`P1`-`P8`) and `celltype.l2` (8 classes);
- generic pretrained scGPT bundle:
  `./scgpt/{best_model.pt,args.json,vocab.json}`;
- installed `scgpt==0.2.1` model implementation.

Not available:

- a PBMC-specific, fine-tuned scGPT integration checkpoint;
- the cell-level coordinates used for the original scGPT panel;
- a saved scGPT integration training run or its optimizer state.

The local `best_model.pt` is a generic continuous-pretraining checkpoint.  It
has no learned PBMC batch encoder, DSBN, or DAB parameters.  The local
`1_pretrain_model.pt` ... `100_pretrain_model.pt` files and
`fintune_model/rna_embeddings.pickle` belong to our method, not to the standalone
scGPT comparison.

## Weight-loading audit

The supplied checkpoint was saved with flash-attention parameter names such as
`transformer_encoder.layers.*.self_attn.Wqkv.*`, while this machine has no
flash-attention and PyTorch expects `in_proj_weight` / `in_proj_bias`.

`reproduce_scgpt_embedding.py` explicitly maps `Wqkv -> in_proj` and aborts if
an attention weight is silently skipped.  The verified load report is:

| item | count/details |
|---|---:|
| checkpoint tensors | 173 |
| target model tensors | 172 |
| loaded tensors | 170 |
| loaded attention tensors | 24/24 (weight + bias for 12 layers) |
| intentionally missing target tensors | 2 classification-head tensors |
| source-only tensors | the two incompatible 177-class head tensors and `flag_encoder.weight` |

The skipped 177-class annotation head and generative flag encoder are not used
to produce the final-layer `<cls>` cell embedding.

The script directly imports scGPT's pure-PyTorch model source.  This is needed
because the current Python environment contains `torch==2.9.1` together
with `torchtext==0.16.2`; importing torchtext fails with an undefined-symbol
ABI error.  The repository requirements originally specified `torch==2.1.2`,
which is compatible with torchtext 0.16.2.

## Final output validation

The final H5AD was read back independently and checked:

| check | result |
|---|---|
| shape | `12,872 x 512` |
| cell IDs | exactly equal, in the same order, to `pbmc_gene.h5ad` |
| donor counts | P1 1394, P2 1421, P3 1180, P4 1295, P5 1728, P6 1696, P7 1994, P8 2164 |
| `X_scGPT` | shape `(12872, 512)`, all finite |
| normalized embedding norms | min 0.99999976, max 1.0000002 |
| unique embedding rows | 12,872/12,872 |
| `X_umap` | shape `(12872, 2)`, all finite |
| UMAP coordinate range | x `[-3.895518, 15.592703]`, y `[-5.879157, 12.676865]` |
| matched genes | 16,545/20,729 |
| mode metadata | `zero-shot proxy, truncated 256 (not PBMC fine-tuned batch integration)` |

Checksums:

```text
scGPT source checkpoint:
ad0252a1971e0cd619b7116dbab3177432236c4537225d54280a2aa7e5fe402a

PBMC_scGPT_zero_shot_proxy_truncated256.h5ad:
c652d64f0bf53f1787b2cd238b1bab383728c68ffd5cf76ec292d578d7d47767
```

## Timing and the choice of 256 tokens

There is no visible CUDA device on this machine.  Real PBMC smoke tests using
the fully loaded 12-layer model gave:

| max tokens | test | throughput | projected full transformer time |
|---:|---|---:|---:|
| 1200 | 64 cells, batch 64, 128 threads | 2.233 cells/s | about 96 min |
| 512 | 256 cells, batch 32, 64 threads | 7.677 cells/s | about 28 min, before I/O and UMAP |
| 256 | 128-cell smoke test | 22.25 cells/s | about 9.6 min |
| 256 | actual full run | 24.50 cells/s | 525.38 s transformer; 9 min 43 s end-to-end |

The 256/512 embeddings had mean cosine similarity `0.9731` across 128 matched
cells (median `0.9749`; range `0.9078`-`0.9919`).  The first four 512/1200
comparisons averaged `0.9824`.  Thus the 512-token run was not started: it was
projected to exceed 30 minutes end-to-end and did not show a material enough
change to justify replacing the explicitly labelled lightweight proxy.

## Reproduction commands

Run the following commands from the repository root. Each block changes into
the batch-correction tutorial directory before launching the script.

Smoke test at the model's ordinary zero-shot length:

```bash
cd ./downstream_tasks/batch_correct
env NUMBA_CACHE_DIR=/tmp/integration-numba-cache \
    MPLCONFIGDIR=/tmp/integration-matplotlib-cache \
    python \
    reproduce_scgpt_embedding.py \
    --limit 16 --max-length 1200 --batch-size 16 --threads 64 --no-umap \
    --output /tmp/PBMC_scGPT_smoke16.h5ad
```

Rebuild the full proxy:

```bash
cd ./downstream_tasks/batch_correct
env NUMBA_CACHE_DIR=/tmp/integration-numba-cache \
    MPLCONFIGDIR=/tmp/integration-matplotlib-cache \
    python \
    reproduce_scgpt_embedding.py \
    --max-length 256 --batch-size 32 --threads 64 --checkpoint-every 256 \
    --umap-min-dist 0.3 \
    --output ./PBMC_scGPT_zero_shot_proxy_truncated256.h5ad
```

If interrupted, repeat that command with `--resume`.  Progress and the
memory-mapped embedding live beside the output as `.partial.json` and
`.partial.npy`.

Use it as a panel in the two-row renderer:

```bash
cd ./downstream_tasks/batch_correct
python reproduce_umap_figure.py \
  --panel 'scGPT zero-shot proxy (truncated 256)=PBMC_scGPT_zero_shot_proxy_truncated256.h5ad::X_umap' \
  --output batch_correct_scgpt_zero_shot_proxy_umap.png --titles
```

## Requirements for an exact fine-tuned scGPT attempt

The target experiment described for this comparison is a 15-epoch fine-tune
with 3,000 HVGs, batch size 16, learning rate `1e-3` decayed by `0.9` each
epoch, mask ratio `0.4`, and ECS beta `0.6`.  It must train with donor batch
labels and export the normalized final-layer `<cls>` embedding before UMAP.

That experiment is not practical on the current CPU-only runtime: it uses a
3,001-token sequence, forward and backward passes for all cells, and 15
epochs.  Based on the measured 1,200-token forward throughput and quadratic
attention cost, it is a many-day-to-weeks CPU job.  A compatible CUDA
environment and the exact training script/config are needed for a defensible
fine-tuned reproduction.  Until then, the generated output should only be used
as a visually checkable scGPT zero-shot proxy.
