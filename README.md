# RNA–Protein Multimodal Foundation Model

This repository contains the source code and tutorials for a multimodal
foundation model trained on jointly measured single-cell RNA and cell-surface
protein profiles. The model combines transcriptomic representations, protein
representations, and cross-modal objectives for downstream tasks including
protein prediction, cell-type annotation, multi-omics integration, batch
correction, and cell–cell communication analysis.

Large datasets, trained checkpoints, and generated analysis artifacts are kept
outside Git so that the repository remains lightweight and reproducible.

## Repository layout

- `rna_protein/`: core model and training utilities.
- `pretrain/`: distributed pre-training code.
- `preprocess/`: human and mouse preprocessing scripts.
- `downstream_tasks/`: task-specific fine-tuning code and clean notebooks.
- `subcellular_location.py`: optional subcellular-location parsing, alignment,
  embedding fusion, and checkpoint-sidecar utilities.
- `metadata/`: annotation-format examples (not a complete training dataset).
- `token_dict/`: gene/protein vocabularies and alignment dictionaries.
- `prior_knowledge/`: preprocessing code for gene prior knowledge.
- `scgpt/`: configuration and vocabulary used to initialize the RNA encoder.

## Environment

The reference environment uses Python 3.9, PyTorch 2.1.2, and CUDA 12.8.
Other compatible versions may also work.

```bash
conda create -n rna_protein python=3.9.1 -y
conda activate rna_protein
pip install -r requirements.txt
```

FlashAttention-2 is optional but recommended for accelerated training. Follow
the installation guidance in the
[official FlashAttention repository](https://github.com/Dao-AILab/flash-attention).

## Data

All datasets used for pre-training can be explored and downloaded from the
[scT&P-4M data portal](https://sctp4m.aigenomicsyulab.com).

The downstream tutorials use the following public datasets:

- [Seurat v4 PBMC CITE-seq, GEO GSE164378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164378)
- [Sanger COVID-19 PBMC data](https://covid19.cog.sanger.ac.uk/submissions/release2/vento_pbmc_processed.h5ad)
- [10x Genomics 5k PBMC CITE-seq](https://cf.10xgenomics.com/samples/cell-exp/3.0.2/5k_pbmc_protein_v3/5k_pbmc_protein_v3_filtered_feature_bc_matrix.h5)
- [scvi-tools PBMC dataset](https://docs.scvi-tools.org/en/stable/api/reference/scvi.data.pbmc_dataset.html)

Prepared tutorial files and task outputs are available separately:

- [Protein prediction files](https://drive.google.com/drive/folders/1vT4mYzU5IPYFrD_rWtksK2DVdn9nsnQH?usp=drive_link)
- [Cell-type annotation files](https://drive.google.com/drive/folders/1Gn7S4ERAJybhn28XMIDRhAtsRVo8cG65?usp=drive_link)
- [Multi-omics integration files](https://drive.google.com/drive/folders/1EUjRZqNOFYNwBpGZoAGeyccqk3couReK?usp=drive_link)
- [Batch-correction files](https://drive.google.com/drive/folders/1D05clgX57ISVdUozEz-HiQu5t5kEuNpW?usp=drive_link)
- [Cell–cell communication files](https://drive.google.com/drive/folders/1wV8zkBePlZiPpAlAx_xssUkmWYpCzhuT?usp=drive_link)

## Pre-trained models

| Model | Description | Download |
|---|---|---|
| Base model | Pre-trained on the complete human and mouse collection | [Google Drive](https://drive.google.com/drive/folders/1NE_MJQw6BliExH0l5OcpoJWe3MSJSgin?usp=drive_link) |
| PBMC model | Pre-trained specifically on PBMC data | [Google Drive](https://drive.google.com/drive/folders/1qwQlmT2kg2-o9qwuVlNRVUzAVuwZtUXx?usp=drive_link) |

Pass the downloaded directory to the relevant script with `--load_model`.
Model directories are expected to contain the checkpoint, `args.json`, and
`vocab.json` described by the tutorial.

## Token dictionaries and prior knowledge

The `token_dict/` directory contains:

- `human_mouse_align.pickle`: human–mouse gene mapping.
- `csp_align_dict.pickle`: standardized surface-protein name mapping.
- `csp_token_dict.pickle`: vocabulary for the surface-protein token space.
- `vocab.json`: gene-symbol vocabulary derived from scGPT.

Processed prior-knowledge matrices are available separately:

- [Human gene prior knowledge](https://drive.google.com/file/d/1gnrq4UDhlBM9Hf8heo--RH7exwP7IUB0/view?usp=drive_link)
- [Mouse gene prior knowledge](https://drive.google.com/file/d/18Sm69KL_LX8fOdDrMtFZE2hkuDZDhPS-/view?usp=drive_link)

Place the downloaded matrices at
`prior_knowledge/final_human_prior_knwo.npy` and
`prior_knowledge/final_mouse_prior_knwo.npy`, respectively.

## Subcellular-location-aware embeddings

Subcellular location is an optional, static annotation for a gene or protein
feature. When annotations are enabled, the RNA gene embedding and, where a
task has an ADT branch, the protein token embedding are made
location-aware. Omitting the annotation option preserves the original model
path only when the loaded checkpoint directory has no saved location sidecar;
otherwise the matching sidecar is restored automatically.

For `feature_type=gene`, the location should describe the encoded gene
product (normally the protein), not the intracellular localization of the RNA
transcript. If transcript localization is the intended signal, curate it as a
separate annotation namespace instead of mixing the two biological concepts.

The example file at
[`metadata/subcellular_locations.example.tsv`](metadata/subcellular_locations.example.tsv)
shows the preferred long-form schema:

```text
feature_type  feature_id  subcellular_location
gene          CD74        endoplasmic reticulum
gene          CD74        plasma membrane
protein       CD74        plasma membrane
```

The file is only a format example. Replace it with a complete, curated, and
appropriately licensed annotation set before real training. In particular,
do not interpret the few example rows as comprehensive biological
annotations.

Suitable starting points for building the full table include
[UniProt subcellular-location annotations](https://www.uniprot.org/help/subcellular_location),
[Gene Ontology Cellular Component](https://geneontology.org/docs/ontology-documentation/),
and the [Human Protein Atlas subcellular resource](https://www.proteinatlas.org/humanproteome/subcellular).
Check each source's release, evidence codes, identifier mapping, and license,
then record those choices with the generated annotation file.

### Annotation formats and normalization

TSV, CSV, and JSON inputs are supported. TSV/CSV files should contain one
feature-location pair per row and use the columns `feature_type`,
`feature_id`, and `subcellular_location`. Blank lines and lines beginning
with `#` are ignored. Repeating a feature on several rows assigns multiple
locations. A semicolon or vertical bar within one location field is also
accepted, although repeated long-form rows are preferred.

Use `gene` or `protein` as `feature_type`; `all` explicitly applies a record
to both available modalities. The gene and protein namespaces are otherwise
separate, so a symbol such as `CD74` can have different annotations. JSON can
represent the same records as nested modality mappings:

```json
{
  "gene": {
    "LMNA": ["nuclear lamina"],
    "CD74": ["endoplasmic reticulum", "plasma membrane"]
  },
  "protein": {
    "CD74": ["plasma membrane"]
  }
}
```

For a file intended for both available modalities, a plain JSON mapping such
as `{"LMNA": ["nucleus"]}` is also accepted and is treated as
`feature_type=all`.

Feature identifiers must use the model's standardized identifiers: gene
tokens from the loaded RNA vocabulary and protein tokens from
`token_dict/csp_token_dict.pickle` after the repository's protein-name
alignment. Surrounding whitespace is removed. Matching tries the exact
identifier first and then an unambiguous case-insensitive match; arbitrary
symbol aliases are not inferred. Unmatched annotation features are ignored
and counted in the saved manifest. If an explicitly modality-specific section
has no matches at all, startup fails so an identifier-mapping error cannot go
unnoticed.

Location labels are case-folded, surrounding/repeated whitespace is removed,
an optional `Subcellular location:` prefix and trailing period are removed,
and duplicate labels are merged. Empty values and `-`, `NA`, `N/A`, `NaN`,
`none`, `null`, `unknown`, `not annotated`, `not available`, `not detected`,
or `unannotated` are treated as missing. This normalization does not merge
biological synonyms, so ontology terms and naming conventions should be
standardized before training. Records and labels are sorted when building the
lookup, making token alignment independent of input row order.

### Curated-input boundary

Semantically, this module accepts only annotations equivalent to the
normalized long-form table, whether serialized as TSV/CSV or supported JSON.
Upstream curation must first resolve feature IDs and aliases, species/taxon,
`NOT` qualifiers, evidence or reliability thresholds, isoform and condition
scope, and ontology terms. Do not pass UniProt CC free text, a GO GAF file, or
a raw Human Protein Atlas export directly to the training scripts. Convert and
filter those source formats into the documented `feature_type`, `feature_id`,
and `subcellular_location` schema first.

ADT/CD marker names must also be mapped explicitly to tokens in
`token_dict/csp_token_dict.pickle`. Complex names, isotype controls, and other
control features should normally remain unannotated unless a deliberate token
mapping exists. By default, a feature with more than eight normalized
locations is truncated in deterministic lexicographic order; apply any
biological priority or evidence ranking upstream before generating the input,
or use `--max-locations-per-feature 0` to disable the limit. After startup,
inspect the feature-coverage and unmatched-feature counts in
`subcellular_location_manifest.json` before relying on the annotations.

### Embedding fusion

For token (i), the model computes

```text
location(i) = mean(location_embedding[j] for each annotated location j)
embedding(i) = token_embedding(i) + scale * location(i)
```

The location embedding has the same dimension as its gene or protein token
embedding. Mean pooling lets a feature carry several locations without
increasing the embedding magnitude merely because it has more annotations.
The default maximum is eight locations per feature; use
`--max-locations-per-feature 0` to disable that limit. A feature with no
usable annotation receives an exact zero location vector, so its original
token embedding is unchanged. The special tokens `cls`, `<cls>`, `<pad>`, and
`<eoc>` are always ignored by the annotation matcher and receive no location
vector even if they occur in the input file.

Gene and protein lookups are aligned by integer token ID, not by annotation
row order. Their location embedding tables are trained independently. The
fixed scale is applied before the normal model forward pass; it does not
change token dimensions, attention masks, or output-head dimensions.

### Options

The pre-training script and all five downstream entry points accept the same
options (underscore aliases are also accepted):

| Option | Default | Meaning |
|---|---:|---|
| `--subcellular-location-file PATH` | auto/disabled | JSON/TSV/CSV file; otherwise use the checkpoint sidecar if present |
| `--location-embedding-scale FLOAT` | `1.0` | Fixed multiplier for the pooled location vector |
| `--location-init-std FLOAT` | `0.0` | Standard deviation for new location weights |
| `--max-locations-per-feature INT` | `8` | Deterministic per-feature limit; `0` means unlimited |

For example, a pre-training run can opt into a small random initialization for
the newly added location table:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
torchrun --nproc_per_node=4 --master_port=29512 pretrain/torchrun.py \
  --load-model /path/to/checkpoint_directory \
  --save-dir /path/to/new_output_directory \
  --subcellular-location-file /path/to/complete_subcellular_locations.tsv \
  --location-init-std 0.02
```

When starting from an existing location-unaware checkpoint, keep the default
`--location-init-std 0.0` (omit the option):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
torchrun --nproc_per_node=4 --master_port=29512 pretrain/torchrun.py \
  --load-model /path/to/checkpoint_directory \
  --save-dir /path/to/new_output_directory \
  --subcellular-location-file /path/to/complete_subcellular_locations.tsv
```

The original token parameter remains named `weight`, so the embedding wrapper
can strictly load legacy model state. The shared component loader also
recognizes direct, `module.`, component-prefixed, and distributed
component-prefixed checkpoint keys. Only the newly introduced location
state is supplied by the compatibility path. At the default
initialization they are all zero, so the first forward pass reproduces the old
embedding behavior. These zero weights are trainable and receive gradients,
but an existing checkpoint does not become biologically location-aware until
it is trained or fine-tuned with the annotations. Evaluating it immediately
will therefore give the legacy behavior. Setting a nonzero initialization is
an explicit opt-in that removes this step-zero equivalence.

For downstream fine-tuning, append the same option to the task's normal
command. For example:

```bash
python downstream_tasks/cell_surface_protein_prediction/finetune.py \
  --mode train \
  --species human \
  --rna_file /path/to/rna.h5ad \
  --adt_file /path/to/protein.h5ad \
  --load_model /path/to/checkpoint_directory \
  --save_dir results/protein_prediction_with_location \
  --subcellular-location-file /path/to/complete_subcellular_locations.tsv
```

The same flags work for cell-type annotation, multi-omics integration,
batch correction, and cell-cell communication. Batch correction has no ADT
model and therefore attaches only applicable gene annotations; the other
four downstream scripts attach both gene and protein annotations when both
are present. If an annotation file lacks one requested modality, that
modality keeps its original embedding.

### Checkpoint sidecars

An enabled run writes two files beside its outputs:

- `subcellular_locations.tsv`: the normalized, deterministic long-form
  annotation sidecar.
- `subcellular_location_manifest.json`: source SHA-256, location
  vocabularies, feature coverage, fusion settings, truncation counts, and
  schema version.

If `--subcellular-location-file` is omitted and the directory passed through
`--load_model` contains a matching `subcellular_locations.tsv` and
`subcellular_location_manifest.json` pair, the scripts validate the sidecar
hash and use it automatically. An explicit annotation path always takes
precedence.
Resume or evaluate a location-aware checkpoint with its exact saved sidecar:
the tensor checkpoint also persists the effective token-to-location lookup,
fusion scale, maximum-locations setting, and SHA-256 fingerprints of both the
ordered location vocabulary and the complete token vocabulary/index mapping.
Loading validates these against the configured sidecar and refuses a mismatch
instead of silently reinterpreting learned rows. Existing sidecars and
manifests are also treated as immutable: a run refuses to overwrite them with
incompatible metadata. If a
run used non-default `--location-embedding-scale` or
`--max-locations-per-feature`, pass those same values when resuming; they are
recorded in the manifest. Keep the checkpoint, sidecar, and manifest together
when moving artifacts between directories.

The standalone `rna_protein/main.py` path exposes the equivalent settings as
`subcellular_location_file`, `location_embedding_scale`,
`location_init_std`, `max_locations_per_feature`, and `save_dir` in
`rna_protein/config.py`.

## Pre-training

After downloading the required data, scGPT initialization files, token
dictionaries, and prior-knowledge matrices, place the human and mouse `.h5mu`
training files in `rna_protein/human/` and `rna_protein/mouse/`, respectively,
then launch distributed training from the repository root. The pre-training
entry point currently exposes checkpoint/output arguments but not input-data
directory arguments.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
torchrun --nproc_per_node=4 --master_port=29512 pretrain/torchrun.py \
  --load-model /path/to/checkpoint_directory \
  --save-dir /path/to/new_output_directory
```

The pre-training entry point accepts both `--load-model`/`--load_model` and
`--save-dir`/`--save_dir`. It rejects unknown options; select visible devices
with `CUDA_VISIBLE_DEVICES` as above rather than a `--gpu` argument. The five
downstream scripts continue to use their existing `--load_model` and
`--save_dir` options.

Every training output directory records the artifacts needed for later weight
loading with this repository:

- `model.pt` is the canonical latest model and is refreshed after every
  completed epoch;
- `args.json` records the effective model dimensions required to reconstruct
  the model;
- `vocab.json` records the exact gene token-to-index mapping;
- task-specific epoch checkpoints may also be retained; and
- when location annotations are enabled, `subcellular_locations.tsv` and
  `subcellular_location_manifest.json` are saved alongside them.

The ADT branch uses the fixed protein token mapping committed at
`token_dict/csp_token_dict.pickle`; location-aware checkpoints store and
validate its complete token/index fingerprint. Keep that repository resource
with the code when moving a model output directory. Cell-type annotation also
saves `cell_types.json`, and its trained classification head is included in
`model.pt`.

Always choose an output directory different from the directory supplied to
`--load-model`/`--load_model`; the entry points enforce this separation so the
source checkpoint and metadata cannot be overwritten. Continuation restores
model weights only. Optimizer and scheduler state, AMP `GradScaler`, completed
epoch, and random-number-generator state are not saved or restored, so this is
continued training/fine-tuning rather than a bitwise or full-state resume.
Reusing an output directory with incompatible location metadata is rejected;
use a fresh directory when enabling, disabling, or changing annotations.

## Downstream tutorials

- [Cell-surface protein prediction](downstream_tasks/cell_surface_protein_prediction)
- [Cell-type annotation](downstream_tasks/cell_type_annotation)
- [Multi-omics integration](downstream_tasks/multiomics_integrate)
- [Batch correction](downstream_tasks/batch_correct)
- [Cell–cell communication](downstream_tasks/cell_cell_communication)

Each tutorial lists the required external files and example commands. Notebook
outputs are intentionally cleared from this source release.

## Third-party resources

This project builds on or interoperates with scGPT, scFoundation,
GeneCompass, scBERT, LIANA+, omicverse, MuData, Scanpy, AnnData,
FlashAttention, scvi-tools, PyTorch, and Transformers. Their respective
licenses and terms continue to apply.
