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

## Pre-training

After downloading the required data, scGPT initialization files, token
dictionaries, and prior-knowledge matrices, launch distributed training from
the repository root. Adjust the data and checkpoint arguments for your setup.

```bash
torchrun --nproc_per_node=4 --master_port=29512 pretrain/torchrun.py \
  --gpu 0,1,2,3
```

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
