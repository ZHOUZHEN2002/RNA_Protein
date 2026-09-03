# RNA–Protein Multimodal Foundation Model

This repository contains the source code and tutorials for a multimodal
foundation model trained on jointly measured single-cell RNA and cell-surface
protein profiles. The model combines transcriptomic representations, protein
representations, and cross-modal objectives for downstream tasks including
cell-type annotation, batch
correction, and subcellular embedding.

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


## Pre-training

After downloading the required data, scGPT initialization files, token
dictionaries, and prior-knowledge matrices, launch distributed training from
the repository root. Adjust the data and checkpoint arguments for your setup.

```bash
torchrun --nproc_per_node=4 --master_port=29512 pretrain/torchrun.py \
  --gpu 0,1,2,3
```

## Downstream tutorials
- [Cell-type annotation](downstream_tasks/cell_type_annotation)
- [Batch correction](downstream_tasks/batch_correct)


Each tutorial lists the required external files and example commands. Notebook
outputs are intentionally cleared from this source release.

## Third-party resources

This project builds on or interoperates with scGPT, scFoundation,
GeneCompass, scBERT, LIANA+, omicverse, MuData, Scanpy, AnnData,
FlashAttention, scvi-tools, PyTorch, and Transformers. Their respective
licenses and terms continue to apply.
