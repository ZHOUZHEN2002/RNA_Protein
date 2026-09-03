#!/usr/bin/env python3
"""Create a clearly labelled scGPT zero-shot embedding for the PBMC data.

This is a reproducible *proxy* for the scGPT panel, not the paper's fine-tuned
batch-integration result.  The repository contains the public whole-human
pretrained checkpoint, but it does not contain the PBMC-specific scGPT
fine-tuned checkpoint or its training log.

The installed scGPT 0.2.1 package normally imports torchtext.  In the current
RNA_Protein environment torch was upgraded to 2.9 while torchtext stayed at 0.16,
so that import fails at the binary ABI boundary.  This program only needs
scGPT's pure-PyTorch TransformerModel and loads it directly, avoiding
torchtext.  It also explicitly converts flash-attention checkpoint keys
(``Wqkv``) to PyTorch MultiheadAttention keys (``in_proj``), and refuses to
run if any transformer attention tensor was silently skipped.

The tokenization/bucketing path mirrors ``scgpt.tasks.embed_data``:

* retain genes present in the model vocabulary;
* retain non-zero genes in each cell;
* bin each cell's expression values into 51 quantile bins;
* prepend ``<cls>`` and randomly sample to ``--max-length``;
* take and L2-normalize the final-layer ``<cls>`` representation.

Use ``--limit`` for a smoke test.  A persistent ``*.partial.npy`` plus a JSON
progress file makes long CPU inference resumable with ``--resume``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time
import types
from typing import Any

# scanpy/numba and matplotlib otherwise try to cache below an unwritable home.
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/rna_protein-numba-cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/rna_protein-matplotlib-cache")

import anndata as ad
import numpy as np
from scipy import sparse
import torch


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_INPUT = REPO.parent / "pbmc_gene.h5ad"
DEFAULT_MODEL = REPO / "scgpt"
DEFAULT_OUTPUT = HERE / "PBMC_scGPT_zero_shot_proxy.h5ad"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--max-length",
        type=int,
        default=1200,
        help="Maximum number of tokens including <cls>; 1200 matches scGPT zero-shot.",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=min(32, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N cells (for a quick, real-data smoke test).",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=128,
        help="Flush embeddings and progress after this many cells.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--no-umap",
        action="store_true",
        help="Skip neighbors/UMAP; useful for timing a small inference run.",
    )
    parser.add_argument("--umap-min-dist", type=float, default=0.3)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def import_transformer_model() -> type[torch.nn.Module]:
    """Import scGPT's model without importing its incompatible torchtext."""
    distribution = importlib.metadata.distribution("scgpt")
    model_dir = Path(distribution.locate_file("scgpt/model")).resolve()
    if not (model_dir / "model.py").is_file():
        raise FileNotFoundError(f"Cannot locate installed scGPT model code at {model_dir}")

    package_name = "_rna_protein_scgpt_model"
    package = types.ModuleType(package_name)
    package.__path__ = [str(model_dir)]
    sys.modules[package_name] = package
    for module_name in ("dsbn", "grad_reverse", "model"):
        full_name = f"{package_name}.{module_name}"
        spec = importlib.util.spec_from_file_location(full_name, model_dir / f"{module_name}.py")
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {full_name}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = module
        spec.loader.exec_module(module)
    return sys.modules[f"{package_name}.model"].TransformerModel


def build_and_load_model(
    model_dir: Path, vocab: dict[str, int], device: torch.device
) -> tuple[torch.nn.Module, dict[str, Any]]:
    with (model_dir / "args.json").open() as handle:
        config = json.load(handle)
    checkpoint_path = model_dir / "best_model.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected a state dict in {checkpoint_path}, got {type(checkpoint)}")

    TransformerModel = import_transformer_model()
    model = TransformerModel(
        ntoken=len(vocab),
        d_model=config["embsize"],
        nhead=config["nheads"],
        d_hid=config["d_hid"],
        nlayers=config["nlayers"],
        nlayers_cls=config["n_layers_cls"],
        n_cls=1,
        vocab=vocab,
        dropout=config["dropout"],
        pad_token=config["pad_token"],
        pad_value=config["pad_value"],
        do_mvc=True,
        do_dab=False,
        use_batch_labels=False,
        domain_spec_batchnorm=False,
        input_emb_style="continuous",
        n_input_bins=config["n_bins"],
        cell_emb_style="cls",
        explicit_zero_prob=False,
        use_fast_transformer=False,
        pre_norm=False,
    )

    # The supplied model was saved with FlashMHA.  PyTorch MultiheadAttention
    # uses in_proj_weight/in_proj_bias for the same concatenated QKV tensors.
    converted = {key.replace("Wqkv.", "in_proj_"): value for key, value in checkpoint.items()}
    target = model.state_dict()
    compatible = {
        key: value
        for key, value in converted.items()
        if key in target and tuple(value.shape) == tuple(target[key].shape)
    }
    status = model.load_state_dict(compatible, strict=False)

    attention_source = {key for key in converted if ".self_attn.in_proj_" in key}
    attention_loaded = attention_source.intersection(compatible)
    if attention_loaded != attention_source or len(attention_loaded) != 2 * config["nlayers"]:
        missing_attention = sorted(attention_source - attention_loaded)
        raise RuntimeError(
            "Not all pretrained attention tensors loaded after Wqkv conversion: "
            f"loaded={len(attention_loaded)}/{len(attention_source)}, missing={missing_attention}"
        )

    # n_cls=1 intentionally differs from the checkpoint's 177-class annotation
    # head.  That head and the generative flag encoder are not used for CLS
    # embedding.  Refuse all other silent partial loading.
    allowed_missing = {"cls_decoder.out_layer.weight", "cls_decoder.out_layer.bias"}
    allowed_source_only = allowed_missing | {"flag_encoder.weight"}
    missing = set(status.missing_keys)
    source_only = set(converted) - set(compatible)
    if missing - allowed_missing or source_only - allowed_source_only or status.unexpected_keys:
        raise RuntimeError(
            "Unexpected partial checkpoint load: "
            f"missing={sorted(missing)}, source_only={sorted(source_only)}, "
            f"unexpected={status.unexpected_keys}"
        )

    load_report = {
        "checkpoint_keys": len(checkpoint),
        "target_keys": len(target),
        "loaded_keys": len(compatible),
        "attention_keys_loaded": len(attention_loaded),
        "missing_target_keys": sorted(missing),
        "source_only_or_shape_mismatch": sorted(source_only),
    }
    model.to(device)
    model.eval()
    return model, {**config, "load_report": load_report}


def digitize_like_scgpt(values: np.ndarray, bins: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    left = np.digitize(values, bins)
    right = np.digitize(values, bins, right=True)
    digits = rng.rand(len(values)) * (right - left) + left
    return np.ceil(digits).astype(np.int64)


def bin_like_scgpt(values: np.ndarray, n_bins: int, rng: np.random.RandomState) -> np.ndarray:
    """Exact NumPy equivalent of scgpt.preprocess.binning for nonzero values."""
    if values.size == 0:
        return np.zeros(0, dtype=np.float32)
    bins = np.quantile(values, np.linspace(0, 1, n_bins - 1))
    return digitize_like_scgpt(values, bins, rng).astype(np.float32)


def make_batch(
    matrix: sparse.csr_matrix,
    row_start: int,
    row_stop: int,
    vocab_gene_ids: np.ndarray,
    cls_id: int,
    pad_id: int,
    pad_value: float,
    max_length: int,
    n_bins: int,
    np_rng: np.random.RandomState,
    torch_generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sequences: list[tuple[torch.Tensor, torch.Tensor]] = []
    for row_id in range(row_start, row_stop):
        begin, end = matrix.indptr[row_id], matrix.indptr[row_id + 1]
        columns = matrix.indices[begin:end]
        raw_values = matrix.data[begin:end].astype(np.float32, copy=False)
        gene_ids = vocab_gene_ids[columns]
        binned = bin_like_scgpt(raw_values, n_bins=n_bins, rng=np_rng)

        genes = torch.from_numpy(np.concatenate(([cls_id], gene_ids))).long()
        values = torch.from_numpy(np.concatenate(([pad_value], binned))).float()
        if len(genes) > max_length:
            # Mirrors DataCollator._sample while keeping <cls> first.
            sampled = torch.randperm(len(genes) - 1, generator=torch_generator)[: max_length - 1] + 1
            keep = torch.cat((torch.zeros(1, dtype=torch.long), sampled))
            genes, values = genes[keep], values[keep]
        sequences.append((genes, values))

    batch_length = min(max_length, max(len(item[0]) for item in sequences))
    genes_batch = torch.full((len(sequences), batch_length), pad_id, dtype=torch.long)
    values_batch = torch.full((len(sequences), batch_length), pad_value, dtype=torch.float32)
    for index, (genes, values) in enumerate(sequences):
        length = min(batch_length, len(genes))
        genes_batch[index, :length] = genes[:length]
        values_batch[index, :length] = values[:length]
    padding_mask = genes_batch.eq(pad_id)
    return genes_batch, values_batch, padding_mask


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    if args.max_length < 2 or args.batch_size < 1 or args.threads < 1:
        raise ValueError("--max-length >= 2, --batch-size >= 1, and --threads >= 1 are required")
    for path in (args.input, args.model_dir / "args.json", args.model_dir / "vocab.json", args.model_dir / "best_model.pt"):
        if not path.exists():
            raise FileNotFoundError(path)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(min(4, args.threads))
    except RuntimeError:
        pass
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    np_rng = np.random.RandomState(args.seed)
    torch_generator = torch.Generator(device="cpu").manual_seed(args.seed)
    device = torch.device("cpu")

    print(f"Reading {args.input}", flush=True)
    source = ad.read_h5ad(args.input)
    n_obs = source.n_obs if args.limit is None else min(args.limit, source.n_obs)
    source = source[:n_obs].copy()
    if not sparse.issparse(source.X):
        matrix_all = sparse.csr_matrix(source.X)
    else:
        matrix_all = source.X.tocsr()

    with (args.model_dir / "vocab.json").open() as handle:
        vocab: dict[str, int] = json.load(handle)
    for special in ("<pad>", "<cls>", "<eoc>"):
        if special not in vocab:
            raise KeyError(f"Missing {special} in {args.model_dir / 'vocab.json'}")
    matched_mask = np.fromiter((gene in vocab for gene in source.var_names), dtype=bool)
    matched_indices = np.flatnonzero(matched_mask)
    matched_names = source.var_names[matched_indices].astype(str)
    vocab_gene_ids = np.fromiter((vocab[gene] for gene in matched_names), dtype=np.int64)
    matrix = matrix_all[:, matched_indices].tocsr()
    print(
        f"Cells={n_obs}; matched genes={len(matched_indices)}/{source.n_vars}; "
        f"nonzeros={matrix.nnz}; device={device}; threads={args.threads}",
        flush=True,
    )

    model, model_config = build_and_load_model(args.model_dir, vocab, device)
    report = model_config["load_report"]
    print("Checkpoint load report: " + json.dumps(report, sort_keys=True), flush=True)

    partial_path = Path(str(args.output) + ".partial.npy")
    progress_path = Path(str(args.output) + ".partial.json")
    signature = {
        "input": str(args.input.resolve()),
        "model_dir": str(args.model_dir.resolve()),
        "n_obs": n_obs,
        "max_length": args.max_length,
        "seed": args.seed,
        "embedding_dim": model_config["embsize"],
    }
    completed = 0
    elapsed_before = 0.0
    if args.resume and partial_path.exists() and progress_path.exists():
        with progress_path.open() as handle:
            progress = json.load(handle)
        if progress.get("signature") != signature:
            raise ValueError(f"Resume signature mismatch in {progress_path}")
        completed = int(progress["completed"])
        elapsed_before = float(progress.get("inference_seconds", 0.0))
        embeddings = np.lib.format.open_memmap(partial_path, mode="r+")
        if embeddings.shape != (n_obs, model_config["embsize"]):
            raise ValueError(f"Unexpected partial array shape: {embeddings.shape}")
        # Advance both deterministic RNG streams exactly as the finished rows did.
        for start in range(0, completed, args.batch_size):
            make_batch(
                matrix,
                start,
                min(start + args.batch_size, completed),
                vocab_gene_ids,
                vocab["<cls>"],
                vocab["<pad>"],
                model_config["pad_value"],
                args.max_length,
                model_config["n_bins"],
                np_rng,
                torch_generator,
            )
        print(f"Resuming at cell {completed}/{n_obs}", flush=True)
    else:
        embeddings = np.lib.format.open_memmap(
            partial_path,
            mode="w+",
            dtype=np.float32,
            shape=(n_obs, model_config["embsize"]),
        )
        atomic_write_json(
            progress_path,
            {"signature": signature, "completed": 0, "inference_seconds": 0.0},
        )

    inference_start = time.perf_counter()
    last_checkpoint = completed
    with torch.inference_mode():
        for start in range(completed, n_obs, args.batch_size):
            stop = min(start + args.batch_size, n_obs)
            genes, values, padding_mask = make_batch(
                matrix,
                start,
                stop,
                vocab_gene_ids,
                vocab["<cls>"],
                vocab["<pad>"],
                model_config["pad_value"],
                args.max_length,
                model_config["n_bins"],
                np_rng,
                torch_generator,
            )
            encoded = model._encode(genes, values, padding_mask, batch_labels=None)[:, 0, :]
            encoded = torch.nn.functional.normalize(encoded, p=2, dim=1)
            embeddings[start:stop] = encoded.cpu().numpy().astype(np.float32, copy=False)

            if stop - last_checkpoint >= args.checkpoint_every or stop == n_obs:
                embeddings.flush()
                elapsed = time.perf_counter() - inference_start
                atomic_write_json(
                    progress_path,
                    {
                        "signature": signature,
                        "completed": stop,
                        "inference_seconds": elapsed_before + elapsed,
                    },
                )
                processed_now = stop - completed
                rate = processed_now / elapsed if elapsed else float("nan")
                eta = (n_obs - stop) / rate if rate else float("inf")
                print(
                    f"Embedded {stop}/{n_obs}; {rate:.3f} cells/s; ETA {eta / 60:.1f} min",
                    flush=True,
                )
                last_checkpoint = stop
    invocation_seconds = time.perf_counter() - inference_start
    inference_seconds = elapsed_before + invocation_seconds

    result = ad.AnnData(
        X=np.asarray(embeddings, dtype=np.float32).copy(),
        obs=source.obs.copy(),
    )
    result.obs_names = source.obs_names.copy()
    result.var_names = [f"scGPT_{index:03d}" for index in range(result.n_vars)]
    result.obsm["X_scGPT"] = np.asarray(embeddings, dtype=np.float32).copy()
    mode_label = "zero-shot proxy (not PBMC fine-tuned batch integration)"
    if args.max_length != 1200:
        mode_label = (
            f"zero-shot proxy, truncated {args.max_length} "
            "(not PBMC fine-tuned batch integration)"
        )
    result.uns["scgpt_reproduction"] = {
        "mode": mode_label,
        "input": str(args.input.resolve()),
        "model_dir": str(args.model_dir.resolve()),
        "checkpoint_sha256": sha256(args.model_dir / "best_model.pt"),
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "threads": args.threads,
        "seed": args.seed,
        "matched_genes": len(matched_indices),
        "inference_seconds": inference_seconds,
        **report,
    }

    if not args.no_umap and n_obs >= 3:
        import scanpy as sc

        n_neighbors = min(15, n_obs - 1)
        sc.pp.neighbors(result, use_rep="X_scGPT", n_neighbors=n_neighbors, random_state=args.seed)
        sc.tl.umap(result, min_dist=args.umap_min_dist, random_state=args.seed)

    temporary_output = args.output.with_name(args.output.name + ".tmp")
    result.write_h5ad(temporary_output)
    os.replace(temporary_output, args.output)
    print(
        f"Wrote {args.output} ({n_obs} cells); transformer inference "
        f"{inference_seconds:.2f}s cumulative "
        f"({n_obs / inference_seconds:.3f} cells/s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
