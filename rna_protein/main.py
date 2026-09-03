import os
import json
import sys
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pickle as pkl
import muon as mu
from config import Config, hyperparameter_defaults
from utils import seed_all, read_json_file
from data_preprocessing import our_step_preporcess
from data_preparation import prepare_data_human, prepare_data_mouse, prepare_dataloader
from models import CombinedModel
from train import train
from scgpt.tokenizer import GeneVocab, tokenize_and_pad_batch
from rna_model import TransformerModel
from scgpt.loss import masked_mse_loss, quantile_loss
from scgpt.preprocess import Preprocessor
from protein_model import BLIP_Pretrain
from subcellular_location import (
    checkpoint_contains_component,
    configure_model_location_embeddings,
    ensure_location_artifacts_absent,
    load_component_state_dict,
    resolve_location_annotation_file,
    save_location_artifacts,
)
import numpy as np
from scipy.sparse import issparse

TOKEN_DIR = PROJECT_ROOT / "token_dict"


def find_model_checkpoint(model_dir):
    model_dir = Path(model_dir)
    for filename in ("model.pt", "best_model.pt"):
        preferred = model_dir / filename
        if preferred.is_file():
            return preferred
    candidates = sorted(model_dir.glob("*.pt"))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(f"No model checkpoint found in {model_dir}")
    raise RuntimeError(
        f"Multiple model checkpoints found in {model_dir}; rename the intended file to model.pt"
    )


def write_json_artifact(path, payload):
    """Create reproducibility metadata without replacing incompatible content."""

    path = Path(path)
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        if existing != payload:
            raise FileExistsError(
                f"Refusing to overwrite incompatible metadata at {path}; "
                "choose a different save_dir"
            )
        return
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def save_model_metadata(output_directory, vocabulary, model_args):
    """Save the exact token mapping and model dimensions needed for reload."""

    token_to_index = {
        str(token): int(index)
        for token, index in sorted(
            vocabulary.get_stoi().items(), key=lambda item: item[1]
        )
    }
    write_json_artifact(Path(output_directory) / "args.json", model_args)
    write_json_artifact(Path(output_directory) / "vocab.json", token_to_index)


# Global settings
pad_token = "<pad>"
special_tokens = [pad_token, "<cls>", "<eoc>"]
MLM = True
CLS = False
ADV = False
CCE = False
INPUT_BATCH_LABELS = False
do_sample_in_train = False
per_seq_batch_sample = False

# Setup configuration and environment
config = Config(hyperparameter_defaults)
seed_all(config.seed)
local_rank = int(os.environ['LOCAL_RANK'])
dist.init_process_group(backend='gloo')
torch.cuda.set_device(local_rank)
device = torch.device("cuda", local_rank)
seed_all(config.seed + dist.get_rank())
is_master = dist.get_rank() == 0

# Load external data
vocab_temp = read_json_file(TOKEN_DIR / "vocab.json")
with (TOKEN_DIR / "human_mouse_align.pickle").open("rb") as fp:
    human_mouse_align = pkl.load(fp)
with (TOKEN_DIR / "csp_token_dict.pickle").open("rb") as fp:
    adt_token_dict = pkl.load(fp)
with (TOKEN_DIR / "csp_align_dict.pickle").open("rb") as fp:
    adt_align_dict = pkl.load(fp)

# Model initialization
model_dir = Path(config.load_model).expanduser().resolve()
model_config_file = model_dir / "args.json"
model_file = find_model_checkpoint(model_dir)
vocab_file = model_dir / "vocab.json"
vocab = GeneVocab.from_file(vocab_file)
for s in special_tokens:
    if s not in vocab:
        vocab.append_token(s)
with open(model_config_file, "r") as f:
    model_configs = json.load(f)
n_layers_cls = model_configs.get("n_layers_cls", 3)

ntokens = len(vocab)
model = TransformerModel(
    ntokens,
    model_configs["embsize"],
    model_configs["nheads"],
    model_configs["d_hid"],
    model_configs["nlayers"],
    nlayers_cls=n_layers_cls,
    n_cls=1 if CLS else 1,
    vocab=vocab,
    dropout=config.dropout,
    pad_token=pad_token,
    pad_value=-2 if config.n_bins else -1,
    do_mvc=config.MVC,
    do_dab=False,
    use_batch_labels=INPUT_BATCH_LABELS,
    num_batch_labels=1,
    domain_spec_batchnorm=config.DSBN,
    input_emb_style="continuous",
    n_input_bins=config.n_bins,
    cell_emb_style="cls",
    ecs_threshold=config.ecs_thres,
    explicit_zero_prob=config.include_zero_gene and MLM,
    use_fast_transformer=config.fast_transformer,
    pre_norm=config.pre_norm,
)
adt_model = BLIP_Pretrain(num_tokens2=387, adt_max_seq_len=387)
save_dir = Path(config.save_dir).expanduser().resolve()
if save_dir == model_dir:
    raise ValueError(
        "save_dir must differ from load_model so source checkpoint artifacts "
        "are not overwritten"
    )
save_dir.mkdir(parents=True, exist_ok=True)

if is_master:
    save_model_metadata(
        save_dir,
        vocab,
        {
            "embsize": model_configs["embsize"],
            "nheads": model_configs["nheads"],
            "d_hid": model_configs["d_hid"],
            "nlayers": model_configs["nlayers"],
            "n_layers_cls": n_layers_cls,
        },
    )

location_file = resolve_location_annotation_file(
    config.subcellular_location_file,
    model_dir,
)
if location_file is not None:
    location_annotations, location_indices = configure_model_location_embeddings(
        location_file,
        gene_model=model,
        gene_vocabulary=vocab,
        protein_model=adt_model,
        protein_vocabulary=adt_token_dict,
        fusion_scale=config.location_embedding_scale,
        init_std=config.location_init_std,
        max_locations_per_feature=config.max_locations_per_feature,
    )
else:
    ensure_location_artifacts_absent(save_dir)

if config.load_model:
    checkpoint = torch.load(model_file, map_location=device)
    load_component_state_dict(
        model,
        checkpoint,
        "rna_model",
        allow_partial=True,
        allow_legacy_location=config.subcellular_location_file is not None,
    )

    if checkpoint_contains_component(checkpoint, "adt_model"):
        load_component_state_dict(
            adt_model,
            checkpoint,
            "adt_model",
            allow_partial=True,
            allow_legacy_location=config.subcellular_location_file is not None,
        )
    else:
        print("Checkpoint has no ADT component; initializing the ADT model from scratch")
    print(f"Loaded model parameters from {model_file}")

if location_file is not None and is_master:
    save_location_artifacts(
        location_annotations,
        location_indices,
        save_dir,
        fusion_scale=config.location_embedding_scale,
        init_std=config.location_init_std,
    )

model = CombinedModel(model, adt_model)
model.to(device)
model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

# Optimizer and scheduler
optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, eps=1e-4 if config.amp else 1e-8)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=config.schedule_ratio)
scaler = torch.cuda.amp.GradScaler(enabled=config.amp)
criterion = masked_mse_loss
criterion_quantile = quantile_loss

# Training loop
for epoch in range(config.epochs):
    for species in ["human", "mouse"]:
        fold_fold_1 = PROJECT_ROOT / "data" / species
        save_model_count = 0
        for file_name in os.listdir(fold_fold_1):
            save_model_count += 1
            print(f"Processing {file_name} for {species}")
            a = mu.read_h5mu(fold_fold_1 / file_name)
            adata, adt_data = our_step_preporcess(
                a.mod["rna"],
                a.mod["adt"],
                species,
                vocab_temp,
                adt_token_dict,
                adt_align_dict,
                human_mouse_align=human_mouse_align,
            )

            adata.var["gene_name"] = adata.var.index.tolist()
            adt_data.var["gene_name"] = adt_data.var.index.tolist()
            adata.var["id_in_vocab"] = [1 if gene in vocab else -1 for gene in adata.var["gene_name"]]
            adata = adata[:, adata.var["id_in_vocab"] >= 0]

            preprocessor = Preprocessor(
                use_key="X",
                filter_gene_by_counts=False,
                filter_cell_by_counts=False,
                normalize_total=False,
                result_normed_key="X_normed",
                log1p=False,
                result_log1p_key="X_log1p",
                subset_hvg=False,
                binning=config.n_bins,
                result_binned_key="X_binned",
            )
            preprocessor(adata, batch_key=None)

            all_counts = adata.layers["X_binned"].A if issparse(adata.layers["X_binned"]) else adata.layers["X_binned"]
            gene_ids = np.array(vocab(adata.var["gene_name"].tolist()), dtype=int)
            tokenized_train = tokenize_and_pad_batch(
                all_counts,
                gene_ids,
                max_len=3001,
                vocab=vocab,
                pad_token=pad_token,
                pad_value=-2,
                append_cls=True,
                include_zero_gene=config.include_zero_gene,
            )

            train_data_pt = (prepare_data_human if species == "human" else prepare_data_mouse)(
                tokenized_train, config.mask_ratio, -1, -2, adt_data
            )
            train_loader = prepare_dataloader(
                train_data_pt,
                config.batch_size,
                shuffle=False,
                intra_domain_shuffle=True,
                drop_last=False,
                per_seq_batch_sample=per_seq_batch_sample,
            )

            if config.do_train:
                train(model, train_loader, config, device, optimizer, scheduler, scaler, criterion, criterion_quantile, vocab, pad_token, -1)
                if save_model_count % 10 == 0 and is_master:
                    checkpoint_name = (
                        f"epoch_{epoch + 1}_{species}_"
                        f"{os.path.splitext(file_name)[0]}_model.pt"
                    )
                    torch.save(model.state_dict(), save_dir / checkpoint_name)
                scheduler.step()

    if config.do_train and is_master:
        torch.save(model.state_dict(), save_dir / "model.pt")
