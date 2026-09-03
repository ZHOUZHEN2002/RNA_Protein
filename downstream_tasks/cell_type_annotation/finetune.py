from rna_model import TransformerModel
from protein_model import BLIP_Pretrain
import scanpy as sc,numpy as np,pandas as pd,anndata as ad,scgpt as scg
import os,sys,json,warnings,torch,argparse,pickle,time
import scipy.sparse as sp
from pathlib import Path
from torchtext.vocab import Vocab
from torchtext._torchtext import Vocab as VocabPybind
from scipy.sparse import issparse
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from scgpt.tokenizer import tokenize_and_pad_batch, random_mask_value
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scgpt.preprocess import Preprocessor
from scgpt.utils import set_seed

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOKEN_DIR = PROJECT_ROOT / "token_dict"
EXAMPLE_DATA_DIR = PROJECT_ROOT / "example_data" / "cell_type_annotation"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "pretrained_models" / "base_model"
sys.path.insert(0, str(PROJECT_ROOT))
from subcellular_location import (
    add_subcellular_location_arguments,
    checkpoint_contains_component,
    configure_model_location_embeddings,
    ensure_location_artifacts_absent,
    load_component_state_dict,
    resolve_location_annotation_file,
    save_location_artifacts,
)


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
    path = Path(path)
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        if existing != payload:
            raise FileExistsError(
                f"Refusing to overwrite incompatible metadata at {path}; "
                "choose a different --save_dir"
            )
        return
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def save_model_metadata(output_directory, vocabulary, model_args):
    output_directory = Path(output_directory)
    token_to_index = {
        str(token): int(index)
        for token, index in sorted(
            vocabulary.get_stoi().items(), key=lambda item: item[1]
        )
    }
    write_json_artifact(output_directory / "args.json", model_args)
    write_json_artifact(output_directory / "vocab.json", token_to_index)


def read_json_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
    return data

def read_pickle_file(file_path):
    with open(file_path, 'rb') as fp:
        data = pickle.load(fp)
    return data

def preprocss_rna(data, species):
    sc.pp.filter_genes(data, min_counts=20)
    sc.pp.filter_cells(data, min_counts=200)
    if species == "mouse":
        data.var = data.var.rename(index=human_mouse_align)
        data.var_names = data.var.index
    rna_name = data.var.index.tolist()
    common_elements = set(rna_name) & set(vocab_temp.keys())
    print(f"Number of RNA genes in vocab: {len(common_elements)}")
    if len(common_elements) == 0:
        print("No matching genes found, exiting.")
        sys.exit()
    return data

def preprocss_adt(data, species):
    sc.pp.normalize_total(data)
    sc.pp.log1p(data)
    sc.pp.scale(data)
    data.var = data.var.rename(index=adt_align_dict)
    data.var_names = data.var.index
    duplicated_genes = data.var_names.duplicated(keep='first')
    genes_to_keep = ~duplicated_genes
    data = data[:, genes_to_keep]
    gene_name = list(adt_token_dict.keys())
    adt_name = data.var.index.tolist()
    common_elements = set(adt_name) & set(gene_name)
    print(f"Number of ADT genes in vocab: {len(common_elements)}")
    if len(common_elements) == 0:
        print("No matching proteins found, exiting.")
        sys.exit()
    new_adata = ad.AnnData(np.zeros((data.shape[0], len(gene_name))), obs=data.obs.copy(), var=pd.DataFrame(index=gene_name))
    for gene in common_elements:
        if sp.issparse(data.X):
            try:
                new_adata.X[:, new_adata.var_names == gene] = data.X[:, data.var_names == gene].toarray()
            except IndexError:
                print(f"IndexError when processing {gene}")
                continue
        else:
            try:
                new_adata.X[:, new_adata.var_names == gene] = data.X[:, data.var_names == gene]
            except IndexError:
                print(f"IndexError when processing {gene}")
                continue
    return new_adata

def check_adata_x(adata):
    if sp.issparse(adata.X):
        non_zero_data = adata.X.data
        has_negative = (non_zero_data < 0).any()
        has_float = (non_zero_data != non_zero_data.astype(int)).any()
    else:
        has_negative = (adata.X < 0).any()
        has_float = (adata.X != adata.X.astype(int)).any()
    if has_negative or has_float:
        print("adata.X contains negative values or float values, which may cause problems in the downstream analysis.")
        sys.exit()

def our_step_preporcess(adata, adata_protein, species):
    check_adata_x(adata)
    check_adata_x(adata_protein)
    rna_data_pre = preprocss_rna(adata, species=species)
    adt_data_pre = preprocss_adt(adata_protein, species=species)
    common_obs = rna_data_pre.obs_names.intersection(adt_data_pre.obs_names)
    rna_data_pre = rna_data_pre[common_obs]
    adt_data_pre = adt_data_pre[common_obs]
    return rna_data_pre, adt_data_pre

def prepare_data_mouse(tokenized_train, adata_protein, celltypes_labels, mask_ratio, mask_value, pad_value):
    masked_values_train = random_mask_value(
        tokenized_train["values"],
        mask_ratio=mask_ratio,
        mask_value=mask_value,
        pad_value=pad_value,
    )
    input_gene_ids_train = tokenized_train["genes"]
    input_values_train = masked_values_train
    target_values_train = tokenized_train["values"]
    train_data_pt = {
        "gene_ids": input_gene_ids_train,
        "values": input_values_train,
        "target_values": target_values_train,
        "adt_values": torch.tensor(adata_protein.X, dtype=torch.float32),
        "species_values": torch.ones_like(target_values_train).to(input_gene_ids_train.dtype),
        "celltype_labels": torch.from_numpy(celltypes_labels).long(),
    }
    return train_data_pt

def prepare_data_human(tokenized_train, adata_protein, celltypes_labels, mask_ratio, mask_value, pad_value):
    masked_values_train = random_mask_value(
        tokenized_train["values"],
        mask_ratio=mask_ratio,
        mask_value=mask_value,
        pad_value=pad_value,
    )
    input_gene_ids_train = tokenized_train["genes"]
    input_values_train = masked_values_train
    target_values_train = tokenized_train["values"]
    train_data_pt = {
        "gene_ids": input_gene_ids_train,
        "values": input_values_train,
        "target_values": target_values_train,
        "adt_values": torch.tensor(adata_protein.X, dtype=torch.float32),
        "species_values": torch.zeros_like(target_values_train).to(input_gene_ids_train.dtype),
        "celltype_labels": torch.from_numpy(celltypes_labels).long(),
    }
    return train_data_pt

class SeqDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return self.data["gene_ids"].shape[0]

    def __getitem__(self, idx):
        return {k: v[idx] for k, v in self.data.items()}

def prepare_dataloader(data_pt, batch_size, shuffle=False, intra_domain_shuffle=False, drop_last=False, num_workers=0):
    if num_workers == 0:
        num_workers = min(len(os.sched_getaffinity(0)), batch_size // 2)
    dataset = SeqDataset(data_pt)
    data_loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=True,
    )
    return data_loader

def train(model, loader):
    model.train()
    total_loss = 0.0
    start_time = time.time()
    for batch, batch_data in enumerate(loader):
        input_gene_ids = batch_data["gene_ids"].to(device)
        input_values = batch_data["values"].to(device)
        target_values = batch_data["target_values"].to(device)
        src_key_padding_mask = input_gene_ids.eq(vocab[pad_token])
        species_values = batch_data["species_values"].to(device)
        adt_values = batch_data["adt_values"].to(device)
        adt_data = torch.arange(0, adt_values.shape[1], device=adt_values.device).repeat(adt_values.shape[0], 1)
        celltype_labels = batch_data["celltype_labels"].to(device)
        with torch.cuda.amp.autocast(enabled=config.amp):
            output_dict, transformer_out = model.rna_model(
                input_gene_ids,
                input_values,
                species_values,
                src_key_padding_mask=src_key_padding_mask,
                batch_labels=None,
                CLS=CLS,
                CCE=CCE,
                MVC=MVC,
                ECS=ECS,
                do_sample=do_sample_in_train,
            )
            adt_embeddings, adt_to_out, adt_to_out_quantiles, adt_gene_atten, labels_adt_data, adt_mask = model.adt_model(
                adt_data,
                transformer_out,
                src_key_padding_mask,
                adt_values,
                output_atten=False
            )
            loss = criterion_cls(
                model.celltype_head(adt_embeddings[:, -1, :]), celltype_labels
            )
        model.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        with warnings.catch_warnings(record=True):
            warnings.filterwarnings("always")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=False if scaler.is_enabled() else True)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
        if batch % log_interval == 0 and batch > 0:
            lr = scheduler.get_last_lr()[0]
            ms_per_batch = (time.time() - start_time) * 1000 / log_interval
            cur_loss = total_loss / log_interval
            print(f"lr {lr:05.4f} | ms/batch {ms_per_batch:5.2f} | loss {cur_loss:5.2f}")
            total_loss = 0
            start_time = time.time()

def test(model, loader):
    model.eval()
    total_loss = 0.0
    predictions = []
    embs = []
    with torch.no_grad():
        for batch, batch_data in enumerate(loader):
            input_gene_ids = batch_data["gene_ids"].to(device)
            input_values = batch_data["values"].to(device)
            target_values = batch_data["target_values"].to(device)
            src_key_padding_mask = input_gene_ids.eq(vocab[pad_token])
            species_values = batch_data["species_values"].to(device)
            adt_values = batch_data["adt_values"].to(device)
            adt_data = torch.arange(0, adt_values.shape[1], device=adt_values.device).repeat(adt_values.shape[0], 1)
            celltype_labels = batch_data["celltype_labels"].to(device)
            with torch.cuda.amp.autocast(enabled=config.amp):
                output_dict, transformer_out = model.rna_model(
                    input_gene_ids,
                    input_values,
                    species_values,
                    src_key_padding_mask=src_key_padding_mask,
                    batch_labels=None,
                    CLS=CLS,
                    CCE=CCE,
                    MVC=MVC,
                    ECS=ECS,
                    do_sample=do_sample_in_train,
                )
                adt_embeddings, adt_to_out, adt_to_out_quantiles, adt_gene_atten, labels_adt_data, adt_mask = model.adt_model(
                    adt_data,
                    transformer_out,
                    src_key_padding_mask,
                    adt_values,
                    output_atten=False
                )
                output_values = model.celltype_head(adt_embeddings[:, -1, :])
                loss = criterion_cls(output_values, celltype_labels)
            total_loss += loss.item()
            preds = output_values.argmax(1).cpu().numpy()
            predictions.append(preds)
            embs.append(adt_embeddings[:, -1, :])
        print(total_loss)
        return np.concatenate(predictions, axis=0), embs

class Config:
    def __init__(self, defaults):
        for key, value in defaults.items():
            setattr(self, key, value)

class CombinedModel(nn.Module):
    def __init__(self, main_model, sub_model, celltype_head):
        super(CombinedModel, self).__init__()
        self.rna_model = main_model
        self.adt_model = sub_model
        self.celltype_head = celltype_head

    def forward(self, x):
        pass

class Identity_Celltype(nn.Module):
    def __init__(self, in_dim=512, dropout=0., h_dim=100, out_dim=10):
        super(Identity_Celltype, self).__init__()
        self.fc1 = nn.Linear(in_features=in_dim, out_features=h_dim, bias=True)
        self.act1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(in_features=h_dim, out_features=out_dim, bias=True)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act1(x)
        x = self.dropout1(x)
        x = self.fc2(x)
        return x

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the scRNA-seq and ADT processing script.")
    parser.add_argument("--species", type=str, default="human", help="Species type: human or mouse")
    parser.add_argument("--train_gene_file", type=str, default=str(EXAMPLE_DATA_DIR / "pbmc_gene_train.h5ad"), help="Path to training gene data file")
    parser.add_argument("--train_protein_file", type=str, default=str(EXAMPLE_DATA_DIR / "pbmc_protein_train.h5ad"), help="Path to training protein data file")
    parser.add_argument("--test_gene_file", type=str, default=str(EXAMPLE_DATA_DIR / "pbmc_gene_test.h5ad"), help="Path to test gene data file")
    parser.add_argument("--test_protein_file", type=str, default=str(EXAMPLE_DATA_DIR / "pbmc_protein_test.h5ad"), help="Path to test protein data file")
    parser.add_argument("--save_dir", type=str, default=str(PROJECT_ROOT / "results" / "cell_type_annotation"), help="Directory to save results")
    parser.add_argument("--load_model", type=str, default=str(DEFAULT_MODEL_DIR), help="Path to load pre-trained model")
    parser.add_argument("--epochs", type=int, default=40, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=26, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    add_subcellular_location_arguments(parser)
    args = parser.parse_args()
    if not args.load_model:
        parser.error(
            "--load_model is required because the cell-type annotation entry "
            "point fine-tunes a pre-trained RNA-protein model"
        )
    set_seed(args.seed)

    save_dir = Path(args.save_dir).expanduser().resolve()
    if args.load_model is not None:
        source_model_dir = Path(args.load_model).expanduser().resolve()
        if save_dir == source_model_dir:
            parser.error(
                "--save_dir must differ from --load_model so source checkpoint "
                "artifacts are not overwritten"
            )
    save_dir.mkdir(parents=True, exist_ok=True)
    args.save_dir = str(save_dir)

    location_annotation_file = resolve_location_annotation_file(
        args.subcellular_location_file,
        args.load_model,
    )
    if location_annotation_file is None:
        ensure_location_artifacts_absent(save_dir)

    vocab_temp = read_json_file(TOKEN_DIR / "vocab.json")
    human_mouse_align = read_pickle_file(TOKEN_DIR / "human_mouse_align.pickle")
    adt_token_dict = read_pickle_file(TOKEN_DIR / "csp_token_dict.pickle")
    adt_align_dict = read_pickle_file(TOKEN_DIR / "csp_align_dict.pickle")

    hyperparameter_defaults = dict(
        seed=args.seed,
        dataset_name="ms",
        do_train=True,
        load_model=args.load_model,
        mask_ratio=0.0,
        epochs=args.epochs,
        n_bins=51,
        MVC=False,
        ecs_thres=0.0,
        dab_weight=1.0,
        lr=args.lr,
        batch_size=args.batch_size,
        layer_size=512,
        nlayers=12,
        nhead=8,
        dropout=0.2,
        schedule_ratio=0.9,
        save_eval_interval=5,
        fast_transformer=True,
        pre_norm=False,
        amp=True,
        include_zero_gene=False,
        freeze=False,
        DSBN=False,
        use_mod=True,
    )

    config = Config(hyperparameter_defaults)
    pad_token = "<pad>"
    special_tokens = [pad_token, "<cls>", "<eoc>"]
    mask_ratio = config.mask_ratio
    include_zero_gene = config.include_zero_gene
    max_seq_len = 3001
    n_bins = config.n_bins
    input_style = "binned"
    MLM = False
    CLS = False
    ADV = False
    CCE = False
    MVC = config.MVC
    ECS = config.ecs_thres > 0
    DAB = False
    INPUT_BATCH_LABELS = False
    input_emb_style = "continuous"
    cell_emb_style = "cls"
    mvc_decoder_style = "inner product"
    ecs_threshold = config.ecs_thres
    dab_weight = config.dab_weight
    explicit_zero_prob = MLM and include_zero_gene
    do_sample_in_train = False and explicit_zero_prob
    per_seq_batch_sample = False
    log_interval = 100
    save_eval_interval = config.save_eval_interval

    if input_emb_style == "category":
        mask_value = n_bins + 1
        pad_value = n_bins
        n_input_bins = n_bins + 2
    else:
        mask_value = -1
        pad_value = -2
        n_input_bins = n_bins

    print(f"save to {save_dir}")

    if config.load_model:
        model_dir = Path(config.load_model)
        model_config_file = model_dir / "args.json"
        model_file = find_model_checkpoint(model_dir)
        vocab_file = model_dir / "vocab.json"
        vocab = GeneVocab.from_file(vocab_file)
        for s in special_tokens:
            if s not in vocab:
                vocab.append_token(s)
        with open(model_config_file, "r") as f:
            model_configs = json.load(f)
        embsize = model_configs["embsize"]
        nhead = model_configs["nheads"]
        d_hid = model_configs["d_hid"]
        nlayers = model_configs["nlayers"]
        n_layers_cls = model_configs["n_layers_cls"]
    else:
        vocab = None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ntokens = len(vocab) if vocab else 0
    model = TransformerModel(
        ntokens,
        embsize,
        nhead,
        d_hid,
        nlayers,
        nlayers_cls=n_layers_cls,
        n_cls=1 if CLS else 1,
        vocab=vocab,
        dropout=config.dropout,
        pad_token=pad_token,
        pad_value=pad_value,
        do_mvc=MVC,
        do_dab=DAB,
        use_batch_labels=INPUT_BATCH_LABELS,
        num_batch_labels=1,
        domain_spec_batchnorm=config.DSBN,
        input_emb_style=input_emb_style,
        n_input_bins=n_input_bins,
        cell_emb_style=cell_emb_style,
        mvc_decoder_style=mvc_decoder_style,
        ecs_threshold=ecs_threshold,
        explicit_zero_prob=explicit_zero_prob,
        use_fast_transformer=config.fast_transformer,
        fast_transformer_backend="flash",
        pre_norm=config.pre_norm,
    )
    adt_model = BLIP_Pretrain(num_tokens2=387, adt_max_seq_len=387)
    location_artifacts = None
    if location_annotation_file is not None:
        location_artifacts = configure_model_location_embeddings(
            location_annotation_file,
            gene_model=model,
            gene_vocabulary=vocab,
            protein_model=adt_model,
            protein_vocabulary=adt_token_dict,
            fusion_scale=args.location_embedding_scale,
            init_std=args.location_init_std,
            max_locations_per_feature=args.max_locations_per_feature,
        )

    checkpoint = None
    if config.load_model:
        checkpoint = torch.load(model_file, map_location=device)
        restoring_celltype_checkpoint = checkpoint_contains_component(
            checkpoint, "celltype_head"
        )
        load_component_state_dict(
            model,
            checkpoint,
            "rna_model",
            allow_partial=not restoring_celltype_checkpoint,
            allow_legacy_location=args.subcellular_location_file is not None,
        )
        if checkpoint_contains_component(checkpoint, "adt_model"):
            load_component_state_dict(
                adt_model,
                checkpoint,
                "adt_model",
                allow_partial=not restoring_celltype_checkpoint,
                allow_legacy_location=args.subcellular_location_file is not None,
            )
        elif restoring_celltype_checkpoint:
            raise RuntimeError(
                "Cell-type checkpoint contains a trained classification head "
                "but no ADT backbone"
            )
        else:
            print("Checkpoint has no ADT component; initializing the ADT model from scratch")
        print(f"Loaded model from {model_file}")

    save_model_metadata(
        save_dir,
        vocab,
        {
            "embsize": embsize,
            "nheads": nhead,
            "d_hid": d_hid,
            "nlayers": nlayers,
            "n_layers_cls": n_layers_cls,
        },
    )

    if location_artifacts is not None:
        annotations, location_indices = location_artifacts
        save_location_artifacts(
            annotations,
            location_indices,
            save_dir,
            fusion_scale=args.location_embedding_scale,
            init_std=args.location_init_std,
        )

    adata = sc.read_h5ad(args.train_gene_file)
    adata_protein = sc.read_h5ad(args.train_protein_file)
    adata, adata_protein = our_step_preporcess(adata, adata_protein, args.species)
    adata.var.set_index(adata.var.index, inplace=True)
    adata.var["gene_name"] = adata.var.index.tolist()
    adata_protein.var["gene_name"] = adata_protein.var.index.tolist()
    adata.var["id_in_vocab"] = [1 if gene in vocab else -1 for gene in adata.var["gene_name"]]
    gene_ids_in_vocab = np.array(adata.var["id_in_vocab"])
    print(f"match {np.sum(gene_ids_in_vocab >= 0)}/{len(gene_ids_in_vocab)} genes in vocabulary of size {len(vocab)}.")
    adata = adata[:, adata.var["id_in_vocab"] >= 0]
    if adata.obs["celltype.l2"].isna().any():
        raise ValueError("Training data contains missing celltype.l2 labels")
    train_celltypes = pd.Categorical(
        adata.obs["celltype.l2"]
    ).remove_unused_categories()
    celltype_categories = list(train_celltypes.categories)
    celltype_id_labels = train_celltypes.codes
    num_types = len(celltype_categories)
    write_json_artifact(
        save_dir / "cell_types.json",
        {"cell_types": [str(value) for value in celltype_categories]},
    )
    adata.obs["celltype_id"] = celltype_id_labels
    celltypes_labels = np.array(adata.obs["celltype_id"].tolist())
    preprocessor = Preprocessor(
        use_key="X",
        filter_gene_by_counts=False,
        filter_cell_by_counts=False,
        normalize_total=True,
        result_normed_key="X_normed",
        log1p=True,
        result_log1p_key="X_log1p",
        subset_hvg=False,
        hvg_flavor="seurat_v3",
        binning=n_bins,
        result_binned_key="X_binned",
    )
    preprocessor(adata, batch_key=None)
    all_counts = adata.layers["X_binned"].A if sp.issparse(adata.layers["X_binned"]) else adata.layers["X_binned"]
    genes = adata.var["gene_name"].tolist()
    train_data = all_counts
    if config.load_model is None:
        vocab = Vocab(VocabPybind(genes + special_tokens, None))
    vocab.set_default_index(vocab["<pad>"])
    gene_ids = np.array(vocab(genes), dtype=int)
    tokenized_train = tokenize_and_pad_batch(
        train_data,
        gene_ids,
        max_len=max_seq_len,
        vocab=vocab,
        pad_token=pad_token,
        pad_value=pad_value,
        append_cls=True,
        include_zero_gene=include_zero_gene,
    )
    print(f"train set number of samples: {tokenized_train['genes'].shape[0]}, \n\t feature length: {tokenized_train['genes'].shape[1]}")
    if args.species == "human":
        train_data_pt = prepare_data_human(tokenized_train, adata_protein, celltypes_labels, mask_ratio, mask_value, pad_value)
    elif args.species == "mouse":
        train_data_pt = prepare_data_mouse(tokenized_train, adata_protein, celltypes_labels, mask_ratio, mask_value, pad_value)
    train_loader = prepare_dataloader(
        train_data_pt,
        batch_size=config.batch_size,
        shuffle=False,
        intra_domain_shuffle=True,
        drop_last=False,
    )

    adata = sc.read_h5ad(args.test_gene_file)
    adata_protein = sc.read_h5ad(args.test_protein_file)
    adata, adata_protein = our_step_preporcess(adata, adata_protein, args.species)
    adata.var.set_index(adata.var.index, inplace=True)
    adata.var["gene_name"] = adata.var.index.tolist()
    adata_protein.var["gene_name"] = adata_protein.var.index.tolist()
    adata.var["id_in_vocab"] = [1 if gene in vocab else -1 for gene in adata.var["gene_name"]]
    gene_ids_in_vocab = np.array(adata.var["id_in_vocab"])
    print(f"match {np.sum(gene_ids_in_vocab >= 0)}/{len(gene_ids_in_vocab)} genes in vocabulary of size {len(vocab)}.")
    adata = adata[:, adata.var["id_in_vocab"] >= 0]
    if adata.obs["celltype.l2"].isna().any():
        raise ValueError("Test data contains missing celltype.l2 labels")
    test_celltypes = pd.Categorical(
        adata.obs["celltype.l2"], categories=celltype_categories
    )
    celltype_id_labels = test_celltypes.codes
    if np.any(celltype_id_labels < 0):
        unknown_celltypes = sorted(
            {str(value) for value in adata.obs["celltype.l2"][celltype_id_labels < 0]}
        )
        raise ValueError(
            "Test data contains cell types absent from the training labels: "
            + ", ".join(unknown_celltypes)
        )
    adata.obs["celltype_id"] = celltype_id_labels
    celltypes_labels = np.array(adata.obs["celltype_id"].tolist())
    preprocessor(adata, batch_key=None)
    all_counts = adata.layers["X_binned"].A if sp.issparse(adata.layers["X_binned"]) else adata.layers["X_binned"]
    genes = adata.var["gene_name"].tolist()
    train_data = all_counts
    if config.load_model is None:
        vocab = Vocab(VocabPybind(genes + special_tokens, None))
    vocab.set_default_index(vocab["<pad>"])
    gene_ids = np.array(vocab(genes), dtype=int)
    tokenized_train = tokenize_and_pad_batch(
        train_data,
        gene_ids,
        max_len=max_seq_len,
        vocab=vocab,
        pad_token=pad_token,
        pad_value=pad_value,
        append_cls=True,
        include_zero_gene=include_zero_gene,
    )
    print(f"test set number of samples: {tokenized_train['genes'].shape[0]}, \n\t feature length: {tokenized_train['genes'].shape[1]}")
    if args.species == "human":
        train_data_pt = prepare_data_human(tokenized_train, adata_protein, celltypes_labels, mask_ratio, mask_value, pad_value)
    elif args.species == "mouse":
        train_data_pt = prepare_data_mouse(tokenized_train, adata_protein, celltypes_labels, mask_ratio, mask_value, pad_value)
    test_loader = prepare_dataloader(
        train_data_pt,
        batch_size=config.batch_size,
        shuffle=False,
        intra_domain_shuffle=True,
        drop_last=False,
    )

    celltype_mlp = Identity_Celltype(
        in_dim=adt_model.adt_model.token_emb.embedding_dim,
        dropout=0.0,
        h_dim=256,
        out_dim=num_types,
    )
    if checkpoint is not None and checkpoint_contains_component(
        checkpoint, "celltype_head"
    ):
        source_labels_file = model_dir / "cell_types.json"
        if not source_labels_file.is_file():
            raise FileNotFoundError(
                "Checkpoint contains a cell-type head but cell_types.json is "
                f"missing from {model_dir}"
            )
        source_labels = read_json_file(source_labels_file).get("cell_types")
        current_labels = [str(value) for value in celltype_categories]
        if source_labels != current_labels:
            raise ValueError(
                "Checkpoint cell_types.json does not match the current training "
                "label order"
            )
        load_component_state_dict(
            celltype_mlp, checkpoint, "celltype_head", allow_partial=False
        )

    model = CombinedModel(model, adt_model, celltype_mlp)
    model.to(device)

    criterion_cls = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.lr,
        eps=1e-4 if config.amp else 1e-8,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, 1, gamma=config.schedule_ratio
    )
    scaler = torch.cuda.amp.GradScaler(enabled=config.amp)

    for epoch in range(1, config.epochs + 1):
        if config.do_train:
            train(model, loader=train_loader)
            predictions, embs = test(model, loader=test_loader)
            name = f"{save_dir}/{epoch}finetune_model.pt"
            state_dict = model.state_dict()
            torch.save(state_dict, name)
            torch.save(state_dict, save_dir / "model.pt")
            name = f"{save_dir}/{epoch}predictions.npy"
            np.save(name, predictions)
            name = f"{save_dir}/{epoch}embs.pt"
            torch.save([emb.cpu() for emb in embs], name)
            scheduler.step()
