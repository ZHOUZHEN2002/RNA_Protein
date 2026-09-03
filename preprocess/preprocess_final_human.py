import scanpy as sc, numpy as np, pandas as pd, anndata as ad
import pickle as pkl
import muon as mu
import json,scipy,sys
import scipy.sparse as sp
from argparse import ArgumentParser
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOKEN_DICT_DIR = PROJECT_ROOT / "token_dict"

# Function to read JSON files
def read_json_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
    return data

vocab_temp = read_json_file(TOKEN_DICT_DIR / "vocab.json")

with (TOKEN_DICT_DIR / "human_mouse_align.pickle").open("rb") as fp:
    human_mouse_align = pkl.load(fp)
with (TOKEN_DICT_DIR / "csp_token_dict.pickle").open("rb") as fp:
    csp_token_dict = pkl.load(fp)
with (TOKEN_DICT_DIR / "csp_align_dict.pickle").open("rb") as fp:
    csp_align_dict = pkl.load(fp)

def preprocss_rna(data, species):
    sc.pp.filter_genes(data, min_counts=20)
    sc.pp.filter_cells(data, min_counts=200)
    sc.pp.normalize_total(data)
    sc.pp.log1p(data)
    if species == "mouse":
        data.var = data.var.rename(index=human_mouse_align)
        data.var_names = data.var.index
    rna_name = data.var.index.tolist()
    common_elements = set(rna_name) & set(vocab_temp.keys())
    print("Number of RNA genes present in both the RNA list and AnnData object:", len(common_elements))
    if len(common_elements) == 0:
        print("No matching genes found, exiting the program.")
        sys.exit()
    return data

def preprocss_adt(data):
    sc.pp.normalize_total(data)
    sc.pp.log1p(data)
    sc.pp.scale(data)
    data.var = data.var.rename(index=csp_align_dict)
    data.var_names = data.var.index
    duplicated_genes = data.var_names.duplicated(keep='first')
    genes_to_keep = ~duplicated_genes
    data = data[:, genes_to_keep]
    gene_name = list(csp_token_dict.keys())
    adt_name = data.var.index.tolist()
    common_elements = set(adt_name) & set(gene_name)
    print("Number of ADT genes present in both the ADT list and AnnData object:", len(common_elements))
    if len(common_elements) == 0:
        print("No matching proteins found, exiting the program.")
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
    if scipy.sparse.issparse(adata.X):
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
    adt_data_pre = preprocss_adt(adata_protein)
    common_obs = rna_data_pre.obs_names.intersection(adt_data_pre.obs_names)
    rna_data_pre = rna_data_pre[common_obs]
    adt_data_pre = adt_data_pre[common_obs]
    return rna_data_pre, adt_data_pre

def parse_args():
    parser = ArgumentParser(description="Preprocess human RNA and protein data.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=PROJECT_ROOT / "rna_protein" / "human",
        help="Directory containing input .h5mu files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "rna_protein" / "human_done",
        help="Directory for processed .h5mu files.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    species = "human"

    for input_path in sorted(args.input_dir.glob("*.h5mu")):
        print(input_path.name)
        a = mu.read_h5mu(input_path)
        adata = a.mod["rna"]
        adata_protein = a.mod["adt"]
        adata, adata_protein = our_step_preporcess(adata, adata_protein, species)
        print(adata)
        print(adata_protein)
        mdata = mu.MuData({"rna": adata, "adt": adata_protein})
        mdata.write_h5mu(args.output_dir / input_path.name, compression="gzip")


if __name__ == "__main__":
    main()
