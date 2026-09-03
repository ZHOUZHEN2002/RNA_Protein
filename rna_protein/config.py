import torch
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

class Config:
    """Configuration class to hold hyperparameters and settings."""
    def __init__(self, defaults):
        for key, value in defaults.items():
            setattr(self, key, value)

hyperparameter_defaults = dict(
    seed=0,
    dataset_name="ms",
    do_train=True,
    load_model=str(PROJECT_ROOT / "pretrained_models" / "base_model"),
    save_dir=str(PROJECT_ROOT / "results" / "pretraining"),
    mask_ratio=0.15,
    epochs=40,
    n_bins=51,
    MVC=False,
    ecs_thres=0.0,
    dab_weight=1.0,
    lr=1e-5,
    batch_size=20,
    layer_size=512,
    nlayers=12,
    nhead=8,
    dropout=0.2,
    schedule_ratio=1,
    save_eval_interval=5,
    fast_transformer=True,
    pre_norm=False,
    amp=True,
    include_zero_gene=False,
    freeze=False,
    DSBN=False,
    use_mod=True,
    subcellular_location_file=None,
    location_embedding_scale=1.0,
    location_init_std=0.0,
    max_locations_per_feature=8,
)
