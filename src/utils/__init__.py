from pathlib import Path
from types import SimpleNamespace

import yaml

from src import paths

_overrides = {}


def _namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{key: _namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_namespace(item) for item in value]
    return value


def get_config(name, *, overrides=True):
    with (paths.CONFIGS / f"{name}.yaml").open() as file:
        config = _namespace(yaml.safe_load(file))
    values = _overrides.get(Path(name).name, {}) if overrides else {}
    for key, value in values.items():
        setattr(config, key, _namespace(value))
    return config


def configure(args):
    _overrides.clear()
    base = get_config("base")
    for key in ("add_geom", "add_embs", "add_visual", "add_eweights", "encoder"):
        setattr(base.FEATURES, key, getattr(args, key))
    base.LOADER.src_data = args.src_data
    _overrides["base"] = vars(base)
    _overrides["train"] = {
        key: value
        for key, value in (
            ("seed", args.seed),
            ("epochs", args.epochs),
            ("lr", args.lr),
            ("mini_batch_size", args.batch_size),
        )
        if value is not None
    }
    model = {
        key: value
        for key, value in (
            ("num_layers", args.layers),
            ("num_heads", args.heads),
            ("dropout", args.dropout),
        )
        if value is not None
    }
    _overrides["model"] = model


def create_folder(folder_path):
    Path(folder_path).mkdir(parents=True, exist_ok=True)


def project_tree():
    for path in (
        paths.DATA,
        paths.RUNS,
        paths.RESULTS,
        paths.TRAIN_SAMPLES,
        paths.TEST_SAMPLES,
        paths.CHECKPOINTS,
    ):
        create_folder(path)
