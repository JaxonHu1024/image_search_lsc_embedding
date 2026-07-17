"""Security helpers shared by training and evaluation entry points."""

import re
from collections.abc import Mapping
from pathlib import Path

import torch


_SENSITIVE_CONFIG_KEY_PARTS = frozenset(
    {
        "apikey",
        "credential",
        "key",
        "password",
        "passwd",
        "secret",
        "token",
    }
)
_PRIVATE_EXPERIMENT_CONFIG_KEYS = frozenset(
    {
        "data_dir",
        "data_root",
        "dataset_dir",
        "dataset_path",
        "eval_data_root",
        "image_root",
        "output",
        "pretrain",
        "rec",
        "resume_from",
        "root_dir",
        "root_path",
        "train_file",
        "vit_pretrained",
    }
)


def load_checkpoint(checkpoint_path, map_location="cpu"):
    """Load tensor-only checkpoints without executing embedded pickle payloads."""
    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")

    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError as error:
        raise RuntimeError(
            "Secure checkpoint loading requires a PyTorch version with "
            "`torch.load(..., weights_only=True)` support. Upgrade PyTorch "
            "instead of loading an untrusted checkpoint unsafely."
        ) from error


def load_model_state_dict(checkpoint_path, map_location="cpu"):
    """Load model weights from a trusted local checkpoint in supported layouts."""
    checkpoint = load_checkpoint(checkpoint_path, map_location=map_location)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Checkpoint must contain a model state dictionary.")

    for state_key in ("state_dict_backbone", "state_dict_model", "model_state_dict"):
        state_dict = checkpoint.get(state_key)
        if isinstance(state_dict, Mapping):
            return state_dict

    if checkpoint and all(isinstance(key, str) and isinstance(value, torch.Tensor)
                          for key, value in checkpoint.items()):
        return checkpoint

    raise ValueError(
        "Checkpoint does not contain model weights. Expected a plain state "
        "dictionary or one of: state_dict_backbone, state_dict_model, "
        "model_state_dict."
    )


def sanitize_experiment_config(config):
    """Remove credentials and local data locations before external logging."""
    return _sanitize_value(dict(config))


def _sanitize_value(value):
    if isinstance(value, Mapping):
        return {
            key: _sanitize_value(item)
            for key, item in value.items()
            if not _is_private_config_key(str(key))
        }
    if isinstance(value, list):
        return [_sanitize_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_value(item) for item in value)
    return value


def _is_private_config_key(key):
    normalized = key.lower()
    if normalized in _PRIVATE_EXPERIMENT_CONFIG_KEYS:
        return True

    parts = [part for part in re.split(r"[^a-z0-9]+", normalized) if part]
    return any(part in _SENSITIVE_CONFIG_KEY_PARTS for part in parts) or normalized in {
        "apikey",
        "clientsecret",
        "privatekey",
    }
