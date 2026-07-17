from pathlib import Path

import yaml
from easydict import EasyDict as BaseEasyDict


_CONFIG_DIR = Path(__file__).resolve().parent


class EasyDict(BaseEasyDict):
    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return None


def get_config(config_name):
    with _get_config_path("base").open("r", encoding="utf-8") as f:
        base_config = yaml.safe_load(f)
    base_config = EasyDict(base_config)

    with _get_config_path(config_name).open("r", encoding="utf-8") as f:
        job_config = yaml.safe_load(f)
    job_config = EasyDict(job_config)

    base_config.update(job_config)
    return base_config


def _get_config_path(config_name):
    if not isinstance(config_name, str) or not config_name or config_name.endswith(".yaml"):
        raise ValueError("Config name must be a non-empty path relative to configs/ without .yaml.")

    config_path = (_CONFIG_DIR / f"{config_name}.yaml").resolve()
    try:
        config_path.relative_to(_CONFIG_DIR)
    except ValueError as error:
        raise ValueError("Config name must not escape the configs directory.") from error

    if not config_path.is_file():
        raise FileNotFoundError(f"Config does not exist: {config_path}")
    return config_path
