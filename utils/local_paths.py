"""Validated local-path helpers for datasets and model artifacts."""

from pathlib import Path
from urllib.parse import urlsplit


def resolve_local_directory(directory_path, description):
    """Return an existing local directory as an absolute path."""
    directory = _as_local_path(directory_path, description)
    if not directory.is_dir():
        raise FileNotFoundError(f"{description} directory does not exist: {directory}")
    return directory.resolve()


def resolve_local_file(file_path, description):
    """Return an existing local file as an absolute path."""
    file = _as_local_path(file_path, description)
    if not file.is_file():
        raise FileNotFoundError(f"{description} file does not exist: {file}")
    return file.resolve()


def resolve_path_under_root(root_directory, relative_path, description):
    """Resolve a relative local path without allowing it to escape ``root_directory``."""
    root = Path(root_directory).expanduser().resolve()
    path = _as_local_path(relative_path, description)
    if path.is_absolute():
        raise ValueError(f"{description} must be relative to its configured root directory.")

    resolved_path = (root / path).resolve()
    try:
        resolved_path.relative_to(root)
    except ValueError as error:
        raise ValueError(f"{description} escapes its configured root directory.") from error
    return resolved_path


def _as_local_path(path_value, description):
    if not isinstance(path_value, (str, Path)):
        raise TypeError(f"{description} must be a local filesystem path.")

    value = str(path_value).strip()
    if not value:
        raise ValueError(f"{description} must not be empty.")
    if urlsplit(value).scheme:
        raise ValueError(f"{description} must be a local filesystem path, not a URL.")
    return Path(value).expanduser()
