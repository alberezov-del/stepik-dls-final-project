from __future__ import annotations

import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import yaml


def _resolve_relative_to_data_yaml(data_yaml: Path, value: str) -> str:
    path = Path(value)
    if path.is_absolute():
        return str(path)
    return str((data_yaml.parent / path).resolve())


@contextmanager
def ultralytics_data_yaml(data_yaml: Path) -> Iterator[Path]:
    """Yield a temporary YOLO data.yaml whose paths are absolute.

    Ultralytics resolves relative `path:` entries against its global datasets
    directory, while this project keeps data paths relative to the config file.
    """

    config = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    if "path" in config and config["path"]:
        config["path"] = _resolve_relative_to_data_yaml(data_yaml, str(config["path"]))
    else:
        for split in ("train", "val", "valid", "test"):
            value = config.get(split)
            if isinstance(value, str):
                config[split] = _resolve_relative_to_data_yaml(data_yaml, value)
            elif isinstance(value, list):
                config[split] = [
                    _resolve_relative_to_data_yaml(data_yaml, str(item))
                    for item in value
                ]

    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".yaml",
        encoding="utf-8",
        delete=False,
    ) as file:
        yaml.safe_dump(config, file, allow_unicode=True, sort_keys=False)
        temp_path = Path(file.name)

    try:
        yield temp_path
    finally:
        temp_path.unlink(missing_ok=True)
