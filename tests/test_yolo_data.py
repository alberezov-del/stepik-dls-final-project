from pathlib import Path

import yaml

from dls_fracture_detection.yolo_data import ultralytics_data_yaml


def test_ultralytics_data_yaml_resolves_relative_path(tmp_path: Path) -> None:
    data_yaml = tmp_path / "dataset" / "data.yaml"
    data_yaml.parent.mkdir()
    data_yaml.write_text(
        "path: ../raw/example\n"
        "train: train/images\n"
        "val: valid/images\n"
        "names: [fracture]\n",
        encoding="utf-8",
    )

    with ultralytics_data_yaml(data_yaml) as normalized_path:
        config = yaml.safe_load(normalized_path.read_text(encoding="utf-8"))

    assert config["path"] == str((tmp_path / "raw" / "example").resolve())
    assert config["train"] == "train/images"
    assert config["val"] == "valid/images"
