from pathlib import Path

from train_ssd_vla import SOFT_FEEDBACK, load_config, training_objective


ROOT = Path(__file__).resolve().parents[2]


def test_example_training_config_resolves_environment_paths(monkeypatch):
    monkeypatch.setenv("DREAM_VLX_ROOT", "/opt/dream-vlx")
    monkeypatch.setenv("DREAM_VL_CHECKPOINT", "/models/dream-vl-7b")
    monkeypatch.setenv("SSD_VLA_DATA_ROOT", "/datasets/ssd-vla")
    monkeypatch.setenv("SSD_VLA_DATASET_NAME", "verified_rlds")
    monkeypatch.setenv("SSD_VLA_OUTPUT_ROOT", "/runs/ssd-vla")

    config = load_config(ROOT / "examples/ssd_vla_training.yaml")

    assert config["backbone_config"]["root"] == "/opt/dream-vlx/vla"
    assert config["backbone_config"]["checkpoint"] == "/models/dream-vl-7b"
    assert config["rlds"] == {"dataset_name": "verified_rlds", "root": "/datasets/ssd-vla"}
    assert config["method_config"]["statistics_path"] == "/datasets/ssd-vla/train_statistics.json"
    assert config["method_config"]["manifest_path"] == "/datasets/ssd-vla/split_manifest.json"
    assert config["training"]["run_root"] == "/runs/ssd-vla/ssd_vla_example/seed42"
    assert training_objective(config) == SOFT_FEEDBACK
