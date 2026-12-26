"""Real-arm checkpoints: portable deployment files and task identity."""

from collections import Counter
from pathlib import Path
import hashlib
import json
import os

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = Path(os.getenv("SSD_VLA_ROOT", ROOT / "data")).expanduser().resolve()
BASE = DATA / "Dream-VL-7B"
BACKEND = ROOT / "third_party/Dream-VLX-SSD/vla"
TASKS = json.loads((HERE / "tasks.json").read_text())
CONTRACT = json.loads((HERE / "contract.json").read_text())


def task_id(value):
    tag = value.lower().removeprefix("t")
    if "t" + tag not in TASKS:
        raise ValueError("任务必须是 T1、T2、T3 或 T4")
    return "t" + tag


def directory(tag, step):
    return DATA / "SSD-VLA-Real" / tag / f"checkpoint-{step}"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def files(step):
    return (
        "soft_feedback.json",
        "split_manifest.json",
        "dataset_statistics.json",
        "train_statistics.json",
        "training_state.json",
        "refinement_config.json",
        "lora_adapter/adapter_model.safetensors",
        "lora_adapter/adapter_config.json",
        f"proprio_projector--{step}_checkpoint.pt",
        "config.json",
        "configuration_dreamvl.py",
        "preprocessor_config.json",
        "processor_config.json",
        "image_processing_dreamvl.py",
        "processing_dreamvl.py",
        "tokenizer_config.json",
        "tokenization_dream.py",
        "merges.txt",
        "vocab.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "chat_template.json",
    )


def check(tag, step, cp, base=BASE, backend=BACKEND):
    if not cp.is_dir():
        raise ValueError(f"缺少真机权重目录 {cp}。请单独拷入该任务权重，或用 --checkpoint 指定。")
    for name in files(step):
        path = cp / name
        if not path.is_file() or path.stat().st_size < (
            1024**2 if name.endswith((".pt", ".safetensors")) else 1
        ):
            raise ValueError(f"文件不存在、不完整或仍是 LFS 指针：{path}")
    if list(cp.glob("proprio_projector--*_checkpoint.pt")) != [
        cp / f"proprio_projector--{step}_checkpoint.pt"
    ]:
        raise ValueError("一个目录只允许一套对应步数的本体投影权重")
    saved = json.loads((cp / "soft_feedback.json").read_text())
    method = saved["method"]
    manifest = json.loads((cp / "split_manifest.json").read_text())
    if json.loads((cp / "training_state.json").read_text())["global_step"] != step:
        raise ValueError("权重步数与 --step 不一致")
    task = TASKS[tag]
    dataset = task["dataset"]
    if (
        method["action_contract"] != CONTRACT
        or method["dataset_name"] != dataset
        or manifest["dataset_name"] != dataset
        or manifest["training_protocol"] != task["protocol"]
    ):
        raise ValueError(f"{tag.upper()} 任务或 Piper X 法兰动作定义不匹配")
    rows = manifest["episodes"]
    if (
        manifest["val"]
        or len(rows) != task["training_size"]
        or len(set(manifest["train"])) != len(rows)
        or Counter(row["id"] for row in rows) != Counter(manifest["train"])
        or Counter(row["task"] for row in rows) != task["prompts"]
    ):
        raise ValueError("训练集划分或任务指令与定稿不一致")
    for path, expected in (
        (cp / "split_manifest.json", method["split_sha256"]),
        (cp / "train_statistics.json", method["statistics_sha256"]),
        (base / "config.json", saved["backbone"]["config_sha256"]),
        (backend / "dreamvla/modeling_dreamvl.py", saved["backend"]["model_sha256"]),
    ):
        if digest(path) != expected:
            raise ValueError(f"文件校验失败：{path}")
    train = json.loads((cp / "train_statistics.json").read_text())
    stats = json.loads((cp / "dataset_statistics.json").read_text())[dataset]
    if (
        train["action_contract"] != CONTRACT
        or train["action"] != method["action_bounds"]
        or any(train[k] != stats[k] for k in ("action_contract", "action", "proprio"))
    ):
        raise ValueError("坐标或归一化统计不匹配")
    capture = manifest["source_capture_metadata"]
    serials = capture["camera_serials"]
    if (
        set(serials) != {"cam1", "cam2", "cam3"}
        or len(set(serials.values())) != 3
        or not all(serials.values())
        or (capture["width"], capture["height"], capture["fps"]) != (640, 480, 15)
        or capture["follower_gripper_range_raw"] != {"follower1": 100000, "follower2": 100000}
    ):
        raise ValueError("训练采集的相机、频率或夹爪量程不匹配")
    return dict(
        task_id=tag,
        step=step,
        dataset=dataset,
        checkpoint=str(cp.resolve()),
        split_sha256=method["split_sha256"],
        camera_serials=serials,
    )


def export(tag, step, cp, output):
    """Export only the files needed to serve a verified checkpoint."""
    import shutil
    import tempfile

    dest = output.resolve() / tag / f"checkpoint-{step}"
    if dest.exists():
        raise ValueError(f"目标已存在，未覆盖：{dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp) / "payload"
        staging.mkdir(mode=0o700)
        checksums = []
        for name in files(step):
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            shutil.copyfile(cp / name, target)
            checksum = digest(target)
            if checksum != digest(cp / name):
                raise ValueError(f"导出文件校验失败：{name}")
            checksums.append(f"{checksum}  {name}\n")
        check(tag, step, staging)
        (staging / "SHA256SUMS").write_text("".join(checksums))
        staging.rename(dest)
    return dest
