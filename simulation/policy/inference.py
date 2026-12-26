"""Inference-only adapters for the published ALOHA checkpoints.

Use the pinned Dream projector and the training JPEG/Lanczos/crop pipeline,
without importing the RLDS dataset loaders, simulator or training framework.
"""
from pathlib import Path
from contextlib import redirect_stdout
import io
import runpy

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor

from dream_robotwin.data.pose import packed_robotwin_ee_to_state


EE_KEYS = ('left_ee_pose', 'left_ee_joint_state', 'right_ee_pose', 'right_ee_joint_state')


def state_vector(obs):
    fields = [np.asarray(obs['state'][key]) for key in EE_KEYS]
    if [v.shape for v in fields] != [(7,), (1,), (7,), (1,)]:
        raise ValueError('Expected left/right xyz+wxyz pose and one gripper value per arm')
    return packed_robotwin_ee_to_state(np.concatenate(fields))


def unpack_actions(rows):
    if rows.ndim != 2 or rows.shape[1] != 16:
        raise ValueError('Expected a sequence of 16D dual-arm actions')
    return [dict(zip(EE_KEYS, np.split(row, (7, 8, 15)))) for row in rows]


def normalize_proprio(value, stats):
    lower, upper = np.asarray(stats['min']), np.asarray(stats['max'])
    mask = np.asarray(stats.get('mask', np.ones_like(lower)), dtype=bool)
    scaled = 2 * (value - lower) / np.maximum(upper - lower, 1e-8) - 1
    return np.where(mask, np.where(lower == upper, 0., scaled.clip(-1., 1.)), value)


def prepare_images(images):
    import tensorflow as tf
    # Keep CUDA memory for the policy, including in an existing full TF install.
    with tf.device('/CPU:0'):
        offset = (1 - tf.sqrt(0.9)) / 2
        box = tf.stack([offset, offset, offset + tf.sqrt(0.9), offset + tf.sqrt(0.9)])[None]
        results = []
        for rgb in images:
            if rgb.shape != (224, 224, 3):
                decoded = tf.io.decode_image(tf.image.encode_jpeg(rgb), expand_animations=False)
                scaled = tf.image.resize(decoded, (224, 224), method='lanczos3', antialias=True)
                rgb = tf.cast(tf.clip_by_value(tf.round(scaled), 0, 255), tf.uint8)
            unit = tf.image.convert_image_dtype(tf.convert_to_tensor(rgb), tf.float32)
            crop = tf.image.crop_and_resize(unit[None], box, [0], (224, 224))[0]
            result = tf.image.convert_image_dtype(tf.clip_by_value(crop, 0., 1.), tf.uint8, saturate=True)
            results.append(Image.fromarray(result.numpy()).convert('RGB'))
        return results


def processor(checkpoint):
    return AutoProcessor.from_pretrained(str(checkpoint), trust_remote_code=True, local_files_only=True,
                                         use_fast=False)


def projector_class(dream_root):
    # prismatic.__init__ imports the entire training stack. These two source
    # files are standalone and come from the same pinned Dream-VLX checkout.
    root = Path(dream_root) / 'prismatic'
    # The upstream script prints a guess based on sys.argv; we explicitly
    # select ALOHA regardless of the installer's command line.
    with redirect_stdout(io.StringIO()):
        constants = runpy.run_path(str(root / 'vla/constants.py'))['ALOHA_CONSTANTS']
    if (constants['ACTION_DIM'], constants['NUM_ACTIONS_CHUNK'],
            constants['ACTION_PROPRIO_NORMALIZATION_TYPE'].value) != (14, 25, 'bounds'):
        raise ValueError('Incompatible Dream ALOHA constants')
    return runpy.run_path(str(root / 'models/projectors.py'))['ProprioProjector']


def load_projector(dream_root, checkpoint, hidden, device, dtype):
    projector = projector_class(dream_root)(llm_dim=hidden, proprio_dim=14).to(device=device, dtype=dtype)
    path, = checkpoint.glob('proprio_projector--*_checkpoint.pt')
    state = torch.load(path, weights_only=True, map_location=device)
    projector.load_state_dict({k.removeprefix('module.'): v for k, v in state.items()})
    return projector.eval()


def load_adapter(base, checkpoint, device, dtype, *, fixed_visual_adapter):
    """Load a single saved visual encoder and the policy LoRA weights."""
    import json
    from peft import PeftModel

    lora_path = checkpoint / "lora_adapter"
    adapter_config = json.loads((lora_path / "adapter_config.json").read_text())
    if "visual" in (adapter_config.get("modules_to_save") or []):
        # Match training FP32 visual weights before PEFT loads them;
        # the forward path uses the native CUDA autocast precision.
        base.visual.float()
    model = PeftModel.from_pretrained(base, lora_path, local_files_only=True)
    if fixed_visual_adapter and "visual" in (adapter_config.get("modules_to_save") or []):
        # The standalone server never disables or switches adapters. PEFT also
        # registers a full original_module for that case (~2.5 GiB). Keep only
        # the exact trained encoder that forward() selects, before moving to CUDA.
        from peft.utils.other import ModulesToSaveWrapper

        visual = base.visual
        if (not isinstance(visual, ModulesToSaveWrapper) or visual.disable_adapters
                or visual.active_adapters != [model.active_adapter]):
            raise RuntimeError("Expected one active, saved visual encoder for the fixed policy")
        base.visual = visual.modules_to_save[model.active_adapter]
        del visual
        if device.type == "cuda":
            # CUDA autocast runs these projections in policy precision. Store
            # them that way once; keep normalization and rotary buffers FP32.
            for module in base.visual.modules():
                if isinstance(module, (torch.nn.Linear, torch.nn.Conv3d)):
                    module.to(dtype=dtype)
    return model
