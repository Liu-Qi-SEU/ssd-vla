"""Import the pinned upstream implementation without modifying its source."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import os
import sys
import types

_WORKSPACE_DEFAULT = Path(__file__).resolve().parents[4] / 'external/soft-masked-diffusion-language-models'
ROOT = Path(os.environ.get('SSD_VLA_SOFTMASK_ROOT', _WORKSPACE_DEFAULT)).expanduser().resolve()
COMMIT = '8c3ec65872f6943ad366ffac877a0d6d8cffe29e'


@lru_cache(maxsize=1)
def interfaces():
    required = ROOT / 'coding/train/utils.py'
    if not required.is_file():
        raise FileNotFoundError(
            f"Pinned soft-masking dependency not found at {ROOT}; set SSD_VLA_SOFTMASK_ROOT "
            "to the checkout of the documented upstream revision"
        )
    # Upstream uses absolute `utils` and `components` imports. Isolate those
    # names during loading; do not replace another project's modules globally.
    names = ('utils', 'components', 'components.transparency_head')
    saved = {name: sys.modules.get(name) for name in names}
    modules = {}
    try:
        package = types.ModuleType('components')
        package.__path__ = [str(ROOT / 'coding/train/components')]
        sys.modules['components'] = package
        for name, relative in (
            ('utils', 'utils.py'),
            ('components.transparency_head', 'components/transparency_head.py'),
            ('_dream_official_sm_collator', 'components/data_collator.py'),
            ('_dream_official_sm_trainer', 'components/trainer.py'),
        ):
            location = ROOT / 'coding/train' / relative
            spec = importlib.util.spec_from_file_location(name, location)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            modules[name] = module
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    return (modules['_dream_official_sm_trainer'].dLLMTrainer,
            modules['_dream_official_sm_collator'].dLLMDataCollator,
            modules['_dream_official_sm_collator'].CollatorConfig,
            modules['components.transparency_head'].TransparencyHead,
            modules['components.transparency_head'].get_th_kwargs)
