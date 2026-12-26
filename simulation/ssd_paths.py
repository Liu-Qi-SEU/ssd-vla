"""Runtime locations; no site-local directories are required."""
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
REPO = PROJECT_DIR.parent
DATA = Path(os.getenv('SSD_VLA_ROOT', REPO / 'data')).expanduser().resolve()


def robotwin_root(repo, override=None):
    root = override or os.getenv('ROBOTWIN_ROOT')
    if root:
        return Path(root).expanduser().resolve()
    candidates = (repo / 'RoboTwin', repo / 'simulation/RoboTwin', repo / 'third_party/comb10-v1/RoboTwin')
    return next((p for p in candidates if (p / 'assets/objects/021_cup/model_data0.json').is_file()),
                next((p for p in candidates if p.is_dir()), candidates[0]))


def check_assets(root):
    import xml.etree.ElementTree as ET
    arm = root / 'assets/embodiments/aloha-agilex'
    cup = root / 'assets/objects/021_cup'
    urdf = arm / 'urdf/arx5_description_isaac.urdf'
    required = [root / 'env_cfg/task_config/_camera_config.yml', arm / 'config.yml', urdf,
                cup / 'model_data0.json', cup / 'collision/base0.glb', cup / 'visual/base0.glb']
    for path in required:
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f'缺少 Comb10 资产：{path}。请运行 bash sim.sh，或检查 ROBOTWIN_ROOT。')
    for mesh in ET.parse(urdf).iter('mesh'):
        path = urdf.parent / mesh.attrib['filename']
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f'缺少机械臂网格：{path}')


ROBOTWIN = robotwin_root(REPO)
SCENES = DATA / 'SSD-VLA-RoboTwin'
OVERLAY = SCENES / 'assets'
RUNS = Path(os.getenv('SSD_VLA_RUNS', REPO / 'outputs')).expanduser().resolve()
