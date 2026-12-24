"""Runtime locations; no site-local directories are required."""
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
REPO = PROJECT_DIR.parent
DATA = Path(os.getenv('SSD_VLA_ROOT', REPO / 'data')).expanduser().resolve()
ROBOTWIN = Path(os.getenv('ROBOTWIN_ROOT', PROJECT_DIR / 'RoboTwin')).expanduser().resolve()
SCENES = DATA / 'SSD-VLA-RoboTwin'
OVERLAY = SCENES / 'assets'
RUNS = Path(os.getenv('SSD_VLA_RUNS', REPO / 'outputs')).expanduser().resolve()
