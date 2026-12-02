"""Community Cloud entry point for the CPU app and the public sample."""

import os
from pathlib import Path
from runpy import run_path
import sys


root = Path(__file__).resolve().parents[1]
if str(root) not in sys.path:
    sys.path.insert(0, str(root))
os.environ["SIJ_PUBLIC_HOST"] = "1"
os.environ["SIJ_DEVICE"] = "cpu"
run_path(str(root / "app.py"), run_name="__main__")
