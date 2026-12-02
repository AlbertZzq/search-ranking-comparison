from pathlib import Path
import os
import sys
from importlib.util import find_spec

ROOT = Path(__file__).resolve().parent
if find_spec("matplotlib") is None and (ROOT / "packages").exists():
    sys.path.insert(0, str(ROOT / "packages"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
from src.semantic_experiment import run_experiment

if __name__ == "__main__":
    run_experiment(ROOT)
