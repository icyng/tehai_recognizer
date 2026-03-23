import sys
from pathlib import Path

def add_src_to_path() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
