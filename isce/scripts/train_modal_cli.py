"""
CLI wrapper for Modal training. Forwards arguments to `modal run scripts/train_modal.py`.

Usage (after pip install -e .):
    poaf-train-modal
    poaf-train-modal --cohort all
    poaf-train-modal --cohort all --repeat
"""
import subprocess
import sys
from pathlib import Path


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    train_modal = script_dir / "train_modal.py"
    if not train_modal.exists():
        print(f"Error: {train_modal} not found", file=sys.stderr)
        sys.exit(1)
    rc = subprocess.run(
        ["modal", "run", str(train_modal)] + sys.argv[1:],
        cwd=script_dir.parent,
    )
    sys.exit(rc.returncode)
