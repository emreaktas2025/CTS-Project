"""
Download training outputs from the Modal volume to the local output directory.

Run from project root (isce). Uses the volume name from train_modal.py (poaf-data).

Usage:
    python scripts/download_modal_outputs.py              # download all of output/
    python scripts/download_modal_outputs.py --path phase11   # only output/phase11
"""
import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VOLUME_NAME = "poaf-data"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Modal volume outputs locally")
    parser.add_argument(
        "--path",
        default="output",
        help="Remote path on volume (default: output). Use 'output/phase11' for phase11 only.",
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=None,
        help="Local destination (default: project output/ or output/<path basename>)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing files (modal volume get --force)",
    )
    args = parser.parse_args()

    remote = args.path
    if args.local_dir is not None:
        local_dest = args.local_dir.resolve()
    else:
        # Modal creates a dir named like the remote path inside local_dest. So use project root
        # for "output" so we get output/phase11, output/run_*, etc. under PROJECT_ROOT/output.
        if remote == "output":
            local_dest = PROJECT_ROOT
        elif remote.startswith("output/"):
            local_dest = PROJECT_ROOT
        else:
            local_dest = PROJECT_ROOT / "output"

    local_dest.mkdir(parents=True, exist_ok=True)
    cmd = [
        "modal", "volume", "get", VOLUME_NAME, remote, str(local_dest),
    ]
    if args.force:
        cmd.insert(-1, "--force")

    print(f"Downloading Modal volume '{VOLUME_NAME}' {remote!r} -> {local_dest}")
    rc = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if rc.returncode != 0:
        sys.exit(rc.returncode)
    print(f"Done. Outputs saved under {local_dest}")


if __name__ == "__main__":
    main()
