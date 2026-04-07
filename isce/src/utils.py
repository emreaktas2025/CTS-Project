"""
Utility functions: seeding, logging, device detection, config serialization.
"""
import json
import logging
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch


def set_seeds(seed: int = 42) -> None:
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Detect best available device."""
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        logging.info(f"Using CUDA: {name}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
        logging.info("Using Apple MPS")
    else:
        dev = torch.device("cpu")
        logging.info("Using CPU")
    return dev


def setup_logging(output_dir: Path, name: str = "poaf") -> logging.Logger:
    """Configure file + console logging."""
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(output_dir / "train.log")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


def save_config(cfg, path: Path) -> None:
    """Serialize config dataclass to JSON."""
    d = asdict(cfg)
    # Convert Path objects to strings
    def convert(obj):
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [convert(v) for v in obj]
        if isinstance(obj, Path):
            return str(obj)
        return obj
    with open(path, "w") as f:
        json.dump(convert(d), f, indent=2)
