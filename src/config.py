"""Shared paths and reproducibility settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("NORMAL", "PNEUMONIA")
IMAGE_SIZE = (150, 150)
SEED = 42


def default_data_dir():
    """Prefer the bundled sibling dataset, then the standard data location."""
    candidates = (ROOT.parent / "chest_xray", ROOT / "data" / "chest_xray")
    return next((path for path in candidates if all((path / s).is_dir()
                 for s in ("train", "val", "test"))), candidates[1])
