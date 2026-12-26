"""Inspect the original split layout without moving any images."""
import hashlib
from pathlib import Path

from .config import CLASSES

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def scan_dataset(data_dir):
    """Return records with path, split and numeric label in deterministic order."""
    root = Path(data_dir).resolve()
    records = []
    for split in ("train", "val", "test"):
        for label, name in enumerate(CLASSES):
            folder = root / split / name
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing dataset folder: {folder}")
            paths = sorted(p for p in folder.rglob("*")
                           if p.is_file() and p.suffix.lower() in EXTENSIONS
                           and not p.name.startswith("."))
            if not paths:
                raise ValueError(f"No supported images in {folder}")
            records.extend({"path": p, "split": split, "label": label}
                           for p in paths)
    return records


def distribution(records):
    """Return a table of counts using the fixed class ordering."""
    import pandas as pd
    frame = pd.DataFrame(records)
    counts = pd.crosstab(frame["split"], frame["label"])
    return counts.reindex(index=["train", "val", "test"], columns=[0, 1],
                          fill_value=0).rename(columns=dict(enumerate(CLASSES)))


def cross_split_duplicates(records):
    """Find byte-identical files across splits. This cannot detect patient overlap."""
    seen = {}
    collisions = []
    for record in records:
        digest = hashlib.sha256()
        with record["path"].open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        key = digest.digest()
        previous = seen.setdefault(key, record)
        if previous["split"] != record["split"]:
            collisions.append((previous["path"], record["path"]))
    return collisions


def assert_no_cross_split_duplicates(records):
    """Stop training if exact cross-split duplicates are found."""
    duplicates = cross_split_duplicates(records)
    if duplicates:
        raise ValueError(f"Found {len(duplicates)} cross-split duplicate(s), e.g. "
                         f"{duplicates[0]}. Resolve leakage before training.")
