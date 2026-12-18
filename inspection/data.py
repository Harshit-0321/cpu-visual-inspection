"""Find MVTec AD images on disk, read them safely and build reproducible splits."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}
SYNTHETIC_MARKER = "SYNTHETIC_DATA.txt"


class ImageReadError(ValueError):
    """Raised when bytes or a file cannot be decoded as an image."""


def decode_image_bytes(data: bytes) -> np.ndarray:
    """Decode raw file bytes into a 3-channel BGR uint8 image, or raise ImageReadError."""
    if not data:
        raise ImageReadError("The file is empty.")
    buf = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)  # always returns 3 channels (or None)
    if img is None or img.size == 0:
        raise ImageReadError("The file could not be decoded as an image (PNG, JPEG or BMP expected).")
    return img


def read_image(path: str | Path) -> np.ndarray:
    """Read an image from disk. np.fromfile + imdecode also works with non-ASCII Windows paths."""
    path = Path(path)
    if not path.is_file():
        raise ImageReadError(f"File not found: {path}")
    return decode_image_bytes(np.fromfile(str(path), dtype=np.uint8).tobytes())


def read_mask(path: str | Path | None, shape: tuple[int, int]) -> np.ndarray:
    """Read a ground-truth mask as bool. Good images have no mask, so return all False."""
    if path is None or (isinstance(path, float) and np.isnan(path)) or str(path) == "":
        return np.zeros(shape, dtype=bool)
    m = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise ImageReadError(f"Could not read mask: {path}")
    return m > 127


def data_source(data_root: str | Path) -> str:
    """'synthetic' if the folder was made by our generator, else 'mvtec_ad'."""
    return "synthetic" if (Path(data_root) / SYNTHETIC_MARKER).exists() else "mvtec_ad"


@dataclass
class Record:
    image_id: str          # e.g. "test/crack/003"
    relpath: str           # path relative to the category folder, forward slashes
    source_split: str      # "train" or "test" (the official MVTec split)
    defect_type: str       # "good" or a defect folder name
    mask_relpath: str      # "" for good images


def category_dir(data_root: str | Path, category: str) -> Path:
    root = Path(data_root)
    # Accept either the MVTec root (containing capsule/) or the capsule folder itself.
    if (root / category / "train").is_dir():
        return root / category
    if (root / "train").is_dir() and root.name == category:
        return root
    raise FileNotFoundError(
        f"Could not find '{category}/train' under {root}. "
        "Pass --data-root pointing at the folder that contains the 'capsule' folder."
    )


def _images_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def discover(data_root: str | Path, category: str = "capsule") -> list[Record]:
    """List every image in train/ and test/ by walking the folders (nothing is hard-coded)."""
    cdir = category_dir(data_root, category)
    records: list[Record] = []
    for split in ("train", "test"):
        split_dir = cdir / split
        if not split_dir.is_dir():
            continue
        for cls_dir in sorted(d for d in split_dir.iterdir() if d.is_dir()):
            for img in _images_in(cls_dir):
                mask_rel = ""
                if cls_dir.name != "good":
                    mask = cdir / "ground_truth" / cls_dir.name / f"{img.stem}_mask.png"
                    mask_rel = mask.relative_to(cdir).as_posix() if mask.exists() else ""
                records.append(
                    Record(
                        image_id=f"{split}/{cls_dir.name}/{img.stem}",
                        relpath=img.relative_to(cdir).as_posix(),
                        source_split=split,
                        defect_type=cls_dir.name,
                        mask_relpath=mask_rel,
                    )
                )
    return records


def make_splits(records: list[Record], seed: int = 42, val_fraction: float = 0.2) -> pd.DataFrame:
    """80/20 fit/validation split of train/good (seeded). Official test images keep subset='test'."""
    df = pd.DataFrame([r.__dict__ for r in records])
    df["is_anomalous"] = (df["defect_type"] != "good").astype(int)
    df["subset"] = "test"

    train_idx = df.index[(df["source_split"] == "train") & (df["defect_type"] == "good")]
    train_idx = np.array(sorted(train_idx, key=lambda i: df.at[i, "relpath"]))  # stable order
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(train_idx)
    n_val = int(round(val_fraction * len(shuffled)))
    df.loc[shuffled[:n_val], "subset"] = "val"
    df.loc[shuffled[n_val:], "subset"] = "fit"
    # Any non-good image in train/ (not expected in MVTec) is excluded from fitting.
    df.loc[(df["source_split"] == "train") & (df["defect_type"] != "good"), "subset"] = "excluded"
    cols = ["image_id", "subset", "source_split", "defect_type", "is_anomalous", "relpath", "mask_relpath"]
    return df[cols].sort_values(["subset", "image_id"]).reset_index(drop=True)


def load_splits(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False)
    return df


def paths_for(df: pd.DataFrame, data_root: str | Path, category: str, subset: str) -> list[Path]:
    cdir = category_dir(data_root, category)
    return [cdir / p for p in df.loc[df["subset"] == subset, "relpath"]]
