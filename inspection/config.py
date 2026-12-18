"""Load the project configuration.

All tunable settings live in one JSON file (configs/default.json) so that the
exact preprocessing, model settings and cutoff rules can be frozen and copied
into every saved model.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.json"


def load_config(path: str | Path | None = None) -> dict:
    """Read the JSON config. Relative paths inside it are resolved later, from the repo root."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve(path_str: str | Path) -> Path:
    """Turn a config path (relative to the repository root) into an absolute path."""
    p = Path(path_str)
    return p if p.is_absolute() else PROJECT_ROOT / p


def settings_hash(settings: dict) -> str:
    """Short, stable fingerprint of a settings dict. Used as the detector version."""
    blob = json.dumps(settings, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:8]
