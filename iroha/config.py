"""Where things are: the datasets (datasets.json) and the working directory (IROHA_WORK).

    <work>/features/<dataset>/<matcher>/<scene>/<frame>.npz     region features X of a matcher
    <work>/views/<dataset>/<view>/<scene>/<frame>.npz           DINOv3 views: global, local, ft
    <work>/assignments/<dataset>/<matcher>/<protocol>/<scene>/<frame>.npz   for a matcher that outputs an
                                                                assignment instead of features (BasicPBC)
    <work>/predictions/<dataset>/<protocol>/<matcher>/<arm>/<scene>/<frame>.npz
    <work>/scores/<dataset>/<protocol>/<matcher>/<arm>.json
    <work>/images/<dataset>/<protocol>/<matcher>/<arm>/<scene>/<frame>.png   the colored frames (scripts/render.py)

Every per-frame file holds `native_ids` (the region ids of seg/*.png, ascending, without the
region outside the character) and one row per id: `features` or `rgba`.  An assignment file holds
`colors` (K x 4, the reference colors) and `mass` (one row per id, K columns: the share of the
region that the matcher assigns to reference regions of each color).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get("IROHA_WORK", REPO / "work")).resolve()


def dataset(name: str) -> tuple[Path, int | None]:
    """(root, clip length) of a dataset declared in datasets.json."""
    path = Path(os.environ.get("IROHA_DATASETS", REPO / "datasets.json"))
    if not path.is_file():
        raise SystemExit(f"{path} is missing: copy datasets.example.json and set the dataset roots")
    entries = json.loads(path.read_text())
    if name not in entries:
        raise SystemExit(f"dataset {name!r} is not declared in {path} (declared: {sorted(entries)})")
    root = Path(entries[name]["root"]).expanduser()
    if not root.is_dir():
        raise SystemExit(f"dataset root does not exist: {root}")
    if "clip_length" not in entries[name]:
        raise SystemExit(f"dataset {name!r} in {path} has no \"clip_length\": 20 for PBC-3D, null for one clip per folder")
    return root, entries[name]["clip_length"]


def frame_file(kind: str, *parts: str, scene: str, frame: int) -> Path:
    return WORK.joinpath(kind, *parts, scene, f"{frame:04d}.npz")


def save_rows(path: Path, native_ids: np.ndarray, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, native_ids=np.asarray(native_ids, np.int32), **arrays)
    temporary.replace(path)


def load_rows(path: Path, native_ids: np.ndarray, field: str) -> np.ndarray:
    """Rows of `field` for exactly the regions `native_ids`, in that order."""
    if not path.is_file():
        raise SystemExit(f"missing {path}: run the step that produces it (see README)")
    with np.load(path, allow_pickle=False) as payload:
        ids, values = payload["native_ids"], payload[field]
    if not np.array_equal(ids, native_ids):
        raise ValueError(f"regions of {path} differ from the regions of the frame")
    return values
