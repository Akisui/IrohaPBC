"""Reading a dataset in the PaintBucket format.

    <root>/<scene>/line/0000.png   line art, RGBA (alpha > 0 where a line is drawn)
    <root>/<scene>/seg/0000.png    region ids, id = R * 65536 + G * 256 + B (0 = line)
    <root>/<scene>/seg/0000.json   {region id: [R, G, B, A]}, the color of every region
    <root>/<scene>/gt/0000.png     the painted frame (read only by the baselines that need it)

Regions are exactly the ids of seg/*.png with their pixel masks; nothing is re-segmented.
Colors are read for reference frames (as input) and by the scorer (as ground truth), never
for a target frame during inference.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

BLACK, BLUE, RED, OTHER = 1, 2, 3, 4            # line types; 0 = no line
LINE_COLORS = {BLACK: (0, 0, 0), BLUE: (0, 0, 255), RED: (255, 0, 0)}
BACKGROUND = (255, 255, 255, 0)                 # the color given to the region outside the character


@dataclass(frozen=True)
class Clip:
    scene: str                # folder under the dataset root
    name: str                 # scene, or scene/clip_000 when a folder holds several clips
    frames: tuple[int, ...]   # frame numbers in temporal order


@dataclass(frozen=True)
class Frame:
    rgba: np.ndarray          # H x W x 4 uint8, the line art
    region_map: np.ndarray    # H x W int32, row of the pixel's region in native_ids; -1 on lines
    line_map: np.ndarray      # H x W uint8, line type of the pixel (0 = no line)
    native_ids: np.ndarray    # N int32, ascending ids of seg/*.png
    areas: np.ndarray         # N int64, pixels
    bboxes: np.ndarray        # N x 4 int32, x0, y0, x1, y1 (exclusive)
    exterior: np.ndarray      # N bool, the region outside the character (never predicted)

    @property
    def retained(self) -> np.ndarray:
        """Rows of the regions that receive a color."""
        return np.flatnonzero(~self.exterior)


def list_clips(root: str | Path, clip_length: int | None = None) -> list[Clip]:
    """Clips of a dataset.  PBC-Real: one clip per folder (clip_length None).
    PBC-3D: every folder holds consecutive clips of 20 frames (clip_length 20)."""
    clips, root = [], Path(root)
    if (root / "line").is_dir():
        raise SystemExit(f"dataset root {root} is itself one scene folder (it holds line/): set the root of this "
                         f"dataset in datasets.json to its parent folder")
    for scene in sorted(p for p in root.iterdir() if (p / "line").is_dir()):
        if not any((scene / "seg").glob("*.json")):
            raise SystemExit(f"{scene} has no seg/*.json (the colors of the regions): {root} is not a test split in the "
                             f"PaintBucket format (the training split of PBC-3D keeps them in json_color/)")
        frames = sorted(int(p.stem) for p in (scene / "line").glob("*.png"))
        if clip_length is None:
            clips.append(Clip(scene.name, scene.name, tuple(frames)))
        else:
            for start in range(0, len(frames), clip_length):
                clips.append(Clip(scene.name, f"{scene.name}/clip_{start // clip_length:03d}",
                                  tuple(frames[start:start + clip_length])))
    if not clips:
        raise SystemExit(f"no clip found under {root}: the dataset root must be the folder that directly contains the "
                         f"scene folders, each with line/, seg/ and gt/ (for PBC-3D the character folders, e.g. "
                         f"<root>/Bocchi/line/0000.png). Check the root of this dataset in datasets.json.")
    return clips


def line_types(rgba: np.ndarray) -> np.ndarray:
    """Type of every visible line pixel by its exact color: black, blue, red or other."""
    visible = rgba[..., 3] > 0
    types = np.zeros(rgba.shape[:2], np.uint8)
    types[visible] = OTHER
    for code, color in LINE_COLORS.items():
        types[visible & np.all(rgba[..., :3] == color, axis=-1)] = code
    return types


def read_frame(root: str | Path, scene: str, frame: int) -> Frame:
    """Geometry of one frame.  Reads line/ and seg/*.png only: no color enters."""
    base = Path(root) / scene
    with Image.open(base / "line" / f"{frame:04d}.png") as image:
        rgba = np.asarray(image.convert("RGBA"))
    with Image.open(base / "seg" / f"{frame:04d}.png") as image:
        seg = np.asarray(image.convert("RGB")).astype(np.int32)
    native = seg[..., 0] * 65536 + seg[..., 1] * 256 + seg[..., 2]
    if native.shape != rgba.shape[:2]:
        raise ValueError(f"line and seg images differ in size: {base} {frame}")
    native_ids = np.unique(native[native > 0])
    region_map = np.full(native.shape, -1, np.int32)
    region_map[native > 0] = np.searchsorted(native_ids, native[native > 0])
    count = len(native_ids)
    areas = np.bincount(region_map[region_map >= 0], minlength=count).astype(np.int64)
    boxes = ndimage.find_objects(region_map + 1, max_label=count)
    bboxes = np.asarray([(xs.start, ys.start, xs.stop, ys.stop) for ys, xs in boxes], np.int32).reshape(-1, 4)
    # The region outside the character: the largest region that covers a corner of the image
    # (if no region covers a corner, the largest region on the border).
    height, width = native.shape
    corners = {int(region_map[y, x]) for y, x in ((0, 0), (0, width - 1), (height - 1, 0), (height - 1, width - 1))
               if region_map[y, x] >= 0}
    on_border = (bboxes[:, 0] == 0) | (bboxes[:, 1] == 0) | (bboxes[:, 2] == width) | (bboxes[:, 3] == height)
    candidates = corners or set(np.flatnonzero(on_border).tolist())
    exterior = np.zeros(count, bool)
    if candidates:
        exterior[max(candidates, key=lambda i: (areas[i], -i))] = True
    return Frame(rgba, region_map, line_types(rgba), native_ids.astype(np.int32), areas, bboxes, exterior)


def read_colors(root: str | Path, scene: str, frame: int, native_ids: np.ndarray) -> np.ndarray:
    """RGBA color of the given regions from seg/<frame>.json, as N x 4 uint8."""
    labels = json.loads((Path(root) / scene / "seg" / f"{frame:04d}.json").read_text())
    colors = np.asarray([labels[str(int(i))] for i in native_ids], np.int64).reshape(-1, 4)
    if colors.min(initial=0) < 0 or colors.max(initial=0) > 255:
        raise ValueError(f"colors outside 0..255: {scene} {frame}")
    return colors.astype(np.uint8)
