#!/usr/bin/env python3
"""Write the colored target frames of one dataset / protocol / matcher as images.

    python scripts/render.py --dataset pbc_real --protocol kall --matcher none
    python scripts/render.py --dataset pbc_real --protocol kall --matcher none --arms Iroha-Momiji --scenes dog

A prediction (work/predictions/.../<frame>.npz) holds one color per region: `native_ids`, the region
ids of seg/<frame>.png, and `rgba`, the predicted color of each.  This script fills every region of
the frame with its color and writes

    <work>/images/<dataset>/<protocol>/<matcher>/<arm>/<scene>/<frame:04d>.png

in the format of the dataset's gt/ images (RGBA): the lines of line/ on the line pixels, the predicted
color in every region, and the region outside the character transparent.  Only target frames have a
prediction (the reference frames are the painted gt/ frames).  Target colors are never read here.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from iroha import config, data, protocols  # noqa: E402


def paint(frame: data.Frame, rgba: np.ndarray) -> np.ndarray:
    """H x W x 4 image of a frame from the colors of its retained regions (one row per region)."""
    colors = np.tile(np.asarray(data.BACKGROUND, np.uint8), (len(frame.native_ids), 1))
    colors[frame.retained] = rgba
    image = frame.rgba.copy()                    # the line art; kept on the line pixels
    inside = frame.region_map >= 0
    image[inside] = colors[frame.region_map[inside]]
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--protocol", required=True, choices=protocols.PROTOCOLS)
    parser.add_argument("--matcher", required=True)
    parser.add_argument("--arms", nargs="*", help="default: every arm that has predictions")
    parser.add_argument("--scenes", nargs="*", help="only these scenes (default: all)")
    parser.add_argument("--out", type=Path, help="output folder (default: <work>/images/<dataset>/<protocol>/<matcher>)")
    args = parser.parse_args()
    root, clip_length = config.dataset(args.dataset)
    base = config.WORK / "predictions" / args.dataset / args.protocol / args.matcher
    present = sorted(p.name for p in base.iterdir() if p.is_dir()) if base.is_dir() else []
    if not present:
        raise SystemExit(f"no predictions under {base}: run scripts/run_iroha.py (or scripts/reproduce.sh) for this "
                         f"dataset, protocol and matcher first, with the same IROHA_WORK")
    arms = args.arms or present
    unknown = [arm for arm in arms if arm not in present]
    if unknown:
        raise SystemExit(f"no predictions for {unknown} under {base} (arms with predictions: {present})")
    out = args.out or config.WORK / "images" / args.dataset / args.protocol / args.matcher
    clips = [clip for clip in data.list_clips(root, clip_length) if not args.scenes or clip.scene in args.scenes]
    if not clips:
        raise SystemExit(f"no scene of {args.dataset} is named {args.scenes}")
    written = 0
    for clip in clips:
        for _, targets in protocols.groups(len(clip.frames), args.protocol):
            for position in targets:
                number = clip.frames[position]
                frame = data.read_frame(root, clip.scene, number)
                for arm in arms:
                    path = config.frame_file("predictions", args.dataset, args.protocol, args.matcher, arm, scene=clip.scene, frame=number)
                    rgba = config.load_rows(path, frame.native_ids[frame.retained], "rgba")
                    target = out / arm / clip.scene / f"{number:04d}.png"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(paint(frame, rgba), "RGBA").save(target)
                    written += 1
        print(f"{clip.name}: done ({written} images)", flush=True)
    print(f"{written} images under {out}")


if __name__ == "__main__":
    main()
