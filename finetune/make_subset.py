#!/usr/bin/env python3
"""Build the training and validation data of Momiji from the training split of PaintBucket-Character.

    python finetune/make_subset.py --source <PaintBucket_Char_v2 training split> --out data/pbc_char_ft

From each character we take nine clips of 20 consecutive frames whose first frames are evenly spaced
over the frames of the character, round(linspace(0, n - 20, 9)), 180 frames per character.  The ten
training characters give 1,800 frames (data/pbc_char_ft/train).  Ryo and TheBoss are held out and
select the checkpoint (data/pbc_char_ft/val).  The frames are linked, not copied, in the PaintBucket
layout that iroha.data reads: <out>/<split>/<character>/{line,gt,seg}/NNNN.png and seg/NNNN.json
(from json_color/), numbered 0000-0179, so that clip_length 20 gives the nine clips.  Then declare in
datasets.json

    "pbc_char_ft_train": {"root": "data/pbc_char_ft/train", "clip_length": 20},
    "pbc_char_ft_val":   {"root": "data/pbc_char_ft/val",   "clip_length": 20}
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

TRAIN = ("Abe", "Aj", "BigVegas", "Clarie", "Doozy", "Jackie", "Kaya", "Kita", "Ortiz", "Remy")
VAL = ("Ryo", "TheBoss")
CLIPS, LENGTH = 9, 20


def starts(n: int) -> list[int]:
    return [int(s) for s in np.round(np.linspace(0, n - LENGTH, CLIPS))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="folder that holds one folder per character (line/, gt/, seg/, json_color/)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    source, out = Path(args.source), Path(args.out)
    missing = [c for c in TRAIN + VAL if not (source / c / "line").is_dir()]
    if missing:
        raise SystemExit(f"{source} has no {missing[0]}/line: --source must be the folder that directly holds the twelve training characters")
    selection = {}
    for split, characters in (("train", TRAIN), ("val", VAL)):
        for character in characters:
            frames = sorted(p.stem for p in (source / character / "line").glob("*.png"))
            chosen = [frames[s + i] for s in starts(len(frames)) for i in range(LENGTH)]
            selection[character] = {"split": split, "frames": len(frames), "starts": starts(len(frames))}
            for number, stem in enumerate(chosen):
                for kind, name, ext in (("line", "line", ".png"), ("gt", "gt", ".png"), ("seg", "seg", ".png"), ("json_color", "seg", ".json")):
                    target = out / split / character / name / f"{number:04d}{ext}"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        os.symlink((source / character / kind / f"{stem}{ext}").resolve(), target)
    (out / "selection.json").write_text(json.dumps(selection, indent=1) + "\n")
    n_train = sum(LENGTH * CLIPS for c in TRAIN)
    print(f"{n_train} training frames ({len(TRAIN)} characters), {LENGTH * CLIPS * len(VAL)} validation frames ({', '.join(VAL)}) -> {out}")


if __name__ == "__main__":
    main()
