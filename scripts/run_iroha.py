#!/usr/bin/env python3
"""Color the target frames of a dataset with Iroha (CPU only).

    python scripts/run_iroha.py --dataset pbc_real --protocol kall --matcher dacon_v1_1    # an existing matcher X
    python scripts/run_iroha.py --dataset pbc_real --protocol kall --matcher none          # our region matchers Aoba and Momiji

Inputs: the matcher's region features X (baselines/peca/run_peca.py, baselines/dacon/, or the
assignments of baselines/basicpbc/) and, for the arms that use them, the DINOv3 views
(scripts/extract_views.py).  Target colors are never read here.
Arms (iroha/update.py): with a matcher, X and X+Iroha; with --matcher none, our region matchers
Aoba, Iroha-Aoba, Momiji and Iroha-Momiji (Table 1, last rows).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from iroha import config, contacts, data, protocols, update  # noqa: E402


def load_group(root, dataset, matcher, clip, references, targets, views, protocol=None):
    """All regions of the frames of one group as rows, frame after frame.  With `protocol`, the matcher is one
    that outputs assignments: the mass of every target region per reference color is loaded as well."""
    positions = sorted(references + targets)
    features = {name: [] for name in views}
    frame_of, is_reference, ids, colors, assigned = [], [], [], [], []
    source, target, weight, offset = [], [], [], 0
    for position in positions:
        number = clip.frames[position]
        frame = data.read_frame(root, clip.scene, number)
        rows = frame.retained
        native = frame.native_ids[rows]
        for name in views:
            path = (config.frame_file("features", dataset, matcher, scene=clip.scene, frame=number) if name == "x"
                    else config.frame_file("views", dataset, name, scene=clip.scene, frame=number))
            features[name].append(config.load_rows(path, native, "features").astype(np.float32))
        s, t, w = contacts.frame_contacts(frame.region_map, frame.line_map, rows)
        source.append(s + offset); target.append(t + offset); weight.append(w)
        offset += len(rows)
        frame_of.append(np.full(len(rows), position)); ids.append(native)
        is_reference.append(np.full(len(rows), position in references))
        # Colors are read for reference frames only.
        colors.append(data.read_colors(root, clip.scene, number, native) if position in references else None)
        if protocol and position in targets:
            path = config.frame_file("assignments", dataset, matcher, protocol, scene=clip.scene, frame=number)
            with np.load(path, allow_pickle=False) as payload:
                assigned.append((config.load_rows(path, native, "mass"), payload["colors"]))
    return dict(features={name: np.concatenate(parts) for name, parts in features.items()},
                frame=np.concatenate(frame_of), reference=np.concatenate(is_reference), ids=ids, colors=colors, assigned=assigned,
                positions=positions, count=offset,
                contacts=(np.concatenate(source), np.concatenate(target), np.concatenate(weight)))


def palette_of(colors):
    """Colors of the reference regions, numbered in order of first appearance."""
    index, palette, labels = {}, [], []
    for frame_colors in colors:
        if frame_colors is None:
            continue
        for color in map(tuple, frame_colors.tolist()):
            if color not in index:
                index[color] = len(palette); palette.append(color)
            labels.append(index[color])
    return np.asarray(palette, np.uint8), np.asarray(labels, np.int64)


def assignment_scores(assigned, palette, labels):
    """T x R scores from a matcher's assignments: the score of a target region for a reference region is the
    mass the matcher gives to that reference region's color."""
    blocks = []
    for mass, colors in assigned:
        column = {tuple(color): k for k, color in enumerate(colors.tolist())}
        index = np.asarray([column.get(tuple(color), -1) for color in palette[labels].tolist()])
        blocks.append(np.where(index[None, :] >= 0, mass[:, np.maximum(index, 0)], 0.0).astype(np.float32))
    return np.concatenate(blocks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--protocol", required=True, choices=protocols.PROTOCOLS)
    parser.add_argument("--matcher", required=True,
                        help="name of the features under <work>/features/<dataset>/, or none for our region matchers alone")
    parser.add_argument("--arms", nargs="+", choices=list(update.ARMS),
                        help="default: all arms of a matcher, or the arms of our region matchers with --matcher none")
    parser.add_argument("--scenes", nargs="*", help="only these scenes (default: all)")
    args = parser.parse_args()
    backbone_only = args.matcher == "none"
    args.arms = args.arms or list(update.BACKBONE_ARMS if backbone_only else update.MATCHER_ARMS)
    wrong = [arm for arm in args.arms if (arm in update.BACKBONE_ARMS) != backbone_only]
    if wrong:
        raise SystemExit(f"arms {wrong} need {'a matcher' if backbone_only else '--matcher none'}")
    root, clip_length = config.dataset(args.dataset)
    assigns = (config.WORK / "assignments" / args.dataset / args.matcher).is_dir()    # e.g. BasicPBC
    views = sorted({name for arm in args.arms for key in ("views", "links") for name in update.ARMS[arm].get(key, ())}
                   - ({"x"} if assigns else set()))
    started, frames = time.time(), 0
    for clip in data.list_clips(root, clip_length):
        if args.scenes and clip.scene not in args.scenes:
            continue
        for references, targets in protocols.groups(len(clip.frames), args.protocol):
            group = load_group(root, args.dataset, args.matcher, clip, references, targets, views, args.protocol if assigns else None)
            palette, labels = palette_of(group["colors"])
            scores = assignment_scores(group["assigned"], palette, labels) if assigns else None
            matrices = contacts.per_type_matrices(*group["contacts"], group["count"])
            for arm in args.arms:
                predicted = update.run_arm(arm, group["features"], group["frame"], group["reference"], labels, matrices, scores=scores)
                rgba = palette[predicted]
                target_frame = group["frame"][~group["reference"]]
                for position, native in zip(group["positions"], group["ids"]):
                    if position in targets:
                        config.save_rows(config.frame_file("predictions", args.dataset, args.protocol, args.matcher, arm,
                                                           scene=clip.scene, frame=clip.frames[position]),
                                         native, rgba=rgba[target_frame == position])
            frames += len(targets)
        print(f"{clip.name}: done ({frames} target frames, {time.time() - started:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
