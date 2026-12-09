#!/usr/bin/env python3
"""Compute the DINOv3 views of every region of a dataset (one GPU; the line art is the only input).

    python scripts/extract_views.py --dataset pbc_real --views global local ft

`global` and `local` need the DINOv3 ViT-L/16 checkpoint; `ft` also needs the LoRA checkpoint
(checkpoints/momiji_lora.pt).  Existing files are kept, so the command can be resumed.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from iroha import config, data, views  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--views", nargs="+", default=["global", "local", "ft"], choices=["global", "local", "ft"])
    parser.add_argument("--dinov3-repo", default=str(config.REPO / "third_party/dinov3"))
    parser.add_argument("--dinov3-weights", default=str(config.REPO / "checkpoints/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"))
    parser.add_argument("--ft-checkpoint", default=str(config.REPO / "checkpoints/momiji_lora.pt"))
    parser.add_argument("--scenes", nargs="*", help="only these scenes (default: all)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root, clip_length = config.dataset(args.dataset)
    device = torch.device(args.device)
    frozen = views.load_dinov3(args.dinov3_repo, args.dinov3_weights, device) if {"global", "local"} & set(args.views) else None
    tuned = views.load_finetuned(args.dinov3_repo, args.dinov3_weights, args.ft_checkpoint, device) if "ft" in args.views else None
    started, done = time.time(), 0
    for clip in data.list_clips(root, clip_length):
        if args.scenes and clip.scene not in args.scenes:
            continue
        for number in clip.frames:
            paths = {name: config.frame_file("views", args.dataset, name, scene=clip.scene, frame=number) for name in args.views}
            if all(path.is_file() for path in paths.values()):
                continue
            frame = data.read_frame(root, clip.scene, number)
            rows = frame.retained
            native = frame.native_ids[rows]
            if "global" in paths and not paths["global"].is_file():
                features = views.global_view(frozen, frame.rgba, frame.region_map, len(frame.native_ids), device)
                config.save_rows(paths["global"], native, features=features[rows].astype(np.float16))
            if "local" in paths and not paths["local"].is_file():
                features = views.local_view(frozen, frame.rgba, frame.region_map, rows, frame.bboxes[rows], device)
                config.save_rows(paths["local"], native, features=features.astype(np.float16))
            if "ft" in paths and not paths["ft"].is_file():
                features = views.finetuned_view(*tuned, frame.rgba, frame.region_map, rows, device)
                config.save_rows(paths["ft"], native, features=features)
            done += 1
        print(f"{clip.name}: done ({done} frames, {time.time() - started:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
