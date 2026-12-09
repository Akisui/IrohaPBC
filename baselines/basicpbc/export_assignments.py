#!/usr/bin/env python3
"""BasicPBC under the references Iroha sees, from its official code and checkpoint.

    python baselines/basicpbc/export_assignments.py --dataset pbc_real --protocol k2

BasicPBC matches the regions of a target frame to the regions of one reference frame (optical
flow and inclusion matching); it has no region feature that could be compared across frames.
For every target frame, BasicPBC is run against each of its reference frames and the matching
scores are summed per reference color: `mass[i, k]` is the share of target region i that
BasicPBC assigns to reference regions of color k, averaged over the references.  Its own
answer is the color with the largest mass (arm `X` of scripts/run_iroha.py --matcher basicpbc);
Iroha uses the mass as the matcher's score of a target region for a reference region.

BasicPBC's inference draws random numbers (its data loader re-indexes the colors of the reference
at every call), so two runs do not return the same assignment for every region; --seed fixes the
generators of one run.
"""
from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from iroha import config, data, protocols  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--protocol", required=True, choices=["k1", "k2", "kall", "adj"])
    parser.add_argument("--basicpbc-repo", default=str(config.REPO / "third_party/BasicPBC"))
    parser.add_argument("--raft-resolution", type=int, default=320, help="BasicPBC's default")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    root, clip_length = config.dataset(args.dataset)
    repo = Path(args.basicpbc_repo).resolve()

    try:
        import torch_scatter  # noqa: F401
    except ImportError:               # see scatter_fallback.py
        import importlib.util
        spec = importlib.util.spec_from_file_location("torch_scatter", Path(__file__).resolve().parent / "scatter_fallback.py")
        sys.modules["torch_scatter"] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules["torch_scatter"])
    sys.path.insert(0, str(repo))
    os.chdir(repo)                      # BasicPBC loads ckpt/basicpbc.pth and its other weights relative to its repository
    from basicsr.archs.basicpbc_arch import BasicPBC
    from basicsr.data.pbc_inference_dataset import AnimeInferenceDataset
    from inference_line_frames import load_params
    model = BasicPBC(ch_in=6, descriptor_dim=128, keypoint_encoder=[32, 64, 128], GNN_layer_num=9, use_clip=True,
                     encoder_resolution=(640, 640), raft_resolution=(args.raft_resolution,) * 2, clip_resolution=(320, 320)).cuda()
    model.load_state_dict(load_params("ckpt/basicpbc.pth"))
    model.eval()
    loader = AnimeInferenceDataset()

    def sample(scene: Path, target: int, reference: int) -> dict:
        t, r = f"{target:04d}", f"{reference:04d}"
        loader.data_list = [dict(file_name=str(scene / "line" / t), line=str(scene / "line" / f"{t}.png"), seg=str(scene / "seg" / f"{t}.png"),
                                 file_name_ref=str(scene / "line" / r), line_ref=str(scene / "line" / f"{r}.png"),
                                 seg_ref=str(scene / "seg" / f"{r}.png"), gt_ref=str(scene / "gt" / f"{r}.png"))]
        return {k: (torch.as_tensor(v)[None].cuda() if not isinstance(v, str) else [v]) for k, v in loader[0].items()}

    done = 0
    for clip in data.list_clips(root, clip_length):
        for references, targets in protocols.groups(len(clip.frames), args.protocol):
            painted = {}                # reference frame -> its region ids' colors (all regions of seg/*.png)
            for position in references:
                number = clip.frames[position]
                ids = data.read_frame(root, clip.scene, number).native_ids
                painted[number] = [tuple(c) for c in data.read_colors(root, clip.scene, number, ids).tolist()]
            for position in targets:
                number = clip.frames[position]
                path = config.frame_file("assignments", args.dataset, "basicpbc", args.protocol, scene=clip.scene, frame=number)
                if path.is_file():
                    continue
                frame = data.read_frame(root, clip.scene, number)
                column, columns = {}, []
                for reference, colors in painted.items():
                    with torch.no_grad():
                        scores = model(sample(root / clip.scene, number, reference))["match_scores"].float().cpu().numpy()
                    if scores.shape != (len(frame.native_ids), len(colors) + 1):      # the last column is "no match"
                        raise RuntimeError(f"unexpected score shape {scores.shape} for {clip.scene} {number} / {reference}")
                    share = np.clip(scores, 0, None)
                    share = share / np.maximum(share.sum(1, keepdims=True), 1e-12)
                    for j, color in enumerate(colors):
                        if color not in column:
                            column[color] = len(columns); columns.append(np.zeros(len(frame.native_ids)))
                        columns[column[color]] += share[:, j]
                mass = (np.stack(columns, axis=1) / len(painted)).astype(np.float32)
                rows = frame.retained
                config.save_rows(path, frame.native_ids[rows], mass=mass[rows], colors=np.asarray(list(column), np.uint8).reshape(-1, 4))
                done += 1
        print(f"{clip.name}: done ({done} target frames)", flush=True)
    print(f"assignments: {config.WORK / 'assignments' / args.dataset / 'basicpbc' / args.protocol}")


if __name__ == "__main__":
    main()
