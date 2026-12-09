#!/usr/bin/env python3
"""Region features X of DACoN from its official code and checkpoint, on the regions Iroha colors.

    python baselines/dacon/export_features.py --dataset pbc_real --version 1_0

DACoN v1.1 is also available through PeCA's code (baselines/peca/run_peca.py); DACoN v1.0 is
not, so its features are exported here: DACoN's own model, called on the line art and the
region map of every frame, exactly as its inference calls it.  All its arms follow from
scripts/run_iroha.py --matcher dacon_v1_0; `X` there is DACoN matched by its own features.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from iroha import config, data  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--version", default="1_0", choices=["1_0", "1_1"])
    parser.add_argument("--dacon-repo", default=str(config.REPO / "third_party/DACoN"))
    parser.add_argument("--checkpoint", help="default: checkpoints/dacon_v<version>.pth")
    args = parser.parse_args()
    root, clip_length = config.dataset(args.dataset)
    name = f"dacon_v{args.version}"
    checkpoint = Path(args.checkpoint or config.REPO / "checkpoints" / f"{name}.pth").resolve()
    repo = Path(args.dacon_repo).resolve()
    device = torch.device("cuda")

    sys.path.insert(0, str(repo)); sys.path.insert(0, str(repo / "dacon"))
    here = os.getcwd()
    os.chdir(repo)                      # DACoN reads its configuration relative to its repository
    from dacon.models.dacon import DACoNModel
    network = yaml.safe_load(open("configs/test.yaml"))["network"]
    model = DACoNModel(network, args.version).to(device).eval()
    model.load_state_dict(torch.load(checkpoint, map_location=device), strict=False)
    os.chdir(here)

    done = 0
    for clip in data.list_clips(root, clip_length):
        for number in clip.frames:
            path = config.frame_file("features", args.dataset, name, scene=clip.scene, frame=number)
            if path.is_file():
                continue
            frame = data.read_frame(root, clip.scene, number)
            rows = frame.retained
            lookup = np.zeros(len(frame.native_ids) + 1, np.int64)
            lookup[rows] = np.arange(1, len(rows) + 1)
            seg = np.where(frame.region_map >= 0, lookup[np.maximum(frame.region_map, 0)], 0)     # 1..R, 0 elsewhere
            line = torch.from_numpy(frame.rgba).permute(2, 0, 1).float() / 255                  # as DACoN's get_image
            with torch.no_grad():
                features, _ = model._process_single(line[None].to(device), torch.from_numpy(seg)[None].to(device),
                                                    torch.tensor([len(rows)]).to(device))
            features = torch.nn.functional.normalize(features[0].float(), dim=-1).cpu().numpy().astype(np.float32)
            config.save_rows(path, frame.native_ids[rows], features=features)
            done += 1
        print(f"{clip.name}: done ({done} frames)", flush=True)
    print(f"features: {config.WORK / 'features' / args.dataset / name}")


if __name__ == "__main__":
    main()
