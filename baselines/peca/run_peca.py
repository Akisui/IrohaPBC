#!/usr/bin/env python3
"""Run a matcher alone, or the matcher + PeCA, with PeCA's own code under the references Iroha sees.

    python baselines/peca/run_peca.py --dataset pbc_real --protocol k2 --matcher dacon_v1_1 --method matcher
    python baselines/peca/run_peca.py --dataset pbc_real --protocol k2 --matcher dacon_v1_1 --method peca

Besides the predictions (arm `matcher` or `PeCA`), every run exports the matcher's region
features X of the unaugmented frames, which scripts/run_iroha.py reads: all methods then start
from the same features on the same regions.

What is ours here, and what is PeCA's:
  * PeCA's configuration is composed by PeCA's own `peca.config` from its component files
    (backbone, method); ARE, PA, CT and the backbones are PeCA's code, unchanged.
  * same_video_iroha.py is PeCA's runner plus the reference groups k1 / k2 / kall and three
    export hooks (see its header).
  * Frames are loaded through the adapter below, so that both methods color the same regions:
    every region id of seg/*.png except the region outside the character.  Target frames are
    given placeholder colors; PeCA never sees a target color.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import find_objects

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from iroha import config, data, protocols  # noqa: E402

MATCHERS = ("dacon_v1_1", "dinov2_vitl14", "sam2_1_large", "dinov3_convnext_l", "siglip2_vit_b16", "clip_vit_l14")
PECA_PROTOCOL = {"k1": "k1", "k2": "k2", "kall": "kall", "ends": "inbetween"}


class Adapter:
    """Frames of the dataset in the form PeCA's datasets return, on the common set of regions."""

    def __init__(self, root: Path, references: set):
        self.root, self.references = root, references

    @lru_cache(maxsize=32)
    def info(self, scene: str, number: int) -> dict:
        frame = data.read_frame(self.root, scene, number)
        rows = frame.retained
        lookup = np.zeros(len(frame.native_ids) + 1, np.int64)
        lookup[rows] = np.arange(1, len(rows) + 1)
        seg = np.where(frame.region_map >= 0, lookup[np.maximum(frame.region_map, 0)], 0)   # 1..R, 0 elsewhere
        boxes = [(ys.start, ys.stop, xs.start, xs.stop) for ys, xs in find_objects(seg, max_label=len(rows))]
        coords = np.asarray([[(y0 + y1 - 1) // 2, (x0 + x1 - 1) // 2, y1 - y0, x1 - x0] for y0, y1, x0, x1 in boxes], np.float32)
        coords /= np.asarray([seg.shape[0], seg.shape[1]] * 2, np.float32)
        return dict(native=frame.native_ids[rows], areas=frame.areas[rows], coords=coords, seg=seg)

    def load(self, scene: str, number: int) -> dict:
        import torch
        from peca.utils import get_image
        info = self.info(str(scene), int(number))
        base = self.root / str(scene)
        line = get_image(str(base / "line" / f"{int(number):04d}.png"))
        count = len(info["native"])
        if (str(scene), int(number)) in self.references:
            colors = torch.from_numpy(data.read_colors(self.root, str(scene), int(number), info["native"]).astype(np.float32) / 255.0)
            paint = get_image(str(base / "gt" / f"{int(number):04d}.png"))
        else:   # a target frame: placeholders only
            colors, paint = torch.zeros((count, 4), dtype=torch.float32), torch.zeros_like(line)
        return dict(color_image=paint, line_image=line, seg_num=count,
                    seg_sizes=torch.from_numpy(info["areas"].astype(np.float32)), seg_colors=colors,
                    seg_coords=torch.from_numpy(info["coords"].copy()), seg_image=torch.from_numpy(info["seg"].copy()))

    def dataset_classes(self):
        from peca.data import DACoNDataset, DACoNSingleDataset
        adapter = self

        class GroupDataset(DACoNDataset):
            def load_frame_data(self, char_name, frame_idx, frame_type):
                return adapter.load(char_name, frame_idx)

        class SingleDataset(DACoNSingleDataset):
            def __getitem__(self, idx):
                scene, frame = self.data_list[idx]
                number = int(Path(str(frame)).stem)
                return dict(char_name=scene, frame_name=f"{number:04d}", **adapter.load(scene, number))

        return GroupDataset, SingleDataset


def to_numpy(value) -> np.ndarray:
    return np.asarray(value.detach().float().cpu().numpy() if hasattr(value, "detach") else value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--protocol", required=True, choices=sorted(PECA_PROTOCOL))
    parser.add_argument("--matcher", required=True, choices=MATCHERS)
    parser.add_argument("--method", required=True, choices=["matcher", "peca"])
    parser.add_argument("--peca-code", default=str(config.REPO / "third_party/PeCA/code"))
    parser.add_argument("--dacon-checkpoint", default=str(config.REPO / "checkpoints/dacon_v1_1.pth"))
    args = parser.parse_args()
    root, clip_length = config.dataset(args.dataset)
    arm = "PeCA" if args.method == "peca" else "matcher"
    out = config.WORK / "peca_runs" / args.dataset / args.protocol / args.matcher / arm
    if (out / "done").exists():
        raise SystemExit(f"{out} is complete; delete it to run again")
    out.mkdir(parents=True, exist_ok=True)

    # The references and groups of the protocol, as Iroha defines them.
    references, expected = set(), set()
    for clip in data.list_clips(root, clip_length):
        for refs, targets in protocols.groups(len(clip.frames), args.protocol):
            references.update((clip.scene, clip.frames[p]) for p in refs)
            expected.add((clip.scene, tuple(clip.frames[p] for p in refs), tuple(clip.frames[p] for p in targets)))

    code = Path(args.peca_code).resolve()
    sys.path.insert(0, str(code / "src"))
    from peca.config import dump_yaml, load_config, to_runtime_config
    clip_adapter = None
    if args.matcher == "clip_vit_l14":
        sys.path.insert(0, str(HERE))
        import clip_adapter
        clip_adapter.install()
    backbone = "siglip2_vit_b16" if clip_adapter else args.matcher     # CLIP reuses PeCA's generic timm path
    cfg = load_config(code / "configs" / "default.yaml",
                      components={"backbone": backbone, "method": "peca" if args.method == "peca" else "base", "dataset": "pbc_real"})
    cfg["dataset"]["root"], cfg["dataset"]["name"] = str(root), "custom"
    cfg["protocol"] = {"name": "first_frame", "clip_length": "max" if clip_length is None else int(clip_length)}
    cfg["output"].update(dir=str(out), save_images=False, save_json=False)
    cfg["experiment"]["seed"] = 0
    if args.matcher == "dacon_v1_1":
        cfg["backbone"]["checkpoint"] = str(Path(args.dacon_checkpoint).resolve())
    runtime = to_runtime_config(cfg)
    runtime["inference"].update(save_path=str(out), save_images=False, save_json=True)
    runtime.setdefault("wandb", {})["enable"] = False
    if clip_adapter:
        runtime["memory"]["timm"] = {"model": clip_adapter.MODEL_ID, "pretrained": True, "input_size": list(clip_adapter.INPUT_SIZE)}
    dump_yaml(runtime, out / "runtime.yaml")

    namespace = {"__name__": "peca_runner_iroha", "__file__": str(HERE / "same_video_iroha.py")}
    exec(compile((HERE / "same_video_iroha.py").read_text(), str(HERE / "same_video_iroha.py"), "exec"), namespace)
    clip = "max" if clip_length is None else str(int(clip_length))
    _, lookup = namespace["make_group_data_list"](str(root), "max" if clip_length is None else int(clip_length), PECA_PROTOCOL[args.protocol])
    got = {(scene, tuple(refs), tuple(targets)) for scene, (groups, _) in lookup.items() for refs, targets in groups}
    if got != expected:
        raise SystemExit(f"the groups of PeCA's runner differ from iroha.protocols: {sorted(got ^ expected)[:3]}")

    adapter = Adapter(root, references)

    def export_features(scene, frame, features, role):
        native = adapter.info(str(scene), int(frame))["native"]
        features = to_numpy(features).astype(np.float32, copy=False)
        if features.shape[0] != len(native) or not np.isfinite(features).all():
            raise ValueError(f"unexpected features for {scene}/{int(frame):04d}: {features.shape}")
        path = config.frame_file("features", args.dataset, args.matcher, scene=str(scene), frame=int(frame))
        if path.exists():      # a frame is exported by several runs: the features must agree
            if not np.allclose(config.load_rows(path, native, "features"), features, rtol=1e-4, atol=1e-5):
                raise ValueError(f"features of {path} differ from an earlier run")
        else:
            config.save_rows(path, native, features=features)

    def export_reference(scene, frame, views, base_line, base_seg):
        if not views or views[0].get("line") is not base_line or views[0].get("feats") is None:
            raise RuntimeError("the first view of ARE is expected to be the unaugmented reference")
        export_features(scene, frame, views[0]["feats"], "reference")

    def save_prediction(colors_u8, scene, frame, stage):
        native = adapter.info(str(scene), int(frame))["native"]
        rgba = np.rint(to_numpy(colors_u8)).clip(0, 255).astype(np.uint8)
        if rgba.shape != (len(native), 4):
            raise ValueError(f"unexpected prediction for {scene}/{int(frame):04d}: {rgba.shape}")
        config.save_rows(config.frame_file("predictions", args.dataset, args.protocol, args.matcher, arm,
                                           scene=str(scene), frame=int(frame)), native, rgba=rgba)

    group_dataset, single_dataset = adapter.dataset_classes()
    namespace.update(DACoNDataset=group_dataset, DACoNSingleDataset=single_dataset, iroha_export_features=export_features,
                     iroha_export_reference=export_reference, iroha_save_prediction=save_prediction)
    argv = ["same_video_iroha.py", "--config", str(out / "runtime.yaml"), "--data-root", str(root), "--out-dir", str(out),
            "--proto", PECA_PROTOCOL[args.protocol], "--clip-interval", clip]
    if args.matcher == "dacon_v1_1":
        argv += ["--model", str(Path(args.dacon_checkpoint).resolve())]
    sys.argv = argv
    namespace["main"]()
    (out / "done").write_text("")
    print("The metrics printed above by PeCA's runner compare with placeholder target colors and mean nothing here;")
    print("score the predictions with scripts/evaluate.py.")
    print(f"predictions: {config.WORK / 'predictions' / args.dataset / args.protocol / args.matcher / arm}")


if __name__ == "__main__":
    main()
