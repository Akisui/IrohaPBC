#!/usr/bin/env python3
"""Build the three-frame scenes on which PeCA runs under the Adj protocol.

    python baselines/peca/make_adj_dataset.py --dataset pbc_real

Under Adj a target frame t sees frames t - 1 and t + 1, so a frame is a target in one group and
a reference in two others.  PeCA's runner gives a frame one role per scene; every group therefore
becomes a scene of its own, <scene>__t<frame>, that holds frames t - 1, t, t + 1 (symbolic links to
the original files).  PeCA is then run with `--protocol ends` on the dataset <dataset>_adj, which
this script adds to datasets.json.  Iroha needs none of this: scripts/run_iroha.py --protocol adj
works on the original dataset.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from iroha import config, data, protocols  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()
    root, clip_length = config.dataset(args.dataset)
    out = config.WORK / "datasets" / f"{args.dataset}_adj"
    scenes = 0
    for clip in data.list_clips(root, clip_length):
        for references, targets in protocols.groups(len(clip.frames), "adj"):
            scene = out / f"{clip.scene}__t{clip.frames[targets[0]]:04d}"
            for position in sorted(references + targets):
                for folder, suffix in (("line", "png"), ("gt", "png"), ("seg", "png"), ("seg", "json")):
                    link = scene / folder / f"{clip.frames[position]:04d}.{suffix}"
                    link.parent.mkdir(parents=True, exist_ok=True)
                    if not link.exists():
                        os.symlink(root / clip.scene / folder / link.name, link)
            scenes += 1
    listing = Path(os.environ.get("IROHA_DATASETS", config.REPO / "datasets.json"))
    entries = json.loads(listing.read_text())
    entries[f"{args.dataset}_adj"] = {"root": str(out), "clip_length": None}
    listing.write_text(json.dumps(entries, indent=1) + "\n")
    print(f"{scenes} scenes in {out}; dataset {args.dataset}_adj added to {listing}")


if __name__ == "__main__":
    main()
