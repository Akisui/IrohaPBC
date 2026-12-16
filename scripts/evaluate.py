#!/usr/bin/env python3
"""Score the predictions of one dataset / protocol / matcher (the only step that reads target colors).

    python scripts/evaluate.py --dataset pbc_real --protocol k2 --matcher dacon_v1_1

Prints, per arm, the region accuracy of the paper (pooled over all target regions of the setting:
correct regions / regions, both without the one region per frame outside the character, which the
benchmark counts as correct; the metric of Table 1), the five metrics of the
PaintBucket benchmark (mean over the target frames, in percent; Table S9) and,
when the number of the paper is known for the setting (expected/paper_numbers.json), the difference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from iroha import config, data, metrics, protocols  # noqa: E402


def score(root, clip_length, dataset, protocol, matcher, arms):
    """Per-frame metrics of every arm; a frame is read once."""
    rows = {arm: [] for arm in arms}
    for clip in data.list_clips(root, clip_length):
        for _, targets in protocols.groups(len(clip.frames), protocol):
            for position in targets:
                number = clip.frames[position]
                frame = data.read_frame(root, clip.scene, number)
                truth = data.read_colors(root, clip.scene, number, frame.native_ids)
                for arm in arms:
                    path = config.frame_file("predictions", dataset, protocol, matcher, arm, scene=clip.scene, frame=number)
                    predicted = np.tile(np.asarray(data.BACKGROUND, np.uint8), (len(frame.native_ids), 1))
                    predicted[frame.retained] = config.load_rows(path, frame.native_ids[frame.retained], "rgba")
                    # the paper's count: all regions of the frame, minus the one region outside the character,
                    # which the benchmark counts as correct
                    hits = int(np.all(predicted == truth, axis=1).sum()) - 1
                    rows[arm].append({"scene": clip.scene, "frame": number, "hits": hits, "regions": int(len(predicted)) - 1,
                                      **metrics.frame_metrics(predicted, truth, frame.areas)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--protocol", required=True, choices=protocols.PROTOCOLS)
    parser.add_argument("--matcher", required=True)
    parser.add_argument("--arms", nargs="*", help="default: every arm that has predictions")
    args = parser.parse_args()
    root, clip_length = config.dataset(args.dataset)
    base = config.WORK / "predictions" / args.dataset / args.protocol / args.matcher
    order = ["matcher", "PeCA", "X", "X+Iroha", "Aoba", "Momiji", "Iroha-Aoba", "Iroha-Momiji"]
    present = sorted((p.name for p in base.iterdir() if p.is_dir()), key=lambda a: (order.index(a) if a in order else len(order), a)) if base.is_dir() else []
    if not present:
        raise SystemExit(f"no predictions under {base}: run scripts/run_iroha.py (or scripts/reproduce.sh) for this "
                         f"dataset, protocol and matcher first, with the same IROHA_WORK")
    arms = args.arms or present
    expected_file = config.REPO / "expected" / "paper_numbers.json"
    expected = json.loads(expected_file.read_text()) if expected_file.is_file() else {}
    expected = expected.get(args.dataset, {}).get(args.protocol, {}).get(args.matcher, {})
    print(f"{args.dataset} / {args.protocol} / {args.matcher}")
    print(f"{'arm':<16}{'Acc':>8}{'paper':>8}{'diff':>7}   benchmark:" + "".join(f"{name:>11}" for name in metrics.NAMES)
          + f"{'frames':>8}{'regions':>9}")
    targets = [(clip.scene, clip.frames[p]) for clip in data.list_clips(root, clip_length)
               for _, group in protocols.groups(len(clip.frames), args.protocol) for p in group]
    for arm in list(arms):      # an arm whose run has not finished is left out
        missing = sum(not config.frame_file("predictions", args.dataset, args.protocol, args.matcher, arm, scene=s, frame=f).is_file()
                      for s, f in targets)
        if missing:
            print(f"{arm:<16} incomplete: {missing} of {len(targets)} target frames have no prediction yet")
            arms.remove(arm)
    print(f"scoring {len(targets)} target frames ...", file=sys.stderr, flush=True)
    scored = score(root, clip_length, args.dataset, args.protocol, args.matcher, arms)
    for arm in arms:
        rows = scored[arm]
        mean = {name: 100 * float(np.mean([row[name] for row in rows])) for name in metrics.NAMES}
        regions = sum(row["regions"] for row in rows)
        pooled = 100 * sum(row["hits"] for row in rows) / regions
        out = config.WORK / "scores" / args.dataset / args.protocol / args.matcher / f"{arm}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"accuracy": pooled, "regions": regions, "benchmark_mean": mean, "frames": len(rows),
                                   "rows": rows}, indent=1) + "\n")
        paper = expected.get(arm)
        tail = f"{paper:>8.2f}{pooled - paper:>+7.2f}" if paper is not None else f"{'-':>8}{'-':>7}"
        print(f"{arm:<16}{pooled:>8.2f}" + tail + " " * 13 + "".join(f"{mean[name]:>11.2f}" for name in metrics.NAMES)
              + f"{len(rows):>8}{regions:>9}")


if __name__ == "__main__":
    main()
