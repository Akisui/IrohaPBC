"""Which frames of a clip are painted references, and which references a target frame sees.

A clip of n frames has k = max(2, ceil(n / 4)) keyframes, spread evenly from the first to the
last frame.  The keyframes are the references; every other frame is a target.

    K-all   a target sees all keyframes of its clip
    K-2     a target sees the nearest keyframe before it and the nearest one after it
    K-1     a target sees its nearest keyframe (equal distance: the earlier one)
    Adj     a target t sees frames t - 1 and t + 1 (the protocol of DACoN); every frame except
            the first and the last one is a target
    ends    the first and the last frame of a clip are the references (used on the three-frame
            scenes that baselines/peca/make_adj_dataset.py builds to run PeCA under Adj)

A group is (reference positions, target positions) inside the clip; the frames of one group
are colored together in one inference.
"""
from __future__ import annotations

import math

import numpy as np

PROTOCOLS = ("k1", "k2", "kall", "adj", "ends")


def keyframes(n: int) -> list[int]:
    k = max(2, math.ceil(n / 4))
    return sorted({int(v) for v in np.rint(np.linspace(0, n - 1, k))})


def groups(n: int, protocol: str) -> list[tuple[list[int], list[int]]]:
    if protocol == "adj":
        return [([t - 1, t + 1], [t]) for t in range(1, n - 1)]
    if protocol == "ends":
        return [([0, n - 1], list(range(1, n - 1)))] if n > 2 else []
    keys = keyframes(n)
    if protocol == "kall":
        targets = [p for p in range(n) if p not in keys]
        return [(keys, targets)] if targets else []
    if protocol == "k2":
        return [([a, b], list(range(a + 1, b))) for a, b in zip(keys[:-1], keys[1:]) if b - a > 1]
    if protocol == "k1":
        own = {key: [] for key in keys}
        for p in range(n):
            if p not in own:
                own[min(keys, key=lambda key: (abs(key - p), key))].append(p)
        return [([key], targets) for key, targets in own.items() if targets]
    raise ValueError(f"unknown protocol {protocol!r}; choose from {PROTOCOLS}")
