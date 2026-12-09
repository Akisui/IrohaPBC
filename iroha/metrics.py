"""The five metrics of the PaintBucket benchmark for one frame, as in the official DACoN
scorer (dacon/utils/metrics.py, calculate_accuracy).  All regions of the frame count; the
region outside the character is given the background color for every method."""
from __future__ import annotations

import numpy as np

from .data import BACKGROUND

NAMES = ("Acc", "Acc-Thres", "Pix-Acc", "Pix-F-Acc", "Pix-B-MIoU")
THRESHOLD = 10   # Acc-Thres counts the regions with more than 10 pixels


def frame_metrics(predicted: np.ndarray, truth: np.ndarray, areas: np.ndarray) -> dict[str, float]:
    """predicted, truth: N x 4 uint8 RGBA per region; areas: N pixels."""
    areas = np.asarray(areas, np.float64)
    hit = np.all(predicted == truth, axis=1)
    background = np.asarray(BACKGROUND, np.uint8)
    truth_bg, predicted_bg = np.all(truth == background, axis=1), np.all(predicted == background, axis=1)
    large = areas > THRESHOLD

    def ratio(numerator, denominator):
        return float(numerator / denominator) if denominator > 0 else 0.0

    bg_hit = areas[hit & truth_bg].sum()
    bg_miss = areas[~hit & (truth_bg | predicted_bg)].sum()
    return {
        "Acc": ratio(hit.sum(), len(hit)),
        "Acc-Thres": ratio((hit & large).sum(), large.sum()),
        "Pix-Acc": ratio(areas[hit].sum(), areas.sum()),
        "Pix-F-Acc": ratio(areas[hit & ~truth_bg].sum(), areas[~truth_bg].sum()),
        "Pix-B-MIoU": ratio(bg_hit, bg_hit + bg_miss),
    }
