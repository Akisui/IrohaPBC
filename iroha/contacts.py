"""The contact graph of a frame (Sec. 3.2): which regions touch, and through which type of line.

Every pixel, line pixels included, is assigned to its nearest region.  Wherever two
horizontally or vertically adjacent pixels belong to different regions and at least one of the
two is a line pixel, the two regions are in contact there.  The contact has unit weight, shared
equally between the line types of its line pixels.  A straight line therefore counts by its
length, not by its thickness.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.ndimage import distance_transform_edt


def frame_contacts(region_map: np.ndarray, line_map: np.ndarray, rows: np.ndarray):
    """Contacts between the regions `rows` (values of region_map) of one frame.

    Returns (source, target, weight): both directions of every pair, as positions in `rows`,
    sorted by (source, target); weight is E x 4, one column per line type
    (black, blue, red, other).  Regions that are not in `rows` (the exterior) still own their
    pixels, so leaving one out does not merge its neighbors.
    """
    region_map, line_map, rows = np.asarray(region_map), np.asarray(line_map), np.asarray(rows)
    empty = (np.empty(0, np.int64), np.empty(0, np.int64), np.empty((0, 4), np.float32))
    seeds = (line_map == 0) & (region_map >= 0)
    if not len(rows) or not seeds.any():
        return empty
    indices = distance_transform_edt(~seeds, return_distances=False, return_indices=True)
    nearest = region_map[tuple(indices)]
    order = np.argsort(rows)
    sorted_rows = rows[order]
    one_hot = np.vstack((np.zeros((1, 4)), np.eye(4))).astype(np.float32)   # line type -> column
    pair_parts, weight_parts = [], []
    for labels, lines in ((nearest, line_map), (nearest.T, line_map.T)):    # horizontal, vertical
        left, right = labels[:, :-1], labels[:, 1:]
        line_left, line_right = lines[:, :-1], lines[:, 1:]
        candidate = (left != right) & ((line_left > 0) | (line_right > 0))
        if not candidate.any():
            continue
        first, second = left[candidate], right[candidate]
        first_pos = np.searchsorted(sorted_rows, first)
        second_pos = np.searchsorted(sorted_rows, second)
        last = len(sorted_rows) - 1
        valid = ((first_pos <= last) & (second_pos <= last)
                 & (sorted_rows[np.minimum(first_pos, last)] == first)
                 & (sorted_rows[np.minimum(second_pos, last)] == second))
        if not valid.any():
            continue
        a, b = order[first_pos[valid]], order[second_pos[valid]]
        pair_parts.append(np.column_stack((np.minimum(a, b), np.maximum(a, b))))
        type_a, type_b = line_left[candidate][valid], line_right[candidate][valid]
        line_pixels = (type_a > 0).astype(np.int8) + (type_b > 0)
        weight_parts.append((one_hot[type_a] + one_hot[type_b]) / line_pixels[:, None])
    if not pair_parts:
        return empty
    pairs, inverse = np.unique(np.concatenate(pair_parts), axis=0, return_inverse=True)
    weight = np.zeros((len(pairs), 4), np.float32)
    np.add.at(weight, np.asarray(inverse).ravel(), np.concatenate(weight_parts))
    directed = np.concatenate((pairs, pairs[:, ::-1]))
    weight = np.concatenate((weight, weight))
    order = np.lexsort((directed[:, 1], directed[:, 0]))
    return directed[order, 0], directed[order, 1], weight[order]


def line_pixel_counts(region_map: np.ndarray, line_map: np.ndarray, rows: np.ndarray):
    """Line pixels by type between the regions `rows` of one frame, as used to train Momiji (Sec. 3.5.2).

    Every horizontal and vertical run of line pixels that has a region pixel at both ends, with
    two different regions there, adds its line pixels, counted by line type, to that pair.  A
    thick line therefore counts by its thickness.  Runs that reach the border of the image add
    nothing.  Returns (source, target, counts) in the layout of frame_contacts: both directions
    of every pair, as positions in `rows`, counts E x 4 (black, blue, red, other).
    """
    region_map, line_map, rows = np.asarray(region_map), np.asarray(line_map), np.asarray(rows)
    empty = (np.empty(0, np.int64), np.empty(0, np.int64), np.empty((0, 4), np.float32))
    position = np.full(int(region_map.max(initial=-1)) + 2, -1, np.int64)   # region -> position in rows
    position[np.asarray(rows, np.int64)] = np.arange(len(rows))
    pair_parts, count_parts = [], []
    for labels, lines in ((region_map, line_map), (region_map.T, line_map.T)):   # horizontal, vertical
        height, width = lines.shape
        padded = np.zeros((height, width + 2), np.int8)
        padded[:, 1:-1] = lines > 0
        change = np.diff(padded, axis=1)                  # +1 where a run starts, -1 after it ends
        run_row, start = np.nonzero(change == 1)
        stop_row, stop = np.nonzero(change == -1)         # both in row order, so they pair up
        inside = (start > 0) & (stop < width)
        run_row, start, stop = run_row[inside], start[inside], stop[inside]
        if not len(start):
            continue
        a = position[labels[run_row, start - 1]]
        b = position[labels[run_row, stop]]
        valid = (a >= 0) & (b >= 0) & (a != b)
        if not valid.any():
            continue
        run_row, start, stop, a, b = run_row[valid], start[valid], stop[valid], a[valid], b[valid]
        cumulative = np.zeros((height, width + 1, 4), np.int64)
        cumulative[:, 1:] = np.cumsum(np.eye(5, dtype=np.int64)[lines][..., 1:], axis=1)
        pair_parts.append(np.column_stack((np.minimum(a, b), np.maximum(a, b))))
        count_parts.append(cumulative[run_row, stop] - cumulative[run_row, start])
    if not pair_parts:
        return empty
    pairs, inverse = np.unique(np.concatenate(pair_parts), axis=0, return_inverse=True)
    counts = np.zeros((len(pairs), 4), np.float32)
    np.add.at(counts, np.asarray(inverse).ravel(), np.concatenate(count_parts))
    directed = np.concatenate((pairs, pairs[:, ::-1]))
    counts = np.concatenate((counts, counts))
    order = np.lexsort((directed[:, 1], directed[:, 0]))
    return directed[order, 0], directed[order, 1], counts[order]


def per_type_matrices(source: np.ndarray, target: np.ndarray, weight: np.ndarray, count: int):
    """Four row-normalized sparse matrices, one per line type: row i holds the shares of the
    regions that touch region i through that type of line."""
    matrices = []
    for line in range(4):
        raw = sparse.coo_matrix((weight[:, line], (source, target)), shape=(count, count)).tocsr()
        total = np.asarray(raw.sum(axis=1)).ravel()
        matrices.append(sparse.diags(1.0 / np.maximum(total, 1.0)) @ raw)
    return matrices
