"""Iroha: direct matching, neighbor colors, temporal links and the update rounds (Sec. 3.1 - 3.4),
and the fused region features of our region matchers Aoba and Momiji (Sec. 3.5; Appendix B).

All regions of the frames of one group (its reference frames and its target frames) are rows
of the arrays below.  Reference rows carry a color label; the method assigns one of the
reference colors to every target row.  Nothing here is trained.

The four constants are the paper's and are the same for every matcher and dataset:
    TEMPERATURE 0.05   scale of a cosine similarity before the softmax over colors
    NEIGHBOR    0.5    weight of the neighbor-color agreement next to the appearance
    TEMPORAL    2.0    weight of the estimate carried over temporal links
    ROUNDS      5      number of update rounds
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

TEMPERATURE, NEIGHBOR, TEMPORAL, ROUNDS = 0.05, 0.5, 2.0, 5


def normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def fuse(views: list[np.ndarray], reference: np.ndarray) -> np.ndarray:
    """One feature per region from several views, F(...) of Sec. 3.5 (Appendix B).

    Every view is L2-normalized and the views are concatenated.  Each coordinate is then
    standardized with the mean and the standard deviation it has over the reference regions
    of the group, so that no view dominates because of its scale.  A standard deviation is
    never taken below the 10th percentile of all coordinates' standard deviations.
    """
    values = normalize(np.concatenate([normalize(view) for view in views], axis=1))
    rows = values[reference]
    mean, scale = rows.mean(axis=0, keepdims=True), rows.std(axis=0, keepdims=True)
    floor = max(float(np.quantile(scale, 0.1)), 1e-5)
    return normalize((values - mean) / np.maximum(scale, floor))


def best_per_color(pair: np.ndarray, labels: np.ndarray, colors: int) -> np.ndarray:
    """Score of a color = the best score among the reference regions of that color."""
    score = np.full((len(pair), colors), -np.inf, np.float32)
    for color in np.unique(labels):
        score[:, color] = pair[:, labels == color].max(axis=1)
    return score


def softmax(score: np.ndarray) -> np.ndarray:
    finite = np.isfinite(score)
    safe = np.where(finite, score, -1e30)
    result = np.exp(safe - safe.max(axis=1, keepdims=True)) * finite
    return result / np.maximum(result.sum(axis=1, keepdims=True), 1e-30)


def neighbor_colors(probability: np.ndarray, matrices: list) -> np.ndarray:
    """Per region and line type, the mix of colors of the regions it touches through lines of
    that type (Sec. 3.2), as one unit vector; the square root makes the inner product of two
    such vectors the overlap of the two color mixes."""
    mix = np.concatenate([matrix @ probability for matrix in matrices], axis=1)
    return normalize(np.sqrt(np.maximum(mix, 0.0)))


def temporal_links(features: np.ndarray, frame: np.ndarray):
    """Links between regions of consecutive frames (Sec. 3.3): two regions are linked when each
    is the other's most similar region in the other frame and the similarity is positive.
    Returns a row-normalized sparse matrix (rows of regions without a link are zero)."""
    count = len(features)
    rows, columns, weights = [], [], []
    order = np.unique(frame)
    for first, second in zip(order[:-1], order[1:]):
        a, b = np.flatnonzero(frame == first), np.flatnonzero(frame == second)
        cosine = features[a] @ features[b].T
        forward, backward = cosine.argmax(axis=1), cosine.argmax(axis=0)
        for i, j in enumerate(forward):
            weight = float(cosine[i, j])
            if backward[j] == i and weight > 0:
                rows.extend((a[i], b[j])); columns.extend((b[j], a[i])); weights.extend((weight, weight))
    adjacency = sparse.coo_matrix((weights, (rows, columns)), shape=(count, count), dtype=np.float32).tocsr()
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    inverse = np.divide(1.0, degree, out=np.zeros_like(degree), where=degree > 0)
    return (sparse.diags(inverse) @ adjacency).tocsr()


def colorize(pair: np.ndarray, reference: np.ndarray, labels: np.ndarray, *,
             contacts: list | None = None, links=None, rounds: int = ROUNDS,
             temperature: float = TEMPERATURE, neighbor: float = NEIGHBOR,
             temporal: float = TEMPORAL, history: list | None = None) -> np.ndarray:
    """Color index of every target region of a group.

    pair       T x R similarities between the target rows and the reference rows
    reference  boolean mask of the reference rows among all rows of the group
    labels     color index of every reference row, in row order
    contacts   per_type_matrices(...) of the group (None: no neighbor colors)
    links      temporal_links(...) of the group (None: no temporal term)
    rounds     0 gives direct matching (the color of the best-matching reference region)

    One round of Iroha (Sec. 3.4), for a target region i and a reference region j of color c:
        s_i(c) = max_j [ f_ij + NEIGHBOR * h_ij ] / TEMPERATURE + TEMPORAL * (linked estimate)_c
    where f_ij is the appearance similarity and h_ij the agreement of the neighbor colors of i
    (current estimate) and of j (painted).  The estimate of all target regions is then
    replaced by softmax(s); reference regions keep their painted color.
    """
    target = ~reference
    colors = int(labels.max()) + 1
    probability = np.zeros((len(reference), colors), np.float32)
    probability[target] = softmax(best_per_color(pair, labels, colors) / temperature)
    painted = np.eye(colors, dtype=np.float32)[labels]
    probability[reference] = painted
    if history is not None:
        history.append(probability.copy())
    for _ in range(rounds if (contacts is not None or links is not None) else 0):
        score = pair
        if contacts is not None:
            described = neighbor_colors(probability, contacts)
            score = pair + neighbor * (described[target] @ described[reference].T)
        score = best_per_color(score, labels, colors) / temperature
        if links is not None:
            score = score + temporal * (links @ probability)[target]
        probability[target] = softmax(score)
        probability[reference] = painted
        if history is not None:
            history.append(probability.copy())
    return np.log(np.maximum(probability[target], 1e-12)).argmax(axis=1)


# The arms.  `views` lists what is fused for the appearance similarity and `links` what is fused
# for the temporal links; "x" is the matcher's own region feature X.  With X alone the similarity
# is the plain cosine of X (and the links use X standardized over the reference regions).
#   with an existing matcher X (Table 1):
#     X                  X matched directly (Eq. 1)
#     X+Iroha            X + Iroha
#   our region matchers (--matcher none; Table 1, last rows):
#     Aoba, Momiji       the region matcher matched directly
#     Iroha-Aoba         Aoba + Iroha
#     Iroha-Momiji       Momiji + Iroha; appearance and temporal links use the same fused feature
MATCHER_ARMS = ("X", "X+Iroha")
BACKBONE_ARMS = ("Aoba", "Iroha-Aoba", "Momiji", "Iroha-Momiji")
AOBA, MOMIJI = ("global", "local"), ("global", "local", "ft")
ARMS = {
    "X":            dict(views=("x",), rounds=0),
    "X+Iroha":      dict(views=("x",), rounds=ROUNDS),
    "Aoba":         dict(views=AOBA, rounds=0),
    "Iroha-Aoba":   dict(views=AOBA, links=AOBA, rounds=ROUNDS),
    "Momiji":       dict(views=MOMIJI, rounds=0),
    "Iroha-Momiji": dict(views=MOMIJI, links=MOMIJI, rounds=ROUNDS),
}


def run_arm(arm: str, features: dict[str, np.ndarray], frame: np.ndarray, reference: np.ndarray,
            labels: np.ndarray, contacts: list, history: list | None = None,
            scores: np.ndarray | None = None) -> np.ndarray:
    """Run one arm on one group.  `features` maps a view name to its N x D array; `frame` gives
    the temporal position of the frame of every row.

    `scores` (T x R) is for a matcher that outputs an assignment instead of region features
    (BasicPBC): its score of every target region for every reference region.  It takes the
    place of X: alone it is the appearance similarity; with views it is added to their cosine.
    """
    spec = ARMS[arm]
    keep = lambda names: tuple(name for name in names if name != "x" or scores is None)
    names = keep(spec["views"])
    features = {name: normalize(features[name]) for name in set(names) | set(keep(spec.get("links", ())))}
    if not names:                      # an assignment matcher alone: no feature to link frames with
        pair, linked = np.ascontiguousarray(scores, dtype=np.float32), None
    elif names == ("x",):
        x = features["x"]
        pair = np.ascontiguousarray(x[~reference] @ x[reference].T, dtype=np.float32)
        linked = fuse([x, x], reference)
    else:
        fused = fuse([features[name] for name in names], reference)
        pair = fused[~reference] @ fused[reference].T
        if scores is not None:
            pair = pair + scores
        pair = np.ascontiguousarray(pair, dtype=np.float32)
        link_names = keep(spec.get("links", spec["views"]))
        linked = fused if link_names == names else fuse([features[name] for name in link_names], reference)
    rounds = spec["rounds"]
    return colorize(pair, reference, labels, contacts=contacts if rounds else None,
                    links=temporal_links(linked, frame) if rounds and linked is not None else None,
                    rounds=rounds, history=history)
