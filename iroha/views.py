"""The DINOv3 views of a region (Sec. 3.5), all from the line art alone.  Aoba fuses `global`
and `local`; Momiji fuses `global`, `local` and `ft`.

    global   the whole frame at 1.5x; a region's feature is the average of the patch tokens it
             covers, weighted by the covered area
    local    a square crop of twice the region's size around every region, resized to 448 px,
             with the region itself filled in gray; average of the patch tokens of the region
    ft       like `global`, from the fine-tuned (LoRA) backbone at a long side of 1920 px, with
             the attention pooling learned in fine-tuning (Sec. 3.5.2)

`global` and `local` use block 17 of the frozen DINOv3 ViT-L/16; `ft` uses its last block.
"""
from __future__ import annotations

import math
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
PATCH, BLOCK = 16, 17
GLOBAL_SCALE = 1.5
CROP_SIZE, CROP_EXPANSION, CROP_MINIMUM, FILL_GRAY = 448, 2.0, 48, 64


def load_dinov3(repo: str, weights: str, device) -> nn.Module:
    """DINOv3 ViT-L/16 from a local clone of facebookresearch/dinov3 and its checkpoint."""
    if not (Path(repo) / "hubconf.py").is_file():
        raise SystemExit(f"DINOv3's code is not at {repo}: run  bash third_party/setup.sh")
    if not Path(weights).is_file():
        raise SystemExit(f"missing {weights}: place the DINOv3 ViT-L/16 checkpoint there under this file name (README, Checkpoints)")
    model = torch.hub.load(str(repo), "dinov3_vitl16", source="local", weights=str(weights), verbose=False)
    model.eval().requires_grad_(False)
    return model.to(device)


def composite(rgba: np.ndarray) -> np.ndarray:
    """Line art over white, as RGB uint8."""
    alpha = rgba[..., 3:4].astype(np.float32) / 255.0
    rgb = rgba[..., :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
    return np.rint(rgb).clip(0, 255).astype(np.uint8)


def _to_tensor(images: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(images).permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.tensor(MEAN, dtype=torch.float32)[None, :, None, None]
    std = torch.tensor(STD, dtype=torch.float32)[None, :, None, None]
    return (x - mean) / std


def _resize_pad(rgb: np.ndarray, height: int, width: int) -> np.ndarray:
    """Bicubic resize, then white padding on the right and bottom up to a multiple of the patch."""
    resized = Image.fromarray(rgb).resize((width, height), resample=Image.Resampling.BICUBIC)
    canvas = np.full((-(-height // PATCH) * PATCH, -(-width // PATCH) * PATCH, 3), 255, np.uint8)
    canvas[:height, :width] = np.asarray(resized)
    return canvas


# ---------------------------------------------------------------- global view
def _axis_shares(original: int, resized: int, cells: int):
    """For every source pixel along one axis: the patches it overlaps after the resize, and the overlap lengths."""
    scale = resized / original
    coordinates = np.arange(original, dtype=np.float64)
    starts, ends = coordinates * scale, (coordinates + 1.0) * scale
    first = np.floor(starts / PATCH).astype(np.int32)
    indices = first[:, None] + np.arange(int(np.ceil(scale / PATCH)) + 1, dtype=np.int32)[None, :]
    cell_starts = indices.astype(np.float64) * PATCH
    weights = np.maximum(np.minimum(ends[:, None], cell_starts + PATCH) - np.maximum(starts[:, None], cell_starts), 0.0)
    invalid = indices >= int(np.ceil(resized / PATCH))
    indices[invalid] = 0
    weights[invalid] = 0.0
    return indices, weights.astype(np.float32)


def area_weighted_average(dense: np.ndarray, region_map: np.ndarray, count: int, resized: tuple[int, int]) -> np.ndarray:
    """Average of the patch tokens `dense` (D x gh x gw) over every region 0..count-1 of `region_map`,
    each token weighted by the area of the region inside its patch (exact under the resize)."""
    height, width = region_map.shape
    grid_h, grid_w = dense.shape[1:]
    scale_y, scale_x = resized[0] / height, resized[1] / width
    ys, xs = np.nonzero(region_map >= 0)
    labels = region_map[ys, xs]
    order = np.argsort(labels, kind="stable")
    labels, ys, xs = labels[order], ys[order], xs[order]
    patch_x, weight_x = _axis_shares(width, resized[1], grid_w)
    patch_y, weight_y = _axis_shares(height, resized[0], grid_h)
    out = np.empty((count, dense.shape[0]), np.float32)
    for region in range(count):
        begin, end = np.searchsorted(labels, region, side="left"), np.searchsorted(labels, region, side="right")
        ry, rx = ys[begin:end], xs[begin:end]
        flat = np.zeros(grid_h * grid_w, np.float64)
        for i in range(patch_x.shape[1]):
            for j in range(patch_y.shape[1]):
                weights = weight_x[rx, i] * weight_y[ry, j]
                active = weights > 0
                if active.any():
                    flat += np.bincount(patch_y[ry[active], j] * grid_w + patch_x[rx[active], i],
                                        weights=weights[active], minlength=grid_h * grid_w)
        full = flat.reshape(grid_h, grid_w).astype(np.float32)
        # window of patches around the bounding box of the region (one patch of margin)
        x0, y0, x1, y1 = int(rx.min()), int(ry.min()), int(rx.max()) + 1, int(ry.max()) + 1
        fx0 = max(0, int(np.floor(x0 * scale_x / PATCH))); fy0 = max(0, int(np.floor(y0 * scale_y / PATCH)))
        fx1 = min(grid_w, max(fx0 + 1, int(np.ceil(x1 * scale_x / PATCH)))); fy1 = min(grid_h, max(fy0 + 1, int(np.ceil(y1 * scale_y / PATCH))))
        fx0, fy0, fx1, fy1 = max(0, fx0 - 1), max(0, fy0 - 1), min(grid_w, fx1 + 1), min(grid_h, fy1 + 1)
        weights = full[fy0:fy1, fx0:fx1]
        if float(weights.sum()) <= 0:      # a region smaller than numerical precision: its center patch
            px = int(np.clip(round(float(rx.mean()) * scale_x / PATCH), fx0, fx1 - 1))
            py = int(np.clip(round(float(ry.mean()) * scale_y / PATCH), fy0, fy1 - 1))
            weights = np.zeros((fy1 - fy0, fx1 - fx0), np.float32)
            weights[py - fy0, px - fx0] = 1.0
        out[region] = np.einsum("dhw,hw->d", dense[:, fy0:fy1, fx0:fx1], weights, optimize=True) / float(weights.sum())
    return out


@torch.inference_mode()
def global_view(model: nn.Module, rgba: np.ndarray, region_map: np.ndarray, count: int, device) -> np.ndarray:
    """count x 1024 features of the regions 0..count-1 from the whole frame."""
    height, width = rgba.shape[:2]
    resized = (max(1, round(height * GLOBAL_SCALE)), max(1, round(width * GLOBAL_SCALE)))
    canvas = _resize_pad(composite(rgba), *resized)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        tokens = model.get_intermediate_layers(_to_tensor(canvas[None]).to(device), n=[BLOCK], reshape=False,
                                               return_class_token=False, norm=True)[0]
    grid = (canvas.shape[0] // PATCH, canvas.shape[1] // PATCH)
    dense = tokens[0].reshape(*grid, -1).permute(2, 0, 1).float().cpu().numpy()
    dense = dense.astype(np.float16).astype(np.float32)
    return area_weighted_average(dense, region_map, count, resized)


# ---------------------------------------------------------------- local view
def _square_window(bbox) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = (int(v) for v in bbox)
    side = max(CROP_MINIMUM, int(math.ceil(max(x1 - x0, y1 - y0) * CROP_EXPANSION)))
    left = int(math.floor((x0 + x1) / 2.0 - side / 2.0))
    top = int(math.floor((y0 + y1) / 2.0 - side / 2.0))
    return left, top, left + side, top + side


def _crop(array: np.ndarray, window, fill) -> np.ndarray:
    x0, y0, x1, y1 = window
    crop = np.full((y1 - y0, x1 - x0, *array.shape[2:]), fill, array.dtype)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(array.shape[1], x1), min(array.shape[0], y1)
    if sx0 < sx1 and sy0 < sy1:
        crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = array[sy0:sy1, sx0:sx1]
    return crop


def render_crops(rgba: np.ndarray, region_map: np.ndarray, rows: np.ndarray, bboxes: np.ndarray):
    """One 448 px image per region: the region in gray, the lines around it as drawn, white elsewhere;
    and the share of the region in every pixel of the crop."""
    rgb, lines = composite(rgba), (rgba[..., 3] > 0).astype(np.uint8)
    images = np.empty((len(rows), CROP_SIZE, CROP_SIZE, 3), np.uint8)
    masks = np.empty((len(rows), CROP_SIZE, CROP_SIZE), np.float32)
    for index, (row, bbox) in enumerate(zip(rows, bboxes)):
        window = _square_window(bbox)
        rgb_crop = _crop(rgb, window, 255)
        inside = _crop(region_map, window, -1) == int(row)
        line_crop = _crop(lines, window, 0).astype(bool)
        picture = np.full_like(rgb_crop, 255)
        picture[inside] = FILL_GRAY
        picture[line_crop] = rgb_crop[line_crop]
        images[index] = cv2.resize(picture, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_CUBIC)
        masks[index] = cv2.resize(inside.astype(np.float32), (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)
    return images, masks


@torch.inference_mode()
def local_view(model: nn.Module, rgba: np.ndarray, region_map: np.ndarray, rows: np.ndarray, bboxes: np.ndarray,
               device, batch_size: int = 16) -> np.ndarray:
    """len(rows) x 1024 unit features, one crop per region."""
    grid, pieces = CROP_SIZE // PATCH, []
    for start in range(0, len(rows), batch_size):
        images, masks = render_crops(rgba, region_map, rows[start:start + batch_size], bboxes[start:start + batch_size])
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            tokens = model.get_intermediate_layers(_to_tensor(images).to(device), n=[BLOCK], reshape=False,
                                                   return_class_token=False, norm=True)[0]
        weights = torch.from_numpy(masks).to(device).reshape(len(images), grid, PATCH, grid, PATCH).mean(dim=(2, 4)).flatten(1)
        pooled = (tokens.float() * weights.unsqueeze(-1)).sum(dim=1) / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        pieces.append(torch.nn.functional.normalize(pooled, dim=1).cpu().numpy().astype(np.float32))
    return np.concatenate(pieces) if pieces else np.empty((0, 1024), np.float32)


# ---------------------------------------------------------------- fine-tuned view
class LoRALinear(nn.Module):
    """A frozen linear layer plus a trainable low-rank update B A (scaled by alpha / rank)."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.A = nn.Parameter(torch.zeros(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

    in_features = property(lambda self: self.base.in_features)
    out_features = property(lambda self: self.base.out_features)
    weight = property(lambda self: self.base.weight)
    bias = property(lambda self: self.base.bias)

    def forward(self, x):
        y = self.base(x)
        return y + (x @ self.A.t() @ self.B.t()).to(y.dtype) * self.scale


def add_lora(model: nn.Module, rank: int = 16, alpha: float = 32.0) -> int:
    """Wrap the attention and MLP linears of every block; returns how many were wrapped."""
    pattern, count = r"blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(fc1|fc2|w1|w2|w3|w12))$", 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and re.search(pattern, f"{name}.{child_name}" if name else child_name):
                setattr(module, child_name, LoRALinear(child, rank, alpha))
                count += 1
    if not count:
        raise RuntimeError("no linear layer matched the LoRA pattern")
    return count


class RegionAttentionPool(nn.Module):
    """Pooling of a region's own patch tokens with learned weights (Sec. 3.5.2; Appendix C).  The query projection starts
    at zero, so before training the weights equal the area shares and the result is the plain average."""

    def __init__(self, dim: int = 1024, inner: int = 256):
        super().__init__()
        self.q, self.k, self.scale = nn.Linear(dim, inner, bias=False), nn.Linear(dim, inner, bias=False), inner ** -0.5
        nn.init.zeros_(self.q.weight)
        nn.init.normal_(self.k.weight, std=0.02)

    def forward(self, tokens: torch.Tensor, shares: torch.Tensor) -> torch.Tensor:
        """tokens T x D; shares R x T, area share of every patch in every region (rows sum to 1)."""
        tokens, shares = tokens.float(), shares.float()
        logits = (self.q(shares @ tokens) @ self.k(tokens).t()) * self.scale + torch.log(shares.clamp_min(1e-12))
        return torch.softmax(logits.masked_fill(shares <= 0, float("-inf")), dim=1) @ tokens


def frame_at_long_side(rgba: np.ndarray, long_side: int):
    """Line art resized so that its longer side is `long_side`, padded to the patch grid."""
    height, width = rgba.shape[:2]
    scale = long_side / max(height, width)
    resized = (max(1, round(height * scale)), max(1, round(width * scale)))
    return _resize_pad(composite(rgba), *resized), resized


def patch_shares(region_map: np.ndarray, rows: np.ndarray, resized: tuple[int, int], grid: tuple[int, int]):
    """R x (gh * gw): share of each region's pixels (nearest-neighbor resize) in every patch; and the pixel counts."""
    height, width = region_map.shape
    ys = np.minimum(((np.arange(resized[0]) + 0.5) * height / resized[0]).astype(int), height - 1)
    xs = np.minimum(((np.arange(resized[1]) + 0.5) * width / resized[1]).astype(int), width - 1)
    small = region_map[ys][:, xs].astype(np.int64)
    lookup = np.full(int(max(region_map.max(), 0)) + 2, -1, np.int64)
    lookup[np.asarray(rows, np.int64)] = np.arange(len(rows))
    region = lookup[np.where(small < 0, len(lookup) - 1, small)]
    patch = (np.arange(resized[0]) // PATCH)[:, None] * grid[1] + (np.arange(resized[1]) // PATCH)[None, :]
    valid, cells = region >= 0, grid[0] * grid[1]
    counts = np.bincount(region[valid] * cells + np.broadcast_to(patch, region.shape)[valid],
                         minlength=len(rows) * cells).reshape(len(rows), cells).astype(np.float32)
    total = counts.sum(1)
    return counts / np.maximum(total, 1)[:, None], total


def last_block_tokens(model: nn.Module, canvas: torch.Tensor, train: bool = False) -> torch.Tensor:
    """Patch tokens (T x 1024) of the last block for one padded uint8 frame on the device."""
    from torch.utils.checkpoint import checkpoint
    x = canvas.permute(2, 0, 1)[None].float().div_(255.0)
    x = (x - torch.tensor(MEAN, device=x.device)[None, :, None, None]) / torch.tensor(STD, device=x.device)[None, :, None, None]
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        h, hw = model.prepare_tokens_with_masks(x, None)
        rope = model.rope_embed(H=hw[0], W=hw[1]) if model.rope_embed is not None else None
        for block in model.blocks:
            h = checkpoint(lambda t, b=block: b(t, rope), h, use_reentrant=False) if train else block(h, rope)
        h = model.norm(h)
    return h[0, model.n_storage_tokens + 1:, :]


def load_finetuned(repo: str, weights: str, checkpoint: str, device):
    """The fine-tuned backbone: DINOv3 ViT-L/16 + the LoRA weights and the pooling of `checkpoint`."""
    state = torch.load(checkpoint, map_location="cpu")
    model = load_dinov3(repo, weights, device)
    add_lora(model, state["args"]["rank"])
    model.to(device)
    result = model.load_state_dict(state["lora"], strict=False)
    if result.unexpected_keys:
        raise RuntimeError(f"unexpected keys in the checkpoint: {result.unexpected_keys[:3]}")
    pool = RegionAttentionPool().to(device)
    pool.load_state_dict(state["pool"])
    return model.eval(), pool.eval(), int(state["args"]["long"])


@torch.no_grad()
def finetuned_view(model: nn.Module, pool: nn.Module, long_side: int, rgba: np.ndarray, region_map: np.ndarray,
                   rows: np.ndarray, device) -> np.ndarray:
    """len(rows) x 1024 unit features from the fine-tuned backbone."""
    canvas, resized = frame_at_long_side(rgba, long_side)
    grid = (canvas.shape[0] // PATCH, canvas.shape[1] // PATCH)
    tokens = last_block_tokens(model, torch.from_numpy(canvas).to(device)).float()
    shares, total = patch_shares(region_map, rows, resized, grid)
    features = pool(tokens, torch.from_numpy(shares).to(device)).cpu().numpy().astype(np.float32)
    features[total <= 0] = 0.0
    return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-9)
