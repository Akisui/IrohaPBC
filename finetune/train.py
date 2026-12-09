#!/usr/bin/env python3
"""Fine-tune DINOv3 ViT-L/16 with LoRA on line-art frames (Sec. 3.5.2); the result is the `ft` view of Momiji.

    python finetune/train.py --train pbc_3d_train --val pbc_3d_val --out runs/momiji

Two frames A and B of one clip are drawn (up to --max-gap frames apart).  The regions of A are
matched to the regions of B exactly as at inference: the score of a color is the best cosine
among the regions of B with that color, divided by the temperature.  The loss is the
cross-entropy over the colors of B, in both directions, with an additive margin on the colors
of the regions that touch the region (log(1 + 2) through a black line, log(1 + 2 + 2) through a
color line): taking a neighbor's color is the error the method must not make.  A supervised
contrastive term over the regions of both frames (weight 0.5) regularizes the features.
Regions are pooled from their own patch tokens with the attention pooling of iroha.views.

Datasets are names from datasets.json; any dataset in the PaintBucket format can be used.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from iroha import config, contacts, data, views  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--train", nargs="+", required=True)
parser.add_argument("--val", nargs="+", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--dinov3-repo", default=str(config.REPO / "third_party/dinov3"))
parser.add_argument("--dinov3-weights", default=str(config.REPO / "checkpoints/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"))
parser.add_argument("--steps", type=int, default=4000)
parser.add_argument("--long", type=int, default=1920, help="long side of a frame in pixels")
parser.add_argument("--max-gap", type=int, default=19)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--rank", type=int, default=16)
parser.add_argument("--tau", type=float, default=0.05)
parser.add_argument("--neighbor-margin", type=float, default=2.0)
parser.add_argument("--line-margin", type=float, default=2.0)
parser.add_argument("--contrastive-weight", type=float, default=0.5)
parser.add_argument("--max-regions", type=int, default=768)
parser.add_argument("--eval-every", type=int, default=250)
parser.add_argument("--eval-pairs", type=int, default=24)
parser.add_argument("--workers", type=int, default=4)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda")


def clips_of(names):
    return [(name, config.dataset(name)[0], clip) for name in names
            for clip in data.list_clips(*config.dataset(name)) if len(clip.frames) >= 2]


def frame_item(root, tag, clip, number):
    """One frame: padded image, patch shares of its regions, their color labels, areas, and for every
    region the labels of the regions it touches with the color-line share of the contact."""
    frame = data.read_frame(root, clip.scene, number)
    canvas, resized = views.frame_at_long_side(frame.rgba, args.long)
    rows = frame.retained
    shares, pixels = views.patch_shares(frame.region_map, rows, resized, (canvas.shape[0] // views.PATCH, canvas.shape[1] // views.PATCH))
    source, target, weight = contacts.line_pixel_counts(frame.region_map, frame.line_map, rows)
    keep = pixels > 0
    colors = data.read_colors(root, clip.scene, number, frame.native_ids[rows]).astype(np.float64)
    alpha = colors[:, 3:4] / 255.0                      # a color is compared as it looks on white
    rgb = np.rint(colors[:, :3] * alpha + 255.0 * (1.0 - alpha)).astype(int)
    labels = [f"{tag}/{clip.name}|{tuple(c)}" for c in rgb.tolist()]
    touching = [dict() for _ in rows]
    for i, j, w in zip(source.tolist(), target.tolist(), weight):
        if keep[i] and keep[j]:
            share = float(w[1] + w[2]) / max(float(w.sum()), 1e-9)
            touching[i][labels[j]] = max(touching[i].get(labels[j], 0.0), share)
    index = np.flatnonzero(keep)
    return (torch.from_numpy(canvas), torch.from_numpy(shares[index].astype(np.float16)), [labels[i] for i in index],
            frame.areas[rows][index], [touching[i] for i in index])


class Pairs(torch.utils.data.IterableDataset):
    def __init__(self, clips):
        self.clips = clips

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        rng = random.Random(args.seed + 1000 * (worker.id if worker else 0) + int(time.time()))
        while True:
            tag, root, clip = rng.choice(self.clips)
            i = rng.randrange(len(clip.frames))
            j = rng.choice([k for k in range(max(0, i - args.max_gap), min(len(clip.frames), i + args.max_gap + 1)) if k != i])
            yield frame_item(root, tag, clip, clip.frames[i]), frame_item(root, tag, clip, clip.frames[j])


def contrastive(z, labels, tau=0.1):
    z = F.normalize(z.float(), dim=1)
    similarity = z @ z.t() / tau
    eye = torch.eye(len(labels), dtype=torch.bool, device=z.device)
    names = np.array(labels)
    positive = torch.from_numpy(names[:, None] == names[None, :]).to(z.device) & ~eye
    similarity = similarity.masked_fill(eye, -1e9)
    log_p = similarity - torch.logsumexp(similarity, dim=1, keepdim=True)
    has = positive.any(1)
    return -(log_p * positive).sum(1)[has].div(positive.sum(1)[has]).mean() if has.any() else z.sum() * 0


def matching_loss(query, query_labels, query_touching, reference, reference_labels):
    """The region-matching loss: cross-entropy of direct matching, with a margin on the colors of touching regions."""
    q, r = F.normalize(query.float(), dim=1), F.normalize(reference.float(), dim=1)
    colors = sorted(set(reference_labels))
    if len(colors) < 2:
        return None
    index = {c: k for k, c in enumerate(colors)}
    column = torch.tensor([index[l] for l in reference_labels], device=q.device)
    similarity = q @ r.t() / args.tau
    score = torch.full((len(query_labels), len(colors)), -1e4, device=q.device, dtype=similarity.dtype)
    score = score.scatter_reduce(1, column[None].expand(len(query_labels), -1), similarity, reduce="amax", include_self=True)
    target = torch.tensor([index.get(l, -1) for l in query_labels], device=q.device)
    keep = target >= 0
    if not keep.any():
        return None
    margin = np.zeros((len(query_labels), len(colors)), np.float32)
    for i, neighbors in enumerate(query_touching):
        for label, share in neighbors.items():
            k = index.get(label)
            if k is not None and k != int(target[i]):
                margin[i, k] = math.log(1 + args.neighbor_margin + (args.line_margin if share >= 0.5 else 0.0))
    return F.cross_entropy(score[keep] + torch.from_numpy(margin).to(q.device)[keep], target[keep])


model = views.load_dinov3(args.dinov3_repo, args.dinov3_weights, device)
views.add_lora(model, args.rank)
model.to(device)
pool = views.RegionAttentionPool().to(device)
parameters = [p for p in model.parameters() if p.requires_grad] + list(pool.parameters())
optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.01)
warmup = 200
schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (
    1 + np.cos(np.pi * min(1.0, max(0, s - warmup) / max(1, args.steps - warmup)))))
print(f"trainable parameters: {sum(p.numel() for p in parameters) / 1e6:.2f} M", flush=True)

# Fixed validation pairs: direct matching of one frame to another frame of its clip.
val_rng, val_items = random.Random(123), []
val_clips = clips_of(args.val)
for tag, root, clip in val_rng.sample(val_clips, min(args.eval_pairs, len(val_clips))):
    i = val_rng.randrange(len(clip.frames))
    j = val_rng.choice([k for k in range(len(clip.frames)) if k != i and abs(k - i) <= 8])
    val_items.append((frame_item(root, tag, clip, clip.frames[i]), frame_item(root, tag, clip, clip.frames[j])))


def region_features(item, train):
    canvas, shares, labels, areas, touching = item
    tokens = views.last_block_tokens(model, canvas.to(device), train)
    return pool(tokens, shares.to(device)), labels, areas, touching


@torch.no_grad()
def validate():
    model.eval()
    hit = total = 0
    for reference, query in val_items:
        fr, lr, _, _ = region_features(reference, False)
        fq, lq, _, _ = region_features(query, False)
        colors = sorted(set(lr))
        if len(colors) < 2:
            continue
        similarity = F.normalize(fq, dim=1) @ F.normalize(fr, dim=1).t()
        names = np.array(lr)
        score = torch.stack([similarity[:, torch.from_numpy(names == c).to(device)].max(1).values for c in colors], 1)
        predicted = [colors[k] for k in score.argmax(1).tolist()]
        present = [l in set(colors) for l in lq]
        hit += sum(p == l for p, l, ok in zip(predicted, lq, present) if ok); total += sum(present)
    model.train()
    return 100.0 * hit / max(total, 1)


log = open(out / "log.jsonl", "a")
best = validate()
print(f"step 0 (frozen backbone): validation accuracy {best:.2f}", flush=True)
log.write(json.dumps({"step": 0, "val": best}) + "\n"); log.flush()
best = -1.0
loader = iter(torch.utils.data.DataLoader(Pairs(clips_of(args.train)), batch_size=None, num_workers=args.workers, prefetch_factor=2))
recent, started = collections.deque(maxlen=50), time.time()
model.train()
for step in range(1, args.steps + 1):
    a, b = next(loader)
    fa, la, _, ta = region_features(a, True)
    fb, lb, _, tb = region_features(b, True)
    if len(la) + len(lb) > args.max_regions:      # cap the regions of a step (memory)
        ka = np.sort(np.random.default_rng(step).choice(len(la), min(len(la), args.max_regions // 2), replace=False))
        kb = np.sort(np.random.default_rng(step + 1).choice(len(lb), min(len(lb), args.max_regions // 2), replace=False))
        fa, la, ta = fa[torch.from_numpy(ka).to(device)], [la[k] for k in ka], [ta[k] for k in ka]
        fb, lb, tb = fb[torch.from_numpy(kb).to(device)], [lb[k] for k in kb], [tb[k] for k in kb]
    parts = [l for l in (matching_loss(fa, la, ta, fb, lb), matching_loss(fb, lb, tb, fa, la)) if l is not None]
    if not parts:
        continue
    matching = sum(parts) / len(parts)
    loss = matching + args.contrastive_weight * contrastive(torch.cat([fa, fb]), la + lb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, 1.0)
    optimizer.step(); schedule.step()
    recent.append(matching.item())
    if step % 25 == 0:
        print(f"step {step} matching loss {np.mean(recent):.3f} lr {schedule.get_last_lr()[0]:.2e} {(time.time() - started) / step:.2f} s/step", flush=True)
    if step % args.eval_every == 0 or step == args.steps:
        accuracy = validate()
        print(f"step {step}: validation accuracy {accuracy:.2f}", flush=True)
        log.write(json.dumps({"step": step, "val": accuracy, "loss": float(np.mean(recent))}) + "\n"); log.flush()
        state = {"lora": {k: v for k, v in model.state_dict().items() if k.endswith(".A") or k.endswith(".B")},
                 "pool": pool.state_dict(), "args": {"rank": args.rank, "long": args.long, "pool": "attn", "backbone": "dinov3"}, "step": step}
        torch.save(state, out / "last.pt")
        if accuracy > best:
            best = accuracy
            torch.save(state, out / "best.pt")
print("done; use --ft-checkpoint", out / "best.pt", "with scripts/extract_views.py")
