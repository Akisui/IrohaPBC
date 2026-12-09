"""CLIP ViT-L/14 as a matcher through PeCA's generic `timm` feature path.

PeCA ships no CLIP configuration; this adapter is ours.  PeCA's files are not edited: only
`BackboneOnlyModel._load_timm` is wrapped in this process, so that a model id starting with
PREFIX builds the wrapper below instead of calling `timm.create_model`.  Everything after
loading is PeCA's code: bilinear resize to `memory.timm.input_size`, `forward_features`,
class token dropped, 512 x 512 segment pooling, ARE / PA / CT.

The wrapper returns what timm's `forward_features` returns for a CLIP ViT: all tokens (class
token first) after the final LayerNorm.  Weights: OpenAI CLIP ViT-L/14 from Hugging Face.
Positional embeddings are interpolated (bicubic) from 16 x 16 to the 37 x 37 grid of a
518 x 518 input, the input size PeCA uses for its other ViT-L/14 (DINOv2).
"""
from __future__ import annotations

import types

import torch

PREFIX = "iroha-adapter/hf-clip:"
MODEL_ID = PREFIX + "openai/clip-vit-large-patch14"
INPUT_SIZE = [518, 518]


class ClipAsTimm(torch.nn.Module):
    def __init__(self, hf_id: str):
        super().__init__()
        from transformers import CLIPVisionModel
        self.clip = CLIPVisionModel.from_pretrained(hf_id)
        patch = int(self.clip.config.patch_size)
        self.patch_embed = types.SimpleNamespace(grid_size=None, patch_size=(patch, patch))   # read by PeCA
        self.embed_dim = int(self.clip.config.hidden_size)
        tower = getattr(self.clip, "vision_model", self.clip)
        self.final_norm = tower.post_layernorm

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        out = self.clip(pixel_values=images, interpolate_pos_encoding=True)
        return self.final_norm(out.last_hidden_state)

    forward = forward_features


def install() -> None:
    """Wrap PeCA's timm loader for ids that start with PREFIX; other ids are unchanged."""
    import peca.models.backbone_only as backbone_only
    cls = backbone_only.BackboneOnlyModel
    if getattr(cls._load_timm, "_iroha_clip_adapter", False):
        return
    original = cls._load_timm

    def _load_timm(self, model_type, pretrained=True):
        if not str(model_type).startswith(PREFIX):
            return original(self, model_type, pretrained)
        if self.timm is None:
            model = ClipAsTimm(str(model_type)[len(PREFIX):]).eval().to(self.device)
            model.requires_grad_(False)
            self.timm = model

    _load_timm._iroha_clip_adapter = True
    cls._load_timm = _load_timm
