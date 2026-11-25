"""Pretrained DINOv2-Small ViT baseline for WM-811K.

The public timm checkpoint is pretrained on *external* images, not the WM-811K
unlabeled pool. This is a pretrained-transfer baseline, not a fifth from-scratch
wafer SSL algorithm or a reproduction of a published wafer-specific model.

Wafer maps arrive as 3-channel one-hot tensors of die codes 0/1/2. They are
mapped to an explicit RGB palette before ImageNet normalization, and resized
with nearest-neighbor interpolation to preserve discrete wafer structure.
"""
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F


DINOV2_MODEL = "vit_small_patch14_dinov2.lvd142m"


class DINOv2Small(nn.Module):
    """DINOv2 ViT-S/14 + new 9-class head; frozen linear probe by default."""

    def __init__(self, n_classes=9, finetune=False, image_size=224,
                 pretrained=True):
        super().__init__()
        if image_size <= 0 or image_size % 14 != 0:
            raise ValueError("DINOv2 ViT-S/14 input size must be divisible by 14")
        try:
            import timm
        except ImportError as exc:
            raise ImportError(
                "DINOv2 requires timm. Install with "
                "'uv pip install -e \".[transformer]\"' or "
                "'uv pip install -e \".[notebook,download,dev]\"'."
            ) from exc

        self.image_size = image_size
        self.finetune = finetune
        # The timm checkpoint defaults to 518px; adapting img_size causes
        # positional embeddings to be resized at checkpoint load time.
        self.backbone = timm.create_model(
            DINOV2_MODEL, pretrained=pretrained, num_classes=0,
            img_size=image_size,
        )
        self.classifier = nn.Linear(self.backbone.num_features, n_classes)
        if not finetune:
            self.backbone.requires_grad_(False)
            self.backbone.eval()

        # Rows: outside-wafer / working die / failed die.
        palette = torch.tensor([
            [0.06, 0.08, 0.11],  # dark background
            [0.30, 0.70, 0.85],  # working die: cyan
            [0.93, 0.28, 0.23],  # failed die: red
        ], dtype=torch.float32)
        self.register_buffer("palette", palette, persistent=False)
        cfg = getattr(self.backbone, "pretrained_cfg", {}) or {}
        mean = cfg.get("mean", (0.485, 0.456, 0.406))
        std = cfg.get("std", (0.229, 0.224, 0.225))
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

    def preprocess(self, one_hot):
        """[B,3,H,W] discrete one-hot wafer -> [B,3,224,224] normalized RGB."""
        if one_hot.ndim != 4 or one_hot.shape[1] != 3:
            raise ValueError("Expected one-hot wafer tensors with shape [B,3,H,W]")
        # Linear combination of mutually exclusive die-code indicator channels.
        rgb = torch.einsum("bchw,cd->bdhw", one_hot.float(), self.palette)
        rgb = F.interpolate(rgb, size=(self.image_size, self.image_size), mode="nearest")
        return (rgb - self.mean) / self.std

    def train(self, mode=True):
        super().train(mode)
        # A frozen encoder must remain in eval mode (dropout/stochastic depth).
        if not self.finetune:
            self.backbone.eval()
        return self

    def forward(self, x):
        images = self.preprocess(x)
        with nullcontext() if self.finetune else torch.no_grad():
            features = self.backbone(images)
        return self.classifier(features)
