"""Offline DINOv2 integration tests.

A small local timm mock avoids downloading pretrained weights in unit tests.
Real pretrained weights still need to be downloaded by the user's environment.
"""
import sys
import types

import pytest
import torch
from torch import nn

from wafer_ssl.transformer import DINOv2Small, DINOV2_MODEL


class FakeViT(nn.Module):
    num_features = 12
    pretrained_cfg = {
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
    }

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, self.num_features)
        self.last_image_shape = None

    def forward(self, x):
        self.last_image_shape = tuple(x.shape)
        return self.proj(x.mean(dim=(-1, -2)))


@pytest.fixture
def fake_timm(monkeypatch):
    calls = []

    def create_model(name, *, pretrained, num_classes, img_size):
        calls.append((name, pretrained, num_classes, img_size))
        return FakeViT()

    monkeypatch.setitem(sys.modules, "timm", types.SimpleNamespace(create_model=create_model))
    return calls


def make_wafer(batch=2, size=64):
    # WM-811K one-hot code channels: 0 outside, 1 healthy, 2 defective.
    code = torch.zeros(batch, size, size, dtype=torch.long)
    code[:, 12:52, 12:52] = 1
    code[:, 28:32, 24:30] = 2
    return torch.nn.functional.one_hot(code, 3).permute(0, 3, 1, 2).float()


def test_pretrained_vit_linear_probe_is_frozen(fake_timm):
    model = DINOv2Small(n_classes=9, finetune=False, pretrained=True)
    assert fake_timm == [(DINOV2_MODEL, True, 0, 224)]
    model.train()
    assert model.classifier.training
    assert not model.backbone.training
    assert not any(param.requires_grad for param in model.backbone.parameters())

    x = make_wafer()
    scores = model(x)
    assert scores.shape == (2, 9)
    assert model.backbone.last_image_shape == (2, 3, 224, 224)
    scores.mean().backward()
    assert model.classifier.weight.grad is not None
    assert model.backbone.proj.weight.grad is None


def test_finetune_unfreezes_backbone(fake_timm):
    model = DINOv2Small(finetune=True, pretrained=False)
    model.train()
    assert model.backbone.training
    score = model(make_wafer()).sum()
    score.backward()
    assert model.backbone.proj.weight.grad is not None


def test_discrete_input_maps_to_fixed_normalized_palette(fake_timm):
    model = DINOv2Small(pretrained=False)
    x = make_wafer(1)
    rgb = model.preprocess(x)
    assert rgb.shape == (1, 3, 224, 224)
    assert rgb.isfinite().all()
    assert torch.unique(rgb[0, 0]).numel() <= 3


def test_wrong_channel_count_rejected(fake_timm):
    model = DINOv2Small(pretrained=False)
    with pytest.raises(ValueError, match="one-hot"):
        model(torch.zeros(1, 1, 64, 64))


def test_dinov2_uses_no_unlabeled_data(tmp_path):
    import json
    import numpy as np
    from types import SimpleNamespace
    from wafer_ssl.engine import make_loaders

    y = np.tile(np.arange(9), 10)
    arrays = {
        "y_l": y,
        "x_l": np.zeros((90, 64, 64), dtype=np.uint8),
        "lot_l": np.array(["l"] * 90),
        "x_u": np.zeros((0, 64, 64), dtype=np.uint8),
        "lot_u": np.array([], dtype=str),
        "splits": {"train": np.arange(72),
                   "val": np.arange(72, 81),
                   "test": np.arange(81, 90)},
    }
    (tmp_path / "metadata.json").write_text(
        json.dumps({"split": "stratified", "image_size": 64}), encoding="utf8"
    )
    args = SimpleNamespace(method="dinov2", backbone="dinov2_vits14",
                           data_dir=str(tmp_path), batch_size=2,
                           unlabeled_batch_size=2, workers=0, label_fraction=0.1,
                           seed=123, data_seed=42, unlabeled_source="real",
                           prior_mode="matched", u_size=0)
    loaders, protocol, ids = make_loaders(args, arrays)
    assert "unlabeled" not in loaders
    assert protocol["unlabeled_source"] == "none"
    assert len(ids) >= 9
