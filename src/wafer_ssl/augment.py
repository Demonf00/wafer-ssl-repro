"""Discrete, wafer-compatible augmentation: 90-degree rotations and mirroring.

Images encode outside/normal/failed die as integers 0/1/2. Avoid image
interpolation or color jitter that would create invalid die values.
"""
import numpy as np
import torch
import torch.nn.functional as F


def augment_map(a, rng, strong=False):
    a = np.asarray(a, dtype=np.uint8)
    if rng.random() < .5:
        a = np.flip(a, axis=0)
    if rng.random() < .5:
        a = np.flip(a, axis=1)
    a = np.rot90(a, k=int(rng.integers(0, 4))).copy()
    if strong and rng.random() < .5:
        # Keep the wafer outline valid; modest die dropout may hide defect
        # evidence and MUST be analyzed in an augmentation ablation.
        inside = (a != 0)
        a = a.copy()
        drop = rng.random(a.shape) < .015
        a[inside & drop] = 1
    return a


def to_tensor(a):
    x = torch.from_numpy(np.array(a, dtype=np.int64, copy=True))
    return F.one_hot(x, num_classes=3).permute(2, 0, 1).float()
