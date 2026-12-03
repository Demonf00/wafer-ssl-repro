"""Memory-mapped WM-811K datasets, controlled class-prior shifts and splits."""
from pathlib import Path
import json
import numpy as np
from torch.utils.data import Dataset
from .augment import augment_map, to_tensor
from .constants import CLASSES, N_CLASSES


def load_prepared(root):
    root = Path(root)
    if not (root / 'labeled_maps.npy').exists():
        raise FileNotFoundError(f'Missing prepared dataset at {root}. Run scripts/prepare_wm811k.py first.')
    return {
        'x_l': np.load(root / 'labeled_maps.npy', mmap_mode='r'),
        'y_l': np.load(root / 'labeled_labels.npy'),
        'lot_l': np.load(root / 'labeled_lots.npy'),
        'x_u': np.load(root / 'unlabeled_maps.npy', mmap_mode='r'),
        'lot_u': np.load(root / 'unlabeled_lots.npy'),
        'splits': dict(np.load(root / 'splits.npz')),
    }


def labeled_budget(train_ids, labels, fraction, seed):
    """Subsample labeled train samples; ensure at least one from each class."""
    if not (0 < fraction <= 1):
        raise ValueError('fraction must be in (0,1]')
    train_ids = np.asarray(train_ids, dtype=np.int64)
    if fraction == 1:
        return train_ids, np.array([], dtype=np.int64)
    rng = np.random.default_rng(seed)
    budget = max(N_CLASSES, int(round(len(train_ids) * fraction)))
    selected = []
    for cls in range(N_CLASSES):
        inds = train_ids[labels[train_ids] == cls]
        if not len(inds):
            raise ValueError(f'Training split has no samples of class {CLASSES[cls]}')
        selected.append(int(rng.choice(inds)))
    selected = np.array(selected, dtype=np.int64)
    remaining = np.setdiff1d(train_ids, selected)
    extra = rng.choice(remaining, size=min(budget-len(selected),len(remaining)), replace=False)
    selected = np.concatenate([selected, extra])
    held_out = np.setdiff1d(train_ids, selected)
    return rng.permutation(selected), held_out


def make_controlled_unlabeled(available, y, labeled_indices, mode, n_samples, seed):
    """Sample only from unused TRAIN labels; conceal those labels from trainer.

    When scarce classes cannot fill a target prior, class-conditional sampling
    uses replacement, and duplicate counts are recorded. Interpret carefully.
    """
    rng = np.random.default_rng(seed)
    available = np.asarray(available, dtype=np.int64)
    if len(available) == 0:
        raise ValueError('No hidden-label train samples remain. Use --label-fraction < 1.')
    counts = np.bincount(y[labeled_indices], minlength=N_CLASSES).astype(np.float64)
    base = counts / counts.sum()
    if mode == 'matched':
        prior = base
    elif mode == 'uniform':
        prior = np.ones(N_CLASSES, dtype=float) / N_CLASSES
    elif mode == 'reversed':
        # Reverse the *ranks* of class prevalence, not arbitrary class IDs.
        prevalence_order = np.argsort(base)
        reversed_prior = np.empty_like(base)
        reversed_prior[prevalence_order] = base[prevalence_order[::-1]]
        prior = reversed_prior
    else:
        raise ValueError(f'Unknown prior mode: {mode}')
    present = np.array([np.any(y[available] == cls) for cls in range(N_CLASSES)])
    if np.any((prior > 0) & ~present):
        raise ValueError('A controlled class is absent from hidden-label TRAIN pool')
    prior = prior * present
    prior = prior / prior.sum()
    target_counts = rng.multinomial(n_samples, prior)
    chunks=[]
    replacements={}
    for cls,n in enumerate(target_counts):
        if n == 0: continue
        candidates = available[y[available] == cls]
        if n <= len(candidates):
            draws = rng.choice(candidates, size=n, replace=False)
        else:
            # Use every available distinct wafer once, then make only the
            # unavoidable repeated draws. A single choice(replace=True)
            # unnecessarily drops unique examples and inflates duplicates.
            extras = rng.choice(candidates, size=n-len(candidates), replace=True)
            draws = rng.permutation(np.concatenate([candidates, extras]))
            replacements[CLASSES[cls]] = int(n-len(candidates))
        chunks.append(draws)
    selected = rng.permutation(np.concatenate(chunks))
    realized = np.bincount(y[selected], minlength=N_CLASSES) / len(selected)
    info = {'mode': mode, 'target_prior': prior.tolist(),
            'realized_prior': realized.tolist(),
            'n_selected': len(selected), 'unique_samples': int(len(np.unique(selected))),
            'duplicate_count': int(len(selected)-len(np.unique(selected))),
            'duplicate_fraction': float(1-len(np.unique(selected))/len(selected)),
            'replacement_necessary_for_classes': replacements}
    return selected, info


class WaferDataset(Dataset):
    def __init__(self, maps, indices, labels=None, kind='labeled', seed=42):
        self.maps = maps
        self.indices = np.asarray(indices, dtype=np.int64)
        self.labels = labels
        self.kind = kind
        self.seed = seed

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        idx=int(self.indices[index])
        a=np.asarray(self.maps[idx], dtype=np.uint8)
        # Fresh generator is based on worker-local NumPy global RNG to change
        # views between epochs while remaining controllable with worker seed.
        rng=np.random.default_rng(np.random.randint(0,2**31-1))
        if self.kind == 'labeled':
            return to_tensor(augment_map(a, rng)), int(self.labels[idx])
        if self.kind == 'eval':
            return to_tensor(a), int(self.labels[idx])
        if self.kind in ('unlabeled', 'unlabeled_diagnostic'):
            views = (to_tensor(augment_map(a, rng)), to_tensor(augment_map(a, rng, strong=True)))
            return (*views, int(self.labels[idx])) if self.kind == 'unlabeled_diagnostic' else views
        if self.kind == 'simclr':
            return to_tensor(augment_map(a, rng, strong=True)), to_tensor(augment_map(a, rng, strong=True))
        raise ValueError(self.kind)


def write_protocol(output_dir, info):
    path=Path(output_dir); path.mkdir(parents=True, exist_ok=True)
    (path/'protocol.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
