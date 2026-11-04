"""Canonical WM-811K label order (unchanged across experiments)."""
CLASSES = ('none', 'Center', 'Donut', 'Edge-Loc', 'Edge-Ring', 'Loc', 'Near-full', 'Random', 'Scratch')
CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CLASSES)}
N_CLASSES = len(CLASSES)
