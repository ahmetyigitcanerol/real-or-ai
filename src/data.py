"""Dataset and transforms shared by all experiments.

Images come from data/processed (output of scripts/preprocess.py: short side
756 px, full frame, PNG). The models never see the whole image:
  - train: a random 224x224 crop at native scale + light augmentation
  - eval:  K fixed 224x224 crops (corners + center), logits averaged
The JPEG/blur augmentation is applied to BOTH classes, so compression or
softness alone cannot separate them.
"""
import csv
import io
import os
import random

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
CROP = 224


def load_manifest(path, split=None, generators=None):
    """Rows of manifest.csv; `generators` filters the AI rows (real rows are always kept)."""
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    if split:
        rows = [r for r in rows if r["split"] == split]
    if generators:
        gens = set(generators)
        rows = [r for r in rows if r["label"] == "real" or r["generator"] in gens]
    return rows


def _to_tensor(img):
    a = (np.asarray(img, np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(a.transpose(2, 0, 1).copy())


def random_jpeg(img, qmin=60, qmax=95):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=random.randint(qmin, qmax))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def eval_crops(img, k=5):
    """k=1: center; k=5: 4 corners + center; k=9: 3x3 grid."""
    w, h = img.size
    if k == 1:
        boxes = [((w - CROP) // 2, (h - CROP) // 2)]
    elif k == 5:
        boxes = [(0, 0), (w - CROP, 0), (0, h - CROP), (w - CROP, h - CROP),
                 ((w - CROP) // 2, (h - CROP) // 2)]
    else:
        xs, ys = np.linspace(0, w - CROP, 3).astype(int), np.linspace(0, h - CROP, 3).astype(int)
        boxes = [(x, y) for y in ys for x in xs]
    return [img.crop((x, y, x + CROP, y + CROP)) for x, y in boxes]


class ImageSet(Dataset):
    def __init__(self, rows, root, train, aug=True, eval_k=5, perturb=None):
        """perturb: optional fn(PIL)->PIL applied before cropping (robustness tests)."""
        self.rows, self.root, self.train, self.aug = rows, root, train, aug
        self.eval_k, self.perturb = eval_k, perturb

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(os.path.join(self.root, r["filename"])).convert("RGB")
        if self.perturb:
            img = self.perturb(img)
        y = torch.tensor(1.0 if r["label"] == "ai" else 0.0)
        if self.train:
            w, h = img.size
            x0, y0 = random.randint(0, w - CROP), random.randint(0, h - CROP)
            img = img.crop((x0, y0, x0 + CROP, y0 + CROP))
            if self.aug:
                if random.random() < 0.5:
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)
                if random.random() < 0.5:
                    img = random_jpeg(img)
                if random.random() < 0.3:
                    img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 1.5)))
            return _to_tensor(img), y
        crops = torch.stack([_to_tensor(c) for c in eval_crops(img, self.eval_k)])
        return crops, y  # (K,3,224,224)


def balanced_weights(rows):
    """Sampling weights so real and AI are drawn equally often (several generators
    means more AI rows than real ones)."""
    n_ai = sum(r["label"] == "ai" for r in rows)
    n_real = len(rows) - n_ai
    return [0.5 / n_ai if r["label"] == "ai" else 0.5 / n_real for r in rows]
