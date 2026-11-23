"""Load the PD12M subset (see download_pd12m.py) as PyTorch tensors in [0, 1]."""
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data" / "pd12m" / "images"      # default; Colab passes its own folder
IDS_CSV = Path(__file__).with_name("pd12m_ids.csv")


def ids(split: str, images: Path = IMAGES) -> list[str]:
    """Image IDs of one split ('train', 'val' or 'test') that are on disk, in the order of the ID list."""
    with open(IDS_CSV) as f:
        return [r["id"] for r in csv.DictReader(f) if r["split"] == split and (images / f"{r['id']}.jpg").exists()]


def load(image_id: str, images: Path = IMAGES) -> np.ndarray:
    """One full stored image (short side 512) as H x W x 3 uint8."""
    return np.array(Image.open(images / f"{image_id}.jpg").convert("RGB"))


class Crops(Dataset):
    """Square crops. Training: a random crop and a random left-right flip. Validation: the centre."""

    def __init__(self, split: str, size: int = 256, train: bool = True, images: Path = IMAGES):
        self.images = Path(images)
        self.ids, self.size, self.train = ids(split, self.images), size, train

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        a = load(self.ids[i], self.images)
        h, w, s = a.shape[0], a.shape[1], self.size
        if self.train:
            # torch's random numbers (not numpy's): PyTorch gives each loader worker its own seed.
            y = int(torch.randint(0, h - s + 1, ()))
            x = int(torch.randint(0, w - s + 1, ()))
        else:
            y, x = (h - s) // 2, (w - s) // 2
        a = a[y:y + s, x:x + s]
        if self.train and torch.rand(()) < 0.5:
            a = a[:, ::-1]
        return torch.from_numpy(a.copy()).permute(2, 0, 1).float() / 255


class ResumableSampler(Sampler):
    """Shuffles the training images in an order fixed by (seed, epoch), and can start mid-epoch.

    After a crash or a Colab disconnect we rebuild the same order for that epoch and skip the
    batches already done, so training continues from the exact batch where it stopped.
    """

    def __init__(self, n: int, batch: int, seed: int = 0):
        self.n, self.batch, self.seed = n, batch, seed
        self.epoch, self.start_batch = 0, 0

    def set_position(self, epoch: int, start_batch: int = 0):
        self.epoch, self.start_batch = epoch, start_batch

    def batches_per_epoch(self) -> int:
        return self.n // self.batch                           # the last incomplete batch is dropped

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 100_003 + self.epoch)
        order = torch.randperm(self.n, generator=g)[: self.batches_per_epoch() * self.batch]
        return iter(order[self.start_batch * self.batch:].tolist())

    def __len__(self):
        return (self.batches_per_epoch() - self.start_batch) * self.batch
