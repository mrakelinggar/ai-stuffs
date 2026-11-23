"""Score a watermarking method: hide the message, apply every edit, count the bits that come back."""
import csv
from pathlib import Path

import numpy as np
from skimage.metrics import peak_signal_noise_ratio

from common.attacks import EDITS
from common.message import MESSAGE_BITS


def bit_accuracy(found: np.ndarray, expected: np.ndarray = MESSAGE_BITS) -> float:
    """Share of bits that came back right. 1.0 = perfect, about 0.5 = no better than random guessing (message lost)."""
    return float((np.asarray(found) == expected).mean())


def looks_different(original: np.ndarray, marked: np.ndarray) -> float:
    """PSNR in dB: higher = harder to see. Above ~40 dB the change is very hard to spot."""
    return float(peak_signal_noise_ratio(original, marked))


def score(method, image: np.ndarray) -> dict:
    """Run one method through every edit. Returns {'psnr': ..., 'accuracy': {edit: share}}."""
    marked = method.embed(image, MESSAGE_BITS)
    accuracy = {name: bit_accuracy(method.extract(edit(marked))) for name, edit in EDITS.items()}
    return {"psnr": looks_different(image, marked), "accuracy": accuracy, "marked": marked}


def save_csv(results: dict, path: Path) -> None:
    """results = {method name: score(...)} -> one row per method."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "psnr_db", *EDITS])
        for name, r in results.items():
            w.writerow([name, f"{r['psnr']:.1f}", *(f"{r['accuracy'][e]:.3f}" for e in EDITS)])
