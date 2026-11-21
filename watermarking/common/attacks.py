"""Everyday edits a watermark has to survive.

Each edit takes an RGB image (H x W x 3, uint8) and returns an edited image of the same size,
so every method can be scored the same way.
"""
import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def _pil(a: np.ndarray) -> Image.Image:
    return Image.fromarray(a)


def no_edit(a):
    return a.copy()


def jpeg(quality: int):
    def edit(a):
        buf = io.BytesIO()
        _pil(a).save(buf, "JPEG", quality=quality)
        return np.array(Image.open(buf).convert("RGB"))
    return edit


def half_size_and_back(a):
    h, w = a.shape[:2]
    return np.array(_pil(a).resize((w // 2, h // 2), Image.BILINEAR).resize((w, h), Image.BILINEAR))


def crop_edges(a):
    """Trim 5% off every side, then stretch back to the original size."""
    h, w = a.shape[:2]
    dy, dx = h // 20, w // 20
    return np.array(_pil(a[dy:h - dy, dx:w - dx]).resize((w, h), Image.BILINEAR))


def slight_blur(a):
    return np.array(_pil(a).filter(ImageFilter.GaussianBlur(radius=1)))


def brighter(a):
    return np.array(ImageEnhance.Brightness(_pil(a)).enhance(1.2))


def rotate_5(a):
    return np.array(_pil(a).rotate(5, resample=Image.BILINEAR))


# Order matters: it is the column order of every chart and table.
EDITS = {
    "No edit": no_edit,
    "JPEG 90": jpeg(90),
    "JPEG 75": jpeg(75),
    "JPEG 50": jpeg(50),
    "Half size & back": half_size_and_back,
    "Crop edges": crop_edges,
    "Slight blur": slight_blur,
    "Brighter": brighter,
    "Rotate 5°": rotate_5,
}
