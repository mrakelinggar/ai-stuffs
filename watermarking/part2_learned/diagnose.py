"""What did the encoder actually learn? The checks we first ran by hand in Colab, as code.

    python -m part2_learned.diagnose --run ref_hidden --ckpt-dir CHECKPOINTS --images IMAGES

Prints the numbers and any red flags, and saves <run>_change.png (original | watermarked |
change x10, grey = no change) next to the checkpoint. train.py runs the same checks at every
validation and prints the red flags.

The border test puts the outer pixels back to the original and reads the bits again: if accuracy
drops, the decoder relies on the border (fragile to cropping). Extra change in the border alone is
not flagged; zero padding in the convolutions often leaves some there.

The red-flag thresholds are rules of thumb from our own failed runs (a collapse to "hide nothing",
a colour-tint shortcut and a colour-grading shortcut), not standard values.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from part2_learned.data import IMAGES, Crops
from part2_learned.model import build_models


def _psnr(a, b):
    mse = F.mse_loss(a.float(), b.float()).item()
    return 10 * np.log10(1 / max(mse, 1e-12))


def _corr(bits, feats):
    """Correlation of each bit (rows) with each feature column (cols); 0 where a column doesn't vary."""
    b = bits - bits.mean(0)
    f = feats - feats.mean(0)
    denom = np.sqrt((b ** 2).sum(0))[:, None] * np.sqrt((f ** 2).sum(0))[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        c = (b.T @ f) / denom
    return np.nan_to_num(c)


@torch.no_grad()
def diagnose(enc, dec, x, n_bits, seed=1, chunk=16):
    """Watermark a batch x (B,3,H,W in 0-1) with fixed random messages and measure what the change is made of.

    The networks run `chunk` images at a time (a full-resolution decoder on 128 images of 256 px at
    once needs more GPU memory than Colab has); the measurements are then made on the CPU.
    """
    was_training = enc.training, dec.training
    enc.eval(), dec.eval()
    dev = x.device
    bits = torch.randint(0, 2, (len(x), n_bits), generator=torch.Generator().manual_seed(seed)).float()
    h, w = x.shape[-2:]
    # Border mask: the outer e pixels on every side. e scales with the size (8 px at 128, 16 px at 256),
    # so the border is always ~23% of the image. Until 2026-12-06 it was 16 px at 128 (44% of the image).
    m = torch.zeros(1, 1, h, w)
    e = max(1, min(16, h // 16, w // 16))
    m[..., :e, :] = 1; m[..., -e:, :] = 1; m[..., :e] = 1; m[..., -e:] = 1
    # Control: a centred square of the same area. Putting back ANY 23% of the change costs some accuracy;
    # the border only matters if putting it back costs clearly more than putting back the centre.
    side = min(h, w, max(1, round(math.sqrt(m.mean().item() * h * w))))
    c = torch.zeros(1, 1, h, w)
    t, l = (h - side) // 2, (w - side) // 2
    c[..., t:t + side, l:l + side] = 1
    mb, cb = m.to(dev), c.to(dev)
    ys, oks, oks_reset, oks_only, oks_centre = [], [], [], [], []

    def read(img, bb):
        return ((dec(img).float() > 0).float() == bb).float().cpu()

    for i in range(0, len(x), chunk):
        xb, bb = x[i:i + chunk], bits[i:i + chunk].to(dev)
        yb = (enc(xb, bb).float().clamp(0, 1) * 255).round() / 255   # saved as an 8-bit image
        oks.append(read(yb, bb))
        oks_reset.append(read(yb * (1 - mb) + xb.float() * mb, bb))   # border put back to the original
        oks_only.append(read(xb.float() * (1 - mb) + yb * mb, bb))    # only the border change kept
        oks_centre.append(read(yb * (1 - cb) + xb.float() * cb, bb))  # control: the centre put back
        ys.append(yb.cpu())
    enc.train(was_training[0]), dec.train(was_training[1])
    y, ok, x = torch.cat(ys), torch.cat(oks), x.float().cpu()
    ok_reset, ok_only, ok_centre = torch.cat(oks_reset), torch.cat(oks_only), torch.cat(oks_centre)
    r = y - x
    energy = (r ** 2).sum().item() or 1e-12
    flat = r.mean(dim=(2, 3))                                    # flat colour shift per image and channel
    xc = x - x.mean(dim=(2, 3), keepdim=True)
    gain = (r * xc).sum(dim=(2, 3)) / (xc * xc).sum(dim=(2, 3)).clamp_min(1e-12)   # contrast change per channel
    k = max(1, min(32, h // 4, w // 4))
    low = F.interpolate(F.avg_pool2d(r, k), size=(h, w), mode="bilinear", align_corners=False)
    b_np = bits.cpu().numpy()
    return {
        "x": x, "y": y,
        "psnr": _psnr(x, y),
        "acc": ok.mean().item(),
        "acc_per_bit": ok.mean(0).cpu().numpy(),
        "flat_share": (flat ** 2).sum().item() * h * w / energy,
        "contrast_share": ((gain[..., None, None] * xc) ** 2).sum().item() / energy,
        "coarse_share": (low ** 2).sum().item() / energy,
        "border_share": (r ** 2 * m).sum().item() / energy,
        "border_area": m.mean().item(),
        "border_px": e,
        "acc_border_reset": ok_reset.mean().item(),             # does the decoder need the border?
        "acc_per_bit_border_reset": ok_reset.mean(0).numpy(),
        "acc_border_only": ok_only.mean().item(),               # can the border alone carry the bits?
        "acc_centre_reset": ok_centre.mean().item(),            # control: same area, in the middle
        "acc_per_bit_centre_reset": ok_centre.mean(0).numpy(),
        "corr_flat": _corr(b_np, flat.cpu().numpy()),             # bits x (R, G, B)
        "corr_contrast": _corr(b_np, gain.cpu().numpy()),
    }


def _border_drop(d):
    """Accuracy lost when the border is put back to the original: overall, largest single bit, which bit.
    When the centre control was measured, both numbers are net of it (border drop minus centre drop)."""
    if "acc_border_reset" not in d:
        return 0.0, 0.0, None
    per = d["acc_per_bit"] - d["acc_per_bit_border_reset"]
    drop = d["acc"] - d["acc_border_reset"]
    if "acc_centre_reset" in d:
        per = per - (d["acc_per_bit"] - d["acc_per_bit_centre_reset"])
        drop -= d["acc"] - d["acc_centre_reset"]
    return drop, float(per.max()), int(per.argmax())


def red_flags(d, acc_by_edit=None):
    """Plain-language warnings for the failure patterns we've seen."""
    out = []
    few = len(d["x"]) < 16          # per-bit numbers and correlations are too noisy on a handful of images
    if d["psnr"] > 55 and d["acc"] < 0.55:
        out.append(f"hiding nothing: the change is almost zero (PSNR {d['psnr']:.0f} dB) and bits are guessed "
                   f"({d['acc']:.0%}). The image goal is winning; lower the image weight.")
    per_bit = d["acc_per_bit"]
    good, n = int((per_bit >= 0.9).sum()), len(per_bit)
    rest = per_bit[per_bit < 0.9]
    if not few and 0 < good < n and rest.mean() < 0.6:          # a few bits read, the rest near chance
        out.append(f"only {good} of {n} bits are read (>= 90%); the rest are guessed "
                   f"(average {rest.mean():.0%}). Typical of a shortcut.")
    tint = np.abs(d["corr_flat"]).max(1)
    if not few and d["flat_share"] > 0.4 and (tint > 0.6).any():
        out.append(f"colour-tint shortcut: {d['flat_share']:.0%} of the change is a flat colour shift, "
                   f"and bit(s) {list(np.where(tint > 0.6)[0])} follow it.")
    grade = np.abs(d["corr_contrast"]).max(1)
    if not few and d["contrast_share"] > 0.25 and (grade > 0.6).any():
        out.append(f"colour-grading shortcut: {d['contrast_share']:.0%} of the change is a contrast/colour-strength "
                   f"change, and bit(s) {list(np.where(grade > 0.6)[0])} follow it.")
    # Judged on what the decoder needs (the causal test against the centre control), not on where the
    # change sits: the old "share > 2 x area" condition could never fire at 128 px and hid hidden128's shortcut.
    drop, bit_drop, worst = _border_drop(d)
    if not few and (drop > 0.03 or bit_drop > 0.2):
        ctrl = f", vs {d['acc_centre_reset']:.0%} with the centre put back" if "acc_centre_reset" in d else ""
        out.append(f"border shortcut: the decoder needs the border: putting it back drops accuracy from "
                   f"{d['acc']:.0%} to {d['acc_border_reset']:.0%}{ctrl} (bit {worst}: -{bit_drop:.0%} more). "
                   f"{d['border_share']:.0%} of the change sits there ({d['border_area']:.0%} of the area).")
    if acc_by_edit:
        v = np.array(list(acc_by_edit.values()))
        if 0.55 < v.mean() < 0.97 and v.max() - v.min() < 0.015:
            out.append("accuracy is the same under every edit (JPEG, blur, rotation...): the signal is probably "
                       "image-wide (colour or contrast), not a fine pattern.")
    return out


def change_picture(d, path, n=3):
    """Save original | watermarked | change x10 (grey = no change) for the first n images."""
    x, y = d["x"][:n], d["y"][:n]
    rows = [torch.cat([x[i], y[i], ((y[i] - x[i]) * 10 + 0.5).clamp(0, 1)], dim=2) for i in range(len(x))]
    pic = (torch.cat(rows, dim=1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(pic).save(path)
    return path


def report(d):
    lines = [
        f"PSNR {d['psnr']:.1f} dB | bit accuracy (no edit) {d['acc']:.1%}",
        "accuracy per bit: " + " ".join(f"{v:.0%}" for v in d["acc_per_bit"]),
        *(["(the change is almost zero, so the shares below describe rounding noise, not a watermark)"]
          if d["psnr"] > 55 else []),
        f"share of the change that is: flat colour shift {d['flat_share']:.0%} | contrast/colour strength "
        f"{d['contrast_share']:.0%} | coarse blobs {d['coarse_share']:.0%} | border {d['border_share']:.0%} "
        f"(border area {d['border_area']:.0%})",
        *([f"border test ({d['border_px']} px on every side): accuracy with the border put back to the original "
           f"{d['acc_border_reset']:.1%} (largest single-bit drop: bit {_border_drop(d)[2]}, "
           f"-{_border_drop(d)[1]:.0%} beyond the centre control) | with only the border change kept "
           f"{d['acc_border_only']:.1%}" + (f" | control, centre put back {d['acc_centre_reset']:.1%}"
                                            if "acc_centre_reset" in d else "")]
          if "acc_border_reset" in d else []),
        "strongest link of each bit with a colour tint (R/G/B): " +
        " ".join(f"{v:.2f}" for v in np.abs(d["corr_flat"]).max(1)),
        "strongest link of each bit with a contrast change (R/G/B): " +
        " ".join(f"{v:.2f}" for v in np.abs(d["corr_contrast"]).max(1)),
    ]
    flags = red_flags(d)
    lines += [f"RED FLAG: {f}" for f in flags] or ["no red flags"]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name (loads <run>.pt)")
    ap.add_argument("--ckpt-dir", type=Path, default=Path(__file__).resolve().parents[1] / "checkpoints")
    ap.add_argument("--images", type=Path, default=IMAGES)
    ap.add_argument("--n", type=int, default=128, help="validation images to use")
    args = ap.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt_dir / f"{args.run}.pt", map_location=dev, weights_only=False)
    cfg = ck["args"]
    enc, dec = (m.to(dev) for m in build_models(cfg))
    enc.load_state_dict(ck["encoder"]); dec.load_state_dict(ck["decoder"])
    loader = DataLoader(Crops("val", cfg.get("crop", 256), train=False, images=args.images), batch_size=32)
    x = torch.cat([b for _, b in zip(range((args.n + 31) // 32), loader)])[: args.n].to(dev)
    d = diagnose(enc, dec, x, cfg.get("bits", 32))
    print(f"{args.run} at step {ck.get('step')}")
    print(report(d))
    print("picture:", change_picture(d, args.ckpt_dir / f"{args.run}_change.png"))
    return d


if __name__ == "__main__":
    main()
