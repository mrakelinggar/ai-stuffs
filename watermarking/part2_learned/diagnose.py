"""What did the encoder actually learn? The checks we first ran by hand in Colab, as code.

    python -m part2_learned.diagnose --run ref_hidden --ckpt-dir CHECKPOINTS --images IMAGES

Prints the numbers and any red flags, and saves <run>_change.png (original | watermarked |
change x10, grey = no change) next to the checkpoint. train.py runs the same checks at every
validation and prints the red flags.

The red-flag thresholds are rules of thumb from our own failed runs (a collapse to "hide nothing",
a colour-tint shortcut and a colour-grading shortcut), not standard values.
"""
import argparse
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
def diagnose(enc, dec, x, n_bits, seed=1):
    """Watermark a batch x (B,3,H,W in 0-1) with fixed random messages and measure what the change is made of."""
    was_training = enc.training, dec.training
    enc.eval(), dec.eval()
    bits = torch.randint(0, 2, (len(x), n_bits), generator=torch.Generator().manual_seed(seed)).float().to(x.device)
    y = enc(x, bits).float()
    y = (y * 255).round() / 255                                  # saved as an 8-bit image
    ok = ((dec(y).float() > 0).float() == bits).float()
    enc.train(was_training[0]), dec.train(was_training[1])

    x = x.float()
    r = y - x
    energy = (r ** 2).sum().item() or 1e-12
    flat = r.mean(dim=(2, 3))                                    # flat colour shift per image and channel
    xc = x - x.mean(dim=(2, 3), keepdim=True)
    gain = (r * xc).sum(dim=(2, 3)) / (xc * xc).sum(dim=(2, 3)).clamp_min(1e-12)   # contrast change per channel
    h, w = r.shape[-2:]
    k = max(1, min(32, h // 4, w // 4))
    low = F.interpolate(F.avg_pool2d(r, k), size=(h, w), mode="bilinear", align_corners=False)
    m = torch.zeros_like(r[:1, :1])
    e = max(1, min(16, h // 8, w // 8))
    m[..., :e, :] = 1; m[..., -e:, :] = 1; m[..., :e] = 1; m[..., -e:] = 1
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
        "corr_flat": _corr(b_np, flat.cpu().numpy()),             # bits x (R, G, B)
        "corr_contrast": _corr(b_np, gain.cpu().numpy()),
    }


def red_flags(d, acc_by_edit=None):
    """Plain-language warnings for the failure patterns we've seen."""
    out = []
    few = len(d["x"]) < 16          # per-bit numbers and correlations are too noisy on a handful of images
    if d["psnr"] > 55 and d["acc"] < 0.55:
        out.append(f"hiding nothing: the change is almost zero (PSNR {d['psnr']:.0f} dB) and bits are guessed "
                   f"({d['acc']:.0%}). The image goal is winning; lower the image weight.")
    good = int((d["acc_per_bit"] >= 0.9).sum())
    n = len(d["acc_per_bit"])
    if not few and 0 < good < n and d["acc"] < 0.85:
        out.append(f"only {good} of {n} bits are read (>= 90%); the rest are guessed. Typical of a shortcut.")
    tint = np.abs(d["corr_flat"]).max(1)
    if not few and d["flat_share"] > 0.4 and (tint > 0.6).any():
        out.append(f"colour-tint shortcut: {d['flat_share']:.0%} of the change is a flat colour shift, "
                   f"and bit(s) {list(np.where(tint > 0.6)[0])} follow it.")
    grade = np.abs(d["corr_contrast"]).max(1)
    if not few and d["contrast_share"] > 0.25 and (grade > 0.6).any():
        out.append(f"colour-grading shortcut: {d['contrast_share']:.0%} of the change is a contrast/colour-strength "
                   f"change, and bit(s) {list(np.where(grade > 0.6)[0])} follow it.")
    if not few and d["border_share"] > 2 * d["border_area"]:
        out.append(f"border shortcut: {d['border_share']:.0%} of the change sits in the border "
                   f"({d['border_area']:.0%} of the area).")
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
        f"share of the change that is: flat colour shift {d['flat_share']:.0%} | contrast/colour strength "
        f"{d['contrast_share']:.0%} | coarse blobs {d['coarse_share']:.0%} | border {d['border_share']:.0%} "
        f"(border area {d['border_area']:.0%})",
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
