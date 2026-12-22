"""The Part 2 scorecard: our trained encoder/decoder pairs on the held-out test images, under Part 1's edits.

    python -m part2_learned.scorecard --runs hidden128b hidden128b_noise hidden128b_hnoise --ckpt-dir checkpoints/modal

Same 9 edits as Part 1 (common/attacks.py: real JPEG, PIL resize/crop/blur/brightness/rotate), applied to
the watermarked image saved as 8-bit, so the numbers line up with Part 1's table. Differences from Part 1:
1,000 test images (never seen in training or validation) instead of one photo, the centre 128 x 128 crop
(the size the models were trained at), and 30 random bits per image (fixed seed) instead of 'CAFE'.

Writes figures/p2_scorecard.csv (one row per run: PSNR + accuracy per edit) and figures/p2_bits.csv
(accuracy of every bit with no edit, one row per run).
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from common.attacks import EDITS
from part2_learned.data import IMAGES, Crops
from part2_learned.model import build_models

ROOT = Path(__file__).resolve().parents[1]


def _to_uint8(t):
    """B x 3 x H x W in 0-1 -> list of H x W x 3 uint8 arrays."""
    return [a for a in (t.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()]


def _to_tensor(arrays, dev):
    return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).float().div(255).to(dev)


def load_run(path: Path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    enc, dec = (m.to(dev).eval() for m in build_models(ck["args"]))
    enc.load_state_dict(ck["encoder"]); dec.load_state_dict(ck["decoder"])
    return enc, dec, ck["args"], ck.get("step")


@torch.no_grad()
def score_run(enc, dec, batches, n_bits, dev, seed=0):
    """Mean PSNR, accuracy per edit, and accuracy per bit (no edit) over all images in `batches`."""
    g = torch.Generator().manual_seed(seed)           # same messages for every run
    correct = {e: 0.0 for e in EDITS}
    per_bit = torch.zeros(n_bits)
    psnrs, n = [], 0
    for x in batches:
        x = x.to(dev)
        bits = torch.randint(0, 2, (len(x), n_bits), generator=g).float()
        marked = _to_uint8(enc(x, bits.to(dev)))     # saved as an 8-bit image, as a reader would
        orig = _to_uint8(x)
        for o, m in zip(orig, marked):
            mse = np.mean((o.astype(np.float64) - m.astype(np.float64)) ** 2)
            psnrs.append(10 * np.log10(255 ** 2 / max(mse, 1e-12)))
        for name, edit in EDITS.items():
            read = (dec(_to_tensor([edit(m) for m in marked], dev)) > 0).float().cpu()
            ok = (read == bits).float()
            correct[name] += ok.sum().item() / n_bits
            if name == "No edit":
                per_bit += ok.sum(0)
        n += len(x)
    return {"psnr": float(np.mean(psnrs)), "accuracy": {e: v / n for e, v in correct.items()},
            "per_bit": (per_bit / n).numpy(), "n": n}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run names (loads <run>.pt from --ckpt-dir)")
    ap.add_argument("--ckpt-dir", type=Path, default=ROOT / "checkpoints")
    ap.add_argument("--images", type=Path, default=IMAGES)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=0, help="images to use (0 = the whole split)")
    ap.add_argument("--out", type=Path, default=ROOT / "figures")
    args = ap.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = {}
    for run in args.runs:
        enc, dec, cfg, step = load_run(args.ckpt_dir / f"{run}.pt", dev)
        ds = Crops(args.split, cfg.get("crop", 128), train=False, images=args.images)
        if args.n:
            ds.ids = ds.ids[: args.n]
        r = score_run(enc, dec, DataLoader(ds, batch_size=32), cfg.get("bits", 30), dev)
        r["step"] = step
        rows[run] = r
        print(f"{run} (step {step}, {r['n']} {args.split} images): PSNR {r['psnr']:.1f} dB | " +
              " | ".join(f"{e} {v:.1%}" for e, v in r["accuracy"].items()))
        print(f"  bits at >= 99%: {int((r['per_bit'] >= 0.99).sum())} of {len(r['per_bit'])} | per bit: " +
              " ".join(f"{v:.0%}" for v in r["per_bit"]))
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "p2_scorecard.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "step", "images", "psnr_db", *EDITS])
        for run, r in rows.items():
            w.writerow([run, r["step"], r["n"], f"{r['psnr']:.2f}", *(f"{r['accuracy'][e]:.4f}" for e in EDITS)])
    with open(args.out / "p2_bits.csv", "w", newline="") as f:
        w = csv.writer(f)
        n_bits = max(len(r["per_bit"]) for r in rows.values())
        w.writerow(["run", *(f"bit{i}" for i in range(n_bits))])
        for run, r in rows.items():
            w.writerow([run, *(f"{v:.4f}" for v in r["per_bit"])])
    print("saved", args.out / "p2_scorecard.csv", "and", args.out / "p2_bits.csv")
    return rows


if __name__ == "__main__":
    main()
