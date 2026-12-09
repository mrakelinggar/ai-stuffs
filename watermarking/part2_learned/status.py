"""One plain-text status report for a training run: settings, progress, trend, diagnosis, verdict.

    python -m part2_learned.status --run ref_hidden --ckpt-dir CHECKPOINTS --images IMAGES

Made to be copied and pasted into a chat for review (Colab notebook cell 9). It reads
<run>_log.csv (one row per validation check) and <run>.pt (the networks at the latest check).
The verdict rules are rules of thumb from our own runs, not standard values.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from part2_learned.data import IMAGES, Crops
from part2_learned.diagnose import change_picture, diagnose, red_flags, report
from part2_learned.model import build_models
from part2_learned.version import describe

KEY_SETTINGS = ["recipe", "bits", "crop", "batch", "ch", "dec_ch", "dec_full_res", "bound", "flat_free",
                "msg_loss", "img_weight", "img_weight_start", "img_gate", "no_noise", "lr", "lr_schedule", "steps",
                "adv_weight", "enc_out", "pix_range", "msg_in", "dec_last", "pad", "shift", "amp"]


def _rows(log_path):
    with open(log_path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def _slope_per_1000(rows, key, last=5):
    """Change of `key` per 1,000 steps over the last few checks (least-squares line), or None."""
    pts = [(r["step"], r[key]) for r in rows[-last:] if isinstance(r.get(key), float)]
    if len(pts) < 3:
        return None
    s, v = np.array(pts).T
    return float(np.polyfit(s, v, 1)[0] * 1000)


def verdict(rows, d, cfg=None):
    """Plain-language reading of the run so far."""
    out = []
    last = rows[-1]
    edits = {k[4:]: v for k, v in last.items() if k.startswith("val_") and k != "val_psnr"}
    acc_none, psnr = edits.get("none", d["acc"]), last.get("val_psnr", d["psnr"])
    slope = _slope_per_1000(rows, "train_acc") if "train_acc" in last else _slope_per_1000(rows, "val_none")
    flags = red_flags(d, edits)
    if psnr > 55 and acc_none < 0.55:
        out.append("COLLAPSED: the encoder hides nothing (very high PSNR, bits guessed). Stop this run.")
    elif flags:
        out.append("SUSPICIOUS: red flags below suggest a shortcut, not a real watermark.")
    collapsed = psnr > 55 and acc_none < 0.55
    if collapsed:
        pass                                                  # trend and edit lines would only add noise
    elif slope is not None:
        pts = slope * 100
        if acc_none >= 0.95:
            out.append(f"GOOD: {acc_none:.0%} of bits read with no edit.")
        elif pts >= 0.5:
            out.append(f"LEARNING: training accuracy rising about {pts:.1f} points per 1,000 steps.")
        elif pts > 0.15:
            out.append(f"SLOW: training accuracy rising only about {pts:.1f} points per 1,000 steps.")
        else:
            out.append(f"PLATEAU: training accuracy flat ({pts:+.1f} points per 1,000 steps) at {acc_none:.0%}.")
    else:
        out.append("TOO EARLY: fewer than 3 validation checks; no trend yet.")
    if edits and not collapsed:
        spread = max(edits.values()) - min(edits.values())
        if spread >= 0.03 and 0.55 < acc_none:
            weakest = min(edits, key=edits.get)
            out.append(f"REAL-PATTERN SIGN: edits differ by {spread:.0%} (weakest: {weakest}), as expected "
                       f"for a fine pattern{' trained without noise' if (cfg or {}).get('no_noise') else ''}.")
    if 30 <= psnr < 38:
        out.append(f"VISIBILITY: PSNR {psnr:.1f} dB, below the 38 dB target; the change may be visible up close.")
    elif psnr < 30:
        out.append(f"VISIBILITY: PSNR {psnr:.1f} dB is low; the change is likely visible.")
    return out


def status(run, ckpt_dir, images, n=128, picture=True):
    ckpt_dir = Path(ckpt_dir)
    rows = _rows(ckpt_dir / f"{run}_log.csv")
    if not rows:
        return f"{run}: no validation checks logged yet."
    ck = torch.load(ckpt_dir / f"{run}.pt", map_location="cpu", weights_only=False)
    cfg = ck["args"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc, dec = (m.to(dev) for m in build_models(cfg))
    enc.load_state_dict(ck["encoder"]); dec.load_state_dict(ck["decoder"])
    loader = DataLoader(Crops("val", cfg.get("crop", 256), train=False, images=Path(images)), batch_size=32)
    x = torch.cat([b for _, b in zip(range((n + 31) // 32), loader)])[:n].to(dev)
    d = diagnose(enc, dec, x, cfg.get("bits", 32))

    last = rows[-1]
    step, secs, steps = int(last["step"]), last.get("secs", 0.0), cfg.get("steps")
    rate = secs / step if step else 0
    edit_keys = [k for k in last if k.startswith("val_") and k != "val_psnr"]
    lines = [f"=== STATUS: {run} ===",
             "settings: " + " ".join(f"{k}={cfg[k]}" for k in KEY_SETTINGS if k in cfg),
             describe(ck.get("code")),
             f"progress: step {step:,} of {steps:,} | {secs / 60:.0f} min so far | {rate:.2f} s/step | "
             f"about {(steps - step) * rate / 60:.0f} min to go" if steps else f"progress: step {step:,}",
             "",
             "step    train  PSNR  " + " ".join(f"{k[4:]:>6}" for k in edit_keys)]
    for r in rows[-8:]:
        tr = f"{100 * r['train_acc']:4.0f}%" if isinstance(r.get("train_acc"), float) else "   - "
        lines.append(f"{int(r['step']):>6} {tr}  {r['val_psnr']:4.1f}  " +
                     " ".join(f"{100 * r[k]:5.0f}%" for k in edit_keys))
    slope = _slope_per_1000(rows, "train_acc")
    lines += ["",
              f"trend (last 5 checks): train accuracy {'n/a' if slope is None else f'{100 * slope:+.1f} points'} "
              f"per 1,000 steps | PSNR range {min(r['val_psnr'] for r in rows[-5:]):.1f}-"
              f"{max(r['val_psnr'] for r in rows[-5:]):.1f} dB",
              "",
              f"diagnosis at step {ck.get('step')} ({len(x)} validation images):",
              report(d),
              "",
              "verdict:"]
    lines += [f"- {v}" for v in verdict(rows, d, cfg)]
    if picture:
        lines.append(f"picture: {change_picture(d, ckpt_dir / f'{run}_change.png')}")
    lines.append(f"=== END {run} ===")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt-dir", type=Path, default=Path(__file__).resolve().parents[1] / "checkpoints")
    ap.add_argument("--images", type=Path, default=IMAGES)
    ap.add_argument("--n", type=int, default=128, help="validation images for the diagnosis")
    a = ap.parse_args(argv)
    print(status(a.run, a.ckpt_dir, a.images, a.n))


if __name__ == "__main__":
    main()
