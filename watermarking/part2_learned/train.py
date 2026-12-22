"""Train the encoder and decoder together. Safe to stop at any time: rerun the same command to resume.

    uv run python -m part2_learned.train --name with_noise
    uv run python -m part2_learned.train --name no_noise --no-noise      # the comparison run

Each step: random messages (--bits long) -> encoder hides them -> noise layer damages the images ->
decoder reads the bits back. The loss adds two goals:
  message loss  (binary cross-entropy): did the bits come back right?
  image loss    (mean squared error x weight): does the watermarked image still look like the original?

Training runs in phases, because asking for an invisible watermark from step 0 makes the encoder
give up and hide nothing (the image loss wins, the message never gets learned):
  1. message only: image weight 0, no noise, until the training bit accuracy reaches --img-gate.
  2. the image weight ramps from --img-weight-start to --img-weight over --ramp steps;
     the noise layer switches on --warmup steps after phase 2 starts.

Files in --ckpt-dir (default checkpoints/, or a Google Drive folder on Colab):
  <name>_last.pt   everything needed to resume: both networks, the optimiser, the learning-rate
                   schedule, the random-number states, and the position (epoch, batch, step).
                   Saved every --ckpt-every steps, so a disconnect loses at most that many steps.
  <name>.pt        the networks only, from the most recent validation check.
  <name>_best.pt   the networks only, from the best validation check so far: highest average bit
                   accuracy over the validation edits, among checks with PSNR >= --best-min-psnr
                   (otherwise "best" could be a model whose watermark is plainly visible).
  <name>_log.csv   one row per validation check.
If <name>_last.pt exists, training resumes from it automatically (use --fresh to start over).
"""
import argparse
import csv
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from part2_learned.data import IMAGES, Crops, ResumableSampler
from part2_learned.diagnose import diagnose, red_flags
from part2_learned.version import code_version, describe
from part2_learned.model import (N_BITS, Discriminator, build_models, crop_and_back, gaussian_blur, jpeg, message_loss, noise_layer,
                                 random_trim, resize_and_back, rotate)

ROOT = Path(__file__).resolve().parents[1]

# Fixed edits for the validation check (one strength each, close to the scorecard's edits).
VAL_EDITS = {
    "none": lambda x: x,
    "jpeg50": lambda x: jpeg(x, 50),
    "half": lambda x: resize_and_back(x, 0.5),
    "crop": lambda x: crop_and_back(x, 0.05),
    "blur": lambda x: gaussian_blur(x, 1.0),
    "bright": lambda x: (x * 1.2).clamp(0, 1),
    "rot5": lambda x: rotate(x, 5),
}
# Settings that define the model or the data order; they must match when resuming.
FIXED_ON_RESUME = ["ch", "dec_ch", "dec_full_res", "bound", "flat_free", "msg_loss", "lr_schedule", "bits", "crop", "batch", "seed", "steps", "no_noise", "adv_weight",
                   "enc_out", "pix_range", "msg_in", "dec_last", "pad", "shift", "noise_set"]
# What a setting was before it existed, for checkpoints saved by older code.
OLD_DEFAULTS = {"adv_weight": 0.0, "enc_out": "residual", "pix_range": "01", "msg_in": "pm1", "dec_last": "conv",
                "pad": "zeros", "shift": 0, "noise_set": "ours"}


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def psnr(a, b):
    mse = F.mse_loss(a.float(), b.float()).item()
    return 10 * math.log10(1 / max(mse, 1e-12))


@torch.no_grad()
def validate(enc, dec, batches, dev, n_bits):
    enc.eval(), dec.eval()
    acc = {k: 0.0 for k in VAL_EDITS}
    p, n = 0.0, 0
    g = torch.Generator().manual_seed(0)                 # same messages at every check
    for x in batches:
        x = x.to(dev)
        bits = torch.randint(0, 2, (x.shape[0], n_bits), generator=g).float().to(dev)
        y = enc(x, bits)
        y = (y.clamp(0, 1) * 255).round() / 255             # saved as an 8-bit image
        p += psnr(x, y) * len(x); n += len(x)
        for k, edit in VAL_EDITS.items():
            acc[k] += ((dec(edit(y)) > 0).float() == bits).float().mean().item() * len(x)
    enc.train(), dec.train()
    return p / n, {k: v / n for k, v in acc.items()}


def save_atomic(obj, path: Path):
    """Write to a temporary file, then rename: a disconnect mid-save can't leave a broken checkpoint."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def rng_states():
    s = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_states(s):
    # torch.load(map_location=GPU) moves these to the GPU, but they must be CPU byte tensors.
    random.setstate(s["python"])
    torch.set_rng_state(s["torch"].cpu())
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in s["cuda"]])


def parse_args(argv=None):
    """Read the command line (or `argv`, a list of strings, in tests)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=20_000, help="total training steps (batches)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--img-weight", type=float, default=10.0, help="weight of the image loss at the end")
    ap.add_argument("--img-weight-start", type=float, default=0.1, help="image loss weight when phase 2 starts")
    ap.add_argument("--ramp", type=int, default=5_000, help="steps (from the start of phase 2) to grow the image weight")
    ap.add_argument("--warmup", type=int, default=2_000, help="steps after phase 2 starts before the noise layer switches on")
    ap.add_argument("--img-gate", type=float, default=0.9,
                    help="phase 1 (message only) lasts until the training bit accuracy reaches this; 0 = skip phase 1")
    ap.add_argument("--bits", type=int, default=N_BITS, help="message length in bits")
    ap.add_argument("--crop", type=int, default=256, help="training crop size (pixels)")
    ap.add_argument("--ch", type=int, default=32, help="channels per convolution layer (encoder)")
    ap.add_argument("--dec-ch", type=int, default=None, help="channels per decoder layer (default: same as --ch)")
    ap.add_argument("--dec-full-res", action="store_true",
                    help="HiDDeN-style decoder: no downsampling (slower, keeps fine detail)")
    ap.add_argument("--no-noise", action="store_true", help="train without the noise layer (comparison run)")
    ap.add_argument("--val-every", type=int, default=1_000)
    ap.add_argument("--ckpt-every", type=int, default=250, help="save a resume point every N steps")
    ap.add_argument("--ckpt-dir", type=Path, default=ROOT / "checkpoints")
    ap.add_argument("--images", type=Path, default=IMAGES, help="folder with the PD12M .jpg files")
    ap.add_argument("--workers", type=int, default=4, help="processes loading images")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None,
                    help="mixed precision (default: on with an NVIDIA GPU, off otherwise)")
    ap.add_argument("--best-min-psnr", type=float, default=38.0,
                    help="a validation check only counts as 'best' if PSNR is at least this (dB)")
    ap.add_argument("--best-min-acc", type=float, default=0.6,
                    help="... and its average bit accuracy is at least this (50%% is guessing)")
    ap.add_argument("--seed", type=int, default=0, help="random seed (image order, crops, messages)")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing resume point and start over")
    ap.add_argument("--bound", action=argparse.BooleanOptionalAction, default=True,
                    help="limit each pixel change to +-0.1 with tanh (--no-bound: HiDDeN-style, unlimited)")
    ap.add_argument("--flat-free", action=argparse.BooleanOptionalAction, default=True,
                    help="remove the flat colour shift from the encoder's change")
    ap.add_argument("--msg-loss", choices=["bce", "mse"], default="bce",
                    help="message loss: binary cross-entropy, or HiDDeN's mean squared error")
    ap.add_argument("--lr-schedule", choices=["cosine", "constant"], default="cosine",
                    help="cosine: the learning rate falls to 0 by --steps (bad for short test runs)")
    ap.add_argument("--adv-weight", type=float, default=0.0,
                    help="weight of the discriminator (adversarial) loss; 0 = no discriminator (HiDDeN: 0.001)")
    ap.add_argument("--enc-out", choices=["residual", "direct"], default="residual",
                    help="encoder output: a change added to the image (ours) or the image itself (HiDDeN)")
    ap.add_argument("--pix-range", choices=["01", "sym"], default="01",
                    help="pixel range inside the networks: 0-1 (ours) or -1..1 (sym, HiDDeN)")
    ap.add_argument("--msg-in", choices=["pm1", "01"], default="pm1",
                    help="message fed to the encoder as -1/+1 (ours) or 0/1 (HiDDeN)")
    ap.add_argument("--dec-last", choices=["conv", "cbr"], default="conv",
                    help="decoder's last layer: plain conv (ours) or conv + batch norm + ReLU (HiDDeN)")
    # Border fixes (not HiDDeN): our runs hid bits in the image border (2026-11-24 and 2026-12-06).
    ap.add_argument("--pad", choices=["zeros", "reflect"], default="zeros",
                    help="convolution padding; reflect hides where the edge is")
    ap.add_argument("--shift", type=int, default=0,
                    help="cut a random 0..N px off each side before the decoder (training only), so the "
                         "border can't carry bits; 0 = off")
    ap.add_argument("--stop-on-border", type=int, default=3,
                    help="stop training when the border-shortcut flag shows at this many checks in a row; 0 = never")
    ap.add_argument("--target-acc", type=float, default=0.0,
                    help="stop early once bit accuracy is at least this under every edit in --target-edits, "
                         "at --target-checks validations in a row; 0 = off")
    ap.add_argument("--target-edits", default="none",
                    help="comma-separated validation edits the target applies to (e.g. none, or all)")
    ap.add_argument("--noise-set", choices=["ours", "hidden"], default="ours",
                    help="training edits: ours (real JPEG, resize, rotate...) or hidden (HiDDeN's Combined list: "
                         "dropout, cropout, crop, blur, JPEG-Drop, JPEG-Mask, identity)")
    ap.add_argument("--target", default="",
                    help="per-edit targets, e.g. none:0.90,jpeg50:0.65 (stop early once every listed edit reaches "
                         "its own value at --target-checks validations in a row); overrides --target-acc/--target-edits")
    ap.add_argument("--target-checks", type=int, default=2, help="validations in a row the target must hold")
    ap.add_argument("--recipe", choices=["ours", "hidden"], default="ours",
                    help="hidden: start from HiDDeN's settings (any flag given explicitly still wins)")
    # HiDDeN's settings (paper + the MIT PyTorch reimplementation ando-khachatryan/HiDDeN):
    # 64 channels, full-resolution decoder, unlimited change, MSE message loss, image weight 0.7 on
    # images scaled to [-1, 1] (= 2.8 x MSE on our 0-1 scale = 0.0028 x our x1000 factor), no ramp,
    # Adam at 1e-3 without a schedule, and a discriminator at weight 0.001 (main.py: adversarial_loss=1e-3).
    # Added 2026-12-06 after reading their model code: the encoder's output is the image itself (no
    # residual, no clipping), the networks see [-1, 1], the message goes in as 0/1, the decoder's last
    # layer is conv + BN + ReLU, and training is full precision (no mixed precision).
    # They trained without noise for the reference model.
    HIDDEN = dict(ch=64, dec_full_res=True, bound=False, flat_free=False, msg_loss="mse",
                  img_weight=0.0028, img_weight_start=0.0028, img_gate=0, lr_schedule="constant", adv_weight=1e-3,
                  enc_out="direct", pix_range="sym", msg_in="01", dec_last="cbr", amp=False)
    first, _ = ap.parse_known_args(argv)
    if first.recipe == "hidden":
        ap.set_defaults(**HIDDEN)
    args = ap.parse_args(argv)
    args.dec_ch = args.dec_ch or args.ch
    return args


def main(argv=None):
    args = parse_args(argv)
    version = code_version()
    print("settings: " + " ".join(f"{k}={v}" for k, v in vars(args).items() if k not in ("ckpt_dir", "images")),
          flush=True)
    print(describe(version), flush=True)

    dev = device()
    use_amp = (dev.type == "cuda") if args.amp is None else (args.amp and dev.type == "cuda")
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_path = args.ckpt_dir / f"{args.name}_last.pt"
    log_path = args.ckpt_dir / f"{args.name}_log.csv"

    torch.manual_seed(args.seed); random.seed(args.seed)
    enc, dec = (m.to(dev) for m in build_models(vars(args)))
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=args.lr)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps) if args.lr_schedule == "cosine"
             else torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    # HiDDeN's discriminator, with its own Adam (their code: default settings, i.e. lr 1e-3) and loss scaler.
    disc = Discriminator(pad=args.pad).to(dev) if args.adv_weight > 0 else None
    opt_d = torch.optim.Adam(disc.parameters(), lr=1e-3) if disc else None
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_amp)
    d_loss = adv_loss = torch.zeros(())

    # ---- resume point: where we are in training
    step, epoch, batch_in_epoch, elapsed = 0, 0, 0, 0.0
    best = {"score": -1.0, "step": None}                # best validation check so far
    gate_step = 0 if args.img_gate <= 0 else None       # step when phase 2 started (None: still in phase 1)
    train_acc = 0.5                                      # running average of the training bit accuracy
    border_run = 0                                       # validation checks in a row with the border flag
    target_run = 0                                       # validation checks in a row at --target-acc
    if args.target:                                       # {edit: minimum accuracy}
        targets = {e: float(v) for e, v in (item.split(":") for item in args.target.split(","))}
    elif args.target_acc > 0:
        edits = list(VAL_EDITS) if args.target_edits == "all" else args.target_edits.split(",")
        targets = {e: args.target_acc for e in edits}
    else:
        targets = {}
    assert all(e in VAL_EDITS for e in targets), f"target: unknown edit in {list(targets)} (known: {list(VAL_EDITS)})"
    resuming = last_path.exists() and not args.fresh
    if resuming:
        ck = torch.load(last_path, map_location=dev, weights_only=False)
        # --steps may grow when the learning rate is constant (to train a run for longer); with the
        # cosine schedule the whole schedule depends on it, so it must stay the same.
        fixed = [k for k in FIXED_ON_RESUME if not (k == "steps" and args.lr_schedule == "constant")]
        changed = [k for k in fixed if ck["args"].get(k, OLD_DEFAULTS.get(k)) != getattr(args, k)]
        if changed:
            raise SystemExit(f"These settings differ from the saved run: {changed}. "
                             f"Use the same settings, a new --name, or --fresh.")
        enc.load_state_dict(ck["encoder"]); dec.load_state_dict(ck["decoder"])
        opt.load_state_dict(ck["optimizer"]); sched.load_state_dict(ck["scheduler"])
        if ck["scaler"] and use_amp:                       # empty when saved without mixed precision (e.g. on a Mac)
            scaler.load_state_dict(ck["scaler"])
        if disc:
            disc.load_state_dict(ck["disc"]); opt_d.load_state_dict(ck["opt_d"])
            if ck.get("scaler_d") and use_amp:
                scaler_d.load_state_dict(ck["scaler_d"])
        set_rng_states(ck["rng"])
        step, epoch, batch_in_epoch, elapsed = ck["step"], ck["epoch"], ck["batch_in_epoch"], ck["elapsed"]
        best = ck.get("best", best)
        old = (ck.get("code") or {}).get("hash")
        if old != version["hash"]:
            print(f"  note: the code changed since this run's last save ({old or 'not recorded'} -> "
                  f"{version['hash']}); results after this point come from the new code.", flush=True)
        gate_step, train_acc = ck.get("gate_step", gate_step), ck.get("train_acc", train_acc)
        border_run = ck.get("border_run", 0)
        target_run = ck.get("target_run", 0)
        print(f"resuming '{args.name}' at step {step:,} (epoch {epoch}, batch {batch_in_epoch}); "
              f"best so far: {best['score']:.3f} at step {best['step']}")

    train_set = Crops("train", size=args.crop, images=args.images)
    sampler = ResumableSampler(len(train_set), args.batch, seed=args.seed)
    val = list(DataLoader(Crops("val", size=args.crop, train=False, images=args.images), batch_size=32))[:4]
    print(f"device {dev}{' + mixed precision' if use_amp else ''}, {len(train_set):,} training images "
          f"({sampler.batches_per_epoch():,} batches per epoch), {sum(len(v) for v in val)} validation images")
    if len(train_set) < args.batch:
        raise SystemExit("No training images found: check --images.")

    new_log = not (resuming and log_path.exists())
    log_file = open(log_path, "a" if not new_log else "w", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["step", "epoch", "img_weight", "train_acc", "msg_loss", "img_loss", "val_psnr",
                      *[f"val_{k}" for k in VAL_EDITS], "secs"])

    def checkpoint():
        save_atomic({"encoder": enc.state_dict(), "decoder": dec.state_dict(), "optimizer": opt.state_dict(),
                     "scheduler": sched.state_dict(), "scaler": scaler.state_dict(), "rng": rng_states(),
                     "disc": disc.state_dict() if disc else None, "opt_d": opt_d.state_dict() if disc else None,
                     "scaler_d": scaler_d.state_dict() if disc else None,
                     "step": step, "epoch": epoch, "batch_in_epoch": batch_in_epoch, "best": best,
                     "gate_step": gate_step, "train_acc": train_acc, "border_run": border_run, "target_run": target_run,
                     "elapsed": elapsed + time.time() - t0, "code": version, "args": vars(args) | {"ckpt_dir": str(args.ckpt_dir),
                                                                                    "images": str(args.images)}},
                    last_path)

    t0 = time.time()
    while step < args.steps:
        sampler.set_position(epoch, batch_in_epoch)
        loader = DataLoader(train_set, batch_size=args.batch, sampler=sampler, drop_last=True,
                            num_workers=args.workers, pin_memory=dev.type == "cuda")
        for x in loader:
            x = x.to(dev, non_blocking=True)
            bits = torch.randint(0, 2, (x.shape[0], args.bits), device=dev).float()
            phase2 = gate_step is not None
            noisy = phase2 and not args.no_noise and step - gate_step >= args.warmup
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                y = enc(x, bits)
                scores = dec(random_trim(noise_layer(y, enabled=noisy, cover=x, kind=args.noise_set), args.shift))
                msg_loss = message_loss(scores, bits, args.msg_loss)
                img_loss = F.mse_loss(y.float(), x)
            if phase2:
                frac = min(1.0, (step - gate_step) / max(1, args.ramp))
                w = args.img_weight_start + (args.img_weight - args.img_weight_start) * frac
            else:
                w = 0.0
            if disc:
                # Discriminator step (HiDDeN's train_on_batch): originals labelled 1, watermarked images
                # (detached, so this step doesn't touch the encoder) labelled 0.
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    d_real, d_fake = disc(x), disc(y.detach())
                    d_loss = (F.binary_cross_entropy_with_logits(d_real.float(), torch.ones_like(d_real.float()))
                              + F.binary_cross_entropy_with_logits(d_fake.float(), torch.zeros_like(d_fake.float())))
                opt_d.zero_grad(set_to_none=True)
                scaler_d.scale(d_loss).backward()
                scaler_d.step(opt_d); scaler_d.update()
                # Encoder's adversarial loss: make the watermarked image pass as an original (label 1).
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    d_enc = disc(y).float()
                    adv_loss = F.binary_cross_entropy_with_logits(d_enc, torch.ones_like(d_enc))
            train_acc = 0.98 * train_acc + 0.02 * ((scores.detach() > 0).float() == bits).float().mean().item()
            loss = msg_loss + w * img_loss * 1000          # MSE is tiny (~1e-4); x1000 puts it on a similar scale
            if disc:
                loss = loss + args.adv_weight * adv_loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            step += 1; batch_in_epoch += 1
            if not phase2 and train_acc >= args.img_gate:
                gate_step = step
                print(f"  phase 2 from step {step:,}: training bit accuracy {train_acc:.1%}; "
                      f"image weight on, noise from step {step + args.warmup:,}", flush=True)

            if step % args.val_every == 0 or step == args.steps:
                p, acc = validate(enc, dec, val, dev, args.bits)
                secs = elapsed + time.time() - t0
                log.writerow([step, epoch, f"{w:.3f}", f"{train_acc:.4f}", f"{msg_loss.item():.4f}", f"{img_loss.item():.6f}", f"{p:.2f}",
                              *[f"{acc[k]:.4f}" for k in VAL_EDITS], f"{secs:.0f}"])
                log_file.flush()
                print(f"step {step:>6} | epoch {epoch} | w {w:6.4g} | train {100 * train_acc:3.0f}% | PSNR {p:5.1f} dB | " +
                      " ".join(f"{k} {100 * v:3.0f}%" for k, v in acc.items()) + (f" | disc {d_loss.item():.2f} adv {adv_loss.item():.2f}" if disc else "")
                      + f" | {secs / 60:.1f} min", flush=True)
                flags = red_flags(diagnose(enc, dec, val[0].to(dev), args.bits), acc)
                for line in flags:
                    print("  WARNING: " + line, flush=True)
                border_run = border_run + 1 if any(f.startswith("border shortcut") for f in flags) else 0
                if targets:
                    target_run = target_run + 1 if all(acc[e] >= v for e, v in targets.items()) else 0
                weights = {"encoder": enc.state_dict(), "decoder": dec.state_dict(), "step": step, "code": version,
                           "val_psnr": p, "val_acc": acc,
                           "args": vars(args) | {"ckpt_dir": str(args.ckpt_dir), "images": str(args.images)}}
                save_atomic(weights, args.ckpt_dir / f"{args.name}.pt")
                score = sum(acc.values()) / len(acc)          # average bit accuracy over the validation edits
                if p >= args.best_min_psnr and score >= args.best_min_acc and score > best["score"]:
                    best = {"score": score, "step": step}
                    save_atomic(weights, args.ckpt_dir / f"{args.name}_best.pt")
                    print(f"  new best: {score:.3f} average bit accuracy at {p:.1f} dB", flush=True)
            stop = args.stop_on_border > 0 and border_run >= args.stop_on_border
            reached = bool(targets) and target_run >= args.target_checks
            if step % args.ckpt_every == 0 or step == args.steps or stop or reached:
                checkpoint()
            if reached:
                print(f"TARGET REACHED: {', '.join(f'{e} >= {v:.0%}' for e, v in targets.items())} at {target_run} checks in a row "
                      f"(step {step:,}). Resume point: {last_path}", flush=True)
                log_file.close()
                return
            if stop:
                print(f"STOPPED: border shortcut flagged at {border_run} checks in a row (step {step:,}). "
                      f"The decoder reads the bits from the image border; more steps won't fix that.", flush=True)
                log_file.close()
                return
            if step >= args.steps:
                break
        else:                                              # finished the epoch without hitting --steps
            epoch, batch_in_epoch = epoch + 1, 0
            checkpoint()
    log_file.close()
    print(f"done: {step:,} steps. Resume point: {last_path}")


if __name__ == "__main__":
    main()
