"""Fast checks for the Part 2 training code (seconds on a laptop CPU, no GPU or dataset needed).

They automate the checks we first did by hand: every setting exists, the recipes give the intended
values, the networks accept any size, the starting loss is at chance, the encoder/decoder pair can
learn at all on one tiny batch, the resume order is right, and the shortcut detectors catch the
shortcuts we actually hit.
"""
import math
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from skimage import data

from part2_learned.data import ResumableSampler
from part2_learned.diagnose import diagnose, red_flags
from part2_learned.model import Decoder, Encoder, build_models, message_loss
from part2_learned.train import FIXED_ON_RESUME, parse_args

TRAIN_PY = Path(__file__).resolve().parents[1] / "part2_learned" / "train.py"


def photos(n=8, size=32, seed=0):
    """n small crops of real photos (skimage's sample images), shape (n,3,size,size) in 0-1."""
    g = np.random.default_rng(seed)
    srcs = [data.astronaut(), data.coffee(), data.chelsea(), data.rocket()]
    out = []
    for i in range(n):
        a = srcs[i % len(srcs)]
        y, x = g.integers(0, a.shape[0] - size), g.integers(0, a.shape[1] - size)
        out.append(a[y:y + size, x:x + size])
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).float() / 255


# ---------------------------------------------------------------- settings
def test_every_setting_the_code_uses_exists():
    """The --seed crash: train.py read args.seed but no --seed option existed."""
    src = TRAIN_PY.read_text()
    used = set(re.findall(r"args\.(\w+)", src)) | set(FIXED_ON_RESUME)
    defined = set(vars(parse_args(["--name", "t"])))
    assert used <= defined, f"used but not defined: {used - defined}"


def test_hidden_recipe_settings():
    a = parse_args(["--name", "t", "--recipe", "hidden"])
    assert (a.ch, a.dec_ch, a.dec_full_res, a.bound, a.flat_free) == (64, 64, True, False, False)
    assert (a.msg_loss, a.lr_schedule, a.img_gate) == ("mse", "constant", 0)
    assert a.img_weight == a.img_weight_start == pytest.approx(0.0028)
    assert a.adv_weight == pytest.approx(1e-3)                  # HiDDeN's discriminator weight
    # Added 2026-12-06 from HiDDeN's model code: direct output, [-1, 1], 0/1 message, conv+BN+ReLU last, fp32.
    assert (a.enc_out, a.pix_range, a.msg_in, a.dec_last, a.amp) == ("direct", "sym", "01", "cbr", False)
    assert (a.pad, a.shift) == ("zeros", 0)                      # border fixes are ours: never part of the recipe


def test_explicit_flags_beat_the_recipe():
    a = parse_args(["--name", "t", "--recipe", "hidden", "--ch", "32", "--bound"])
    assert a.ch == 32 and a.dec_ch == 32 and a.bound is True


# ---------------------------------------------------------------- networks
@pytest.mark.parametrize("bound,flat_free", [(True, True), (False, False)])
def test_encoder_output_is_a_valid_image(bound, flat_free):
    torch.manual_seed(0)
    enc = Encoder(n_bits=8, ch=8, bound=bound, flat_free=flat_free)
    x = photos(4)
    y = enc(x, torch.randint(0, 2, (4, 8)).float())
    assert y.shape == x.shape
    assert y.min() >= 0 and y.max() <= 1
    if bound:
        assert (y - x).abs().max() <= 2 * enc.strength + 1e-6   # +-strength, x2 after removing the mean


def test_flat_free_removes_the_flat_shift():
    torch.manual_seed(0)
    enc = Encoder(n_bits=8, ch=8, flat_free=True)
    x = torch.full((2, 3, 32, 32), 0.5)                          # mid-grey: no clipping
    y = enc(x, torch.randint(0, 2, (2, 8)).float())
    assert (y - x).mean(dim=(2, 3)).abs().max() < 1e-5


@pytest.mark.parametrize("full_res", [False, True])
@pytest.mark.parametrize("hw", [(32, 32), (40, 56), (64, 48)])
def test_decoder_reads_any_size(full_res, hw):
    dec = Decoder(n_bits=8, ch=8, full_res=full_res)
    assert dec(torch.rand(2, 3, *hw)).shape == (2, 8)


def test_build_models_handles_old_checkpoints():
    enc, dec = build_models({"ch": 16})                          # older checkpoints saved fewer settings
    assert enc.bound and enc.flat_free and dec(torch.rand(1, 3, 32, 32)).shape[1] == 32


# ---------------------------------------------------------------- loss and learning
@pytest.mark.parametrize("kind,chance", [("bce", math.log(2)), ("mse", 0.25)])
def test_message_loss_at_chance(kind, chance):
    """With scores of 0 (no idea), the loss must equal its 'pure guessing' value."""
    bits = torch.randint(0, 2, (64, 32)).float()
    assert message_loss(torch.zeros(64, 32), bits, kind).item() == pytest.approx(chance, rel=1e-4)


def test_untrained_pair_starts_near_chance():
    torch.manual_seed(0)
    enc, dec = build_models({"bits": 8, "ch": 8})
    x, bits = photos(8), torch.randint(0, 2, (8, 8)).float()
    loss = message_loss(dec(enc(x, bits)), bits, "bce").item()
    assert 0.5 < loss < 1.0, loss                                # ln 2 = 0.69; far off means a broken start


def test_pair_can_learn_on_one_tiny_batch():
    """Overfit-one-batch check: same 8 photos, NEW random messages every step, no image goal.
    The decoder can't memorise the messages, so it can only pass if the encoder really carries bits.

    The bar is "well above chance" (70%; chance is 50%), not ~100%: on 2026-11-23 even this tiny
    setup climbed slowly and noisily (79% after 300 steps, 94-98% only after ~2,000). A broken
    pipeline stays at 50%.
    """
    torch.manual_seed(0)
    enc, dec = Encoder(n_bits=4, ch=16, bound=False, flat_free=False), Decoder(n_bits=4, ch=16, full_res=True)
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=1e-3)
    x = photos(8)
    for _ in range(300):
        bits = torch.randint(0, 2, (8, 4)).float()
        loss = message_loss(dec(enc(x, bits)), bits, "bce")
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval(), dec.eval()
    with torch.no_grad():
        bits = torch.randint(0, 2, (64, 4)).float()
        acc = ((dec(enc(x.repeat(8, 1, 1, 1), bits)) > 0).float() == bits).float().mean().item()
    assert acc > 0.7, acc


# ---------------------------------------------------------------- resume
def test_resume_continues_the_same_order():
    s = ResumableSampler(n=100, batch=10, seed=3)
    s.set_position(epoch=2)
    full = list(s)
    s.set_position(epoch=2, start_batch=4)
    assert list(s) == full[40:]
    s.set_position(epoch=3)
    assert list(s) != full                                       # a new epoch reshuffles


# ---------------------------------------------------------------- shortcut detectors
class FakeEncoder(torch.nn.Module):
    """Encodes bits in a chosen (bad) way, to check that the detectors notice."""

    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def forward(self, x, bits):
        s = (bits[:, :3] * 2 - 1)[..., None, None]               # first 3 bits -> R, G, B
        if self.mode == "nothing":
            return x
        if self.mode == "tint":
            return (x + 0.08 * s).clamp(0, 1)
        if self.mode == "grade":
            return (x + 0.3 * s * (x - x.mean(dim=(2, 3), keepdim=True))).clamp(0, 1)
        raise ValueError(self.mode)


class FakeDecoder(torch.nn.Module):
    def __init__(self, n_bits):
        super().__init__()
        self.n_bits = n_bits

    def forward(self, y):
        return torch.zeros(len(y), self.n_bits)


@pytest.mark.parametrize("mode,expected", [("nothing", "hiding nothing"), ("tint", "colour-tint shortcut"),
                                           ("grade", "colour-grading shortcut")])
def test_detectors_catch_the_shortcuts_we_hit(mode, expected):
    x = photos(32, size=64)
    flags = red_flags(diagnose(FakeEncoder(mode), FakeDecoder(8), x, n_bits=8))
    assert any(f.startswith(expected) for f in flags), flags


class BorderEncoder(torch.nn.Module):
    """Hides the first 3 bits as a brightness step in the outer 4 rows (one bit per colour channel)."""
    def forward(self, x, bits):
        y = x.clone()
        y[:, :, :4] += 0.1 * (bits[:, :3] * 2 - 1)[..., None, None]
        return y.clamp(0, 1)


class BorderDecoder(torch.nn.Module):
    def __init__(self, n_bits):
        super().__init__()
        self.n_bits = n_bits

    def forward(self, y):
        s = y[:, :, :4].mean(dim=(2, 3)) - y[:, :, 4:8].mean(dim=(2, 3))
        return torch.cat([s, torch.zeros(len(y), self.n_bits - 3)], dim=1)


def test_border_shortcut_is_flagged_only_when_the_decoder_needs_the_border():
    x = photos(32, size=64)
    d = diagnose(BorderEncoder(), BorderDecoder(8), x, n_bits=8)
    assert d["acc_border_reset"] < d["acc"] - 0.1 and d["acc_border_only"] > 0.6
    assert any(f.startswith("border shortcut") for f in red_flags(d))
    d = diagnose(BorderEncoder(), FakeDecoder(8), x, n_bits=8)      # change in the border, but nothing reads it
    assert not any(f.startswith("border shortcut") for f in red_flags(d))


def test_few_bits_flag_needs_the_rest_near_chance():
    """ref_hidden at 10k (2026-11-23): one bit at 100%, the rest 54-81%. That's slow learning, not a shortcut."""
    d = diagnose(FakeEncoder("nothing"), FakeDecoder(30), photos(16, size=32), n_bits=30)
    d["psnr"] = 39.0
    d["acc_per_bit"] = np.array([1.0] + [0.66] * 29); d["acc"] = 0.67
    assert not any(f.startswith("only") for f in red_flags(d))
    d["acc_per_bit"] = np.array([1.0] * 3 + [0.5] * 27); d["acc"] = 0.55
    assert any(f.startswith("only 3 of 30") for f in red_flags(d))


def test_same_accuracy_under_every_edit_is_flagged():
    d = diagnose(FakeEncoder("tint"), FakeDecoder(8), photos(8, size=64), n_bits=8)
    flags = red_flags(d, {"none": 0.62, "jpeg50": 0.62, "blur": 0.62, "rot5": 0.615})
    assert any("same under every edit" in f for f in flags), flags


# ---------------------------------------------------------------- end to end
def _fake_dataset(folder, n_train=8, n_val=4):
    """Write a few real-photo crops under real IDs from the ID list, so Crops() finds them."""
    import csv
    from PIL import Image
    from part2_learned.data import IDS_CSV
    rows = list(csv.DictReader(open(IDS_CSV)))
    want = {"train": n_train, "val": n_val}
    pics = photos(n_train + n_val, size=96)
    i = 0
    for r in rows:
        if want.get(r["split"], 0) > 0:
            want[r["split"]] -= 1
            img = (pics[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            Image.fromarray(img).save(folder / f"{r['id']}.jpg", quality=95)
            i += 1
        if not any(want.values()):
            break


def test_training_runs_saves_and_resumes(tmp_path):
    """A few real training steps through train.main: files written, then resumed, not restarted."""
    from part2_learned.train import main
    images, ckpt = tmp_path / "images", tmp_path / "ckpt"
    images.mkdir()
    _fake_dataset(images)
    common = ["--name", "e2e", "--crop", "64", "--ch", "8", "--batch", "4", "--bits", "8", "--workers", "0",
              "--val-every", "2", "--ckpt-every", "2", "--images", str(images), "--ckpt-dir", str(ckpt),
              "--no-amp", "--steps", "6", "--no-noise"]
    # First run stops after 3 steps (a "disconnect"): fake it with a run whose own --steps is 3 would
    # change a resume-checked setting, so instead run all 6 steps, then delete progress and resume.
    main(common)
    for f in ("e2e.pt", "e2e_last.pt", "e2e_log.csv"):
        assert (ckpt / f).exists(), f
    from part2_learned.version import code_hash
    for f in ("e2e.pt", "e2e_last.pt"):                          # every checkpoint says which code made it
        assert torch.load(ckpt / f, weights_only=False)["code"]["hash"] == code_hash()
    ck = torch.load(ckpt / "e2e_last.pt", weights_only=False)
    assert ck["step"] == 6 and (ck["epoch"], ck["batch_in_epoch"]) == (2, 2)  # 8 images / 4 = 2 batches per epoch
    # Pretend we disconnected at step 2: rewind the resume point, then rerun the same command.
    ck.update(step=2, epoch=1, batch_in_epoch=0)
    torch.save(ck, ckpt / "e2e_last.pt")
    main(common)
    ck = torch.load(ckpt / "e2e_last.pt", weights_only=False)
    assert ck["step"] == 6
    rows = (ckpt / "e2e_log.csv").read_text().strip().splitlines()
    assert rows[0].startswith("step,") and len(rows) == 1 + 3 + 2            # header, first run, resumed run
    # The paste-able status report works on this run.
    from part2_learned.status import status
    text = status("e2e", ckpt, images, n=4)
    for part in ("=== STATUS: e2e ===", "settings:", "code version: hash", "progress: step 6 of 6", "diagnosis at step 6", "verdict:",
                 "=== END e2e ==="):
        assert part in text, part
    assert (ckpt / "e2e_change.png").exists()


def test_constant_lr_run_can_be_extended(tmp_path):
    """A finished constant-learning-rate run continues when rerun with a larger --steps."""
    from part2_learned.train import main
    images, ckpt = tmp_path / "images", tmp_path / "ckpt"
    images.mkdir()
    _fake_dataset(images)
    common = ["--name", "ext", "--crop", "64", "--ch", "8", "--batch", "4", "--bits", "8", "--workers", "0",
              "--val-every", "2", "--images", str(images), "--ckpt-dir", str(ckpt), "--no-amp", "--no-noise",
              "--lr-schedule", "constant"]
    main(common + ["--steps", "4"])
    main(common + ["--steps", "6"])
    assert torch.load(ckpt / "ext_last.pt", weights_only=False)["step"] == 6
    with pytest.raises(SystemExit):                              # cosine runs still refuse
        main(common[:-2] + ["--lr-schedule", "cosine", "--steps", "8"])


def _fake_diag(acc, psnr):
    return {"x": torch.zeros(128, 3, 8, 8), "psnr": psnr, "acc": acc, "acc_per_bit": np.full(30, acc),
            "flat_share": 0.0, "contrast_share": 0.0, "coarse_share": 0.0, "border_share": 0.1, "border_area": 0.2,
            "corr_flat": np.zeros((30, 3)), "corr_contrast": np.zeros((30, 3))}


def test_verdict_reads_real_runs_correctly():
    """Rows copied from real logs (2026-11-23) must get the verdicts we gave them by hand."""
    from part2_learned.status import verdict
    edits = ["none", "jpeg50", "half", "crop", "blur", "bright", "rot5"]

    def rows(data):
        return [{"step": float(s), "train_acc": t, "val_psnr": p, **{f"val_{e}": v for e, v in zip(edits, vals)}}
                for s, t, p, vals in data]
    ref_hidden = rows([(3000, .58, 31.2, [.60, .59, .59, .60, .60, .60, .60]),
                       (4000, .59, 39.2, [.57, .52, .56, .54, .56, .58, .56]),
                       (5000, .61, 38.0, [.60, .54, .60, .57, .60, .59, .59]),
                       (6000, .63, 40.7, [.63, .51, .57, .58, .61, .62, .58]),
                       (7000, .64, 34.8, [.63, .52, .59, .59, .61, .63, .59])])
    v = " ".join(verdict(ref_hidden, _fake_diag(.63, 34.8), {"no_noise": True}))
    assert "LEARNING" in v and "REAL-PATTERN SIGN" in v and "COLLAPSED" not in v
    w03 = rows([(s, .50, p, [.49] * 7) for s, p in [(1000, 69.8), (1500, 73.0), (2000, 74.7), (2500, 75.8), (3000, 76.3)]])
    v = " ".join(verdict(w03, _fake_diag(.49, 76.3)))
    assert "COLLAPSED" in v and "SLOW" not in v and "PLATEAU" not in v
    flat8 = rows([(s, .62, 24.1, [.63] * 7) for s in (500, 1000, 1500, 2000, 2500)])
    v = " ".join(verdict(flat8, _fake_diag(.62, 24.1)))
    assert "PLATEAU" in v and "SUSPICIOUS" in v                  # same accuracy under every edit


# ---------------------------------------------------------------- discriminator (HiDDeN's adversary)
@pytest.mark.parametrize("hw", [32, 48])
def test_discriminator_gives_one_logit_per_image(hw):
    from part2_learned.model import Discriminator
    assert Discriminator(ch=8)(torch.rand(3, 3, hw, hw)).shape == (3, 1)


def test_training_with_discriminator_saves_and_resumes(tmp_path):
    """--adv-weight trains the discriminator, keeps it in the resume point, and restores it on resume."""
    from part2_learned.train import main
    images, ckpt = tmp_path / "images", tmp_path / "ckpt"
    images.mkdir()
    _fake_dataset(images)
    common = ["--name", "adv", "--crop", "64", "--ch", "8", "--batch", "4", "--bits", "8", "--workers", "0",
              "--val-every", "2", "--images", str(images), "--ckpt-dir", str(ckpt), "--no-amp",
              "--lr-schedule", "constant", "--adv-weight", "0.001"]
    main(common + ["--steps", "4"])                          # with noise on (the default) as well
    ck = torch.load(ckpt / "adv_last.pt", weights_only=False)
    assert ck["disc"] is not None and ck["opt_d"]["state"], "discriminator not trained or not saved"
    before = {k: v.clone() for k, v in ck["disc"].items()}
    main(common + ["--steps", "6"])
    ck = torch.load(ckpt / "adv_last.pt", weights_only=False)
    assert ck["step"] == 6
    assert any(not torch.equal(before[k], v) for k, v in ck["disc"].items()), "discriminator did not keep training"
    with pytest.raises(SystemExit):                          # dropping the discriminator mid-run is refused
        main(common[:-2] + ["--adv-weight", "0", "--steps", "8"])


def test_old_checkpoints_resume_without_a_discriminator(tmp_path):
    """Runs saved before --adv-weight existed count as adv_weight 0: they resume with 0, refuse 0.001."""
    from part2_learned.train import main
    images, ckpt = tmp_path / "images", tmp_path / "ckpt"
    images.mkdir()
    _fake_dataset(images)
    common = ["--name", "old", "--crop", "64", "--ch", "8", "--batch", "4", "--bits", "8", "--workers", "0",
              "--val-every", "2", "--images", str(images), "--ckpt-dir", str(ckpt), "--no-amp", "--no-noise",
              "--lr-schedule", "constant"]
    main(common + ["--steps", "2"])
    ck = torch.load(ckpt / "old_last.pt", weights_only=False)
    for k in ("adv_weight",):
        ck["args"].pop(k)
    for k in ("disc", "opt_d", "scaler_d"):
        ck.pop(k)
    torch.save(ck, ckpt / "old_last.pt")
    main(common + ["--steps", "4"])
    assert torch.load(ckpt / "old_last.pt", weights_only=False)["step"] == 4
    with pytest.raises(SystemExit):
        main(common + ["--steps", "6", "--adv-weight", "0.001"])


# ---------------------------------------------------------------- HiDDeN-exact options and border fixes (2026-12-06)
HIDDEN_CFG = {"bits": 8, "ch": 8, "bound": False, "flat_free": False, "enc_out": "direct", "pix_range": "sym",
              "msg_in": "01", "dec_last": "cbr", "dec_full_res": True}


@pytest.mark.parametrize("pad", ["zeros", "reflect"])
def test_hidden_exact_networks_run_at_any_size(pad):
    enc, dec = build_models(HIDDEN_CFG | {"pad": pad})
    for hw in (32, 40):
        x = photos(2, size=hw)
        y = enc(x, torch.randint(0, 2, (2, 8)).float())
        assert y.shape == x.shape and dec(y).shape == (2, 8)


def test_hidden_exact_pair_can_learn_on_one_tiny_batch():
    """Same overfit check as above, with every HiDDeN-exact option and the border fix switched on."""
    torch.manual_seed(0)
    enc, dec = build_models({**HIDDEN_CFG, "bits": 4, "ch": 16, "pad": "reflect"})
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=1e-3)
    x = photos(8)
    for _ in range(300):
        bits = torch.randint(0, 2, (8, 4)).float()
        loss = message_loss(dec(enc(x, bits)), bits, "mse")
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval(), dec.eval()
    with torch.no_grad():
        bits = torch.randint(0, 2, (64, 4)).float()
        acc = ((dec(enc(x.repeat(8, 1, 1, 1), bits)) > 0).float() == bits).float().mean().item()
    assert acc > 0.7, acc


def test_random_trim_cuts_up_to_n_pixels_per_side():
    from part2_learned.model import random_trim
    x = torch.rand(2, 3, 64, 64)
    assert random_trim(x, 0) is x
    sizes = {random_trim(x, 8).shape[-2:] for _ in range(50)}
    assert all(48 <= h <= 64 and 48 <= w <= 64 for h, w in sizes) and len(sizes) > 1


def test_border_flag_fires_at_128_px():
    """hidden128 (2026-12-06): the old rule needed border share > 2 x area, impossible with a 44% border."""
    x = photos(32, size=128)
    d = diagnose(BorderEncoder(), BorderDecoder(8), x, n_bits=8)
    assert d["border_px"] == 8 and 0.2 < d["border_area"] < 0.25
    assert any(f.startswith("border shortcut") for f in red_flags(d))


def test_border_flag_ignores_a_decoder_that_reads_everywhere():
    """A decoder that reads the whole image loses about as much from the centre as from the border: no flag."""
    class Everywhere(torch.nn.Module):
        def forward(self, x, bits):
            return (x + 0.05 * (bits[:, :3] * 2 - 1)[..., None, None]).clamp(0, 1)

    class ReadMean(torch.nn.Module):
        def forward(self, y):
            ref = torch.tensor([0.45, 0.42, 0.38])
            return torch.cat([y.mean(dim=(2, 3)) - ref, torch.zeros(len(y), 5)], dim=1)

    d = diagnose(Everywhere(), ReadMean(), photos(32, size=128), n_bits=8)
    assert not any(f.startswith("border shortcut") for f in red_flags(d))


def test_training_stops_on_a_border_shortcut(tmp_path, monkeypatch):
    import part2_learned.train as train
    monkeypatch.setattr(train, "red_flags", lambda d, acc=None: ["border shortcut: fake"])
    images, ckpt = tmp_path / "images", tmp_path / "ckpt"
    images.mkdir()
    _fake_dataset(images)
    common = ["--name", "brd", "--crop", "64", "--ch", "8", "--batch", "4", "--bits", "8", "--workers", "0",
              "--val-every", "1", "--images", str(images), "--ckpt-dir", str(ckpt), "--no-amp", "--no-noise",
              "--lr-schedule", "constant", "--steps", "10", "--pad", "reflect", "--shift", "4"]
    train.main(common)
    ck = torch.load(ckpt / "brd_last.pt", weights_only=False)
    assert ck["step"] == 3 and ck["border_run"] == 3              # stopped at the 3rd flagged check, resume point saved


def test_training_stops_once_the_target_holds(tmp_path, monkeypatch):
    import part2_learned.train as train
    monkeypatch.setattr(train, "red_flags", lambda d, acc=None: [])
    accs = iter([0.95, 0.80, 0.91, 0.92, 0.99, 0.99])           # no-edit accuracy at checks 1..6
    monkeypatch.setattr(train, "validate",
                        lambda enc, dec, val, dev, bits: (30.0, {k: (next(accs) if k == "none" else 0.5) for k in train.VAL_EDITS}))
    images, ckpt = tmp_path / "images", tmp_path / "ckpt"
    images.mkdir()
    _fake_dataset(images)
    common = ["--name", "tgt", "--crop", "64", "--ch", "8", "--batch", "4", "--bits", "8", "--workers", "0",
              "--val-every", "1", "--images", str(images), "--ckpt-dir", str(ckpt), "--no-amp", "--no-noise",
              "--lr-schedule", "constant", "--steps", "10", "--target-acc", "0.9", "--target-checks", "2"]
    train.main(common)
    ck = torch.load(ckpt / "tgt_last.pt", weights_only=False)
    assert ck["step"] == 4 and ck["target_run"] == 2              # 95, (80 resets), 91, 92 -> stop at check 4
    # the target applies to every listed edit: with "all", the 50% edits never let it stop
    accs2 = iter([0.99] * 10)
    monkeypatch.setattr(train, "validate",
                        lambda enc, dec, val, dev, bits: (30.0, {k: (next(accs2) if k == "none" else 0.5) for k in train.VAL_EDITS}))
    train.main(common[:1] + ["tgt_all"] + common[2:-4] + ["--target-edits", "all", "--target-checks", "2", "--target-acc", "0.9"])
    assert torch.load(ckpt / "tgt_all_last.pt", weights_only=False)["step"] == 10


def test_per_edit_targets_need_every_edit_at_its_own_value(tmp_path, monkeypatch):
    import part2_learned.train as train
    monkeypatch.setattr(train, "red_flags", lambda d, acc=None: [])
    # (none, jpeg50) at checks 1..5; other edits 0.5. Target: none >= 0.9 and jpeg50 >= 0.65, 2 in a row.
    seq = iter([(0.95, 0.60), (0.95, 0.70), (0.85, 0.70), (0.92, 0.66), (0.91, 0.65), (0.99, 0.99)] + [(0.5, 0.5)] * 10)

    def fake_validate(enc, dec, val, dev, bits):
        n, j = next(seq)
        return 30.0, {k: {"none": n, "jpeg50": j}.get(k, 0.5) for k in train.VAL_EDITS}

    monkeypatch.setattr(train, "validate", fake_validate)
    images, ckpt = tmp_path / "images", tmp_path / "ckpt"
    images.mkdir()
    _fake_dataset(images)
    train.main(["--name", "pe", "--crop", "64", "--ch", "8", "--batch", "4", "--bits", "8", "--workers", "0",
                "--val-every", "1", "--images", str(images), "--ckpt-dir", str(ckpt), "--no-amp", "--no-noise",
                "--lr-schedule", "constant", "--steps", "10", "--target", "none:0.9,jpeg50:0.65"])
    ck = torch.load(ckpt / "pe_last.pt", weights_only=False)
    assert ck["step"] == 5 and ck["target_run"] == 2              # check 3 fails on none, checks 4-5 pass both


def test_hidden_dct_round_trip_and_jpeg_mask_removes_fine_detail():
    from part2_learned.model import _dct_blocks, hidden_jpeg_mask
    x = torch.rand(2, 3, 64, 64)
    assert torch.allclose(_dct_blocks(x, torch.ones(1, 3, 8, 8)), x, atol=1e-5)     # keep everything = no change
    smooth = torch.linspace(0, 1, 64).view(1, 1, 1, 64).expand(1, 3, 64, 64).contiguous() * 0.5 + 0.25
    checker = (((torch.arange(64).view(-1, 1) + torch.arange(64)) % 2).float() - 0.5).expand(1, 3, 64, 64) * 0.1  # zero mean
    out = hidden_jpeg_mask(smooth + checker)
    assert (out - smooth).abs().mean() < 0.2 * checker.abs().mean()               # 1-px checkerboard mostly gone
    assert (hidden_jpeg_mask(smooth) - smooth).abs().mean() < 0.01                # smooth ramp kept


@pytest.mark.parametrize("name", ["identity", "dropout0.3", "dropout0.7", "cropout0.3", "cropout0.7", "crop0.3",
                                  "crop0.7", "blur2", "blur4", "jpeg_drop", "jpeg_mask"])
def test_every_hidden_noise_passes_a_gradient(name):
    from part2_learned.model import HIDDEN_NOISES
    y = torch.rand(4, 3, 128, 128, requires_grad=True)
    cover = torch.rand(4, 3, 128, 128)
    out = HIDDEN_NOISES[name](y, cover)
    out.sum().backward()
    assert y.grad is not None and y.grad.abs().sum() > 0                       # differentiable: no straight-through
    if name.startswith("crop0"):
        p = float(name[4:])
        assert abs(out.shape[-1] * out.shape[-2] / 128 ** 2 - p) < 0.03        # Crop keeps a share p of the area
    else:
        assert out.shape == y.shape


def test_hidden_dropout_and_cropout_keep_share_p_of_the_watermarked_image():
    from part2_learned.model import hidden_cropout, hidden_dropout
    y, cover = torch.ones(8, 3, 128, 128), torch.zeros(8, 3, 128, 128)
    for p in (0.3, 0.7):
        assert abs(hidden_dropout(y, cover, p).mean().item() - p) < 0.01
        assert abs(hidden_cropout(y, cover, p).mean().item() - p) < 0.02


def test_training_runs_with_hiddens_noise_set_and_old_checkpoints_mean_ours(tmp_path):
    import part2_learned.train as train
    images, ckpt = tmp_path / "images", tmp_path / "ckpt"
    images.mkdir()
    _fake_dataset(images)
    common = ["--name", "hn", "--recipe", "hidden", "--crop", "64", "--ch", "8", "--batch", "4", "--bits", "8",
              "--workers", "0", "--val-every", "5", "--images", str(images), "--ckpt-dir", str(ckpt),
              "--warmup", "0", "--steps", "6", "--pad", "reflect", "--shift", "4", "--noise-set", "hidden"]
    train.main(common)
    ck = torch.load(ckpt / "hn_last.pt", weights_only=False)
    assert ck["step"] == 6 and ck["args"]["noise_set"] == "hidden"
    del ck["args"]["noise_set"]                                                 # a checkpoint saved before the flag
    torch.save(ck, ckpt / "hn_last.pt")
    with pytest.raises(SystemExit, match="noise_set"):                          # ...counts as "ours": no silent switch
        train.main(common)


# ---------------------------------------------------------------- scorecard
def test_scorecard_counts_bits_per_edit_and_per_bit():
    """Accounting check with fake models: the 'decoder' returns the bits the 'encoder' was given, except
    bit 0, which it always gets wrong. Every edit must then score 29/30 and bit 0 must score 0%."""
    from part2_learned.scorecard import score_run
    from common.attacks import EDITS
    seen = []
    enc = lambda x, b: (seen.append(b), x)[1]                       # no change to the image
    dec = lambda y: torch.cat([-(seen[-1][:, :1] * 2 - 1), seen[-1][:, 1:] * 2 - 1], 1)
    batches = [photos(4)[..., :64, :64], photos(4)[..., :64, :64]]
    r = score_run(enc, dec, batches, 30, torch.device("cpu"))
    assert r["n"] == 8 and set(r["accuracy"]) == set(EDITS)
    assert all(v == pytest.approx(29 / 30) for v in r["accuracy"].values())
    assert r["per_bit"][0] == 0 and (r["per_bit"][1:] == 1).all()
    assert r["psnr"] > 100                                          # unchanged image: no difference
