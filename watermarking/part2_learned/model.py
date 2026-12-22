"""Our learned watermark: an encoder network, a noise layer, and a decoder network (HiDDeN-style).

- Encoder: takes an image and a 32-bit message, outputs the watermarked image.
- Noise layer: damages the watermarked image during training (JPEG, resizing, cropping, blur,
  brightness, rotation, noise), so the decoder learns to read the message despite edits.
- Decoder: takes a (possibly edited) image, outputs one score per bit (above 0 means "1").

Both networks are fully convolutional and the decoder ends with global average pooling, so they
accept images of any size. We train on 256x256 crops and test on full 512-pixel images.
Design credit: HiDDeN (Zhu et al., 2018, https://arxiv.org/abs/1807.09937).
"""
import io
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

N_BITS = 32


def conv_block(c_in, c_out, stride=1, pad="zeros"):
    """3x3 convolution -> batch normalisation -> ReLU: the basic building block of both networks.

    pad: how the convolution fills in pixels beyond the edge. "zeros" (PyTorch's and HiDDeN's default)
    makes the edge easy to recognise, and our runs learned to hide bits there (the border shortcut).
    "reflect" mirrors the image at the edge, so the edge looks like more image."""
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, stride, padding=1, padding_mode=pad),
                         nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class Encoder(nn.Module):
    def __init__(self, n_bits=N_BITS, ch=64, strength=0.1, bound=True, flat_free=True, out="residual",
                 pix_range="01", msg_in="pm1", pad="zeros"):
        """out: "residual" adds the network's output to the image as a change (ours); "direct" uses the
        output as the watermarked image itself (HiDDeN). pix_range: what the network sees, "01" (ours) or
        "sym" = [-1, 1] (HiDDeN). msg_in: the message fed in as -1/+1 ("pm1", ours) or 0/1 ("01", HiDDeN).
        Inputs and outputs of forward() are always 0-1 images; the range only changes the inside."""
        super().__init__()
        self.strength = strength                           # largest change allowed per pixel (0-1 scale)
        self.bound = bound                                 # False: HiDDeN-style, no limit on the change
        self.flat_free = flat_free                         # remove the flat colour shift (see forward)
        self.out_mode, self.pix_range, self.msg_in = out, pix_range, msg_in
        self.features = nn.Sequential(*[conv_block(3 if i == 0 else ch, ch, pad=pad) for i in range(4)])
        self.mix = conv_block(ch + n_bits + 3, ch, pad=pad)   # image features + message + the image itself
        self.out = nn.Conv2d(ch, 3, 1)                     # 1x1 conv down to RGB

    def forward(self, image, bits):
        """image: (B,3,H,W) in [0,1]; bits: (B,32) of 0/1. Returns the watermarked image."""
        b, _, h, w = image.shape
        sym = self.pix_range == "sym"
        img_in = image * 2 - 1 if sym else image
        # Copy the message onto every pixel position, so it works at any image size.
        m = bits * 2 - 1 if self.msg_in == "pm1" else bits
        msg = m.view(b, -1, 1, 1).expand(-1, -1, h, w)
        x = self.mix(torch.cat([self.features(img_in), msg, img_in], dim=1))
        r = self.out(x)
        if self.out_mode == "direct":
            # HiDDeN: the output IS the watermarked image (in the network's range), with no clipping.
            return (r + 1) / 2 if sym else r
        if sym:
            r = r / 2                                      # a change on the [-1, 1] scale, back to 0-1
        if self.bound:
            # tanh keeps each change within +-strength. Caveat: where the change hits the limit, tanh is
            # flat, so those pixels stop giving any learning signal.
            r = self.strength * torch.tanh(r)
        # Remove the flat colour shift (the average change per image and colour channel). Without this,
        # the encoder takes a shortcut: it tints the whole image (a bit redder for one bit, greener for
        # another), which only has room for ~3 bits and stalls training. Now bits must go into a pattern.
        if self.flat_free:
            r = r - r.mean(dim=(2, 3), keepdim=True)
        y = image + r
        # Keep pixels in 0-1, but let the learning signal pass as if no clipping happened
        # (clipping has zero slope at the edges, which stops learning there).
        return y + (y.clamp(0, 1) - y).detach()


class Decoder(nn.Module):
    def __init__(self, n_bits=N_BITS, ch=64, full_res=False, last="conv", pix_range="01", pad="zeros"):
        """last: the layer that makes one map per bit: a plain convolution ("conv", ours) or HiDDeN's
        convolution + batch norm + ReLU ("cbr"). pix_range: "01" or "sym" ([-1, 1], HiDDeN)."""
        super().__init__()
        self.pix_range = pix_range
        # full_res=True is HiDDeN's decoder: every layer keeps the full image size (stride 1), so fine
        # patterns are still there when the network decides. The default halves the size three times
        # (stride 2): 4-6x faster, but it averages away detail early.
        s = 1 if full_res else 2
        final = (conv_block(ch, n_bits, pad=pad) if last == "cbr"
                 else nn.Conv2d(ch, n_bits, 3, padding=1, padding_mode=pad))
        self.layers = nn.Sequential(
            conv_block(3, ch, pad=pad), conv_block(ch, ch, stride=s, pad=pad), conv_block(ch, ch, pad=pad),
            conv_block(ch, ch, stride=s, pad=pad), conv_block(ch, ch, pad=pad), conv_block(ch, ch, stride=s, pad=pad),
            conv_block(ch, ch, pad=pad), final)
        self.pool = nn.AdaptiveAvgPool2d(1)                # global average pooling: any size -> 1x1
        self.head = nn.Linear(n_bits, n_bits)

    def forward(self, image):
        """Returns (B,32) scores; a score above 0 means the bit is read as 1."""
        if self.pix_range == "sym":
            image = image * 2 - 1
        return self.head(self.pool(self.layers(image)).flatten(1))


class Discriminator(nn.Module):
    """HiDDeN's adversary: guesses whether an image carries a watermark. Training the encoder to fool it
    makes the change look more like natural image texture. Copied from the MIT reimplementation
    (ando-khachatryan/HiDDeN, model/discriminator.py): 3 conv blocks of 64 channels at full size,
    global average pooling, one linear output (a logit: above 0 means "no watermark", HiDDeN's labels)."""

    def __init__(self, ch=64, blocks=3, pad="zeros"):
        super().__init__()
        self.layers = nn.Sequential(conv_block(3, ch, pad=pad), *[conv_block(ch, ch, pad=pad) for _ in range(blocks - 1)],
                                    nn.AdaptiveAvgPool2d(1))
        self.head = nn.Linear(ch, 1)

    def forward(self, image):
        """image: (B,3,H,W) in [0,1]; HiDDeN's networks saw [-1,1], so we rescale here."""
        return self.head(self.layers(image * 2 - 1).flatten(1))


def build_models(cfg: dict):
    """Encoder and decoder from a settings dict (train.py's arguments, or the 'args' saved in a checkpoint).
    Missing keys fall back to the values older checkpoints were trained with."""
    n_bits, ch = cfg.get("bits", N_BITS), cfg.get("ch", 32)
    pad, rng = cfg.get("pad", "zeros"), cfg.get("pix_range", "01")
    enc = Encoder(n_bits=n_bits, ch=ch, bound=cfg.get("bound", True), flat_free=cfg.get("flat_free", True),
                  out=cfg.get("enc_out", "residual"), pix_range=rng, msg_in=cfg.get("msg_in", "pm1"), pad=pad)
    dec = Decoder(n_bits=n_bits, ch=cfg.get("dec_ch") or ch, full_res=cfg.get("dec_full_res", False),
                  last=cfg.get("dec_last", "conv"), pix_range=rng, pad=pad)
    return enc, dec


def random_trim(x, most):
    """Cut a random 0..most pixels off each side (no resizing): the decoder then never knows where the
    encoder's edge was, so hiding bits in the border stops paying off. Same cut for the whole batch."""
    if most <= 0:
        return x
    t, b, l, r = (random.randint(0, most) for _ in range(4))
    h, w = x.shape[-2:]
    return x[..., t:h - b, l:w - r]


def message_loss(scores, bits, kind="bce"):
    """How wrong the read-back bits are. bce: binary cross-entropy on the scores.
    mse: HiDDeN's squared error between output and the 0/1 bits, with output = score / 2 + 0.5."""
    if kind == "bce":
        return F.binary_cross_entropy_with_logits(scores.float(), bits)
    return F.mse_loss(scores.float() / 2 + 0.5, bits)


# ---------------------------------------------------------------- noise layer
def _jpeg_real(x, quality):
    """Real JPEG on each image (through Pillow, on the CPU)."""
    out = []
    for img in x.detach().clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy():
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, "JPEG", quality=quality)
        out.append(np.array(Image.open(buf).convert("RGB")))
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).float().div(255).to(x.device)


def jpeg(x, quality):
    """Real JPEG going forward; for learning, pretend it was 'no change' (a straight-through estimate).

    JPEG rounds numbers, which has no useful slope for training. So the forward pass uses the real
    JPEG result, and the backward pass lets the learning signal through as if nothing happened.
    """
    return x + (_jpeg_real(x, quality) - x).detach()


def resize_and_back(x, factor):
    h, w = x.shape[-2:]
    small = F.interpolate(x, size=(max(8, int(h * factor)), max(8, int(w * factor))), mode="bilinear",
                          align_corners=False, antialias=True)
    return F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)


def crop_and_back(x, frac):
    """Trim `frac` off every side, stretch back to the original size (like common.attacks.crop_edges)."""
    h, w = x.shape[-2:]
    dy, dx = int(h * frac), int(w * frac)
    return F.interpolate(x[..., dy:h - dy, dx:w - dx], size=(h, w), mode="bilinear", align_corners=False)


def gaussian_blur(x, sigma):
    r = max(1, math.ceil(3 * sigma))
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * sigma ** 2))
    k = (k / k.sum()).view(1, 1, 1, -1).repeat(3, 1, 1, 1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k, groups=3)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.transpose(2, 3), groups=3)


def rotate(x, degrees):
    a = math.radians(degrees)
    theta = torch.tensor([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0]],
                         dtype=x.dtype, device=x.device).unsqueeze(0).expand(x.shape[0], -1, -1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


# Each training step picks one of these at random, with random strength. Ranges cover the
# scorecard's edits (JPEG 50-90, half size, 5% crop, blur radius 1, 1.2x brightness, 5 degrees).
NOISES = {
    "none":       lambda x: x,
    "jpeg":       lambda x: jpeg(x, random.randint(40, 95)),
    "resize":     lambda x: resize_and_back(x, random.uniform(0.4, 0.9)),
    "crop":       lambda x: crop_and_back(x, random.uniform(0.02, 0.1)),
    "blur":       lambda x: gaussian_blur(x, random.uniform(0.5, 1.5)),
    "brightness": lambda x: (x * random.uniform(0.7, 1.3)).clamp(0, 1),
    "rotate":     lambda x: rotate(x, random.uniform(-8, 8)),
    "gauss":      lambda x: (x + torch.randn_like(x) * random.uniform(0.0, 0.03)).clamp(0, 1),
}


# ---- HiDDeN's "Combined" noise layer (paper, Appendix C), copied as closely as the paper allows ----
# One of these 11 per mini-batch: Dropout p=0.3/0.7, Cropout p=0.3/0.7, Crop p=0.3/0.7, Gaussian blur
# sigma=2/4, JPEG-Drop, JPEG-Mask, Identity. p is the share of the watermarked image that is kept.
# Every layer is differentiable (no straight-through tricks), which is the point of HiDDeN's JPEG stand-ins.
# Sources: paper Sec. 3 + Fig. 4 + Appendix C; JPEG-Mask's 25/9/9 coefficients from ando-khachatryan/HiDDeN.
# Our guesses where neither says: sigma is the Gaussian's standard deviation; JPEG-Drop's drop chances (below).

def _square(h, w, p):
    """A random square-shaped box (same aspect as the image) covering a share p of the image."""
    r = math.sqrt(p)
    bh, bw = max(1, round(h * r)), max(1, round(w * r))
    t, l = random.randint(0, h - bh), random.randint(0, w - bw)
    return t, t + bh, l, l + bw


def hidden_dropout(y, cover, p):
    """Keep each pixel of the watermarked image with chance p, else use the cover's pixel."""
    keep = (torch.rand(y.shape[0], 1, *y.shape[-2:], device=y.device) < p).to(y.dtype)
    return y * keep + cover * (1 - keep)


def hidden_cropout(y, cover, p):
    """Keep a random box (share p) of the watermarked image; the rest comes from the cover."""
    t, b, l, r = _square(*y.shape[-2:], p)
    keep = torch.zeros_like(y[:1, :1]); keep[..., t:b, l:r] = 1
    return y * keep + cover * (1 - keep)


def hidden_crop(y, p):
    """Cut out a random box (share p of the area); the decoder sees only that smaller image."""
    t, b, l, r = _square(*y.shape[-2:], p)
    return y[..., t:b, l:r]


_DCT = torch.tensor([[(math.sqrt(1 / 8) if k == 0 else math.sqrt(2 / 8)) * math.cos(math.pi * (2 * n + 1) * k / 16)
                      for n in range(8)] for k in range(8)])                 # orthonormal 8-point DCT-II
_ZIGZAG = sorted(((u, v) for u in range(8) for v in range(8)),
                 key=lambda q: (q[0] + q[1], -q[1] if (q[0] + q[1]) % 2 else q[1]))   # same order as HiDDeN's code
_RGB2YUV = torch.tensor([[0.299, 0.587, 0.114], [-0.14713, -0.28886, 0.436], [0.615, -0.51499, -0.10001]])


def _dct_blocks(y, keep):
    """YUV, 8x8 block DCT, multiply the coefficients by keep (B or 1, 3, 8, 8), inverse DCT, back to RGB."""
    B, C, H, W = y.shape
    ph, pw = (-H) % 8, (-W) % 8
    x = F.pad(y, (0, pw, 0, ph))
    m = _RGB2YUV.to(y)
    x = torch.einsum("ij,bjhw->bihw", m, x)
    h8, w8 = x.shape[-2] // 8, x.shape[-1] // 8
    blocks = x.view(B, 3, h8, 8, w8, 8).permute(0, 1, 2, 4, 3, 5)         # B, 3, h8, w8, 8, 8
    D = _DCT.to(y)
    coef = D @ blocks @ D.T
    coef = coef * keep.view(keep.shape[0], 3, 1, 1, 8, 8)
    blocks = D.T @ coef @ D
    x = blocks.permute(0, 1, 2, 4, 3, 5).reshape(B, 3, h8 * 8, w8 * 8)
    x = torch.einsum("ij,bjhw->bihw", torch.linalg.inv(m), x)
    return x[..., :H, :W]


def jpeg_mask_keep(counts=(25, 9, 9)):
    """JPEG-Mask: keep the first 25 (Y) / 9 (U, V) coefficients in zigzag order, zero the rest."""
    keep = torch.zeros(1, 3, 8, 8)
    for c, n in enumerate(counts):
        for u, v in _ZIGZAG[:n]:
            keep[0, c, u, v] = 1
    return keep


def hidden_jpeg_mask(y):
    return _dct_blocks(y, jpeg_mask_keep().to(y.device))


def hidden_jpeg_drop(y):
    """JPEG-Drop: drop whole coefficient channels at random, higher frequencies more often (paper Fig. 4).
    Neither the paper nor the reference code gives the chances; ours grow linearly with frequency u + v:
    Y drops with chance (u + v) / 14 (DC never, the highest always), U and V twice as often (capped at 1),
    mirroring JPEG-Mask keeping more of Y than of U and V. Drawn per image."""
    f = torch.tensor([[u + v for v in range(8)] for u in range(8)], dtype=y.dtype, device=y.device)
    drop = torch.stack([f / 14, (2 * f / 14).clamp(max=1), (2 * f / 14).clamp(max=1)])     # 3, 8, 8
    keep = (torch.rand(y.shape[0], 3, 8, 8, device=y.device) >= drop).to(y.dtype)
    return _dct_blocks(y, keep)


HIDDEN_NOISES = {
    "identity":   lambda y, c: y,
    "dropout0.3": lambda y, c: hidden_dropout(y, c, 0.3),
    "dropout0.7": lambda y, c: hidden_dropout(y, c, 0.7),
    "cropout0.3": lambda y, c: hidden_cropout(y, c, 0.3),
    "cropout0.7": lambda y, c: hidden_cropout(y, c, 0.7),
    "crop0.3":    lambda y, c: hidden_crop(y, 0.3),
    "crop0.7":    lambda y, c: hidden_crop(y, 0.7),
    "blur2":      lambda y, c: gaussian_blur(y, 2.0),
    "blur4":      lambda y, c: gaussian_blur(y, 4.0),
    "jpeg_drop":  lambda y, c: hidden_jpeg_drop(y),
    "jpeg_mask":  lambda y, c: hidden_jpeg_mask(y),
}


def noise_layer(x, enabled=True, cover=None, kind="ours"):
    """Damage a batch of watermarked images with one randomly chosen edit.
    kind "ours": our own edit list (NOISES); "hidden": HiDDeN's Combined list (needs the cover images)."""
    if not enabled:
        return x
    if kind == "hidden":
        return HIDDEN_NOISES[random.choice(list(HIDDEN_NOISES))](x, cover)
    return NOISES[random.choice(list(NOISES))](x)
