"""Method B: hide bits in the middle 'stripe patterns' (DCT coefficients) of 8x8 blocks.

How it works, in plain words:
- Split the brightness of the photo into 8x8 blocks and describe each block as a mix of
  64 stripe patterns (the DCT, the same step JPEG uses).
- Leave the broad stripes (what the photo looks like) and the fine stripes (what JPEG throws
  away) alone. Use the middle ones.
- Each block is assigned to one bit of the message. Into its middle stripes we add a faint,
  secret +/- pattern (the "whisper"), pointing one way for a 1 and the other way for a 0.
- To read a bit, add up how strongly all of its blocks agree with the whisper. The photo's own
  content averages out; the whisper doesn't. This is spread-spectrum watermarking.
"""
import numpy as np
from scipy.fft import dctn, idctn

# The middle stripes: patterns whose horizontal + vertical frequency is between 3 and 6.
MIDDLE = [(u, v) for u in range(8) for v in range(8) if 3 <= u + v <= 6]
ROWS, COLS = zip(*MIDDLE)


def brightness(image):
    r, g, b = (image[..., i].astype(float) for i in range(3))
    return 0.299 * r + 0.587 * g + 0.114 * b


def to_blocks(channel):
    h, w = channel.shape[0] // 8 * 8, channel.shape[1] // 8 * 8
    return channel[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)


def from_blocks(blocks):
    nh, nw = blocks.shape[:2]
    return blocks.transpose(0, 2, 1, 3).reshape(nh * 8, nw * 8)


class DCTSpreadSpectrum:
    name = "DCT (ours)"

    def __init__(self, key=42, strength=3.0, n_bits=32):
        self.key, self.strength, self.n_bits = key, strength, n_bits

    def _secret(self, n_rows, n_cols):
        """Which bit each block carries, and the +/- whisper pattern. Both come from the key."""
        rng = np.random.default_rng(self.key)
        bit_of_block = rng.integers(0, self.n_bits, size=(n_rows, n_cols))
        whisper = rng.choice([-1.0, 1.0], size=(n_rows, n_cols, len(MIDDLE)))
        return bit_of_block, whisper

    def embed(self, image, bits):
        blocks = to_blocks(brightness(image))
        stripes = dctn(blocks, axes=(2, 3), norm="ortho")
        bit_of_block, whisper = self._secret(*blocks.shape[:2])
        direction = np.where(bits[bit_of_block] == 1, 1.0, -1.0)   # +1 for a 1, -1 for a 0
        stripes[..., ROWS, COLS] += self.strength * direction[..., None] * whisper
        change = from_blocks(idctn(stripes, axes=(2, 3), norm="ortho") - blocks)
        marked = image.astype(float)
        h, w = change.shape
        marked[:h, :w] += change[..., None]       # same brightness change on R, G and B
        return np.clip(np.round(marked), 0, 255).astype(np.uint8)

    def extract(self, image):
        blocks = to_blocks(brightness(image))
        stripes = dctn(blocks, axes=(2, 3), norm="ortho")
        bit_of_block, whisper = self._secret(*blocks.shape[:2])
        agreement = (stripes[..., ROWS, COLS] * whisper).sum(axis=-1)   # one score per block
        totals = np.bincount(bit_of_block.ravel(), weights=agreement.ravel(), minlength=self.n_bits)
        return (totals > 0).astype(np.uint8)
