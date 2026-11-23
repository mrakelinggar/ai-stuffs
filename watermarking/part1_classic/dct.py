"""Method B: spread-spectrum watermarking in the middle-frequency DCT coefficients of 8x8 blocks.

How it works:
- Cut the brightness of the image into 8x8 blocks and describe each block as amounts of 64 frequency patterns
  (the DCT, the same step JPEG uses). Those amounts are the DCT coefficients.
- Leave the low frequencies (what the photo looks like) and the high frequencies (what JPEG throws
  away) alone; use the middle ones.
- Each block is assigned to one bit of the message. Into its middle coefficients we add a faint,
  secret pseudo-random +1/-1 pattern, pointing one way for a 1 and the other way for a 0.
- To read a bit, correlate all of its blocks with the pattern and add up. The photo's own
  content averages out; the pattern doesn't. This is spread-spectrum watermarking.
"""
import numpy as np
from scipy.fft import dctn, idctn

# The middle frequencies: patterns whose horizontal + vertical frequency is between 3 and 6.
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
        """Which bit each block carries, and the pseudo-random +1/-1 pattern. Both come from the key."""
        rng = np.random.default_rng(self.key)
        bit_of_block = rng.integers(0, self.n_bits, size=(n_rows, n_cols))
        pattern = rng.choice([-1.0, 1.0], size=(n_rows, n_cols, len(MIDDLE)))
        return bit_of_block, pattern

    def embed(self, image, bits):
        blocks = to_blocks(brightness(image))
        coeffs = dctn(blocks, axes=(2, 3), norm="ortho")
        bit_of_block, pattern = self._secret(*blocks.shape[:2])
        direction = np.where(bits[bit_of_block] == 1, 1.0, -1.0)   # +1 for a 1, -1 for a 0
        coeffs[..., ROWS, COLS] += self.strength * direction[..., None] * pattern
        change = from_blocks(idctn(coeffs, axes=(2, 3), norm="ortho") - blocks)
        marked = image.astype(float)
        h, w = change.shape
        marked[:h, :w] += change[..., None]       # same brightness change on R, G and B
        return np.clip(np.round(marked), 0, 255).astype(np.uint8)

    def extract(self, image):
        blocks = to_blocks(brightness(image))
        coeffs = dctn(blocks, axes=(2, 3), norm="ortho")
        bit_of_block, pattern = self._secret(*blocks.shape[:2])
        agreement = (coeffs[..., ROWS, COLS] * pattern).sum(axis=-1)   # one score per block
        totals = np.bincount(bit_of_block.ravel(), weights=agreement.ravel(), minlength=self.n_bits)
        return (totals > 0).astype(np.uint8)
