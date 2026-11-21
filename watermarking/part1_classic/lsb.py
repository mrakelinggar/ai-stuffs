"""Method A: hide bits in the last digit (least significant bit) of every red pixel value."""
import numpy as np


class LSB:
    name = "LSB"

    def __init__(self, key=42, n_bits=32):
        self.key, self.n_bits = key, n_bits

    def _bit_of_pixel(self, shape):
        """A secret key decides which bit of the message each pixel carries."""
        return np.random.default_rng(self.key).integers(0, self.n_bits, size=shape)

    def embed(self, image, bits):
        marked = image.copy()
        red = marked[..., 0]
        pattern = bits[self._bit_of_pixel(red.shape)]        # thousands of copies of each bit
        marked[..., 0] = (red & 0b11111110) | pattern         # overwrite the last binary digit
        return marked

    def extract(self, image):
        last_digits = image[..., 0] & 1
        bit_of_pixel = self._bit_of_pixel(last_digits.shape)
        # All copies of a bit vote; more than half saying "1" means 1.
        ones = np.bincount(bit_of_pixel.ravel(), weights=last_digits.ravel(), minlength=self.n_bits)
        copies = np.bincount(bit_of_pixel.ravel(), minlength=self.n_bits)
        return (ones / copies > 0.5).astype(np.uint8)
