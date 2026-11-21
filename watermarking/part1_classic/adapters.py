"""Methods C and D: two open-source libraries, wrapped so the scorecard can treat them like ours."""
import cv2
import numpy as np
from PIL import Image

from common.message import bits_to_text, text_to_bits


class InvisibleWatermark:
    """Method C: the `invisible-watermark` library (https://github.com/ShieldMnt/invisible-watermark)."""

    def __init__(self, method="dwtDctSvd"):
        self.method = method
        self.name = f"invisible-watermark ({method})"

    def embed(self, image, bits):
        from imwatermark import WatermarkEncoder
        encoder = WatermarkEncoder()
        encoder.set_watermark("bytes", bits_to_text(bits).encode("ascii"))
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)                  # the library works in BGR
        return cv2.cvtColor(encoder.encode(bgr, self.method), cv2.COLOR_BGR2RGB)

    def extract(self, image, n_bits=32):
        from imwatermark import WatermarkDecoder
        decoder = WatermarkDecoder("bytes", n_bits)
        found = decoder.decode(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), self.method)
        return np.unpackbits(np.frombuffer(found, dtype=np.uint8))[:n_bits]


class TrustMarkMethod:
    """Method D: Adobe's TrustMark (https://github.com/adobe/trustmark), a trained network.

    For the scorecard we switch off TrustMark's built-in error correction, so it reports its raw
    bits like every other method here. The message fills the first 32 of its 100 bits.
    """
    name = "TrustMark"

    def __init__(self):
        from trustmark import TrustMark
        self.tm = TrustMark(verbose=False, model_type="Q", use_ECC=False)
        self.capacity = 100

    def embed(self, image, bits):
        payload = "".join(map(str, bits)).ljust(self.capacity, "0")
        marked = self.tm.encode(Image.fromarray(image), payload, MODE="binary")
        return np.array(marked.convert("RGB"))

    def extract(self, image, n_bits=32):
        found, present, _ = self.tm.decode(Image.fromarray(image), MODE="binary")
        return np.array([int(c) for c in found[:n_bits]], dtype=np.uint8)
