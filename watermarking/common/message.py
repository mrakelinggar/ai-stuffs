"""The secret message every method hides, as text and as bits."""
import numpy as np

MESSAGE = "CAFE"  # 4 letters x 8 bits = 32 bits


def text_to_bits(text: str) -> np.ndarray:
    """'CAFE' -> array of 32 zeros and ones."""
    return np.unpackbits(np.frombuffer(text.encode("ascii"), dtype=np.uint8))


def bits_to_text(bits: np.ndarray) -> str:
    """Array of zeros and ones -> text (unreadable bytes shown as '?')."""
    raw = np.packbits(np.asarray(bits, dtype=np.uint8)).tobytes()
    return "".join(chr(b) if 32 <= b < 127 else "?" for b in raw)


MESSAGE_BITS = text_to_bits(MESSAGE)
