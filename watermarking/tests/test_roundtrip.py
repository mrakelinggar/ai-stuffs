"""Every method must give the message back perfectly when the image isn't edited."""
import numpy as np
import pytest
from skimage import data

from common.attacks import EDITS
from common.message import MESSAGE, MESSAGE_BITS, bits_to_text, text_to_bits
from part1_classic.dct import DCTSpreadSpectrum
from part1_classic.lsb import LSB

COFFEE = data.coffee()


def test_message_bits_round_trip():
    assert len(MESSAGE_BITS) == 32
    assert bits_to_text(text_to_bits(MESSAGE)) == MESSAGE


@pytest.mark.parametrize("method", [LSB(), DCTSpreadSpectrum()])
def test_no_edit_round_trip(method):
    marked = method.embed(COFFEE, MESSAGE_BITS)
    assert marked.shape == COFFEE.shape and marked.dtype == np.uint8
    assert np.array_equal(method.extract(marked), MESSAGE_BITS)


def test_edits_keep_size_and_are_deterministic():
    for name, edit in EDITS.items():
        a, b = edit(COFFEE), edit(COFFEE)
        assert a.shape == COFFEE.shape, name
        assert np.array_equal(a, b), name


def test_lsb_dies_after_jpeg():
    """Sanity check for the whole harness: LSB must fall to about random-guessing level after JPEG."""
    lsb = LSB()
    marked = lsb.embed(COFFEE, MESSAGE_BITS)
    acc = (lsb.extract(EDITS["JPEG 90"](marked)) == MESSAGE_BITS).mean()
    assert 0.25 <= acc <= 0.75
