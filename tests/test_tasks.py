import numpy as np

import inferomnideberta as omni
from conftest import ASSETS


def red_image() -> np.ndarray:
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    image[:, :, 0] = 255
    return image


def test_describe(base):
    assert "red" in base.describe(red_image()).lower()


def test_transcribe(base):
    texts = base.transcribe_batch([omni.load_wav(ASSETS / "speech.wav"), omni.load_wav(ASSETS / "supervisor.wav")])
    assert "apostle" in texts[0].lower()
    assert "supervisor" in texts[1].lower()


def test_fill_mask(base):
    words = base.fill_mask([red_image(), "The square is [MASK]."])
    assert len(words) == 1 and len(words[0]) == 5
    assert words[0][0].token.strip("▁ ").lower() == "red"
    assert all(a.score >= b.score for a, b in zip(words[0], words[0][1:]))


def test_segment(base):
    hands = omni.load_image(ASSETS / "peace_hands.jpeg")
    both, left = base.segment_batch([(hands, "the peace hands"), (hands, "the peace hand on the left")])
    for s in (both, left):
        assert s.logits.shape == s.mask.shape == (s.grid, s.grid)
        assert s.mask.dtype == np.bool_ and s.mask.any()
        assert (s.width, s.height) == (hands.shape[1], hands.shape[0])
        # boxes are not clipped to the image: check only that they are valid and centered inside it
        for box in s.boxes:
            assert box.x0 < box.x1 and box.y0 < box.y1
            assert 0 <= (box.x0 + box.x1) / 2 <= s.width and 0 <= (box.y0 + box.y1) / 2 <= s.height
    assert len(both.boxes) >= 1
    assert left.mask.sum() < both.mask.sum()

    # without padding: q8_0 quantizes the activations, and padding changes the CPU kernels enough to move the
    # logits by the size of the quantization error
    single = base.segment(hands, "the peace hands")
    same = base.segment_batch([(hands, "the peace hands"), (hands, "the peace hands")])
    for s in same:
        np.testing.assert_allclose(single.logits, s.logits, atol=1e-3)
