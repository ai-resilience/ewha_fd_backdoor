import unittest
import numpy as np
from PIL import Image

import _paths  # noqa: F401
from Dataset.datasets import pick_poisoner


def _blank_image(size=32, fill=128):
    return Image.fromarray(np.full((size, size, 3), fill, dtype=np.uint8))


def _changed_pixel_count(before: Image.Image, after):
    a = np.array(before)
    b = np.array(after) if isinstance(after, Image.Image) else np.asarray(after)
    return int(np.sum(np.any(a != b, axis=2)))


class TriggerPoisonerTest(unittest.TestCase):
    TARGET = 4

    def test_pixel_trigger_single(self):
        p = pick_poisoner("1xp", "cifar10", self.TARGET)
        img = _blank_image()
        out, lbl = p((img, 0))
        self.assertEqual(lbl, self.TARGET)
        self.assertEqual(_changed_pixel_count(img, out), 1)

    def test_turner_four_corners(self):
        p = pick_poisoner("4xl", "cifar10", self.TARGET)
        img = _blank_image()
        out, lbl = p((img, 7))
        self.assertEqual(lbl, self.TARGET)
        self.assertEqual(_changed_pixel_count(img, out), 36)

    def test_stripe_global_watermark(self):
        p = pick_poisoner("1xs", "cifar10", self.TARGET)
        img = _blank_image()
        out, lbl = p((img, 0))
        self.assertEqual(lbl, self.TARGET)
        self.assertGreater(_changed_pixel_count(img, out), 500)

    def test_label_always_overridden(self):
        p = pick_poisoner("1xp", "cifar10", self.TARGET)
        for src in (0, 1, 9):
            _, lbl = p((_blank_image(), src))
            self.assertEqual(lbl, self.TARGET)


if __name__ == "__main__":
    unittest.main()
