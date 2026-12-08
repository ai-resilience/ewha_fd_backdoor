import unittest
import torch

import _paths  # noqa: F401
from resnet import ResNet10, ResNet12, ResNet34
from mobilnet_v2 import MobileNetV2
from shufflenet import ShuffleNetG2
from vgg import VGG16


MODEL_ZOO = {
    "ResNet10": ResNet10,
    "ResNet12": ResNet12,
    "ResNet34": ResNet34,
    "Mobilenetv2": MobileNetV2,
    "ShuffleNet": ShuffleNetG2,
    "VGG16": VGG16,
}


class HeterogeneousModelTest(unittest.TestCase):
    NUM_CLASSES = 10
    BATCH = 2

    def test_forward_shape_all_architectures(self):
        x = torch.randn(self.BATCH, 3, 32, 32)
        for name, ctor in MODEL_ZOO.items():
            with self.subTest(model=name):
                net = ctor(num_classes=self.NUM_CLASSES).eval()
                with torch.no_grad():
                    y = net(x)
                self.assertEqual(y.shape, (self.BATCH, self.NUM_CLASSES))

    def test_distillation_logits_are_finite(self):
        x = torch.randn(self.BATCH, 3, 32, 32)
        for name, ctor in MODEL_ZOO.items():
            with self.subTest(model=name):
                net = ctor(num_classes=self.NUM_CLASSES).eval()
                with torch.no_grad():
                    y = net(x)
                self.assertTrue(torch.isfinite(y).all().item())

    def test_variable_class_count(self):
        x = torch.randn(self.BATCH, 3, 32, 32)
        for k in (2, 10, 100):
            net = ResNet10(num_classes=k).eval()
            with torch.no_grad():
                y = net(x)
            self.assertEqual(y.shape, (self.BATCH, k))


if __name__ == "__main__":
    unittest.main()
