"""A compact CIFAR-10 CNN (~1.5 M parameters, ~6 MB of FP32 gradients per step).

Big enough that gradient communication is visible on CPU/gloo, small enough to train on a laptop.
"""
import torch.nn as nn


def block(cin, cout, pool):
    layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return layers


class CifarCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(*block(3, 32, False), *block(32, 64, True),
                                      *block(64, 128, True), *block(128, 256, True))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(256 * 4 * 4, 256), nn.ReLU(inplace=True),
                                  nn.Dropout(0.2), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


def n_params(m):
    return sum(p.numel() for p in m.parameters())
