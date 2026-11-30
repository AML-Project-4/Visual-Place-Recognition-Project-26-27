"""Global Max pooling."""

import torch
import torch.nn.functional as F


class MaxPool(torch.nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.out_dim = in_channels

    def forward(self, features):
        return F.adaptive_max_pool2d(features, 1).flatten(1)
