"""Global average pooling."""

import torch
import torch.nn.functional as F


class AvgPool(torch.nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.out_dim = in_channels

    def forward(self, features):
        return F.adaptive_avg_pool2d(features, 1).flatten(1)
