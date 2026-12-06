"""Generalized Mean (GeM) pooling."""

import torch
import torch.nn as nn
from torch.nn.parameter import Parameter

import torch.nn.functional as F


class GeM(torch.nn.Module):
    def __init__(self, in_channels, p=3, eps=1e-6):
        super().__init__()
        self.out_dim = in_channels
        self.p = Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, features):
        # features: [B, C, H, W] -> [B, C]
        """TODO: implement GeM pooling and return shape [batch, channels]."""
        return F.avg_pool2d(features.clamp(min=self.eps).pow(self.p), (features.size(-2), features.size(-1))).pow(1./self.p).flatten(1)