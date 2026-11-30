"""Generalized Mean (GeM) pooling."""

import torch


class GeM(torch.nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.out_dim = in_channels

    def forward(self, features):
        """TODO: implement GeM pooling and return shape [batch, channels]."""
        raise NotImplementedError("Students should implement GeM pooling.")
