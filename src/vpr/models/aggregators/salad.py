"""Salad (Soft-Assign) pooling."""

import torch


class Salad(torch.nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.out_dim = in_channels

    def forward(self, features):
        """TODO: implement Salad pooling and return shape [batch, channels]."""
        raise NotImplementedError("Students should implement Salad pooling.")
