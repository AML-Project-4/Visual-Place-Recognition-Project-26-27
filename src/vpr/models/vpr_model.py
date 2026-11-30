"""Composite VPR model: backbone -> aggregator -> L2-normalised descriptor."""

import torch
import torch.nn.functional as F


class VPRModel(torch.nn.Module):
    def __init__(self, backbone, aggregator):
        super().__init__()
        self.backbone = backbone
        self.aggregator = aggregator
        self.output_dim = aggregator.out_dim

    def forward(self, images):
        features = self.backbone(images)
        descriptors = self.aggregator(features)
        return F.normalize(descriptors.flatten(1), p=2, dim=1)

    def train(self, mode=True):
        super().train(mode)
        for module in self.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self
