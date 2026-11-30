"""Feature-extraction backbones. Each returns a spatial map [B, C, H, W] and exposes `out_channels`."""

from vpr.models.backbones.resnet import ResNetBackbone

__all__ = ["ResNetBackbone"]
