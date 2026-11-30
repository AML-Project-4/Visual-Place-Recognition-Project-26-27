"""Aggregators: take [B, C, H, W] (built with `in_channels`), return [B, out_dim]."""

from models.aggregators.avg_pool import AvgPool
from models.aggregators.gem import GeM

__all__ = ["AvgPool", "GeM"]
