"""Aggregators: take [B, C, H, W] (built with `in_channels`), return [B, out_dim]."""

from vpr.models.aggregators.avg_pool import AvgPool
from vpr.models.aggregators.gem import GeM
from vpr.models.aggregators.salad import Salad
from vpr.models.aggregators.netvlad import NetVLAD

__all__ = ["AvgPool", "GeM", "Salad", "NetVLAD"]