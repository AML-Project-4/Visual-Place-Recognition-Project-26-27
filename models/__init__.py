"""Model definitions for the VPR experiments."""

from models.vpr_model import VPRModel
from models.vpr_model_factory import AGGREGATORS, BACKBONES, build_model

__all__ = ["AGGREGATORS", "BACKBONES", "VPRModel", "build_model"]
