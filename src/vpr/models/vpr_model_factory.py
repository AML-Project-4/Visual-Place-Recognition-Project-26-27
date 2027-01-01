"""Build a VPRModel from backbone and aggregator names."""

from functools import partial

from vpr.models.aggregators import AvgPool, GeM, Salad, NetVLAD
from vpr.models.backbones import ResNetBackbone
from vpr.models.vpr_model import VPRModel

BACKBONES = {
    "resnet18": partial(ResNetBackbone, "resnet18"),
    "resnet50": partial(ResNetBackbone, "resnet50"),
}

AGGREGATORS = {
    "gem": GeM,
    "avg": AvgPool,
    "salad": Salad,
    "netvlad": NetVLAD,
}


def build_model(
    backbone="resnet50",
    aggregator="gem",
    pretrained=False,
    backbone_training="full",
    **aggregator_kwargs,
):
    if backbone not in BACKBONES:
        raise ValueError(f"Unsupported backbone: {backbone}")
    if aggregator not in AGGREGATORS:
        raise ValueError(f"Unsupported aggregation: {aggregator}")
    if backbone_training not in {"frozen", "conv4", "full"}:
        raise ValueError(f"Unsupported backbone training mode: {backbone_training}")

    backbone_module = BACKBONES[backbone](
        pretrained=pretrained,
        trainable=backbone_training != "frozen",
        conv4_only=backbone_training == "conv4",
    )
    aggregator_module = AGGREGATORS[aggregator](
        backbone_module.out_channels, **aggregator_kwargs
    )
    return VPRModel(backbone_module, aggregator_module)