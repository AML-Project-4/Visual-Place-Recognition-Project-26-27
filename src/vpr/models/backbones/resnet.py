"""ResNet backbone truncated to a spatial feature map."""

import torch
from torchvision import models
from collections import OrderedDict


class ResNetBackbone(torch.nn.Module):
    def __init__(self, name="resnet50", pretrained=False, trainable=True, conv4_only=False):
        super().__init__()
        if name == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            resnet = models.resnet50(weights=weights)
            self.out_channels = 1024
        elif name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            resnet = models.resnet18(weights=weights)
            self.out_channels = 256
        else:
            raise ValueError(f"Unsupported backbone: {name}")

        self.name = name
        
        # Crop to conv4 (layer3)
        children = OrderedDict(resnet.named_children())
        keep = ["conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3"]
        self.model = torch.nn.Sequential(OrderedDict((k, children[k]) for k in keep))
        
        for parameter_name, parameter in self.model.named_parameters():
            in_conv4 = parameter_name.startswith("layer3.")
            parameter.requires_grad_(trainable and (in_conv4 or not conv4_only))

    def forward(self, images):
        """Return the conv4 (layer3) feature map: [B, out_channels, H/16, W/16]."""
        return self.model(images)
