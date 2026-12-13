"""ResNets with a stride-one stem for small images."""

from torch import nn
from torchvision import models


def small_resnet(name, in_channels, num_classes):
    constructor = {"resnet18": models.resnet18, "resnet34": models.resnet34}[name]
    model = constructor(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(in_channels, 64, 3, stride=1, padding=1, bias=False)
    nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
    model.maxpool = nn.Identity()
    return model
