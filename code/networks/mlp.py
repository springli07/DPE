"""A compact fully connected baseline for square images."""

from torch import nn


def mlp(in_channels, image_size, num_classes):
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(in_channels * image_size**2, 128),
        nn.ReLU(),
        nn.Linear(128, num_classes),
    )
