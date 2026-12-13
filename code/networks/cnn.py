"""The two convolutional classifiers used on Fashion-MNIST."""

from torch import nn


def _cnn(in_channels, image_size, num_classes, widths, kernel, hidden):
    first, second = widths
    return nn.Sequential(
        nn.Conv2d(in_channels, first, kernel, padding=kernel // 2),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(first, second, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(second * (image_size // 4) ** 2, hidden),
        nn.ReLU(),
        nn.Linear(hidden, num_classes),
    )


def teacher_cnn(in_channels, image_size, num_classes):
    return _cnn(in_channels, image_size, num_classes, (16, 32), kernel=3, hidden=96)


def student_cnn(in_channels, image_size, num_classes):
    return _cnn(in_channels, image_size, num_classes, (12, 24), kernel=5, hidden=64)
