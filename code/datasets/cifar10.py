"""Official CIFAR-10 training and test splits."""

from .transforms import image_transform


def load(root, download):
    from torchvision.datasets import CIFAR10

    transform = image_transform()
    return tuple(
        CIFAR10(root=root, train=train, transform=transform, download=download)
        for train in (True, False)
    )
