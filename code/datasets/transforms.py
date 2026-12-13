"""Convert PIL images to float tensors in [0, 1]."""


def image_transform(size=None):
    from torchvision import transforms

    operations = []
    if size is not None:
        operations.append(transforms.Resize((size, size)))
    operations.append(transforms.ToTensor())
    return transforms.Compose(operations)
