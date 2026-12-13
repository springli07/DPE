"""Public factory for classifiers. All models return unnormalized logits."""

from .cnn import student_cnn, teacher_cnn
from .mlp import mlp

_MODELS = {"teacher_cnn": teacher_cnn, "student_cnn": student_cnn, "mlp": mlp}
_RESNETS = ("resnet18", "resnet34")


def build_model(name, num_classes=10, in_channels=1, image_size=28):
    """Construct an untrained model for square CHW inputs."""
    if image_size < 4 or num_classes < 2 or in_channels < 1:
        raise ValueError("Expected image_size >= 4, num_classes >= 2, in_channels >= 1")
    if name in _MODELS:
        return _MODELS[name](in_channels, image_size, num_classes)
    if name in _RESNETS:
        from .resnet import small_resnet

        return small_resnet(name, in_channels, num_classes)
    choices = ", ".join((*_MODELS, *_RESNETS))
    raise ValueError(f"Unknown model {name!r}. Available choices: {choices}")
