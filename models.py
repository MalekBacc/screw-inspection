
import torch
import torch.nn as nn
from torchvision import models
from pathlib import Path

DEVICE = torch.device("cpu")

MODEL_PATHS = {
    "ResNet18": "resnet18_best_v2.pth",
    "EfficientNet-B0": "efficientnet_b0_best.pth",
    "MobileNetV3-Small": "mobilenet_v3_small_best.pth",
}


def create_model(model_name):
    """Reconstruct a model with the same architecture as its checkpoint."""

    if model_name == "ResNet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)

    elif model_name == "EfficientNet-B0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features, 2
        )

    elif model_name == "MobileNetV3-Small":
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[3] = nn.Linear(
            model.classifier[3].in_features, 2
        )

    else:
        raise ValueError(f"Unknown model: {model_name}")

    return model


def load_model(model_name, project_dir):
    """Load trained weights and prepare model for inference."""

    model = create_model(model_name)

    checkpoint_path = Path(project_dir) / MODEL_PATHS[model_name]

    state_dict = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict, strict=True)
    model.to(DEVICE)
    model.eval()

    return model
