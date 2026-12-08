import torch
import torch.nn as nn
import torchvision.models as models

from pathlib import Path


# Class order used during model training
CLASS_NAMES = [
    "Cell",
    "Cell-Multi",
    "Cracking",
    "Diode",
    "Diode-Multi",
    "Hot-Spot",
    "Hot-Spot-Multi",
    "No-Anomaly",
    "Offline-Module",
    "Shadowing",
    "Soiling",
    "Vegetation",
]


def load_model():

    # Locate project directory
    project_dir = Path(__file__).resolve().parent.parent

    # Locate checkpoint
    checkpoint_path = project_dir / "resnet18_best.pt"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}"
        )

    # CPU inference
    device = torch.device("cpu")

    # Recreate original ResNet18 architecture
    model = models.resnet18(weights=None)

    # Replace final classification layer
    model.fc = nn.Linear(512, len(CLASS_NAMES))

    # Load trained weights
    state_dict = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    # Evaluation mode
    model.to(device)
    model.eval()

    return model, device
