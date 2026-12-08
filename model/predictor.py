import torch

from model.model_loader import CLASS_NAMES


# Binary classification threshold selected using validation data
DEFECT_THRESHOLD = 0.6332

# Classes excluded from equipment-defect classification
EXCLUDED_CLASSES = {
    "No-Anomaly",
    "Vegetation",
    "Shadowing"
}


def predict_image(image, model, device):

    # Prepare image
    from utils.preprocessing import preprocess_image

    image_tensor = preprocess_image(image).to(device)

    # Generate predictions
    with torch.no_grad():
        logits = model(image_tensor)
        probabilities = torch.softmax(logits, dim=1)

    probabilities = probabilities[0]

    # Predicted fault category
    predicted_index = probabilities.argmax().item()
    predicted_class = CLASS_NAMES[predicted_index]

    # Predicted class confidence
    confidence = probabilities[predicted_index].item()

    # Calculate combined equipment-defect probability
    defect_probability = sum(
        probabilities[i].item()
        for i, name in enumerate(CLASS_NAMES)
        if name not in EXCLUDED_CLASSES
    )

    # Binary classification
    is_defect = defect_probability >= DEFECT_THRESHOLD

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "defect_probability": defect_probability,
        "defect_detected": is_defect,
        "binary_result": (
            "Equipment Defect" if is_defect
            else "No Equipment Defect Detected"
        ),
        "class_probabilities": {
            name: probabilities[i].item()
            for i, name in enumerate(CLASS_NAMES)
        }
    }
