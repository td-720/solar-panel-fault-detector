import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def preprocess_image(image):

    # Convert uploaded image to grayscale
    image = image.convert("L")

    # Match the dataset's original 40 x 24 dimensions
    image = image.resize((24, 40), Image.Resampling.BILINEAR)

    # Convert pixel values to the [0, 1] range
    array = np.asarray(image, dtype=np.float32) / 255.0

    # Convert to tensor: (1, 1, 40, 24)
    tensor = torch.from_numpy(array).unsqueeze(0).unsqueeze(0)

    # Upscale using the same method as training
    tensor = F.interpolate(
        tensor,
        size=(120, 72),
        mode="bilinear",
        align_corners=False
    )

    # Replicate grayscale into three channels
    tensor = tensor.repeat(1, 3, 1, 1)

    # ImageNet normalisation
    return (tensor - MEAN) / STD
