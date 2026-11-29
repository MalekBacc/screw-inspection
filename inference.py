
import torch
from PIL import Image
from torchvision import transforms

from models import load_model

DEVICE = torch.device("cpu")

CLASS_NAMES = ["Normal", "Defective"]

# Same preprocessing used during CNN training
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((320, 320)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def predict_image(model, image):
    """
    Predict whether a screw is normal or defective.
    """

    if image.mode != "RGB":
        image = image.convert("RGB")

    input_tensor = IMAGE_TRANSFORM(image)
    input_tensor = input_tensor.unsqueeze(0).to(DEVICE)

    model.eval()

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_class = torch.max(
            probabilities, dim=1
        )

    predicted_class = predicted_class.item()
    confidence = confidence.item()

    return {
        "prediction": CLASS_NAMES[predicted_class],
        "confidence": confidence,
        "probabilities": {
            CLASS_NAMES[i]: probabilities[0, i].item()
            for i in range(2)
        }
    }
