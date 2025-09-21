import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import io

class FoodClassifier:
    def __init__(self, weights_path: str, device: str = None):
        """
        Initializes the image classification model for food healthiness prediction.

        Sets up the computing device, loads the pretrained EfficientNet-B4 model with
        custom weights, defines preprocessing transforms, initializes the sigmoid
        activation function, and assigns class labels.

        Args:
            weights_path (str): Path to the model weights file (``.pth`` or ``.pt``).
            device (str, optional): Device to run the model on (e.g., ``"cuda"`` or ``"cpu"``).
                If not provided, automatically selects ``"cuda"`` if available, otherwise ``"cpu"``.

        Attributes:
            device (str): The device where the model is loaded.
            model (nn.Module): The EfficientNet-B4 model with a custom classifier head.
            transform (torchvision.transforms.Compose): Transformation pipeline for input images.
            labels (dict[int, str]): Mapping of class indices to human-readable labels.
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = self.load_model(weights_path=weights_path)

        self.transform = transforms.Compose([
                transforms.Resize(384,
                                  interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(380),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])])

        self.labels = {0: "Unhealthy", 1: "Healthy"}

    def load_model(self, weights_path: str) -> nn.Module:
        """
        Loads an EfficientNet-B4 model with a custom classifier head and pretrained weights.

        The method initializes an EfficientNet-B4 backbone pretrained on ImageNet,
        replaces the final classification layer with a dropout and linear layer for
        binary classification, loads model weights from the specified path, moves
        the model to the configured device, and sets it to evaluation mode.

        Args:
            weights_path (str): Path to the model weights file (``.pth`` or ``.pt``).

        Returns:
            nn.Module: The loaded EfficientNet-B4 model ready for inference.

        """
        # Load base model
        model = models.efficientnet_b4(weights="IMAGENET1K_V1")
        num_features = model.classifier[1].in_features

        # Add classifier at the end
        model.classifier[1] = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(num_features, 1)
        )

        # Load weights
        state_dict = torch.load(weights_path, map_location=self.device)
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        return model

    def preprocess(self, image_bytes: bytes) -> torch.Tensor:
        """
        Preprocesses raw image bytes into a normalized tensor for model input.

        This method opens the input image bytes as an RGB image, applies the
        predefined transformation pipeline (`self.transform`), and moves the
        resulting tensor to the configured device.

        Args:
            image_bytes (bytes): The raw image data in bytes.

        Returns:
            torch.Tensor: A preprocessed image tensor.

        Raises:
            ValueError: If the input cannot be opened as a valid image.
        """
        try:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception as e:
            raise ValueError(f"Invalid image file: {e}")
        return self.transform(image).unsqueeze(0).to(self.device)

    def predict(self, image_bytes: bytes) -> dict[str, str | float]:
        """
        Generates a prediction and probability score from raw image bytes.

        Args:
            image_bytes (bytes): Raw image data.

        Returns:
            dict[str, str | float]: A dictionary containing:
                - "prediction" (str): The predicted class label.
                - "probability" (float): The confidence score as a percentage,
                  rounded to one decimal place.

        Raises:
            ValueError: If preprocessing fails (invalid image).
            RuntimeError: If inference fails for any reason.
        """
        tensor = self.preprocess(image_bytes)  # may raise ValueError

        try:
            with torch.no_grad():
                output = self.model(tensor)
        except Exception as e:
            raise RuntimeError(f"Inference failed: {e}")

        prob = torch.sigmoid(output).item()
        pred = int(prob > 0.5)

        return {
            "prediction": self.labels[pred],
            "probability": round(prob * 100, 1)
        }
