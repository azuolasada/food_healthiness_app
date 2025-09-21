import torch
import torch.nn as nn
import torchvision.models as models


class FoodClassifier:
    def __init__(self, weights_path: str, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = self.load_model(weights_path=weights_path)

        self.sigmoid = nn.Sigmoid()


    def load_model(self, weights_path: str) -> nn.Module:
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

