import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models

class GenderModel(nn.Module):
    def __init__(self):
        super().__init__()

        # 🔵 BACKBONE PRETRAINÉ
        self.backbone = models.resnet18(weights="DEFAULT")

        # on enlève la dernière couche
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        # 🟢 HEAD (classification gender)
        self.classifier = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2)  # male / female
        )

    def forward(self, x):
        features = self.backbone(x)
        out = self.classifier(features)
        return out