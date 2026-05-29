import torch
import torch.nn as nn
from torchvision import models

class AgeModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.backbone = models.resnet18(weights="DEFAULT")
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.regressor = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        x = self.backbone(x)
        return self.regressor(x)