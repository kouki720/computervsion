import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

class EmotionDataset(Dataset):

    def __init__(self, root_dir):

        self.samples = []

        self.label_map = {
            "angry": 0,
            "disgust": 1,
            "fear": 2,
            "happy": 3,
            "sad": 4,
            "surprise": 5,
            "neutral": 6
        }

        for label_name in self.label_map:

            folder = os.path.join(root_dir, label_name)

            if not os.path.exists(folder):
                continue

            for file_name in os.listdir(folder):

                if file_name.lower().endswith((".jpg", ".png", ".jpeg")):

                    path = os.path.join(folder, file_name)

                    self.samples.append(
                        (path, self.label_map[label_name])
                    )

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
            transforms.ToTensor(),

            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        path, label = self.samples[idx]

        img = Image.open(path).convert("RGB")
        img = self.transform(img)

        return img, torch.tensor(label, dtype=torch.long)