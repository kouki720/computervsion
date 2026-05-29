import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

class AgeDataset(Dataset):
    def __init__(self, root_dir):
        self.samples = []

        for age in os.listdir(root_dir):
            folder = os.path.join(root_dir, age)

            if not os.path.isdir(folder):
                continue

            for img_name in os.listdir(folder):
                path = os.path.join(folder, img_name)
                self.samples.append((path, float(age)))

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, age = self.samples[idx]

        img = Image.open(path).convert("RGB")
        img = self.transform(img)

        return img, torch.tensor([age], dtype=torch.float32)