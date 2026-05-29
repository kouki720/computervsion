import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

class AgeDatasetBalanced(Dataset):
    def __init__(self, root_dir):
        self.samples = []

        # 🔥 lecture dataset
        for age_folder in os.listdir(root_dir):
            folder_path = os.path.join(root_dir, age_folder)

            if not os.path.isdir(folder_path):
                continue

            try:
                age = int(age_folder)
            except:
                continue

            images = os.listdir(folder_path)

            for img_name in images:
                path = os.path.join(folder_path, img_name)
                self.samples.append((path, age))

        # 🎨 augmentation + preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ColorJitter(0.3, 0.3, 0.3, 0.1),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, age = self.samples[idx]

        img = Image.open(path).convert("RGB")
        img = self.transform(img)

        # 🔥 normalisation âge (important)
        age = torch.tensor([age / 116.0], dtype=torch.float32)

        return img, age