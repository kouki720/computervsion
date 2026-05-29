import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split

class GenderDataset(Dataset):
    def __init__(self, root_dir, split="train", test_size=0.2):

        self.samples = []
        self.label_map = {"male": 0, "female": 1}

        all_data = []

        # ---------------- LOAD DATA ----------------
        for label_name in ["male", "female"]:
            folder = os.path.join(root_dir, label_name)

            for file_name in os.listdir(folder):
                if file_name.lower().endswith((".jpg", ".jpeg", ".png")):
                    path = os.path.join(folder, file_name)
                    label = self.label_map[label_name]
                    all_data.append((path, label))

        # ---------------- SPLIT ----------------
        train_data, test_data = train_test_split(
            all_data,
            test_size=test_size,
            random_state=42,
            shuffle=True
        )

        self.samples = train_data if split == "train" else test_data

        # ---------------- TRANSFORM ----------------
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip() if split == "train" else transforms.Lambda(lambda x: x),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)