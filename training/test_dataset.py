from training.dataset_gender import GenderDataset
from torch.utils.data import DataLoader

# charger dataset
dataset = GenderDataset("data/gender")

# loader (batch)
loader = DataLoader(dataset, batch_size=8, shuffle=True)

# test
for images, labels in loader:
    print("Images shape:", images.shape)
    print("Labels:", labels)
    break