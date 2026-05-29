import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader

from training.dataset_age_balanced import AgeDatasetBalanced
from model.age_model import AgeModel

# ⚙️ CONFIG
EPOCHS = 25
BATCH_SIZE = 32
LR = 0.0001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 📦 DATASET
dataset = AgeDatasetBalanced("data/age")
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# 🧠 MODEL
model = AgeModel().to(DEVICE)

# 🔥 HUBER LOSS (SmoothL1Loss)
criterion = nn.SmoothL1Loss()

# OPTIMIZER
optimizer = optim.Adam(model.parameters(), lr=LR)

print("🚀 Training Age Model (Improved)...")

# 🔥 TRAIN LOOP
for epoch in range(EPOCHS):
    total_loss = 0

    for images, ages in loader:
        images = images.to(DEVICE)
        ages = ages.to(DEVICE)

        # forward
        outputs = model(images)

        # loss
        loss = criterion(outputs, ages)

        # backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {avg_loss:.4f}")

# 💾 SAVE MODEL
torch.save(model.state_dict(), "weights/age_model.pth")
print("✅ Improved Age model saved!")