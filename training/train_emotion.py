import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from training.dataset_emotion import EmotionDataset
from model.emotion_model import EmotionModel

# CONFIG
EPOCHS = 10
BATCH_SIZE = 32
LR = 0.0001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# DATASET
dataset = EmotionDataset("data/emotion")
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# MODEL
model = EmotionModel().to(DEVICE)

# LOSS
criterion = nn.CrossEntropyLoss()

# OPTIMIZER
optimizer = optim.Adam(model.parameters(), lr=LR)

print("🚀 Training Emotion Model...")

# TRAIN LOOP
for epoch in range(EPOCHS):

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        preds = torch.argmax(outputs, dim=1)

        correct += (preds == labels).sum().item()
        total += labels.size(0)

    acc = 100 * correct / total

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"- Loss: {total_loss/len(loader):.4f} "
        f"- Acc: {acc:.2f}%"
    )

# SAVE
torch.save(model.state_dict(), "weights/emotion_model.pth")

print("✅ Emotion model saved!")