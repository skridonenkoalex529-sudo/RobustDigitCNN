import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import os

# 1. Architecture: RobustDigitCNN
class DigitCNN(nn.Module):
    def __init__(self):
        super(DigitCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

# 2. Training Configurations
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
REFERENCE_MODEL_PATH = 'model_checkpoint_ep80.pth'
FINAL_MODEL_NAME = 'RobustMonsterNet_best.pth'
TARGET_LOSS = 0.0010
BATCH_SIZE = 128
LEARNING_RATE = 0.00005

# Augmentation Strategy
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.RandomRotation(15),
    transforms.RandomAffine(0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# Data Loading
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# Model Initialization
model = DigitCNN().to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
criterion = nn.CrossEntropyLoss()
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)

# --- LOAD REFERENCE CHECKPOINT ---
if os.path.exists(REFERENCE_MODEL_PATH):
    print(f"INFO: Loading reference checkpoint: {REFERENCE_MODEL_PATH}")
    model.load_state_dict(torch.load(REFERENCE_MODEL_PATH, map_location=DEVICE))
    best_loss = 0.02720
    print(f"INFO: Initializing with reference loss: {best_loss:.5f}")
else:
    print("WARNING: Reference file not found. Starting training from scratch.")
    best_loss = float('inf')

# 3. Execution Loop
print(f"\nModel Identifier: RobustMonsterNet")
print(f"Target Threshold: {TARGET_LOSS}")
print(f"{'Epoch':<8} | {'Loss':<10} | {'LR':<10} | {'Status'}")
print("-" * 55)

for epoch in range(1, 101):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)
    current_lr = optimizer.param_groups[0]['lr']
    scheduler.step(epoch_loss)

    status = ""
    # Update only on record-breaking loss
    if epoch_loss < best_loss:
        best_loss = epoch_loss
        torch.save(model.state_dict(), FINAL_MODEL_NAME)
        status = "NEW_RECORD_SAVED"

    print(f"{epoch:<8} | {epoch_loss:<10.5f} | {current_lr:<10.7f} | {status}")

    if epoch_loss <= TARGET_LOSS:
        print(f"\nTHRESHOLD MET: Loss reached {epoch_loss:.5f}")
        break

print(f"\nSession Complete. Optimal weights saved to: {FINAL_MODEL_NAME}")
