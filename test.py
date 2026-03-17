import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image, ImageOps
import os

# 1. Model Architecture (Must match the training architecture)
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

# 2. Environment Setup
# Automatically detect GPU if available, otherwise use CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = 'ModelRobustDigitCNN_v80_P100.pth'

# Initialize and load the model
model = DigitCNN().to(DEVICE)
if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    print(f"INFO: Model loaded successfully on {DEVICE}")
else:
    print(f"ERROR: Model file '{MODEL_PATH}' not found!")

# 3. Image Processing Function
def predict_image(img_path):
    # Open image and convert to Grayscale (L mode)
    img = Image.open(img_path).convert('L')

    # Invert colors: model expects white digit on black background
    img = ImageOps.invert(img)

    # Preprocessing: resize to 32x32, convert to tensor, and normalize
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # Add batch dimension and move to DEVICE
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(img_tensor)
        # Calculate confidence using Softmax
        probabilities = torch.nn.functional.softmax(output, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    return predicted.item(), confidence.item()

# 4. Inference Execution
# Change 'test.png' to your actual image filename
image_file = 'test.png'

if os.path.exists(image_file):
    digit, confidence = predict_image(image_file)
    print("-" * 20)
    print(f"Classification Result")
    print(f"Predicted Digit: {digit}")
    print(f"Confidence: {confidence * 100:.2f}%")
    print("-" * 20)
else:
    print(f"ERROR: Image file '{image_file}' not found in the current directory.")
