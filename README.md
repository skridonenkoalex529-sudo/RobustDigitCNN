# RobustDigitCNN

**RobustDigitCNN** is a convolutional neural network (CNN) designed for high-precision handwritten digit recognition. The model's key feature is its resistance to digital noise, distortion, and various writing styles, achieved through an advanced data augmentation system.

## Author and License
* **Author:** Oleksij Skrydonenko
* **License:** MIT License — free use and modification of the code are permitted, provided that authorship is attributed.

## Project Description
This project is a complete machine learning solution. The model was trained on the MNIST dataset using aggressive transformations, allowing it to reach an accuracy of 99.9% even on noisy images. Training was conducted using an NVIDIA P100 GPU.

## Dependencies
The project is written in Python. The following components are required:
* **torch / torch.nn**: Neural network core and layer descriptions.
* **torch.optim**: Training optimization (Adam algorithm used).
* **torchvision**: Working with the MNIST database and image transformations.
* **Pillow (PIL)**: Loading and preprocessing user images.
* **os**: Path management and model checkpoint verification.

## Network Architecture
The model is optimized for 32x32 pixel images.

### Layer Structure:
1. **Convolutional Block 1**: Conv layer (1 -> 32 channels), ReLU activation, 2x2 MaxPool.
2. **Convolutional Block 2**: Conv layer (32 -> 64 channels), ReLU activation, 2x2 MaxPool.
3. **Convolutional Block 3**: Conv layer (64 -> 128 channels), ReLU activation.
4. **Adaptive Pooling**: `AdaptiveAvgPool2d((4, 4))` — ensures data stability before the fully connected layers.
5. **Fully Connected (FC) Layers**:
    * Linear layer (2048 -> 256 neurons).
    * **Dropout (0.3)**: Protection against overfitting (randomly deactivates 30% of neurons).
    * Output layer (256 -> 10): Ten digit classes (0-9).

### Environment Setup
Ensure you have Python 3.8 or higher installed. Install the necessary libraries using the command:
    pip install -r requirements.txt

## Training Process

The training of the **RobustDigitCNN** model took place in several stages, focusing on interference resistance.

### 1. Data Preparation and Augmentation
To enable the neural network to recognize digits even in poor quality, the following transformations were applied to the standard MNIST dataset:
* **Resize**: Rescaling all images to 32x32.
* **RandomRotation (15°)**: Random rotations so the model doesn't become accustomed to perfectly straight digits.
* **RandomAffine**: Horizontal/vertical shifts and scaling (mimicking different handwriting).
* **Normalization**: Bringing pixels to a single standard to speed up training.

### 2. Technical Training Stack
* **Hardware**: **NVIDIA P100** GPU (Kaggle Environment) was used.
* **Optimizer**: **Adam** algorithm with an initial Learning Rate of `0.0001`.
* **Loss Function**: `CrossEntropyLoss` — the standard for classification tasks.
* **Scheduler**: `ReduceLROnPlateau` was utilized. If accuracy stopped increasing, the system automatically reduced the learning rate by 5 times for "fine-tuning" the weights.

### 3. Checkpointing Methodology
The project implements a "smart" saving system:
* The script does not save every epoch to avoid cluttering memory.
* Saving occurs only if the current **Loss** value becomes lower than the previous record.
* The record was set at the 80th epoch with a loss value of **0.02720**.

### 4. Training Execution Instructions
If you want to reproduce the results or fine-tune the model on your own data:
1. Ensure the `LearningModel.py` script is in the project folder.
2. Run the command:
   python LearningModel.py

## Inference (Testing and Launch)
This section describes how to use the trained model to recognize digits on your own images.

### 1. Image Preparation
For the classifier to work correctly, the image must meet the following criteria:
* **Format**: `.png` (recommended).
* **Content**: One clear digit.
* **Colors**: Black digit on a white background (the script automatically inverts colors to the MNIST format — white on black).
* **Filename**: `test.png` (or change the filename in the `test.py` code).

### 2. Running Classification
To check an image, execute the command:
    python test.py

## Results
The model was verified on manually created user data.
* **Accuracy on clean data**: 98+% (MNIST Test set).
* **Confidence on noisy data**: 96+% (e.g., on the digit "5" with interference).

### Example Workflow:
1. Input: `test.png` image (black marker on a white background).
2. Processing: Automatic inversion and normalization.
3. Output: Correct class prediction with a high degree of confidence.
