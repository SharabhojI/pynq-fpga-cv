"""
train_mnist_cnn.py

Trains a compact convolutional neural network (CNN) on the MNIST dataset
for deployment on PYNQ-Z2.

The model is intentionally small to support low-latency inference and
future hardware acceleration.
"""

# =========================
# Imports
# =========================

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from torchvision import datasets, transforms


# =========================
# Configuration Constants
# =========================

# Dataset parameters
IMAGE_SIZE = 28
NUM_CLASSES = 10

# Training parameters
BATCH_SIZE = 64
NUM_EPOCHS = 5
LEARNING_RATE = 1e-3

# Model parameters
CONV1_OUT_CHANNELS = 8
CONV2_OUT_CHANNELS = 16
KERNEL_SIZE = 3
FC_HIDDEN_SIZE = 32

# ONNX export parameters
ONNX_OPSET_VERSION = 18
ONNX_EXPORT_PATH = "models/tinycnn_mnist.onnx"


# =========================
# Model Definition
# =========================

class TinyCNN(nn.Module):
    """
    Compact CNN designed for embedded inference.

    Architecture:
    - Conv2D (8 filters) + ReLU
    - MaxPool
    - Conv2D (16 filters) + ReLU
    - Fully connected layers
    """

    def __init__(self):
        super().__init__()

        # First convolution layer extracts low-level spatial features
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=CONV1_OUT_CHANNELS,
            kernel_size=KERNEL_SIZE
        )

        # Second convolution layer extracts higher-level features
        self.conv2 = nn.Conv2d(
            in_channels=CONV1_OUT_CHANNELS,
            out_channels=CONV2_OUT_CHANNELS,
            kernel_size=KERNEL_SIZE
        )

        # Feature map size after conv + pooling:
        # 28x28 -> conv -> 26x26 -> pool -> 13x13 -> conv -> 11x11
        # After flattening: 16 * 11 * 11 = 1936
        self.fc_input_size = CONV2_OUT_CHANNELS * 11 * 11

        # Fully connected layers for classification
        self.fc1 = nn.Linear(self.fc_input_size, FC_HIDDEN_SIZE)
        self.fc2 = nn.Linear(FC_HIDDEN_SIZE, NUM_CLASSES)

    def forward(self, x):
        # First convolution + activation
        x = F.relu(self.conv1(x))

        # Downsample spatial dimensions
        x = F.max_pool2d(x, kernel_size=2)

        # Second convolution + activation
        x = F.relu(self.conv2(x))

        # Flatten feature maps into a vector
        x = torch.flatten(x, start_dim=1)

        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x


# =========================
# Training Function
# =========================

def train_one_epoch(model, device, train_loader, optimizer, criterion):
    """
    Runs a single training epoch.

    Args:
        model: Neural network model
        device: Torch device
        train_loader: DataLoader for training data
        optimizer: Optimizer instance
        criterion: Loss function

    Returns:
        Average loss for the epoch
    """
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    return running_loss / len(train_loader)


# =========================
# Main Entry Point
# =========================

def main():
    # Select device used for training
    device = torch.device("cpu")

    # Define dataset transformations
    transform = transforms.Compose([
        transforms.ToTensor()
    ])

    # Load MNIST training dataset
    train_dataset = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    # Initialize model, loss function, and optimizer
    model = TinyCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Training loop
    for epoch in range(NUM_EPOCHS):
        avg_loss = train_one_epoch(
            model,
            device,
            train_loader,
            optimizer,
            criterion
        )

        print(f"Epoch [{epoch + 1}/{NUM_EPOCHS}] - Loss: {avg_loss:.4f}")

    # =========================
    # Export to ONNX
    # =========================

    model.eval()
    dummy_input = torch.randn(1, 1, IMAGE_SIZE, IMAGE_SIZE)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(ONNX_EXPORT_PATH), exist_ok=True)

    torch.onnx.export(
        model,
        dummy_input,
        ONNX_EXPORT_PATH,
        input_names=["input"],
        output_names=["output"],
        opset_version=ONNX_OPSET_VERSION
    )

    print(f"ONNX model exported to: {ONNX_EXPORT_PATH}")

    # =========================
    # Export weights for NumPy-based inference
    # =========================

    WEIGHTS_EXPORT_PATH = "models/tinycnn_weights.npz"

    np.savez(
        WEIGHTS_EXPORT_PATH,
        conv1_w=model.conv1.weight.detach().cpu().numpy(),
        conv1_b=model.conv1.bias.detach().cpu().numpy(),
        conv2_w=model.conv2.weight.detach().cpu().numpy(),
        conv2_b=model.conv2.bias.detach().cpu().numpy(),
        fc1_w=model.fc1.weight.detach().cpu().numpy(),
        fc1_b=model.fc1.bias.detach().cpu().numpy(),
        fc2_w=model.fc2.weight.detach().cpu().numpy(),
        fc2_b=model.fc2.bias.detach().cpu().numpy(),
    )

    print(f"NumPy weights exported to: {WEIGHTS_EXPORT_PATH}")

if __name__ == "__main__":
    main()