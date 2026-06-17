"""
ResNet-12 Backbone for Few-Shot Learning

Implements a modular ResNet-12 architecture with layer-wise customization support.
Architecture: 4 ResNetBlocks (64→128→256→512) + Global Average Pooling + FC
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class ResNetBlock(nn.Module):
    """
    ResNet Block with 3 convolutional layers

    Architecture:
        Conv3x3 → BN → ReLU →
        Conv3x3 → BN → ReLU →
        Conv3x3 → BN → ReLU →
        MaxPool2d(2) [downsampling]

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        # First conv layer (may change channel dimension)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)

        # Second conv layer
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Third conv layer
        self.conv3 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

        # Downsampling
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass

        Args:
            x: Input tensor of shape (batch, in_channels, H, W)

        Returns:
            Output tensor of shape (batch, out_channels, H//2, W//2)
        """
        # Conv block 1
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out, inplace=True)

        # Conv block 2
        out = self.conv2(out)
        out = self.bn2(out)
        out = F.relu(out, inplace=True)

        # Conv block 3
        out = self.conv3(out)
        out = self.bn3(out)
        out = F.relu(out, inplace=True)

        # Downsampling
        out = self.maxpool(out)

        return out


class ResNet12(nn.Module):
    """
    ResNet-12 for Few-Shot Learning

    Architecture:
        Input (3, 84, 84) →
        Block1 (64, 42, 42) →
        Block2 (128, 21, 21) →
        Block3 (256, 10, 10) →
        Block4 (512, 5, 5) →
        AdaptiveAvgPool (512, 1, 1) →
        Flatten (512) →
        Linear (num_classes)

    Args:
        num_classes: Number of output classes (default: 5 for 5-way classification)

    Attributes:
        block1-4: ResNet blocks with increasing channel dimensions
        avgpool: Global average pooling layer
        fc: Final classification layer
    """

    def __init__(self, num_classes: int = 5):
        super().__init__()

        self.num_classes = num_classes

        # 4 ResNet blocks with increasing channels: 64 → 128 → 256 → 512
        self.block1 = ResNetBlock(3, 64)      # 84x84 → 42x42
        self.block2 = ResNetBlock(64, 128)    # 42x42 → 21x21
        self.block3 = ResNetBlock(128, 256)   # 21x21 → 10x10
        self.block4 = ResNetBlock(256, 512)   # 10x10 → 5x5

        # Global average pooling
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        # Classification head
        self.fc = nn.Linear(512, num_classes)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """
        Initialize network weights using Kaiming initialization

        - Conv layers: Kaiming normal (He initialization)
        - BatchNorm: weight=1, bias=0
        - Linear: Kaiming normal
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass

        Args:
            x: Input tensor of shape (batch, 3, 84, 84)

        Returns:
            Logits of shape (batch, num_classes)
        """
        # Feature extraction through 4 blocks
        x = self.block1(x)  # (batch, 64, 42, 42)
        x = self.block2(x)  # (batch, 128, 21, 21)
        x = self.block3(x)  # (batch, 256, 10, 10)
        x = self.block4(x)  # (batch, 512, 5, 5)

        # Global average pooling
        x = self.avgpool(x)  # (batch, 512, 1, 1)

        # Flatten
        x = x.view(x.size(0), -1)  # (batch, 512)

        # Classification
        x = self.fc(x)  # (batch, num_classes)

        return x

    def get_feature_vector(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract feature vector (before classification layer)

        Args:
            x: Input tensor of shape (batch, 3, 84, 84)

        Returns:
            Feature vector of shape (batch, 512)
        """
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return x
