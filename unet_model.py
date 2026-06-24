import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Two convolution blocks used by the lightweight U-Net baseline."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class SimpleUNet(nn.Module):
    """Lightweight single-channel U-Net for binary tumor segmentation."""

    def __init__(self):
        super().__init__()
        self.down1 = DoubleConv(1, 16)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = DoubleConv(16, 32)

        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(32, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.up_conv1 = DoubleConv(64, 32)

        self.up2 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.up_conv2 = DoubleConv(32, 16)

        self.out_conv = nn.Conv2d(16, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d1 = self.down1(x)
        p1 = self.pool1(d1)

        d2 = self.down2(p1)
        p2 = self.pool2(d2)

        bottleneck = self.bottleneck(p2)

        u1 = self.up1(bottleneck)
        u1 = torch.cat([u1, d2], dim=1)
        u1 = self.up_conv1(u1)

        u2 = self.up2(u1)
        u2 = torch.cat([u2, d1], dim=1)
        u2 = self.up_conv2(u2)

        return self.sigmoid(self.out_conv(u2))


if __name__ == "__main__":
    model = SimpleUNet()
    dummy_input = torch.randn(1, 1, 128, 128)
    prediction = model(dummy_input)
    print(f"Input shape: {tuple(dummy_input.shape)}")
    print(f"Output shape: {tuple(prediction.shape)}")
