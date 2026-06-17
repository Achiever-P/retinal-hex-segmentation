"""
U-Net Architecture for Retinal Vessel Segmentation

"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── BUILDING BLOCKS ─────────────────────────────────────────────────────────

class DoubleConv(nn.Module):
    """Two consecutive Conv2d → BatchNorm → ReLU blocks (the core U-Net unit)."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    """Downsampling: MaxPool2d → DoubleConv."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x):
        return self.pool_conv(x)


class Up(nn.Module):
    """Upsampling: Upsample → concat skip connection → DoubleConv."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        # Handle size mismatch (in case input isn't perfectly divisible)
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=True)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """Final 1×1 convolution to produce segmentation mask."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


# ─── U-NET ───────────────────────────────────────────────────────────────────

class UNet(nn.Module):
    """
    Lightweight U-Net for retinal vessel segmentation.
    Input:  (B, 1, 256, 256) grayscale image
    Output: (B, 1, 256, 256) binary segmentation mask (logits)
    """
    def __init__(self, in_channels=1, out_channels=1, features=[32, 64, 128, 256]):
        super().__init__()

        # Encoder
        self.inc   = DoubleConv(in_channels, features[0])   # 256 → 256
        self.down1 = Down(features[0], features[1])          # 256 → 128
        self.down2 = Down(features[1], features[2])          # 128 → 64
        self.down3 = Down(features[2], features[3])          # 64  → 32

        # Bottleneck
        self.bottleneck = DoubleConv(features[3], features[3] * 2)  # 32 → 32

        # Decoder
        self.up1 = Up(features[3] * 2 + features[3], features[3])  # 32 → 64
        self.up2 = Up(features[3] + features[2],      features[2])  # 64 → 128
        self.up3 = Up(features[2] + features[1],      features[1])  # 128 → 256
        self.up4 = Up(features[1] + features[0],      features[0])  # 256 → 256

        # Output
        self.outc = OutConv(features[0], out_channels)

    def forward(self, x):
        # Encoder path (save skip connections)
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        # Bottleneck
        x5 = self.bottleneck(x4)

        # Decoder path (with skip connections)
        x  = self.up1(x5, x4)
        x  = self.up2(x,  x3)
        x  = self.up3(x,  x2)
        x  = self.up4(x,  x1)

        return self.outc(x)


# ─── QUICK TEST ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = UNet(in_channels=1, out_channels=1).to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params:,}")

    # Test forward pass
    dummy = torch.randn(2, 1, 256, 256).to(device)  # batch of 2
    out   = model(dummy)
    print(f"Input shape:  {dummy.shape}")
    print(f"Output shape: {out.shape}")
    print("✓ U-Net forward pass successful!")
