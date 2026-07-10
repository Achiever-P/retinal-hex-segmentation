"""
Attention U-Net and Residual U-Net for Retinal Vessel Segmentation
Retinal Vessel Segmentation: Square vs Hexagonal DRIVE Dataset
Author: Payaldurga Paila | IIIT Vadodara | Mentor: Jignesh Patel
Reference: Oktay et al. (2018) - Attention U-Net
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── SHARED BUILDING BLOCKS ──────────────────────────────────────────────────

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.block(x)


class ResidualBlock(nn.Module):
    """Double conv with residual skip connection."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        ) if in_ch != out_ch else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.block(x) + self.shortcut(x))


class Down(nn.Module):
    def __init__(self, in_ch, out_ch, block=DoubleConv):
        super().__init__()
        self.pool_conv = nn.Sequential(nn.MaxPool2d(2), block(in_ch, out_ch))
    def forward(self, x): return self.pool_conv(x)


class Up(nn.Module):
    def __init__(self, in_ch, out_ch, block=DoubleConv):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv = block(in_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=True)
        return self.conv(torch.cat([skip, x], dim=1))


# ─── ATTENTION GATE ──────────────────────────────────────────────────────────

class AttentionGate(nn.Module):
    """
    Soft attention gate (Oktay et al. 2018).
    Learns to focus on relevant vessel regions by comparing
    gating signal (from decoder) with skip connection (from encoder).
    """
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, 1, bias=False),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, 1, bias=False),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        if g1.shape != x1.shape:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode='bilinear', align_corners=True)
        psi = self.psi(self.relu(g1 + x1))
        return x * psi  # attended skip connection


class AttentionUp(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up      = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.attn    = AttentionGate(F_g=in_ch, F_l=skip_ch, F_int=skip_ch // 2)
        self.conv    = DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x    = self.up(x)
        skip = self.attn(g=x, x=skip)  # attend to skip
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=True)
        return self.conv(torch.cat([skip, x], dim=1))


# ─── ATTENTION U-NET ─────────────────────────────────────────────────────────

class AttentionUNet(nn.Module):
    """
    U-Net with attention gates on skip connections.
    Learns to suppress irrelevant background regions and focus on vessels.
    """
    def __init__(self, in_channels=1, out_channels=1, features=[32, 64, 128, 256]):
        super().__init__()
        f = features

        # Encoder
        self.inc   = DoubleConv(in_channels, f[0])
        self.down1 = Down(f[0], f[1])
        self.down2 = Down(f[1], f[2])
        self.down3 = Down(f[2], f[3])

        # Bottleneck
        self.bottleneck = DoubleConv(f[3], f[3] * 2)

        # Decoder with attention gates
        self.up1 = AttentionUp(f[3] * 2, f[3], f[3])
        self.up2 = AttentionUp(f[3],     f[2], f[2])
        self.up3 = AttentionUp(f[2],     f[1], f[1])
        self.up4 = AttentionUp(f[1],     f[0], f[0])

        self.outc = nn.Conv2d(f[0], out_channels, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.bottleneck(x4)

        x  = self.up1(x5, x4)
        x  = self.up2(x,  x3)
        x  = self.up3(x,  x2)
        x  = self.up4(x,  x1)
        return self.outc(x)


# ─── RESIDUAL U-NET ──────────────────────────────────────────────────────────

class ResUNet(nn.Module):
    """
    U-Net with residual blocks instead of standard double conv blocks.
    Helps with gradient flow during training on small datasets.
    """
    def __init__(self, in_channels=1, out_channels=1, features=[32, 64, 128, 256]):
        super().__init__()
        f = features

        self.inc   = ResidualBlock(in_channels, f[0])
        self.down1 = Down(f[0], f[1], block=ResidualBlock)
        self.down2 = Down(f[1], f[2], block=ResidualBlock)
        self.down3 = Down(f[2], f[3], block=ResidualBlock)

        self.bottleneck = ResidualBlock(f[3], f[3] * 2)

        self.up1 = Up(f[3] * 2 + f[3], f[3], block=ResidualBlock)
        self.up2 = Up(f[3] + f[2],     f[2], block=ResidualBlock)
        self.up3 = Up(f[2] + f[1],     f[1], block=ResidualBlock)
        self.up4 = Up(f[1] + f[0],     f[0], block=ResidualBlock)

        self.outc = nn.Conv2d(f[0], out_channels, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.bottleneck(x4)

        x  = self.up1(x5, x4)
        x  = self.up2(x,  x3)
        x  = self.up3(x,  x2)
        x  = self.up4(x,  x1)
        return self.outc(x)


# ─── QUICK TEST ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    dummy = torch.randn(2, 1, 256, 256).to(device)

    for name, Model in [("Attention U-Net", AttentionUNet), ("Residual U-Net", ResUNet)]:
        model  = Model().to(device)
        out    = model(dummy)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"{name}")
        print(f"  Parameters: {params:,}")
        print(f"  Output shape: {out.shape}")
        print(f"  ✓ Forward pass successful!\n")
