"""
HexUNet - U-Net with Hexagonal Convolutions
Replaces all nn.Conv2d blocks with custom HexConv2d (6-neighbor convolution)
Retinal Vessel Segmentation on DRIVE Dataset
Author: Payaldurga Paila | IIIT Vadodara | Mentor: Jignesh Patel

Task assigned by Prof. Jignesh Patel:
"Try U-Net with HexCNN for medical image segmentation."

This is the key experiment that closes the loop:
- Phase 2: Square U-Net on Hex DRIVE     -> Dice 0.7370 (data only changed)
- Phase 3: Hex U-Net on Hex DRIVE        -> Dice ?     (data + architecture both hex-aware)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── CUSTOM HEX CONVOLUTION (same as MNIST task, generalized for any size) ──

class HexConv2d(nn.Module):
    """
    Hexagonal convolution using 6-neighbor gathering.
    Replaces nn.Conv2d's implicit square sliding window with
    an explicit hexagonal neighborhood (6 neighbors + centre = 7 values).

    Key difference from standard Conv2d:
    - Standard: gathers 3x3=9 pixels in a square pattern
    - HexConv2d: gathers 6+1=7 pixels in a hexagonal pattern

    The neighbor table is precomputed from the offset-row hex packing
    (same mapping established in the MNIST investigation task).
    """
    def __init__(self, in_channels, out_channels, rows, cols):
        super().__init__()
        self.in_channels  = in_channels
        self.out_channels = out_channels
        self.rows = rows
        self.cols = cols
        self.num_cells = rows * cols

        # 7 weights: 1 center + 6 hex neighbors
        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, 7) * 0.02
        )
        self.bias = nn.Parameter(torch.zeros(out_channels))

        # Precompute neighbor table (fixed geometry, not trainable)
        neighbor_idx = self._build_neighbor_table(rows, cols)
        self.register_buffer("neighbor_idx", neighbor_idx)

    def _get_hex_neighbors(self, row, col, rows, cols):
        """6-connectivity offsets depend on even/odd row (offset-row packing)."""
        if row % 2 == 0:
            offsets = [(-1, -1), (-1, 0), (0, -1), (0, 1), (1, -1), (1, 0)]
        else:
            offsets = [(-1, 0), (-1, 1), (0, -1), (0, 1), (1, 0), (1, 1)]
        neighbors = []
        for dr, dc in offsets:
            nr, nc = row + dr, col + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                neighbors.append((nr, nc))
            else:
                neighbors.append(None)
        return neighbors

    def _build_neighbor_table(self, rows, cols):
        """Build (rows*cols, 6) tensor of neighbor linear indices. -1 = OOB."""
        n = rows * cols
        table = torch.full((n, 6), -1, dtype=torch.long)
        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                for k, nb in enumerate(self._get_hex_neighbors(r, c, rows, cols)):
                    if nb is not None:
                        table[idx, k] = nb[0] * cols + nb[1]
        return table

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == self.rows and W == self.cols, \
            f"HexConv2d expects ({self.rows},{self.cols}), got ({H},{W})"

        x_flat   = x.view(B, C, self.num_cells)
        zero_pad = torch.zeros(B, C, 1, device=x.device, dtype=x.dtype)
        x_padded = torch.cat([x_flat, zero_pad], dim=2)

        safe_idx = self.neighbor_idx.clone()
        safe_idx[safe_idx == -1] = self.num_cells

        neighbor_vals = x_padded[:, :, safe_idx]          # (B, C, N, 6)
        center_vals   = x_flat.unsqueeze(-1)               # (B, C, N, 1)
        all_vals      = torch.cat([center_vals, neighbor_vals], dim=-1)  # (B, C, N, 7)

        out = torch.einsum('bcnp,ocp->bon', all_vals, self.weight)
        out = out + self.bias.view(1, -1, 1)

        return out.view(B, self.out_channels, H, W).contiguous()


# ─── HEX DOUBLE CONV (replaces DoubleConv in standard U-Net) ────────────────

class HexDoubleConv(nn.Module):
    """Two consecutive HexConv2d → BatchNorm → ReLU blocks."""
    def __init__(self, in_ch, out_ch, rows, cols):
        super().__init__()
        self.conv1 = HexConv2d(in_ch,  out_ch, rows, cols)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = HexConv2d(out_ch, out_ch, rows, cols)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.relu  = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        return x


# ─── HEX U-NET ───────────────────────────────────────────────────────────────

class HexUNet(nn.Module):
    """
    U-Net where every Conv2d block is replaced by HexConv2d.
    The spatial dimensions at each level are:
        Input:      (B, 1, 256, 256)
        After down1: 128x128
        After down2:  64x64
        After down3:  32x32
        Bottleneck:   16x16
    Skip connections and upsampling are identical to standard U-Net.
    Feature channels: [32, 64, 128, 256]
    """
    def __init__(self, in_channels=1, out_channels=1,
                 features=[32, 64, 128, 256], img_size=256):
        super().__init__()
        f = features
        s = img_size

        # Encoder
        self.inc   = HexDoubleConv(in_channels, f[0], s,    s)
        self.pool1 = nn.MaxPool2d(2)
        self.enc1  = HexDoubleConv(f[0],        f[1], s//2, s//2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc2  = HexDoubleConv(f[1],        f[2], s//4, s//4)
        self.pool3 = nn.MaxPool2d(2)
        self.enc3  = HexDoubleConv(f[2],        f[3], s//8, s//8)
        self.pool4 = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = HexDoubleConv(f[3], f[3]*2, s//16, s//16)

        # Decoder
        self.up1   = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec1  = HexDoubleConv(f[3]*2 + f[3], f[3], s//8,  s//8)

        self.up2   = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec2  = HexDoubleConv(f[3] + f[2],   f[2], s//4,  s//4)

        self.up3   = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec3  = HexDoubleConv(f[2] + f[1],   f[1], s//2,  s//2)

        self.up4   = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec4  = HexDoubleConv(f[1] + f[0],   f[0], s,     s)

        # Output — standard 1x1 conv is fine here (just channel mixing, no spatial)
        self.outc  = nn.Conv2d(f[0], out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.enc1(self.pool1(x1))
        x3 = self.enc2(self.pool2(x2))
        x4 = self.enc3(self.pool3(x3))

        # Bottleneck
        x5 = self.bottleneck(self.pool4(x4))

        # Decoder + skip connections
        x  = self.dec1(torch.cat([x4, self.up1(x5)], dim=1))
        x  = self.dec2(torch.cat([x3, self.up2(x)],  dim=1))
        x  = self.dec3(torch.cat([x2, self.up3(x)],  dim=1))
        x  = self.dec4(torch.cat([x1, self.up4(x)],  dim=1))

        return self.outc(x)


# ─── QUICK TEST ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model  = HexUNet(in_channels=1, out_channels=1, img_size=256).to(device)
    dummy  = torch.randn(2, 1, 256, 256).to(device)
    out    = model(dummy)

    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters:   {params:,}")
    print(f"Input shape:  {dummy.shape}")
    print(f"Output shape: {out.shape}")

    loss = out.sum()
    loss.backward()
    print(f"Gradient check: {model.inc.conv1.weight.grad is not None}")
    print("✓ HexUNet forward + backward pass successful!")
