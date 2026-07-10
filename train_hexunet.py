"""
Training Script - HexUNet on DRIVE Dataset
Retinal Vessel Segmentation: Hex U-Net vs Standard U-Net
Author: Payaldurga Paila | IIIT Vadodara | Mentor: Jignesh Patel

Task: "Try U-Net with HexCNN for medical image segmentation." — Prof. Jignesh Patel

Comparison table being built:
  Standard U-Net on Square DRIVE  -> Dice 0.7013  (Phase 2)
  Standard U-Net on Hex DRIVE     -> Dice 0.7370  (Phase 2)
  HexUNet on Hex DRIVE            -> Dice ?        (THIS SCRIPT)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import sys

sys.path.append(str(Path(__file__).parent))
from models.hex_unet import HexUNet
from models.dataset import get_dataloaders

CONFIG = {
    "epochs": 50,
    "batch_size": 4,
    "lr":         1e-3,
    "val_split":  0.2,
    "device":     "cuda" if torch.cuda.is_available() else "cpu",
    "save_dir":   Path("C:/retinal-hex-segmentation/results/checkpoints"),
    "img_size":   256,
}
CONFIG["save_dir"].mkdir(parents=True, exist_ok=True)


# ─── LOSS ────────────────────────────────────────────────────────────────────

class DiceBCELoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.bce    = nn.BCEWithLogitsLoss()
        self.smooth = smooth

    def forward(self, logits, targets):
        bce  = self.bce(logits, targets)
        prob = torch.sigmoid(logits)
        inter = (prob * targets).sum(dim=(2, 3))
        dice  = 1 - (2 * inter + self.smooth) / (
            prob.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + self.smooth)
        return bce + dice.mean()


# ─── METRICS ─────────────────────────────────────────────────────────────────

def compute_metrics(logits, targets, threshold=0.5):
    preds = (torch.sigmoid(logits) > threshold).float()
    tp = (preds * targets).sum().item()
    fp = (preds * (1 - targets)).sum().item()
    fn = ((1 - preds) * targets).sum().item()
    tn = ((1 - preds) * (1 - targets)).sum().item()
    dice = (2 * tp) / (2 * tp + fp + fn + 1e-8)
    sens = tp / (tp + fn + 1e-8)
    spec = tn / (tn + fp + 1e-8)
    return dice, sens, spec


# ─── TRAIN / VAL ─────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total = 0
    for imgs, masks in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        optimizer.zero_grad()
        loss = criterion(model(imgs), masks)
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


def validate(model, loader, criterion, device):
    model.eval()
    loss, dice, sens, spec = 0, 0, 0, 0
    with torch.no_grad():
        for imgs, masks in loader:
            imgs, masks = imgs.to(device), masks.to(device)
            logits = model(imgs)
            loss  += criterion(logits, masks).item()
            d, s, sp = compute_metrics(logits, masks)
            dice += d; sens += s; spec += sp
    n = len(loader)
    return loss/n, dice/n, sens/n, spec/n


# ─── TRAIN ───────────────────────────────────────────────────────────────────

def train():
    print("=" * 60)
    print(" HexUNet Training on Hexagonal DRIVE Dataset")
    print(" Task: U-Net with HexCNN for medical image segmentation")
    print(" Mentor: Prof. Jignesh Patel | IIIT Vadodara")
    print("=" * 60)

    device = torch.device(CONFIG["device"])
    print(f"\nDevice: {device}")

    train_loader, val_loader = get_dataloaders(
        mode="hex", batch_size=CONFIG["batch_size"]
    )

    model     = HexUNet(in_channels=1, out_channels=1,
                        img_size=CONFIG["img_size"]).to(device)
    criterion = DiceBCELoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["lr"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5
    )

    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"HexUNet parameters: {params:,}")

    history   = {"train_loss": [], "val_loss": [], "dice": [],
                 "sensitivity": [], "specificity": []}
    best_dice = 0

    for epoch in range(1, CONFIG["epochs"] + 1):
        tl = train_epoch(model, train_loader, optimizer, criterion, device)
        vl, dice, sens, spec = validate(model, val_loader, criterion, device)
        scheduler.step(vl)

        history["train_loss"].append(tl)
        history["val_loss"].append(vl)
        history["dice"].append(dice)
        history["sensitivity"].append(sens)
        history["specificity"].append(spec)

        print(f"Epoch [{epoch:02d}/{CONFIG['epochs']}] "
              f"Loss: {tl:.4f} | Val: {vl:.4f} | "
              f"Dice: {dice:.4f} | Sens: {sens:.4f} | Spec: {spec:.4f}")

        if dice > best_dice:
            best_dice = dice
            torch.save(model.state_dict(),
                       CONFIG["save_dir"] / "hexunet_hex_best.pth")
            print(f"  ✓ Best saved (Dice: {best_dice:.4f})")

    # Save training curves
    plot_history(history)

    print("\n" + "=" * 60)
    print(" FINAL COMPARISON")
    print("=" * 60)
    print(f" Standard U-Net  on Square DRIVE:  0.7013  [Phase 2]")
    print(f" Standard U-Net  on Hex DRIVE:     0.7370  [Phase 2]")
    print(f" HexUNet         on Hex DRIVE:     {best_dice:.4f}  [This run]")
    print("=" * 60)

    return best_dice


# ─── PLOT ────────────────────────────────────────────────────────────────────

def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("HexUNet Training — Hexagonal DRIVE Dataset", fontsize=13)

    axes[0].plot(history["train_loss"], label="Train Loss")
    axes[0].plot(history["val_loss"],   label="Val Loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.3)

    axes[1].plot(history["dice"],        label="Dice")
    axes[1].plot(history["sensitivity"], label="Sensitivity")
    axes[1].plot(history["specificity"], label="Specificity")
    axes[1].set_title("Metrics")
    axes[1].legend()
    axes[1].set_xlabel("Epoch")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    out = Path("C:/retinal-hex-segmentation/results/hexunet_training_history.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f"\n  Training curves saved → {out}")
    plt.show()
    plt.close()


# ─── MAIN ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    train()
