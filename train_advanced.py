"""
Training Script - Attention U-Net and Residual U-Net
Retinal Vessel Segmentation: Square vs Hexagonal DRIVE Dataset
Author: Payaldurga Paila | IIIT Vadodara | Mentor: Jignesh Patel
"""

import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import sys

sys.path.append(str(Path(__file__).parent))
from models.advanced_unet import AttentionUNet, ResUNet
from models.dataset import get_dataloaders

# ─── CONFIG ──────────────────────────────────────────────────────────────────
CONFIG = {
    "epochs":     30,
    "batch_size": 4,
    "lr":         1e-3,
    "val_split":  0.2,
    "device":     "cuda" if torch.cuda.is_available() else "cpu",
    "save_dir":   Path("C:/retinal-hex-segmentation/results/checkpoints"),
}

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
        dice = 1 - (2 * inter + self.smooth) / (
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

# ─── TRAIN ONE MODEL ─────────────────────────────────────────────────────────
def train(model_name, ModelClass, mode):
    print(f"\n{'='*60}")
    print(f" Training {model_name} on {mode.upper()} DRIVE")
    print(f"{'='*60}")

    device = torch.device(CONFIG["device"])
    train_loader, val_loader = get_dataloaders(mode=mode, batch_size=CONFIG["batch_size"])

    model     = ModelClass(in_channels=1, out_channels=1).to(device)
    criterion = DiceBCELoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["lr"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    best_dice = 0
    history   = {"train_loss": [], "val_loss": [], "dice": [], "sensitivity": [], "specificity": []}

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
            save_name = f"{model_name.lower().replace(' ', '_').replace('-', '')}_{mode}_best.pth"
            torch.save(model.state_dict(), CONFIG["save_dir"] / save_name)
            print(f"  ✓ Best saved (Dice: {best_dice:.4f})")

    return best_dice

# ─── MAIN ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print(" Advanced Architecture Training")
    print(" Attention U-Net + Residual U-Net")
    print(" Retinal Vessel Segmentation | IIIT Vadodara")
    print("=" * 60)

    results = {}

    for model_name, ModelClass in [
        ("Attention UNet", AttentionUNet),
        ("Residual UNet",  ResUNet),
    ]:
        for mode in ["square", "hex"]:
            key       = f"{model_name} ({mode})"
            best_dice = train(model_name, ModelClass, mode)
            results[key] = best_dice

    print("\n" + "=" * 60)
    print(" FINAL RESULTS SUMMARY — ALL MODELS")
    print("=" * 60)
    print(f" {'Model':<35} {'Best Dice':>10}")
    print("-" * 60)

    # Load previous U-Net results for comparison
    baseline = {
        "U-Net (square)": 0.7013,
        "U-Net (hex)":    0.7370,
    }
    for k, v in baseline.items():
        print(f" {k:<35} {v:>10.4f}  [previous]")
    for k, v in results.items():
        sq = baseline.get(k.replace("Attention UNet", "U-Net").replace("Residual UNet", "U-Net"), None)
        print(f" {k:<35} {v:>10.4f}")

    print("=" * 60)
