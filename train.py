"""
Training Script - U-Net for Retinal Vessel Segmentation
Square vs Hexagonal DRIVE Dataset Comparison

"""

import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import matplotlib.pyplot as plt
import sys

sys.path.append(str(Path(__file__).parent))
from models.unet import UNet
from models.dataset import get_dataloaders

# ─── CONFIG ──────────────────────────────────────────────────────────────────
CONFIG = {
    "epochs":     30,
    "batch_size": 4,
    "lr":         1e-3,
    "val_split":  0.2,
    "img_size":   256,
    "device":     "cuda" if torch.cuda.is_available() else "cpu",
    "save_dir":   Path("C:/retinal-hex-segmentation/results/checkpoints"),
}
CONFIG["save_dir"].mkdir(parents=True, exist_ok=True)

# ─── LOSS: DICE + BCE COMBINED ───────────────────────────────────────────────
class DiceBCELoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.bce   = nn.BCEWithLogitsLoss()
        self.smooth = smooth

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)

        probs = torch.sigmoid(logits)
        intersection = (probs * targets).sum(dim=(2, 3))
        dice_loss = 1 - (2 * intersection + self.smooth) / (
            probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + self.smooth
        )
        return bce_loss + dice_loss.mean()

# ─── METRICS ─────────────────────────────────────────────────────────────────
def compute_metrics(logits, targets, threshold=0.5):
    preds = (torch.sigmoid(logits) > threshold).float()
    tp = (preds * targets).sum().item()
    fp = (preds * (1 - targets)).sum().item()
    fn = ((1 - preds) * targets).sum().item()
    tn = ((1 - preds) * (1 - targets)).sum().item()

    dice        = (2 * tp) / (2 * tp + fp + fn + 1e-8)
    sensitivity = tp / (tp + fn + 1e-8)
    specificity = tn / (tn + fp + 1e-8)
    return dice, sensitivity, specificity

# ─── TRAIN ONE EPOCH ─────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for imgs, masks in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss   = criterion(logits, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

# ─── VALIDATE ────────────────────────────────────────────────────────────────
def validate(model, loader, criterion, device):
    model.eval()
    total_loss, dice, sens, spec = 0, 0, 0, 0
    with torch.no_grad():
        for imgs, masks in loader:
            imgs, masks = imgs.to(device), masks.to(device)
            logits = model(imgs)
            total_loss += criterion(logits, masks).item()
            d, s, sp = compute_metrics(logits, masks)
            dice += d; sens += s; spec += sp
    n = len(loader)
    return total_loss/n, dice/n, sens/n, spec/n

# ─── TRAIN FULL ──────────────────────────────────────────────────────────────
def train(mode="square"):
    print(f"\n{'='*55}")
    print(f" Training U-Net on {mode.upper()} DRIVE Dataset")
    print(f" Device: {CONFIG['device']} | Epochs: {CONFIG['epochs']}")
    print(f"{'='*55}")

    device = torch.device(CONFIG["device"])
    train_loader, val_loader = get_dataloaders(mode=mode, batch_size=CONFIG["batch_size"])

    model     = UNet(in_channels=1, out_channels=1).to(device)
    criterion = DiceBCELoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["lr"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    history = {"train_loss": [], "val_loss": [], "dice": [], "sensitivity": [], "specificity": []}
    best_dice = 0

    for epoch in range(1, CONFIG["epochs"] + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, dice, sens, spec = validate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["dice"].append(dice)
        history["sensitivity"].append(sens)
        history["specificity"].append(spec)

        print(f"Epoch [{epoch:02d}/{CONFIG['epochs']}] "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Dice: {dice:.4f} | Sens: {sens:.4f} | Spec: {spec:.4f}")

        # Save best model
        if dice > best_dice:
            best_dice = dice
            torch.save(model.state_dict(),
                       CONFIG["save_dir"] / f"unet_{mode}_best.pth")
            print(f"  ✓ Best model saved (Dice: {best_dice:.4f})")

    # Save training curves
    plot_history(history, mode)
    print(f"\n✓ Training complete! Best Dice: {best_dice:.4f}")
    return history, best_dice

# ─── PLOT ────────────────────────────────────────────────────────────────────
def plot_history(history, mode):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Training History - {mode.upper()} U-Net", fontsize=13)

    axes[0].plot(history["train_loss"], label="Train Loss")
    axes[0].plot(history["val_loss"],   label="Val Loss")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].set_xlabel("Epoch")

    axes[1].plot(history["dice"],        label="Dice")
    axes[1].plot(history["sensitivity"], label="Sensitivity")
    axes[1].plot(history["specificity"], label="Specificity")
    axes[1].set_title("Metrics"); axes[1].legend(); axes[1].set_xlabel("Epoch")

    plt.tight_layout()
    out = Path(f"C:/retinal-hex-segmentation/results/{mode}_training_history.png")
    plt.savefig(out, dpi=150)
    print(f"  Training curves saved → {out}")
    plt.show()

# ─── MAIN ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    results = {}
    for mode in ["square", "hex"]:
        history, best_dice = train(mode=mode)
        results[mode] = best_dice

    print("\n" + "="*55)
    print(" FINAL RESULTS SUMMARY")
    print("="*55)
    print(f" Square U-Net  Best Dice: {results['square']:.4f}")
    print(f" Hex    U-Net  Best Dice: {results['hex']:.4f}")
    improvement = results['hex'] - results['square']
    print(f" Improvement:            {improvement:+.4f}")
    print("="*55)
