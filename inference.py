"""
Phase 3 - Qualitative Analysis & Inference
Retinal Vessel Segmentation: Square vs Hexagonal DRIVE Dataset
Author: Payaldurga Paila | IIIT Vadodara | Mentor: Jignesh Patel
"""

import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent))
from models.unet import UNet

# ─── PATHS ───────────────────────────────────────────────────────────────────
CHECKPOINTS = Path("C:/retinal-hex-segmentation/results/checkpoints")
PREPROCESSED = Path("C:/retinal-hex-segmentation/results/preprocessed")
OUT_DIR = Path("C:/retinal-hex-segmentation/results/qualitative")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── LOAD MODEL ──────────────────────────────────────────────────────────────
def load_model(mode):
    model = UNet(in_channels=1, out_channels=1).to(DEVICE)
    ckpt = CHECKPOINTS / f"unet_{mode}_best.pth"
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    model.eval()
    print(f"  Loaded {ckpt.name}")
    return model

# ─── PREDICT ─────────────────────────────────────────────────────────────────
def predict(model, img_path, threshold=0.5):
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    img_tensor = torch.tensor(img / 255.0, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(img_tensor)
        pred = (torch.sigmoid(logits) > threshold).squeeze().cpu().numpy().astype(np.uint8) * 255
    return img, pred

# ─── DICE SCORE ──────────────────────────────────────────────────────────────
def dice(pred, mask):
    p = (pred > 127).astype(np.float32)
    m = (mask > 127).astype(np.float32)
    return (2 * (p * m).sum()) / (p.sum() + m.sum() + 1e-8)

# ─── OVERLAY ─────────────────────────────────────────────────────────────────
def make_overlay(img, pred, mask):
    """
    Green = True Positive (correctly detected vessel)
    Red   = False Positive (predicted vessel but not in GT)
    Blue  = False Negative (missed vessel)
    """
    overlay = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    p = pred > 127
    m = mask > 127
    overlay[p & m]  = [0, 255, 0]   # TP - green
    overlay[p & ~m] = [0, 0, 255]   # FP - red
    overlay[~p & m] = [255, 0, 0]   # FN - blue
    return overlay

# ─── VISUALIZE ONE SAMPLE ────────────────────────────────────────────────────
def visualize_sample(sq_model, hex_model, sample_id, save=True):
    """
    For a given sample ID (e.g. '21_training'), plot:
    Row 1: Square — Input | Prediction | Ground Truth | Overlay
    Row 2: Hex    — Input | Prediction | Ground Truth | Overlay
    """
    sq_img_path   = PREPROCESSED / "square/images" / f"{sample_id}_orig.png"
    sq_mask_path  = PREPROCESSED / "square/masks"  / f"{sample_id}_orig_mask.png"
    hex_img_path  = PREPROCESSED / "hex/images"    / f"{sample_id}_orig.png"
    hex_mask_path = PREPROCESSED / "hex/masks"     / f"{sample_id}_orig_mask.png"

    if not sq_img_path.exists() or not hex_img_path.exists():
        print(f"  [SKIP] Files not found for {sample_id}")
        return

    # Predict
    sq_img,  sq_pred  = predict(sq_model,  sq_img_path)
    hex_img, hex_pred = predict(hex_model, hex_img_path)

    sq_mask  = cv2.imread(str(sq_mask_path),  cv2.IMREAD_GRAYSCALE)
    hex_mask = cv2.imread(str(hex_mask_path), cv2.IMREAD_GRAYSCALE)

    sq_dice  = dice(sq_pred,  sq_mask)
    hex_dice = dice(hex_pred, hex_mask)

    sq_overlay  = make_overlay(sq_img,  sq_pred,  sq_mask)
    hex_overlay = make_overlay(hex_img, hex_pred, hex_mask)

    # Plot
    fig = plt.figure(figsize=(18, 9))
    fig.suptitle(f"Qualitative Segmentation Comparison — Sample {sample_id}\n"
                 f"Square Dice: {sq_dice:.4f}  |  Hex Dice: {hex_dice:.4f}  |  Improvement: {hex_dice - sq_dice:+.4f}",
                 fontsize=13, fontweight='bold')

    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.35, wspace=0.05)

    titles = ["Input Image", "U-Net Prediction", "Ground Truth", "Overlay (TP/FP/FN)"]
    sq_imgs  = [sq_img,  sq_pred,  sq_mask,  sq_overlay]
    hex_imgs = [hex_img, hex_pred, hex_mask, hex_overlay]
    row_labels = ["Square", "Hex"]

    for col, title in enumerate(titles):
        for row, (imgs, label) in enumerate(zip([sq_imgs, hex_imgs], row_labels)):
            ax = fig.add_subplot(gs[row, col])
            if col == 3:
                ax.imshow(cv2.cvtColor(imgs[col], cv2.COLOR_BGR2RGB))
            else:
                ax.imshow(imgs[col], cmap='gray')
            if row == 0:
                ax.set_title(title, fontsize=10, fontweight='bold')
            if col == 0:
                ax.set_ylabel(label, fontsize=11, fontweight='bold')
            ax.axis('off')

    # Legend for overlay
    from matplotlib.patches import Patch
    legend = [
        Patch(color='green', label='True Positive'),
        Patch(color='red',   label='False Positive'),
        Patch(color='blue',  label='False Negative'),
    ]
    fig.legend(handles=legend, loc='lower center', ncol=3, fontsize=10,
               bbox_to_anchor=(0.5, 0.01))

    if save:
        out_path = OUT_DIR / f"comparison_{sample_id}.png"
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        print(f"  Saved → {out_path}")

    plt.show()
    plt.close()
    return sq_dice, hex_dice

# ─── MAIN ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print(" Phase 3: Qualitative Analysis")
    print(" Retinal Vessel Segmentation | IIIT Vadodara")
    print("=" * 55)

    print("\nLoading models...")
    sq_model  = load_model("square")
    hex_model = load_model("hex")

    # Run on first 5 samples
    sample_ids = [
        "21_training", "22_training", "23_training",
        "24_training", "25_training"
    ]

    all_sq_dice, all_hex_dice = [], []

    for sid in sample_ids:
        print(f"\nProcessing {sid}...")
        result = visualize_sample(sq_model, hex_model, sid)
        if result:
            sq_d, hex_d = result
            all_sq_dice.append(sq_d)
            all_hex_dice.append(hex_d)

    # Summary
    print("\n" + "=" * 55)
    print(" QUALITATIVE ANALYSIS SUMMARY (5 samples)")
    print("=" * 55)
    print(f" {'Sample':<20} {'Square Dice':>12} {'Hex Dice':>12} {'Diff':>10}")
    print("-" * 55)
    for sid, sd, hd in zip(sample_ids, all_sq_dice, all_hex_dice):
        print(f" {sid:<20} {sd:>12.4f} {hd:>12.4f} {hd-sd:>+10.4f}")
    print("-" * 55)
    print(f" {'Mean':<20} {np.mean(all_sq_dice):>12.4f} {np.mean(all_hex_dice):>12.4f} {np.mean(all_hex_dice)-np.mean(all_sq_dice):>+10.4f}")
    print("=" * 55)
    print(f"\n✓ Visualizations saved to: {OUT_DIR}")
