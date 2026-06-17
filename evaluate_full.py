"""
Phase 3 - Complete Evaluation: AUC-ROC + All 20 Samples
Retinal Vessel Segmentation: Square vs Hexagonal DRIVE Dataset
Author: Payaldurga Paila | IIIT Vadodara | Mentor: Jignesh Patel
"""

import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_curve, auc
import sys

sys.path.append(str(Path(__file__).parent))
from models.unet import UNet

# ─── PATHS ───────────────────────────────────────────────────────────────────
CHECKPOINTS  = Path("C:/retinal-hex-segmentation/results/checkpoints")
PREPROCESSED = Path("C:/retinal-hex-segmentation/results/preprocessed")
OUT_DIR      = Path("C:/retinal-hex-segmentation/results/evaluation")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── LOAD MODEL ──────────────────────────────────────────────────────────────
def load_model(mode):
    model = UNet(in_channels=1, out_channels=1).to(DEVICE)
    ckpt  = CHECKPOINTS / f"unet_{mode}_best.pth"
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    model.eval()
    return model

# ─── PREDICT PROBS ───────────────────────────────────────────────────────────
def predict_probs(model, img_path):
    """Returns raw sigmoid probabilities (not thresholded) for AUC computation."""
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None, None
    tensor = torch.tensor(img / 255.0, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.sigmoid(logits).squeeze().cpu().numpy()
    return img, probs

# ─── METRICS ─────────────────────────────────────────────────────────────────
def compute_metrics(probs, mask, threshold=0.5):
    pred = (probs > threshold).astype(np.float32)
    m    = (mask  > 127).astype(np.float32)

    tp = (pred * m).sum()
    fp = (pred * (1 - m)).sum()
    fn = ((1 - pred) * m).sum()
    tn = ((1 - pred) * (1 - m)).sum()

    dice        = (2 * tp) / (2 * tp + fp + fn + 1e-8)
    sensitivity = tp / (tp + fn + 1e-8)
    specificity = tn / (tn + fp + 1e-8)

    return dice, sensitivity, specificity

# ─── EVALUATE ALL SAMPLES ────────────────────────────────────────────────────
def evaluate_all(mode, model):
    print(f"\n── Evaluating {mode.upper()} U-Net on all 20 samples ──")

    img_dir  = PREPROCESSED / mode / "images"
    mask_dir = PREPROCESSED / mode / "masks"

    # Get all original (non-augmented) samples
    img_files = sorted(img_dir.glob("*_orig.png"))

    results   = []
    all_probs = []
    all_masks = []

    for img_path in img_files:
        stem      = img_path.stem.replace("_orig", "")
        mask_path = mask_dir / f"{stem}_orig_mask.png"

        if not mask_path.exists():
            continue

        _, probs = predict_probs(model, img_path)
        mask     = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if probs is None or mask is None:
            continue

        dice, sens, spec = compute_metrics(probs, mask)
        results.append({
            "sample": stem, "dice": dice,
            "sensitivity": sens, "specificity": spec
        })

        # Collect for ROC
        all_probs.append(probs.flatten())
        all_masks.append((mask > 127).astype(np.float32).flatten())

    # Aggregate ROC
    all_probs_np = np.concatenate(all_probs)
    all_masks_np = np.concatenate(all_masks)
    fpr, tpr, _ = roc_curve(all_masks_np, all_probs_np)
    auc_score   = auc(fpr, tpr)

    return results, fpr, tpr, auc_score

# ─── PRINT TABLE ─────────────────────────────────────────────────────────────
def print_table(sq_results, hex_results):
    print("\n" + "=" * 75)
    print(" COMPLETE EVALUATION — ALL 20 SAMPLES")
    print("=" * 75)
    print(f" {'Sample':<20} {'Sq Dice':>8} {'Hex Dice':>9} {'Diff':>8} {'Sq Sens':>8} {'Hex Sens':>9} {'Sq Spec':>8} {'Hex Spec':>9}")
    print("-" * 75)

    for sq, hx in zip(sq_results, hex_results):
        print(f" {sq['sample']:<20} {sq['dice']:>8.4f} {hx['dice']:>9.4f} "
              f"{hx['dice']-sq['dice']:>+8.4f} "
              f"{sq['sensitivity']:>8.4f} {hx['sensitivity']:>9.4f} "
              f"{sq['specificity']:>8.4f} {hx['specificity']:>9.4f}")

    print("-" * 75)
    sq_dice_mean = np.mean([r['dice'] for r in sq_results])
    hx_dice_mean = np.mean([r['dice'] for r in hex_results])
    sq_sens_mean = np.mean([r['sensitivity'] for r in sq_results])
    hx_sens_mean = np.mean([r['sensitivity'] for r in hex_results])
    sq_spec_mean = np.mean([r['specificity'] for r in sq_results])
    hx_spec_mean = np.mean([r['specificity'] for r in hex_results])

    print(f" {'Mean':<20} {sq_dice_mean:>8.4f} {hx_dice_mean:>9.4f} "
          f"{hx_dice_mean-sq_dice_mean:>+8.4f} "
          f"{sq_sens_mean:>8.4f} {hx_sens_mean:>9.4f} "
          f"{sq_spec_mean:>8.4f} {hx_spec_mean:>9.4f}")
    print("=" * 75)

# ─── PLOT ROC ────────────────────────────────────────────────────────────────
def plot_roc(sq_fpr, sq_tpr, sq_auc, hex_fpr, hex_tpr, hex_auc):
    fig, ax = plt.subplots(1, 1, figsize=(8, 7))

    ax.plot(sq_fpr,  sq_tpr,  color='steelblue', lw=2,
            label=f'Square U-Net  (AUC = {sq_auc:.4f})')
    ax.plot(hex_fpr, hex_tpr, color='darkorange', lw=2,
            label=f'Hex U-Net     (AUC = {hex_auc:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Classifier')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curve — Square vs Hexagonal U-Net\nDRIVE Dataset (20 samples)', fontsize=13)
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)

    out = OUT_DIR / "roc_curve.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f"\n  ROC curve saved → {out}")
    plt.show()
    plt.close()

# ─── MAIN ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Install sklearn if needed
    try:
        from sklearn.metrics import roc_curve, auc
    except ImportError:
        import subprocess, sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn"])
        from sklearn.metrics import roc_curve, auc

    print("=" * 55)
    print(" Phase 3: Complete Evaluation + AUC-ROC")
    print(" Retinal Vessel Segmentation | IIIT Vadodara")
    print("=" * 55)

    print("\nLoading models...")
    sq_model  = load_model("square")
    hex_model = load_model("hex")
    print("  ✓ Both models loaded")

    sq_results,  sq_fpr,  sq_tpr,  sq_auc  = evaluate_all("square", sq_model)
    hex_results, hex_fpr, hex_tpr, hex_auc = evaluate_all("hex",    hex_model)

    print_table(sq_results, hex_results)

    print(f"\n  Square U-Net AUC: {sq_auc:.4f}")
    print(f"  Hex    U-Net AUC: {hex_auc:.4f}")
    print(f"  AUC Improvement:  {hex_auc - sq_auc:+.4f}")

    plot_roc(sq_fpr, sq_tpr, sq_auc, hex_fpr, hex_tpr, hex_auc)

    print("\n✓ Phase 3 Complete Evaluation Done!")
