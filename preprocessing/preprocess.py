"""
Phase 1 - Preprocessing Pipeline
Retinal Vessel Segmentation: Square vs Hexagonal DRIVE Dataset

"""

import os
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path

# ─── PATHS ───────────────────────────────────────────────────────────────────
BASE = Path("C:/retinal-hex-segmentation/data")

SQ_TRAIN_IMGS  = BASE / "square_drive/training/images"
SQ_TRAIN_MASKS = BASE / "square_drive/training/1st_manual"
SQ_TRAIN_ROI   = BASE / "square_drive/training/mask"

HEX_IMGS       = BASE / "hex_drive/images"
HEX_MASKS      = BASE / "hex_drive/masks"

OUT_BASE       = Path("C:/retinal-hex-segmentation/results/preprocessed")
SQ_OUT         = OUT_BASE / "square"
HEX_OUT        = OUT_BASE / "hex"

for d in [SQ_OUT / "images", SQ_OUT / "masks",
          HEX_OUT / "images", HEX_OUT / "masks"]:
    d.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (256, 256)

# ─── CORE PREPROCESSING ──────────────────────────────────────────────────────
def preprocess_image(img_array):
    """CLAHE + black-hat morphological filtering (same as 6th sem paper)."""
    # Convert to uint8 grayscale
    if img_array.ndim == 3:
        img = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    else:
        img = img_array.copy()

    img = cv2.resize(img, IMG_SIZE)

    # Normalize to [0,1] then back to uint8
    img_norm = (img - img.min()) / (img.max() - img.min() + 1e-8)
    img_uint8 = (img_norm * 255).astype(np.uint8)

    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(img_uint8)

    # Black-hat morphological filter (highlights dark vessels on bright bg)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    img_blackhat = cv2.morphologyEx(img_clahe, cv2.MORPH_BLACKHAT, kernel)

    return img_blackhat


def preprocess_mask(mask_array):
    """Resize and binarize ground truth mask."""
    if mask_array.ndim == 3:
        mask = cv2.cvtColor(mask_array, cv2.COLOR_RGB2GRAY)
    else:
        mask = mask_array.copy()
    mask = cv2.resize(mask, IMG_SIZE, interpolation=cv2.INTER_NEAREST)
    _, mask_bin = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    return mask_bin


# ─── AUGMENTATION ────────────────────────────────────────────────────────────
def augment(img, mask):
    """
    Returns list of (img, mask) pairs including original + augmented versions.
    Augmentations: horizontal flip, vertical flip, 90° rotation, 180° rotation.
    """
    pairs = [(img, mask)]  # original

    # Horizontal flip
    pairs.append((cv2.flip(img, 1), cv2.flip(mask, 1)))

    # Vertical flip
    pairs.append((cv2.flip(img, 0), cv2.flip(mask, 0)))

    # 90 degree rotation
    pairs.append((cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),
                  cv2.rotate(mask, cv2.ROTATE_90_CLOCKWISE)))

    # 180 degree rotation
    pairs.append((cv2.rotate(img, cv2.ROTATE_180),
                  cv2.rotate(mask, cv2.ROTATE_180)))

    return pairs


# ─── PROCESS SQUARE DRIVE ────────────────────────────────────────────────────
def process_square():
    print("\n── Processing Square DRIVE Dataset ──")
    img_files = sorted(SQ_TRAIN_IMGS.glob("*.tif"))
    processed = 0

    for img_path in img_files:
        stem = img_path.stem  # e.g. 21_training
        num  = stem.split("_")[0]  # e.g. 21

        mask_path = SQ_TRAIN_MASKS / f"{num}_manual1.gif"
        if not mask_path.exists():
            print(f"  [SKIP] Mask not found for {stem}")
            continue

        # Load
        img_arr  = np.array(Image.open(img_path).convert("RGB"))
        mask_arr = np.array(Image.open(mask_path).convert("L"))

        # Preprocess
        img_proc  = preprocess_image(img_arr)
        mask_proc = preprocess_mask(mask_arr)

        # Augment
        pairs = augment(img_proc, mask_proc)
        aug_labels = ["orig", "hflip", "vflip", "rot90", "rot180"]

        for (aug_img, aug_mask), label in zip(pairs, aug_labels):
            cv2.imwrite(str(SQ_OUT / "images" / f"{stem}_{label}.png"), aug_img)
            cv2.imwrite(str(SQ_OUT / "masks"  / f"{stem}_{label}_mask.png"), aug_mask)

        processed += 1

    print(f"  Done: {processed} images × 5 augmentations = {processed*5} total")
    return processed


# ─── PROCESS HEX DRIVE ───────────────────────────────────────────────────────
def process_hex():
    print("\n── Processing Hexagonal DRIVE Dataset ──")
    img_files = sorted(HEX_IMGS.glob("*.png"))  # use PNG versions
    processed = 0

    for img_path in img_files:
        stem = img_path.stem  # e.g. 21_training
        num  = stem.split("_")[0]  # e.g. 21

        mask_path = HEX_MASKS / f"{num}_manual1.png"
        if not mask_path.exists():
            print(f"  [SKIP] Mask not found for {stem}")
            continue

        # Load
        img_arr  = np.array(Image.open(img_path).convert("RGB"))
        mask_arr = np.array(Image.open(mask_path).convert("L"))

        # Preprocess
        img_proc  = preprocess_image(img_arr)
        mask_proc = preprocess_mask(mask_arr)

        # Augment
        pairs = augment(img_proc, mask_proc)
        aug_labels = ["orig", "hflip", "vflip", "rot90", "rot180"]

        for (aug_img, aug_mask), label in zip(pairs, aug_labels):
            cv2.imwrite(str(HEX_OUT / "images" / f"{stem}_{label}.png"), aug_img)
            cv2.imwrite(str(HEX_OUT / "masks"  / f"{stem}_{label}_mask.png"), aug_mask)

        processed += 1

    print(f"  Done: {processed} images × 5 augmentations = {processed*5} total")
    return processed


# ─── VISUALIZE SAMPLE ────────────────────────────────────────────────────────
def visualize_sample():
    """Show a side-by-side comparison of square vs hex preprocessed output."""
    sq_imgs  = sorted((SQ_OUT  / "images").glob("*_orig.png"))
    hex_imgs = sorted((HEX_OUT / "images").glob("*_orig.png"))

    if not sq_imgs or not hex_imgs:
        print("No processed images found to visualize.")
        return

    sq_img   = cv2.imread(str(sq_imgs[0]),  cv2.IMREAD_GRAYSCALE)
    hex_img  = cv2.imread(str(hex_imgs[0]), cv2.IMREAD_GRAYSCALE)
    sq_mask  = cv2.imread(str(SQ_OUT  / "masks" / sq_imgs[0].name.replace("images", "masks").replace(".png", "_mask.png")),  cv2.IMREAD_GRAYSCALE)
    hex_mask = cv2.imread(str(HEX_OUT / "masks" / hex_imgs[0].name.replace("images", "masks").replace(".png", "_mask.png")), cv2.IMREAD_GRAYSCALE)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle("Preprocessing Output: Square vs Hexagonal DRIVE", fontsize=14)

    axes[0, 0].imshow(sq_img,   cmap="gray"); axes[0, 0].set_title("Square - Preprocessed Image")
    axes[0, 1].imshow(hex_img,  cmap="gray"); axes[0, 1].set_title("Hex - Preprocessed Image")

    if sq_mask is not None:
        axes[1, 0].imshow(sq_mask,  cmap="gray"); axes[1, 0].set_title("Square - Ground Truth Mask")
    if hex_mask is not None:
        axes[1, 1].imshow(hex_mask, cmap="gray"); axes[1, 1].set_title("Hex - Ground Truth Mask")

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()
    out_path = Path("C:/retinal-hex-segmentation/results/preprocessing_comparison.png")
    plt.savefig(out_path, dpi=150)
    print(f"\n  Visualization saved → {out_path}")
    plt.show()


# ─── MAIN ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print(" Phase 1: Preprocessing Pipeline")
    print(" Retinal Vessel Segmentation | IIIT Vadodara")
    print("=" * 55)

    sq_count  = process_square()
    hex_count = process_hex()

    print(f"\n✓ Square dataset:     {sq_count * 5} images ready")
    print(f"✓ Hexagonal dataset:  {hex_count * 5} images ready")
    print(f"\nOutput saved to: C:/retinal-hex-segmentation/results/preprocessed/")

    visualize_sample()
    print("\n✓ Phase 1 Complete!")
