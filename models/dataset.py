"""
Dataset Loader for Preprocessed Square and Hexagonal DRIVE Data

"""

import os
import cv2
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import torch


class DRIVEDataset(Dataset):
    """
    Loads preprocessed square or hexagonal DRIVE images and masks.
    mode: 'square' or 'hex'
    """
    def __init__(self, mode="square", img_size=256):
        assert mode in ["square", "hex"], "mode must be 'square' or 'hex'"

        base = Path("C:/retinal-hex-segmentation/results/preprocessed")
        self.img_dir  = base / mode / "images"
        self.mask_dir = base / mode / "masks"
        self.img_size = img_size

        self.images = sorted(self.img_dir.glob("*.png"))
        print(f"[{mode.upper()}] Loaded {len(self.images)} samples")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]

        # Derive mask filename from image filename
        mask_name = img_path.stem + "_mask.png"
        mask_path = self.mask_dir / mask_name

        # Load grayscale
        img  = cv2.imread(str(img_path),  cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        # Normalize image to [0, 1]
        img  = img.astype(np.float32) / 255.0
        # Binarize mask to {0, 1}
        mask = (mask > 127).astype(np.float32)

        # Add channel dimension: (H, W) → (1, H, W)
        img  = torch.tensor(img).unsqueeze(0)
        mask = torch.tensor(mask).unsqueeze(0)

        return img, mask


def get_dataloaders(mode="square", batch_size=4, val_split=0.2):
    """
    Returns train and validation DataLoaders for given mode.
    """
    dataset = DRIVEDataset(mode=mode)

    val_size   = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size

    train_ds, val_ds = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")
    return train_loader, val_loader


if __name__ == "__main__":
    for mode in ["square", "hex"]:
        train_loader, val_loader = get_dataloaders(mode=mode, batch_size=4)
        imgs, masks = next(iter(train_loader))
        print(f"[{mode}] Batch - images: {imgs.shape}, masks: {masks.shape}")
    print("✓ DataLoaders working!")
