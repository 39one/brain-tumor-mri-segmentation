from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from unet_model import SimpleUNet


BASE_DIR = Path(__file__).resolve().parent
DATASET_ROOT = BASE_DIR / "demo_datasets"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
DEFAULT_IMAGE_SIZE = 128
RANDOM_SEED = 20260624


class DemoBrainTumorDataset(Dataset):
    def __init__(self, split_dir: Path, image_size: int = DEFAULT_IMAGE_SIZE, augment: bool = False):
        self.image_dir = split_dir / "images"
        self.mask_dir = split_dir / "masks"
        self.image_size = image_size
        self.augment = augment
        self.image_paths = sorted(self.image_dir.glob("*.png"))

        if not self.image_dir.exists() or not self.mask_dir.exists():
            raise FileNotFoundError(f"数据目录不完整：{split_dir}")
        if not self.image_paths:
            raise RuntimeError(f"未找到训练图片：{self.image_dir}")

        missing_masks = [path.name for path in self.image_paths if not (self.mask_dir / path.name).exists()]
        if missing_masks:
            preview = ", ".join(missing_masks[:5])
            raise RuntimeError(f"图片缺少同名 mask：{preview}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path = self.image_paths[index]
        mask_path = self.mask_dir / image_path.name

        image = ImageOps.autocontrast(Image.open(image_path).convert("L"))
        mask = Image.open(mask_path).convert("L")

        image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        mask = mask.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)

        if self.augment:
            if random.random() < 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
            if random.random() < 0.5:
                image = TF.vflip(image)
                mask = TF.vflip(mask)
            image = TF.adjust_brightness(image, random.uniform(0.85, 1.15))
            image = TF.adjust_contrast(image, random.uniform(0.85, 1.15))

        image_tensor = TF.to_tensor(image)
        mask_tensor = (TF.to_tensor(mask) > 0.5).float()
        return image_tensor, mask_tensor


class DiceBCELoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.bce = nn.BCELoss()
        self.smooth = smooth

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(predictions, targets)
        predictions_flat = predictions.reshape(-1)
        targets_flat = targets.reshape(-1)
        intersection = (predictions_flat * targets_flat).sum()
        dice = (2.0 * intersection + self.smooth) / (
            predictions_flat.sum() + targets_flat.sum() + self.smooth
        )
        return bce_loss + (1.0 - dice)


def segmentation_metrics(predictions: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> tuple[float, float]:
    pred_mask = predictions >= threshold
    target_mask = targets >= 0.5
    intersection = (pred_mask & target_mask).sum(dim=(1, 2, 3)).float()
    pred_sum = pred_mask.sum(dim=(1, 2, 3)).float()
    target_sum = target_mask.sum(dim=(1, 2, 3)).float()
    union = (pred_mask | target_mask).sum(dim=(1, 2, 3)).float()

    dice = (2.0 * intersection + 1.0) / (pred_sum + target_sum + 1.0)
    iou = (intersection + 1.0) / (union + 1.0)
    return float(dice.mean().item()), float(iou.mean().item())


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        predictions = model(images)
        loss = criterion(predictions, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


def validate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    dice_scores = []
    iou_scores = []

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            predictions = model(images)
            loss = criterion(predictions, masks)
            dice, iou = segmentation_metrics(predictions, masks)

            total_loss += loss.item() * images.size(0)
            dice_scores.append(dice)
            iou_scores.append(iou)

    return total_loss / len(loader.dataset), float(np.mean(dice_scores)), float(np.mean(iou_scores))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Simple U-Net on demo_datasets train/val splits.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    train_dir = DATASET_ROOT / "train_samples"
    val_dir = DATASET_ROOT / "val_samples"
    train_dataset = DemoBrainTumorDataset(train_dir, image_size=args.image_size, augment=True)
    val_dataset = DemoBrainTumorDataset(val_dir, image_size=args.image_size, augment=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleUNet().to(device)
    criterion = DiceBCELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    best_model_path = CHECKPOINT_DIR / "best_demo_unet.pth"
    best_val_dice = -1.0

    print(f"device={device}")
    print(f"train_samples={len(train_dataset)} val_samples={len(val_dataset)}")
    print(f"checkpoint={best_model_path}")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_dice, val_iou = validate(model, val_loader, criterion, device)

        print(
            f"epoch={epoch:03d} "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} "
            f"val_dice={val_dice:.4f} "
            f"val_iou={val_iou:.4f}"
        )

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(model.state_dict(), best_model_path)
            print(f"saved_best_model={best_model_path} best_val_dice={best_val_dice:.4f}")

    print(f"training_done best_val_dice={best_val_dice:.4f} best_model={best_model_path}")


if __name__ == "__main__":
    main()
