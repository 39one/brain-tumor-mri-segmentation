from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

try:
    import segmentation_models_pytorch as smp
except ImportError as exc:
    raise RuntimeError("请先安装 segmentation-models-pytorch 后再训练 ResNet34 U-Net。") from exc


BASE_DIR = Path(__file__).resolve().parent
DATASET_ROOT = BASE_DIR / "demo_datasets"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
BEST_MODEL_PATH = CHECKPOINT_DIR / "best_demo_resnet34_unet.pth"
IMAGE_SIZE = 128
RANDOM_SEED = 20260624
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class DemoResNetDataset(Dataset):
    def __init__(self, split_dir: Path, image_size: int = IMAGE_SIZE, augment: bool = False):
        self.image_dir = split_dir / "images"
        self.mask_dir = split_dir / "masks"
        self.image_size = image_size
        self.augment = augment
        self.image_paths = sorted(self.image_dir.glob("*.png"))
        self.image_transform = T.Compose(
            [
                T.Resize((image_size, image_size)),
                T.ToTensor(),
                T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

        if not self.image_dir.exists() or not self.mask_dir.exists():
            raise FileNotFoundError(f"数据目录不完整：{split_dir}")
        if not self.image_paths:
            raise RuntimeError(f"未找到图片：{self.image_dir}")

        missing_masks = [path.name for path in self.image_paths if not (self.mask_dir / path.name).exists()]
        if missing_masks:
            raise RuntimeError(f"图片缺少同名 mask：{', '.join(missing_masks[:5])}")

        self.has_tumor = [self._mask_has_tumor(self.mask_dir / path.name) for path in self.image_paths]

    @staticmethod
    def _mask_has_tumor(mask_path: Path) -> bool:
        with Image.open(mask_path) as image:
            return bool((np.asarray(image.convert("L")) > 0).any())

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path = self.image_paths[index]
        mask_path = self.mask_dir / image_path.name

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if self.augment:
            if random.random() < 0.5:
                image = T.functional.hflip(image)
                mask = T.functional.hflip(mask)
            if random.random() < 0.5:
                image = T.functional.vflip(image)
                mask = T.functional.vflip(mask)
            image = T.functional.adjust_brightness(image, random.uniform(0.90, 1.10))
            image = T.functional.adjust_contrast(image, random.uniform(0.90, 1.10))

        image_tensor = self.image_transform(image)
        mask = mask.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)
        mask_tensor = (T.functional.to_tensor(mask) > 0.5).float()
        return image_tensor, mask_tensor


class DiceBCEWithLogitsLoss(nn.Module):
    def __init__(self, pos_weight: torch.Tensor | None = None, smooth: float = 1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probabilities = torch.sigmoid(logits)
        probabilities_flat = probabilities.reshape(-1)
        targets_flat = targets.reshape(-1)
        intersection = (probabilities_flat * targets_flat).sum()
        dice = (2.0 * intersection + self.smooth) / (
            probabilities_flat.sum() + targets_flat.sum() + self.smooth
        )
        return bce_loss + (1.0 - dice)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_pos_weight(dataset: DemoResNetDataset) -> torch.Tensor:
    positive_pixels = 0
    total_pixels = 0
    for image_path in dataset.image_paths:
        mask_path = dataset.mask_dir / image_path.name
        with Image.open(mask_path) as image:
            mask = np.asarray(image.convert("L")) > 0
        positive_pixels += int(mask.sum())
        total_pixels += int(mask.size)
    negative_pixels = total_pixels - positive_pixels
    if positive_pixels == 0:
        return torch.tensor([1.0], dtype=torch.float32)
    return torch.tensor([min(20.0, negative_pixels / positive_pixels)], dtype=torch.float32)


def make_train_loader(dataset: DemoResNetDataset, batch_size: int, num_workers: int) -> DataLoader:
    weights = [4.0 if has_tumor else 1.0 for has_tumor in dataset.has_tumor]
    sampler = WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def batch_metrics(probabilities: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> dict[str, float]:
    pred_mask = probabilities >= threshold
    target_mask = targets >= 0.5
    has_tumor = target_mask.sum(dim=(1, 2, 3)) > 0

    intersection = (pred_mask & target_mask).sum(dim=(1, 2, 3)).float()
    pred_sum = pred_mask.sum(dim=(1, 2, 3)).float()
    target_sum = target_mask.sum(dim=(1, 2, 3)).float()
    union = (pred_mask | target_mask).sum(dim=(1, 2, 3)).float()
    dice = (2.0 * intersection + 1.0) / (pred_sum + target_sum + 1.0)
    iou = (intersection + 1.0) / (union + 1.0)

    return {
        "dice_sum": float(dice.sum().item()),
        "iou_sum": float(iou.sum().item()),
        "count": float(dice.numel()),
        "positive_dice_sum": float(dice[has_tumor].sum().item()),
        "positive_iou_sum": float(iou[has_tumor].sum().item()),
        "positive_count": float(has_tumor.sum().item()),
        "negative_dice_sum": float(dice[~has_tumor].sum().item()),
        "negative_iou_sum": float(iou[~has_tumor].sum().item()),
        "negative_count": float((~has_tumor).sum().item()),
    }


def train_one_epoch(
    model: torch.nn.Module,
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
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


def validate(model: torch.nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    sums = {
        "dice_sum": 0.0,
        "iou_sum": 0.0,
        "count": 0.0,
        "positive_dice_sum": 0.0,
        "positive_iou_sum": 0.0,
        "positive_count": 0.0,
        "negative_dice_sum": 0.0,
        "negative_iou_sum": 0.0,
        "negative_count": 0.0,
    }
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            logits = model(images)
            loss = criterion(logits, masks)
            total_loss += loss.item() * images.size(0)
            batch = batch_metrics(torch.sigmoid(logits), masks)
            for key, value in batch.items():
                sums[key] += value

    return {
        "loss": total_loss / len(loader.dataset),
        "dice": sums["dice_sum"] / max(1.0, sums["count"]),
        "iou": sums["iou_sum"] / max(1.0, sums["count"]),
        "positive_dice": sums["positive_dice_sum"] / max(1.0, sums["positive_count"]),
        "positive_iou": sums["positive_iou_sum"] / max(1.0, sums["positive_count"]),
        "negative_dice": sums["negative_dice_sum"] / max(1.0, sums["negative_count"]),
        "negative_iou": sums["negative_iou_sum"] / max(1.0, sums["negative_count"]),
        "positive_count": sums["positive_count"],
        "negative_count": sums["negative_count"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ResNet34 U-Net on demo_datasets train/val splits.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    train_dataset = DemoResNetDataset(DATASET_ROOT / "train_samples", image_size=args.image_size, augment=True)
    val_dataset = DemoResNetDataset(DATASET_ROOT / "val_samples", image_size=args.image_size, augment=False)

    train_loader = make_train_loader(train_dataset, args.batch_size, args.num_workers)
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    ).to(device)
    pos_weight = compute_pos_weight(train_dataset).to(device)
    criterion = DiceBCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    best_positive_dice = -1.0
    print(f"device={device}")
    print(f"train_samples={len(train_dataset)} val_samples={len(val_dataset)}")
    print(f"pos_weight={float(pos_weight.item()):.4f}")
    print(f"checkpoint={BEST_MODEL_PATH}")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        metrics = validate(model, val_loader, criterion, device)
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.4f} val_loss={metrics['loss']:.4f} "
            f"all_dice={metrics['dice']:.4f} all_iou={metrics['iou']:.4f} "
            f"positive_dice={metrics['positive_dice']:.4f} positive_iou={metrics['positive_iou']:.4f} "
            f"negative_dice={metrics['negative_dice']:.4f} negative_iou={metrics['negative_iou']:.4f}"
        )
        if metrics["positive_dice"] > best_positive_dice:
            best_positive_dice = metrics["positive_dice"]
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f"saved_best_model={BEST_MODEL_PATH} best_positive_dice={best_positive_dice:.4f}")

    print(f"training_done best_positive_dice={best_positive_dice:.4f} best_model={BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()
