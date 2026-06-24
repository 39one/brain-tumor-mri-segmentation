from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps, ImageDraw
from torchvision.transforms import functional as TF

from train_demo_unet import DEFAULT_IMAGE_SIZE, DemoBrainTumorDataset, segmentation_metrics
from unet_model import SimpleUNet


BASE_DIR = Path(__file__).resolve().parent
DATASET_ROOT = BASE_DIR / "demo_datasets"
CHECKPOINT_PATH = BASE_DIR / "checkpoints" / "best_demo_unet.pth"
OUTPUT_DIR = BASE_DIR / "evaluation_outputs"
THRESHOLD = 0.5


@dataclass
class EvalResult:
    image_path: Path
    mask_path: Path
    dice: float
    iou: float
    max_probability: float
    mean_probability: float
    prediction_area: float
    target_area: float


def _safe_torch_load(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def load_model(device: torch.device) -> SimpleUNet:
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"未找到模型权重：{CHECKPOINT_PATH}")
    model = SimpleUNet().to(device)
    model.load_state_dict(_safe_torch_load(CHECKPOINT_PATH, device))
    model.eval()
    return model


def _relative(path: Path) -> str:
    try:
        return path.relative_to(BASE_DIR).as_posix()
    except ValueError:
        return path.as_posix()


def _make_overlay(base: Image.Image, mask_arr: np.ndarray, color: tuple[int, int, int]) -> Image.Image:
    base_rgb = ImageOps.autocontrast(base.convert("L")).convert("RGB")
    arr = np.asarray(base_rgb).astype(np.float32)
    arr[mask_arr] = arr[mask_arr] * 0.35 + np.asarray(color, dtype=np.float32) * 0.65
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def save_visual(result: EvalResult, output_path: Path) -> None:
    image = Image.open(result.image_path).convert("L").resize((DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE), Image.Resampling.BILINEAR)
    mask = Image.open(result.mask_path).convert("L").resize((DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE), Image.Resampling.NEAREST)
    image_tensor = TF.to_tensor(image).unsqueeze(0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)
    with torch.no_grad():
        probability = model(image_tensor.to(device))[0, 0].detach().cpu().numpy()

    pred_arr = probability >= THRESHOLD
    mask_arr = np.asarray(mask) > 0
    image_display = ImageOps.autocontrast(image).convert("RGB")
    gt_display = Image.fromarray(mask_arr.astype(np.uint8) * 255, mode="L").convert("RGB")
    pred_display = Image.fromarray(pred_arr.astype(np.uint8) * 255, mode="L").convert("RGB")
    gt_overlay = _make_overlay(image, mask_arr, (0, 255, 0))
    pred_overlay = _make_overlay(image, pred_arr, (255, 0, 0))

    width, height = image_display.size
    canvas = Image.new("RGB", (width * 5, height + 34), "white")
    for offset, panel in enumerate([image_display, gt_display, pred_display, gt_overlay, pred_overlay]):
        canvas.paste(panel, (offset * width, 34))

    draw = ImageDraw.Draw(canvas)
    labels = ["image", "gt_mask", "pred_mask", "gt_overlay", "pred_overlay"]
    for offset, label in enumerate(labels):
        draw.text((offset * width + 6, 6), label, fill=(0, 0, 0))
    draw.text((6, 20), f"dice={result.dice:.4f} iou={result.iou:.4f}", fill=(0, 0, 0))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def evaluate() -> list[EvalResult]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = DemoBrainTumorDataset(DATASET_ROOT / "exam_samples", image_size=DEFAULT_IMAGE_SIZE, augment=False)
    model = load_model(device)
    results: list[EvalResult] = []

    for index in range(len(dataset)):
        image_tensor, mask_tensor = dataset[index]
        image_path = dataset.image_paths[index]
        mask_path = dataset.mask_dir / image_path.name

        with torch.no_grad():
            prediction = model(image_tensor.unsqueeze(0).to(device)).cpu()

        dice, iou = segmentation_metrics(prediction, mask_tensor.unsqueeze(0), threshold=THRESHOLD)
        probability = prediction[0, 0].numpy()
        pred_mask = probability >= THRESHOLD
        target_mask = mask_tensor[0].numpy() >= 0.5

        results.append(
            EvalResult(
                image_path=image_path,
                mask_path=mask_path,
                dice=dice,
                iou=iou,
                max_probability=float(probability.max()),
                mean_probability=float(probability.mean()),
                prediction_area=float(pred_mask.mean()),
                target_area=float(target_mask.mean()),
            )
        )

    return results


def write_metrics(results: list[EvalResult]) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    metrics_path = OUTPUT_DIR / "exam_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        fieldnames = [
            "image_path",
            "mask_path",
            "dice",
            "iou",
            "max_probability",
            "mean_probability",
            "prediction_area",
            "target_area",
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "image_path": _relative(result.image_path),
                    "mask_path": _relative(result.mask_path),
                    "dice": f"{result.dice:.6f}",
                    "iou": f"{result.iou:.6f}",
                    "max_probability": f"{result.max_probability:.6f}",
                    "mean_probability": f"{result.mean_probability:.6f}",
                    "prediction_area": f"{result.prediction_area:.6f}",
                    "target_area": f"{result.target_area:.6f}",
                }
            )


def save_ranked_visuals(results: list[EvalResult]) -> None:
    positive_results = [result for result in results if result.target_area > 0]
    ranked_source = positive_results if positive_results else results
    best = sorted(ranked_source, key=lambda item: item.dice, reverse=True)[:10]
    worst = sorted(ranked_source, key=lambda item: item.dice)[:10]

    for rank, result in enumerate(best, start=1):
        save_visual(result, OUTPUT_DIR / "positive_best_10" / f"best_{rank:02d}_{result.image_path.stem}.png")
    for rank, result in enumerate(worst, start=1):
        save_visual(result, OUTPUT_DIR / "positive_worst_10" / f"worst_{rank:02d}_{result.image_path.stem}.png")


def main() -> None:
    results = evaluate()
    if not results:
        raise RuntimeError("exam_samples 为空，无法评估。")

    write_metrics(results)
    save_ranked_visuals(results)

    dice_values = np.asarray([result.dice for result in results], dtype=np.float32)
    iou_values = np.asarray([result.iou for result in results], dtype=np.float32)
    pred_area = np.asarray([result.prediction_area for result in results], dtype=np.float32)
    target_area = np.asarray([result.target_area for result in results], dtype=np.float32)

    print(f"exam_samples={len(results)}")
    print(f"mean_dice={dice_values.mean():.6f}")
    print(f"mean_iou={iou_values.mean():.6f}")
    print(f"median_dice={np.median(dice_values):.6f}")
    print(f"mean_prediction_area={pred_area.mean():.6f}")
    print(f"mean_target_area={target_area.mean():.6f}")
    print(f"outputs={OUTPUT_DIR}")


if __name__ == "__main__":
    main()
