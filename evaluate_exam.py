from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps, ImageDraw
from torchvision import transforms as T
from torchvision.transforms import functional as TF

from train_demo_unet import DEFAULT_IMAGE_SIZE, DemoBrainTumorDataset, segmentation_metrics
from unet_model import SimpleUNet

try:
    import segmentation_models_pytorch as smp
except ImportError:
    smp = None


BASE_DIR = Path(__file__).resolve().parent
DATASET_ROOT = BASE_DIR / "demo_datasets"
OUTPUT_ROOT = BASE_DIR / "evaluation_outputs"
THRESHOLD = 0.5
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

MODEL_CONFIGS = {
    "simple": {
        "display_name": "Simple U-Net（本次训练）",
        "checkpoint": BASE_DIR / "checkpoints" / "best_demo_unet.pth",
        "architecture": "simple_unet",
        "output_dir": OUTPUT_ROOT / "simple_unet",
    },
    "resnet34": {
        "display_name": "ResNet34 U-Net（本次训练）",
        "checkpoint": BASE_DIR / "checkpoints" / "best_demo_resnet34_unet.pth",
        "architecture": "resnet34_unet",
        "output_dir": OUTPUT_ROOT / "resnet34_unet",
    },
}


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


def load_model(model_key: str, device: torch.device) -> torch.nn.Module:
    config = MODEL_CONFIGS[model_key]
    checkpoint = config["checkpoint"]
    if not checkpoint.exists():
        raise FileNotFoundError(f"未找到模型权重：{checkpoint}")

    if config["architecture"] == "simple_unet":
        model = SimpleUNet().to(device)
    elif config["architecture"] == "resnet34_unet":
        if smp is None:
            raise RuntimeError("请先安装 segmentation-models-pytorch 后再评估 ResNet34 U-Net。")
        model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=1,
        ).to(device)
    else:
        raise ValueError(f"未知模型结构：{config['architecture']}")

    model.load_state_dict(_safe_torch_load(checkpoint, device))
    model.eval()
    return model


def _relative(path: Path) -> str:
    try:
        return path.relative_to(BASE_DIR).as_posix()
    except ValueError:
        return path.as_posix()


def preprocess_image(image: Image.Image, model_key: str, image_size: int = DEFAULT_IMAGE_SIZE) -> torch.Tensor:
    architecture = MODEL_CONFIGS[model_key]["architecture"]
    if architecture == "resnet34_unet":
        transform = T.Compose(
            [
                T.Resize((image_size, image_size)),
                T.ToTensor(),
                T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
        return transform(image.convert("RGB"))

    image = ImageOps.autocontrast(image.convert("L")).resize(
        (image_size, image_size), Image.Resampling.BILINEAR
    )
    return TF.to_tensor(image)


def probability_from_output(output: torch.Tensor, model_key: str) -> torch.Tensor:
    architecture = MODEL_CONFIGS[model_key]["architecture"]
    if architecture == "resnet34_unet":
        return torch.sigmoid(output)
    return output


def _make_overlay(base: Image.Image, mask_arr: np.ndarray, color: tuple[int, int, int]) -> Image.Image:
    base_rgb = ImageOps.autocontrast(base.convert("L")).convert("RGB")
    arr = np.asarray(base_rgb).astype(np.float32)
    arr[mask_arr] = arr[mask_arr] * 0.35 + np.asarray(color, dtype=np.float32) * 0.65
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def save_visual(result: EvalResult, output_path: Path, model_key: str, device: torch.device) -> None:
    image = Image.open(result.image_path).convert("L").resize(
        (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE), Image.Resampling.BILINEAR
    )
    mask = Image.open(result.mask_path).convert("L").resize(
        (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE), Image.Resampling.NEAREST
    )
    model = load_model(model_key, device)
    image_tensor = preprocess_image(image, model_key).unsqueeze(0).to(device)
    with torch.no_grad():
        probability = probability_from_output(model(image_tensor), model_key)[0, 0].detach().cpu().numpy()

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


def evaluate(model_key: str) -> list[EvalResult]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = DemoBrainTumorDataset(DATASET_ROOT / "exam_samples", image_size=DEFAULT_IMAGE_SIZE, augment=False)
    model = load_model(model_key, device)
    results: list[EvalResult] = []

    for image_path in dataset.image_paths:
        mask_path = dataset.mask_dir / image_path.name
        image = Image.open(image_path).convert("L")
        mask = Image.open(mask_path).convert("L").resize(
            (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE), Image.Resampling.NEAREST
        )
        image_tensor = preprocess_image(image, model_key).unsqueeze(0).to(device)
        mask_tensor = (TF.to_tensor(mask) > 0.5).float().unsqueeze(0)

        with torch.no_grad():
            probability = probability_from_output(model(image_tensor), model_key).cpu()

        dice, iou = segmentation_metrics(probability, mask_tensor, threshold=THRESHOLD)
        probability_arr = probability[0, 0].numpy()
        pred_mask = probability_arr >= THRESHOLD
        target_mask = mask_tensor[0, 0].numpy() >= 0.5

        results.append(
            EvalResult(
                image_path=image_path,
                mask_path=mask_path,
                dice=dice,
                iou=iou,
                max_probability=float(probability_arr.max()),
                mean_probability=float(probability_arr.mean()),
                prediction_area=float(pred_mask.mean()),
                target_area=float(target_mask.mean()),
            )
        )

    return results


def write_metrics(results: list[EvalResult], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "exam_metrics.csv"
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


def save_ranked_visuals(results: list[EvalResult], output_dir: Path, model_key: str, device: torch.device) -> None:
    positive_results = [result for result in results if result.target_area > 0]
    ranked_source = positive_results if positive_results else results
    best = sorted(ranked_source, key=lambda item: item.dice, reverse=True)[:10]
    worst = sorted(ranked_source, key=lambda item: item.dice)[:10]

    for rank, result in enumerate(best, start=1):
        save_visual(result, output_dir / "positive_best_10" / f"best_{rank:02d}_{result.image_path.stem}.png", model_key, device)
    for rank, result in enumerate(worst, start=1):
        save_visual(result, output_dir / "positive_worst_10" / f"worst_{rank:02d}_{result.image_path.stem}.png", model_key, device)


def summarize(results: list[EvalResult], label: str) -> None:
    subset = results if label == "all" else [
        result for result in results if (result.target_area > 0) == (label == "positive")
    ]
    if not subset:
        print(f"{label}_samples=0")
        return
    dice = np.asarray([result.dice for result in subset], dtype=np.float32)
    iou = np.asarray([result.iou for result in subset], dtype=np.float32)
    print(f"{label}_samples={len(subset)}")
    print(f"{label}_mean_dice={dice.mean():.6f}")
    print(f"{label}_mean_iou={iou.mean():.6f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained demo models on exam_samples.")
    parser.add_argument("--model", choices=sorted(MODEL_CONFIGS), default="simple")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = MODEL_CONFIGS[args.model]["output_dir"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = evaluate(args.model)
    if not results:
        raise RuntimeError("exam_samples 为空，无法评估。")

    write_metrics(results, output_dir)
    save_ranked_visuals(results, output_dir, args.model, device)

    print(f"model={MODEL_CONFIGS[args.model]['display_name']}")
    summarize(results, "all")
    summarize(results, "positive")
    summarize(results, "negative")
    print(f"outputs={output_dir}")


if __name__ == "__main__":
    main()
