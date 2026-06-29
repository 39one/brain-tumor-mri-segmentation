from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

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
ProgressCallback = Callable[[float, str], None]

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


@dataclass
class EvalGroupSummary:
    key: str
    label: str
    sample_count: int
    mean_dice: float
    mean_iou: float


@dataclass
class ExamEvaluationSummary:
    model_key: str
    model_name: str
    checkpoint_path: Path
    threshold: float
    evaluated_at: str
    metrics_path: Path
    output_dir: Path
    groups: tuple[EvalGroupSummary, EvalGroupSummary, EvalGroupSummary]
    best_visuals: list[Path]
    worst_visuals: list[Path]

    @property
    def total_samples(self) -> int:
        return self.groups[0].sample_count

    @property
    def positive_samples(self) -> int:
        return self.groups[1].sample_count

    @property
    def negative_samples(self) -> int:
        return self.groups[2].sample_count


def _notify(progress_callback: ProgressCallback | None, value: float, description: str) -> None:
    if progress_callback is not None:
        progress_callback(float(np.clip(value, 0.0, 1.0)), description)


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


def save_visual(
    result: EvalResult,
    output_path: Path,
    model_key: str,
    device: torch.device,
    threshold: float = THRESHOLD,
    model: torch.nn.Module | None = None,
) -> None:
    image = Image.open(result.image_path).convert("L").resize(
        (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE), Image.Resampling.BILINEAR
    )
    mask = Image.open(result.mask_path).convert("L").resize(
        (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE), Image.Resampling.NEAREST
    )
    if model is None:
        model = load_model(model_key, device)
    image_tensor = preprocess_image(image, model_key).unsqueeze(0).to(device)
    with torch.no_grad():
        probability = probability_from_output(model(image_tensor), model_key)[0, 0].detach().cpu().numpy()

    pred_arr = probability >= threshold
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


def evaluate(
    model_key: str,
    threshold: float = THRESHOLD,
    progress_callback: ProgressCallback | None = None,
) -> list[EvalResult]:
    if model_key not in MODEL_CONFIGS:
        raise ValueError(f"未知评估模型：{model_key}")

    threshold = float(np.clip(threshold, 0.01, 0.99))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exam_root = DATASET_ROOT / "exam_samples"
    if not exam_root.exists():
        raise FileNotFoundError(f"未找到 exam 数据集：{exam_root}")

    dataset = DemoBrainTumorDataset(exam_root, image_size=DEFAULT_IMAGE_SIZE, augment=False)
    model = load_model(model_key, device)
    results: list[EvalResult] = []
    total = len(dataset.image_paths)
    if total == 0:
        raise RuntimeError("exam_samples 为空，无法评估。")

    for index, image_path in enumerate(dataset.image_paths, start=1):
        mask_path = dataset.mask_dir / image_path.name
        image = Image.open(image_path).convert("L")
        mask = Image.open(mask_path).convert("L").resize(
            (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE), Image.Resampling.NEAREST
        )
        image_tensor = preprocess_image(image, model_key).unsqueeze(0).to(device)
        mask_tensor = (TF.to_tensor(mask) > 0.5).float().unsqueeze(0)

        with torch.no_grad():
            probability = probability_from_output(model(image_tensor), model_key).cpu()

        dice, iou = segmentation_metrics(probability, mask_tensor, threshold=threshold)
        probability_arr = probability[0, 0].numpy()
        pred_mask = probability_arr >= threshold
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
        _notify(progress_callback, 0.05 + 0.70 * index / total, f"正在评估 exam 样本：{index}/{total}")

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


def save_ranked_visuals(
    results: list[EvalResult],
    output_dir: Path,
    model_key: str,
    device: torch.device,
    threshold: float = THRESHOLD,
    progress_callback: ProgressCallback | None = None,
) -> tuple[list[Path], list[Path]]:
    positive_results = [result for result in results if result.target_area > 0]
    ranked_source = positive_results if positive_results else results
    best = sorted(ranked_source, key=lambda item: item.dice, reverse=True)[:10]
    worst = sorted(ranked_source, key=lambda item: item.dice)[:10]

    model = load_model(model_key, device)
    best_paths: list[Path] = []
    worst_paths: list[Path] = []
    total_visuals = max(1, len(best) + len(worst))
    completed = 0

    for rank, result in enumerate(best, start=1):
        output_path = output_dir / "positive_best_10" / f"best_{rank:02d}_{result.image_path.stem}.png"
        save_visual(result, output_path, model_key, device, threshold=threshold, model=model)
        best_paths.append(output_path)
        completed += 1
        _notify(progress_callback, 0.80 + 0.18 * completed / total_visuals, f"正在生成评估可视化：{completed}/{total_visuals}")
    for rank, result in enumerate(worst, start=1):
        output_path = output_dir / "positive_worst_10" / f"worst_{rank:02d}_{result.image_path.stem}.png"
        save_visual(result, output_path, model_key, device, threshold=threshold, model=model)
        worst_paths.append(output_path)
        completed += 1
        _notify(progress_callback, 0.80 + 0.18 * completed / total_visuals, f"正在生成评估可视化：{completed}/{total_visuals}")

    return best_paths, worst_paths


def _resolve_recorded_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else BASE_DIR / path


def read_metrics(results_path: Path) -> list[EvalResult]:
    if not results_path.exists():
        raise FileNotFoundError(f"未找到最近评估结果：{results_path}。请点击“重新运行完整评估”。")

    results: list[EvalResult] = []
    with results_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            results.append(
                EvalResult(
                    image_path=_resolve_recorded_path(row["image_path"]),
                    mask_path=_resolve_recorded_path(row["mask_path"]),
                    dice=float(row["dice"]),
                    iou=float(row["iou"]),
                    max_probability=float(row["max_probability"]),
                    mean_probability=float(row["mean_probability"]),
                    prediction_area=float(row["prediction_area"]),
                    target_area=float(row["target_area"]),
                )
            )
    if not results:
        raise RuntimeError(f"评估结果为空：{results_path}")
    return results


def group_summary(results: list[EvalResult], key: str) -> EvalGroupSummary:
    labels = {"all": "全部样本", "positive": "Positive", "negative": "Negative"}
    if key not in labels:
        raise ValueError(f"未知数据分组：{key}")

    subset = results if key == "all" else [
        result for result in results if (result.target_area > 0) == (key == "positive")
    ]
    if not subset:
        return EvalGroupSummary(key, labels[key], 0, 0.0, 0.0)
    return EvalGroupSummary(
        key=key,
        label=labels[key],
        sample_count=len(subset),
        mean_dice=float(np.mean([result.dice for result in subset])),
        mean_iou=float(np.mean([result.iou for result in subset])),
    )


def _existing_visuals(output_dir: Path, folder: str) -> list[Path]:
    return sorted((output_dir / folder).glob("*.png"))[:10]


def load_evaluation_summary(model_key: str) -> ExamEvaluationSummary:
    if model_key not in MODEL_CONFIGS:
        raise ValueError(f"未知评估模型：{model_key}")

    config = MODEL_CONFIGS[model_key]
    output_dir = config["output_dir"]
    metrics_path = output_dir / "exam_metrics.csv"
    metadata_path = output_dir / "evaluation_metadata.json"
    results = read_metrics(metrics_path)
    metadata: dict = {}
    if metadata_path.exists():
        with metadata_path.open(encoding="utf-8") as file:
            metadata = json.load(file)

    threshold = float(metadata.get("threshold", THRESHOLD))
    evaluated_at = metadata.get("evaluated_at") or datetime.fromtimestamp(
        metrics_path.stat().st_mtime
    ).astimezone().isoformat(timespec="seconds")

    def metadata_visuals(key: str, fallback_folder: str) -> list[Path]:
        paths = [_resolve_recorded_path(value) for value in metadata.get(key, [])]
        existing = [path for path in paths if path.exists()]
        return existing[:10] if existing else _existing_visuals(output_dir, fallback_folder)

    return ExamEvaluationSummary(
        model_key=model_key,
        model_name=config["display_name"],
        checkpoint_path=config["checkpoint"],
        threshold=threshold,
        evaluated_at=evaluated_at,
        metrics_path=metrics_path,
        output_dir=output_dir,
        groups=(
            group_summary(results, "all"),
            group_summary(results, "positive"),
            group_summary(results, "negative"),
        ),
        best_visuals=metadata_visuals("best_visuals", "positive_best_10"),
        worst_visuals=metadata_visuals("worst_visuals", "positive_worst_10"),
    )


def write_evaluation_metadata(
    model_key: str,
    threshold: float,
    best_visuals: list[Path],
    worst_visuals: list[Path],
) -> None:
    output_dir = MODEL_CONFIGS[model_key]["output_dir"]
    metadata = {
        "model_key": model_key,
        "model_name": MODEL_CONFIGS[model_key]["display_name"],
        "checkpoint": _relative(MODEL_CONFIGS[model_key]["checkpoint"]),
        "threshold": threshold,
        "evaluated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "best_visuals": [_relative(path) for path in best_visuals],
        "worst_visuals": [_relative(path) for path in worst_visuals],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "evaluation_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)


def run_exam_evaluation(
    model_key: str,
    threshold: float = THRESHOLD,
    progress_callback: ProgressCallback | None = None,
) -> ExamEvaluationSummary:
    if model_key not in MODEL_CONFIGS:
        raise ValueError(f"未知评估模型：{model_key}")
    threshold = float(np.clip(threshold, 0.01, 0.99))
    output_dir = MODEL_CONFIGS[model_key]["output_dir"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _notify(progress_callback, 0.01, "正在加载模型和 exam 数据集")
    results = evaluate(model_key, threshold=threshold, progress_callback=progress_callback)
    write_metrics(results, output_dir)
    _notify(progress_callback, 0.78, "评估完成，正在生成 best/worst 可视化")
    best_visuals, worst_visuals = save_ranked_visuals(
        results,
        output_dir,
        model_key,
        device,
        threshold=threshold,
        progress_callback=progress_callback,
    )
    write_evaluation_metadata(model_key, threshold, best_visuals, worst_visuals)
    _notify(progress_callback, 1.0, "Exam 整体评估完成")
    return load_evaluation_summary(model_key)


def summarize(results: list[EvalResult], label: str) -> None:
    summary = group_summary(results, label)
    if not summary.sample_count:
        print(f"{label}_samples=0")
        return
    print(f"{label}_samples={summary.sample_count}")
    print(f"{label}_mean_dice={summary.mean_dice:.6f}")
    print(f"{label}_mean_iou={summary.mean_iou:.6f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained demo models on exam_samples.")
    parser.add_argument("--model", choices=sorted(MODEL_CONFIGS), default="simple")
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_exam_evaluation(args.model, threshold=args.threshold)
    results = read_metrics(summary.metrics_path)
    print(f"model={summary.model_name}")
    print(f"threshold={summary.threshold:.2f}")
    summarize(results, "all")
    summarize(results, "positive")
    summarize(results, "negative")
    print(f"outputs={summary.output_dir}")


if __name__ == "__main__":
    main()
