from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from os import PathLike
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
from PIL import Image, ImageFilter, UnidentifiedImageError
from torchvision import transforms as T

from unet_model import SimpleUNet

try:
    import segmentation_models_pytorch as smp
except ImportError:  # pragma: no cover - handled at runtime for clearer UI errors.
    smp = None


BASE_DIR = Path(__file__).resolve().parent
IMAGE_SIZE = (128, 128)
ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


@dataclass(frozen=True)
class ModelConfig:
    display_name: str
    weight_file: str
    architecture: str
    description: str


MODEL_REGISTRY: Dict[str, ModelConfig] = {
    "ResNet34 U-Net（推荐）": ModelConfig(
        display_name="ResNet34 U-Net（推荐）",
        weight_file="extreme_brain_ResNet34unet.pth",
        architecture="resnet34_unet",
        description="使用 ResNet34 编码器训练的 3 通道 MRI 肿瘤分割模型。",
    ),
    "Simple U-Net（真实数据）": ModelConfig(
        display_name="Simple U-Net（真实数据）",
        weight_file="real_brain_unet.pth",
        architecture="simple_unet",
        description="基于真实 MRI 图像及其配对掩膜训练的轻量级 1 通道 U-Net 基线模型。",
    ),
    "Simple U-Net（增强数据）": ModelConfig(
        display_name="Simple U-Net（增强数据）",
        weight_file="extreme_brain_unet.pth",
        architecture="simple_unet",
        description="使用增强训练数据得到的轻量级 1 通道 U-Net 模型。",
    ),
    "Simple U-Net（本次训练）": ModelConfig(
        display_name="Simple U-Net（本次训练）",
        weight_file="checkpoints/best_demo_unet.pth",
        architecture="simple_unet",
        description="使用 demo_datasets/train_samples 和 val_samples 新训练的轻量级 U-Net 模型。",
    ),
}


def _model_weight_path(config: ModelConfig) -> Path:
    return BASE_DIR / config.weight_file


def available_models() -> list[str]:
    models = []
    for name, config in MODEL_REGISTRY.items():
        if config.architecture == "resnet34_unet" and smp is None:
            continue
        if not _model_weight_path(config).exists():
            continue
        models.append(name)
    return models


def default_model_name() -> str:
    models = available_models()
    if not models:
        raise RuntimeError("当前环境中没有可用的支持模型。")
    return models[0]


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _safe_torch_load(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


@lru_cache(maxsize=3)
def load_model(model_name: str) -> Tuple[torch.nn.Module, ModelConfig, torch.device]:
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"未知模型：{model_name}")

    config = MODEL_REGISTRY[model_name]
    weight_path = _model_weight_path(config)
    if not weight_path.exists():
        raise FileNotFoundError(f"未找到模型权重文件：{weight_path.name}")

    device = get_device()
    if config.architecture == "resnet34_unet":
        if smp is None:
            raise RuntimeError(
                "当前环境未安装 segmentation-models-pytorch。"
                "请先安装项目依赖后再运行网页演示。"
            )
        model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=1,
        )
    elif config.architecture == "simple_unet":
        model = SimpleUNet()
    else:
        raise ValueError(f"不支持的模型结构：{config.architecture}")

    state_dict = _safe_torch_load(weight_path, device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, config, device


def _preprocess(image: Image.Image, architecture: str) -> torch.Tensor:
    if architecture == "resnet34_unet":
        transform = T.Compose(
            [
                T.Resize(IMAGE_SIZE),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        return transform(image.convert("RGB")).unsqueeze(0)

    transform = T.Compose([T.Resize(IMAGE_SIZE), T.ToTensor()])
    return transform(image.convert("L")).unsqueeze(0)


def _probability_from_output(output: torch.Tensor, architecture: str) -> np.ndarray:
    if architecture == "resnet34_unet":
        prob = torch.sigmoid(output)
    else:
        prob = output
    return prob[0, 0].detach().cpu().numpy()


def _normalize_for_display(image: Image.Image) -> Image.Image:
    arr = np.asarray(image.convert("RGB")).astype(np.float32)
    min_value = arr.min()
    max_value = arr.max()
    if max_value > min_value:
        arr = (arr - min_value) / (max_value - min_value) * 255.0
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _image_from_array(array: np.ndarray) -> Image.Image:
    arr = np.asarray(array)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        if arr.size and arr.max() <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _path_from_upload(upload: Any) -> Path | None:
    if isinstance(upload, (str, Path, PathLike)):
        return Path(upload)
    if isinstance(upload, dict):
        for key in ("path", "name"):
            value = upload.get(key)
            if value:
                return Path(value)
    for attr in ("path", "name"):
        value = getattr(upload, attr, None)
        if value:
            return Path(value)
    return None


def load_mri_image(image_input: Any) -> Image.Image:
    if image_input is None:
        raise ValueError("请先上传一张 MRI 图像。")

    if isinstance(image_input, Image.Image):
        return image_input.copy()

    if isinstance(image_input, np.ndarray):
        return _image_from_array(image_input)

    image_path = _path_from_upload(image_input)
    if image_path is None:
        raise ValueError("图像读取失败，请确认文件格式是否为 png、jpg、jpeg、tif 或 tiff。")

    if image_path.suffix.lower() and image_path.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError("图像读取失败，请确认文件格式是否为 png、jpg、jpeg、tif 或 tiff。")

    try:
        with Image.open(image_path) as image:
            return image.copy()
    except (FileNotFoundError, UnidentifiedImageError, OSError) as exc:
        raise ValueError("图像读取失败，请确认文件格式是否为 png、jpg、jpeg、tif 或 tiff。") from exc


def make_preview_image(image_input: Any) -> Image.Image:
    return _normalize_for_display(load_mri_image(image_input).convert("RGB"))


def _make_mask(probability: np.ndarray, size: tuple[int, int], threshold: float) -> Image.Image:
    mask = (probability >= threshold).astype(np.uint8) * 255
    return Image.fromarray(mask, mode="L").resize(size, Image.Resampling.NEAREST)


def _make_heatmap(probability: np.ndarray, size: tuple[int, int]) -> Image.Image:
    heat = np.clip(probability, 0.0, 1.0)
    red = np.clip(2.0 * heat, 0, 1)
    green = np.clip(2.0 * (1.0 - np.abs(heat - 0.5) * 2.0), 0, 1)
    blue = np.clip(2.0 * (1.0 - heat), 0, 1)
    color = np.stack([red, green, blue], axis=-1)
    heatmap = Image.fromarray((color * 255).astype(np.uint8), mode="RGB")
    return heatmap.resize(size, Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=0.6))


def _make_overlay(original: Image.Image, mask: Image.Image, heatmap: Image.Image) -> Image.Image:
    base = _normalize_for_display(original)
    base_arr = np.asarray(base).astype(np.float32)
    heat_arr = np.asarray(heatmap).astype(np.float32)
    mask_arr = np.asarray(mask) > 0

    overlay = base_arr.copy()
    overlay[mask_arr] = base_arr[mask_arr] * 0.45 + heat_arr[mask_arr] * 0.55
    return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))


def predict_mri(image: Any, model_name: str, threshold: float = 0.5) -> dict:
    threshold = float(np.clip(threshold, 0.01, 0.99))
    original = load_mri_image(image).convert("RGB")
    model, config, device = load_model(model_name)
    tensor = _preprocess(original, config.architecture).to(device)

    with torch.no_grad():
        output = model(tensor)
        probability = _probability_from_output(output, config.architecture)

    mask = _make_mask(probability, original.size, threshold)
    heatmap = _make_heatmap(probability, original.size)
    overlay = _make_overlay(original, mask, heatmap)

    prob_resized = np.asarray(
        Image.fromarray((probability * 255).astype(np.uint8), mode="L").resize(
            original.size, Image.Resampling.BILINEAR
        )
    ).astype(np.float32) / 255.0
    mask_bool = np.asarray(mask) > 0
    area_ratio = float(mask_bool.mean())
    max_probability = float(prob_resized.max())
    mean_probability = float(prob_resized[mask_bool].mean()) if mask_bool.any() else 0.0
    status = "检测到疑似肿瘤区域" if area_ratio > 0 else "未检测到明显肿瘤区域"

    return {
        "original": _normalize_for_display(original),
        "mask": mask,
        "heatmap": heatmap,
        "overlay": overlay,
        "status": status,
        "area_ratio": area_ratio,
        "max_probability": max_probability,
        "mean_probability": mean_probability,
        "model": config.display_name,
        "model_description": config.description,
        "threshold": threshold,
        "device": str(device),
    }
