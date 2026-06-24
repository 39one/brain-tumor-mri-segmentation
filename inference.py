from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from PIL import Image, ImageFilter
from torchvision import transforms as T

from unet_model import SimpleUNet

try:
    import segmentation_models_pytorch as smp
except ImportError:  # pragma: no cover - handled at runtime for clearer UI errors.
    smp = None


BASE_DIR = Path(__file__).resolve().parent
IMAGE_SIZE = (128, 128)


@dataclass(frozen=True)
class ModelConfig:
    display_name: str
    weight_file: str
    architecture: str
    description: str


MODEL_REGISTRY: Dict[str, ModelConfig] = {
    "ResNet34 U-Net (recommended)": ModelConfig(
        display_name="ResNet34 U-Net (recommended)",
        weight_file="extreme_brain_ResNet34unet.pth",
        architecture="resnet34_unet",
        description="3-channel MRI segmentation model trained with a ResNet34 encoder.",
    ),
    "Simple U-Net - real data": ModelConfig(
        display_name="Simple U-Net - real data",
        weight_file="real_brain_unet.pth",
        architecture="simple_unet",
        description="Lightweight 1-channel U-Net baseline trained on paired MRI masks.",
    ),
    "Simple U-Net - extreme": ModelConfig(
        display_name="Simple U-Net - extreme",
        weight_file="extreme_brain_unet.pth",
        architecture="simple_unet",
        description="Lightweight 1-channel U-Net variant from the extended training run.",
    ),
}


def available_models() -> list[str]:
    models = []
    for name, config in MODEL_REGISTRY.items():
        if config.architecture == "resnet34_unet" and smp is None:
            continue
        models.append(name)
    return models


def default_model_name() -> str:
    models = available_models()
    if not models:
        raise RuntimeError("No supported model is available in the current environment.")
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
        raise ValueError(f"Unknown model: {model_name}")

    config = MODEL_REGISTRY[model_name]
    weight_path = BASE_DIR / config.weight_file
    if not weight_path.exists():
        raise FileNotFoundError(f"Model weight file not found: {weight_path.name}")

    device = get_device()
    if config.architecture == "resnet34_unet":
        if smp is None:
            raise RuntimeError(
                "segmentation-models-pytorch is not installed. "
                "Install dependencies from requirements.txt before running the web demo."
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
        raise ValueError(f"Unsupported architecture: {config.architecture}")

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


def predict_mri(image: Image.Image, model_name: str, threshold: float = 0.5) -> dict:
    if image is None:
        raise ValueError("Please upload an MRI image before running inference.")

    threshold = float(np.clip(threshold, 0.01, 0.99))
    original = image.convert("RGB")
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
    status = "Suspicious tumor region detected" if area_ratio > 0 else "No region above threshold"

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
