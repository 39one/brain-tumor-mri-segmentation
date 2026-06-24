from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


BASE_DIR = Path(__file__).resolve().parent
SOURCE_ROOT = BASE_DIR / "brain_tumor_dataset"
OUTPUT_ROOT = BASE_DIR / "demo_datasets"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
RANDOM_SEED = 20260624


@dataclass(frozen=True)
class ImageRecord:
    source_path: Path
    width: int
    height: int
    has_mask: bool
    mask_area_ratio: float
    contrast: float
    score: float


def _relative(path: Path) -> str:
    try:
        return path.relative_to(BASE_DIR).as_posix()
    except ValueError:
        return path.as_posix()


def _is_source_image(path: Path) -> bool:
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        return False
    if ".cache" in path.parts:
        return False
    return "_mask" not in path.stem.lower()


def _find_mask_path(image_path: Path) -> Path | None:
    candidates = [image_path.with_name(f"{image_path.stem}_mask{image_path.suffix}")]
    candidates.extend(image_path.with_name(f"{image_path.stem}_mask{ext}") for ext in IMAGE_EXTENSIONS)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _mask_area_ratio(mask_path: Path | None) -> float:
    if mask_path is None:
        return 0.0
    try:
        with Image.open(mask_path) as image:
            mask = np.asarray(image)
    except (UnidentifiedImageError, OSError):
        return 0.0
    return float((mask > 0).mean())


def _read_image_record(path: Path) -> ImageRecord | None:
    try:
        with Image.open(path) as image:
            gray = image.convert("L")
            width, height = gray.size
            arr = np.asarray(gray).astype(np.float32)
    except (UnidentifiedImageError, OSError):
        return None

    mask_path = _find_mask_path(path)
    mask_ratio = _mask_area_ratio(mask_path)
    contrast = float(arr.std())
    has_mask = mask_path is not None and mask_ratio > 0.0
    score = (1000.0 if has_mask else 0.0) + mask_ratio * 10000.0 + contrast
    return ImageRecord(
        source_path=path,
        width=width,
        height=height,
        has_mask=has_mask,
        mask_area_ratio=mask_ratio,
        contrast=contrast,
        score=score,
    )


def collect_records() -> list[ImageRecord]:
    records = []
    for path in sorted(SOURCE_ROOT.rglob("*")):
        if not path.is_file() or not _is_source_image(path):
            continue
        record = _read_image_record(path)
        if record is not None:
            records.append(record)
    return records


def split_records(records: list[ImageRecord]) -> dict[str, list[ImageRecord]]:
    if not records:
        return {"test": [], "exam": [], "realworld": []}

    total = len(records)
    realworld_count = max(1, round(total * 0.2))
    exam_count = max(1, round(total * 0.2)) if total >= 3 else 0

    realworld = sorted(records, key=lambda item: (-item.score, _relative(item.source_path)))[:realworld_count]
    realworld_sources = {record.source_path for record in realworld}
    remaining = [record for record in records if record.source_path not in realworld_sources]

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(remaining)

    exam = remaining[:exam_count]
    test = remaining[exam_count:]
    return {"test": test, "exam": exam, "realworld": realworld}


def save_png(source_path: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source_path) as image:
        display_image = ImageOps.autocontrast(image.convert("L")).convert("RGB")
        display_image.save(output_path)


def write_readme(split_counts: dict[str, int]) -> None:
    readme = f"""# Demo Datasets

该目录由 `python prepare_demo_datasets.py` 生成。脚本只读取 `brain_tumor_dataset` 原始数据，并将可用 MRI 切片复制/转换为 PNG，不会移动或删除原始数据。

## 目录说明

- `test_samples/`：测试数据集，用于开发时自测网页、推理流程、上传预览、模型输出是否正常。
- `exam_samples/`：考试数据集，也可以理解为面试盲测数据集。用于模拟面试官临时抽图测试，平时不要拿来调页面效果。
- `realworld_samples/`：实战演示数据集，用于录屏、简历展示和正式演示。脚本会优先选择 mask 区域更明显、图像对比度更适合展示的样例。

## 当前数量

- test_samples：{split_counts.get("test", 0)}
- exam_samples：{split_counts.get("exam", 0)}
- realworld_samples：{split_counts.get("realworld", 0)}

## 重要说明

该划分主要用于项目演示、功能测试和面试盲测流程，不代表严格医学模型评估。如果当前模型已经使用 `brain_tumor_dataset` 训练过，`exam_samples` 也不能被宣称为严格意义上的独立测试集。

网页 Demo 默认优先使用 `realworld_samples/` 中前 3-6 张 PNG 作为“演示样例 MRI 切片”。
"""
    (OUTPUT_ROOT / "README.md").write_text(readme, encoding="utf-8")


def write_manifest(rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "split",
        "output_path",
        "original_path",
        "original_filename",
        "width",
        "height",
        "has_mask",
        "note",
    ]
    with (OUTPUT_ROOT / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def prepare_demo_datasets() -> dict[str, int]:
    if not SOURCE_ROOT.exists():
        raise FileNotFoundError(f"未找到原始数据目录：{SOURCE_ROOT}")

    OUTPUT_ROOT.mkdir(exist_ok=True)
    records = collect_records()
    splits = split_records(records)
    manifest_rows: list[dict[str, object]] = []
    split_counts = {name: len(items) for name, items in splits.items()}

    for split, items in splits.items():
        split_dir = OUTPUT_ROOT / f"{split}_samples"
        split_dir.mkdir(parents=True, exist_ok=True)
        prefix = split
        for index, record in enumerate(items, start=1):
            output_path = split_dir / f"{prefix}_{index:03d}.png"
            save_png(record.source_path, output_path)
            note = f"mask_area={record.mask_area_ratio:.6f}; contrast={record.contrast:.2f}"
            if split == "realworld":
                note += "; prioritized_for_recording_demo"
            manifest_rows.append(
                {
                    "split": split,
                    "output_path": _relative(output_path),
                    "original_path": _relative(record.source_path),
                    "original_filename": record.source_path.name,
                    "width": record.width,
                    "height": record.height,
                    "has_mask": record.has_mask,
                    "note": note,
                }
            )

    write_manifest(manifest_rows)
    write_readme(split_counts)
    return split_counts


def main() -> None:
    counts = prepare_demo_datasets()
    total = sum(counts.values())
    print(f"已整理 {total} 张 MRI 图片到 {OUTPUT_ROOT.name}/")
    print(f"test_samples: {counts.get('test', 0)}")
    print(f"exam_samples: {counts.get('exam', 0)}")
    print(f"realworld_samples: {counts.get('realworld', 0)}")
    print("已生成 manifest.csv 和 README.md")


if __name__ == "__main__":
    main()
