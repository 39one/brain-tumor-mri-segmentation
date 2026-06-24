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
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "exam": 0.15}


@dataclass(frozen=True)
class PairedRecord:
    image_path: Path
    mask_path: Path
    width: int
    height: int
    has_tumor: bool
    mask_area_ratio: float
    contrast: float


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
    candidates.extend(image_path.with_name(f"{image_path.stem}_mask{ext}") for ext in sorted(IMAGE_EXTENSIONS))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _read_pair(image_path: Path) -> PairedRecord | None:
    mask_path = _find_mask_path(image_path)
    if mask_path is None:
        return None

    try:
        with Image.open(image_path) as image:
            gray = image.convert("L")
            width, height = gray.size
            image_arr = np.asarray(gray).astype(np.float32)
        with Image.open(mask_path) as mask_image:
            mask_arr = np.asarray(mask_image.convert("L"))
    except (UnidentifiedImageError, OSError):
        return None

    mask_area_ratio = float((mask_arr > 0).mean())
    return PairedRecord(
        image_path=image_path,
        mask_path=mask_path,
        width=width,
        height=height,
        has_tumor=mask_area_ratio > 0.0,
        mask_area_ratio=mask_area_ratio,
        contrast=float(image_arr.std()),
    )


def collect_pairs() -> list[PairedRecord]:
    records: list[PairedRecord] = []
    for path in sorted(SOURCE_ROOT.rglob("*")):
        if not path.is_file() or not _is_source_image(path):
            continue
        record = _read_pair(path)
        if record is not None:
            records.append(record)
    return records


def _split_group(records: list[PairedRecord], rng: random.Random) -> dict[str, list[PairedRecord]]:
    shuffled = records[:]
    rng.shuffle(shuffled)
    total = len(shuffled)
    train_count = round(total * SPLIT_RATIOS["train"])
    val_count = round(total * SPLIT_RATIOS["val"])
    train = shuffled[:train_count]
    val = shuffled[train_count : train_count + val_count]
    exam = shuffled[train_count + val_count :]
    return {"train": train, "val": val, "exam": exam}


def split_records(records: list[PairedRecord]) -> dict[str, list[PairedRecord]]:
    rng = random.Random(RANDOM_SEED)
    positive = [record for record in records if record.has_tumor]
    negative = [record for record in records if not record.has_tumor]
    split_positive = _split_group(positive, rng)
    split_negative = _split_group(negative, rng)

    splits = {"train": [], "val": [], "exam": []}
    for split in splits:
        splits[split].extend(split_positive[split])
        splits[split].extend(split_negative[split])
        if split == "exam":
            splits[split].sort(
                key=lambda record: (
                    not record.has_tumor,
                    -record.mask_area_ratio,
                    -record.contrast,
                    _relative(record.image_path),
                )
            )
        else:
            splits[split].sort(key=lambda record: _relative(record.image_path))
    return splits


def save_image_png(source_path: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source_path) as image:
        display_image = ImageOps.autocontrast(image.convert("L")).convert("RGB")
        display_image.save(output_path)


def save_mask_png(source_path: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source_path) as image:
        mask = image.convert("L")
        mask_arr = (np.asarray(mask) > 0).astype(np.uint8) * 255
        Image.fromarray(mask_arr, mode="L").save(output_path)


def write_manifest(rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "split",
        "image_output_path",
        "mask_output_path",
        "original_image_path",
        "original_mask_path",
        "original_filename",
        "width",
        "height",
        "has_mask",
        "has_tumor",
        "mask_area_ratio",
        "note",
    ]
    with (OUTPUT_ROOT / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_readme(split_counts: dict[str, int], tumor_counts: dict[str, int]) -> None:
    readme = f"""# Demo Datasets

该目录由 `python prepare_demo_datasets.py` 生成。脚本只读取 `brain_tumor_dataset` 原始数据，并将 MRI 图像和对应 mask 复制/转换为 PNG，不会移动或删除原始数据。

## 目录结构

```text
demo_datasets/
  train_samples/
    images/
    masks/
  val_samples/
    images/
    masks/
  exam_samples/
    images/
    masks/
  manifest.csv
  README.md
```

## 用途说明

- `train_samples/`：训练集，用于模型参数学习。
- `val_samples/`：验证集，用于训练过程中调参、早停和保存最佳模型。
- `exam_samples/`：考试/盲测集，用于训练完成后的最终测试、面试现场演示和网页样例入口，不参与训练和验证。

## 当前数量

- train_samples：{split_counts.get("train", 0)} 张，其中有肿瘤 mask {tumor_counts.get("train", 0)} 张
- val_samples：{split_counts.get("val", 0)} 张，其中有肿瘤 mask {tumor_counts.get("val", 0)} 张
- exam_samples：{split_counts.get("exam", 0)} 张，其中有肿瘤 mask {tumor_counts.get("exam", 0)} 张

## 重要说明

该划分主要用于项目训练流程、功能测试和面试盲测流程，不代表严格医学模型评估。如果当前模型已经使用 `brain_tumor_dataset` 训练过，`exam_samples` 也不能被宣称为严格意义上的独立测试集。

网页 Demo 默认优先使用 `exam_samples/images/` 中前 3-6 张 PNG 作为“演示样例 MRI 切片”。
"""
    (OUTPUT_ROOT / "README.md").write_text(readme, encoding="utf-8")


def prepare_demo_datasets() -> dict[str, int]:
    if not SOURCE_ROOT.exists():
        raise FileNotFoundError(f"未找到原始数据目录：{SOURCE_ROOT}")

    OUTPUT_ROOT.mkdir(exist_ok=True)
    records = collect_pairs()
    splits = split_records(records)
    manifest_rows: list[dict[str, object]] = []
    split_counts = {split: len(items) for split, items in splits.items()}
    tumor_counts = {split: sum(1 for item in items if item.has_tumor) for split, items in splits.items()}

    for split, items in splits.items():
        image_dir = OUTPUT_ROOT / f"{split}_samples" / "images"
        mask_dir = OUTPUT_ROOT / f"{split}_samples" / "masks"
        image_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        for index, record in enumerate(items, start=1):
            filename = f"{split}_{index:04d}.png"
            image_output_path = image_dir / filename
            mask_output_path = mask_dir / filename
            save_image_png(record.image_path, image_output_path)
            save_mask_png(record.mask_path, mask_output_path)

            manifest_rows.append(
                {
                    "split": split,
                    "image_output_path": _relative(image_output_path),
                    "mask_output_path": _relative(mask_output_path),
                    "original_image_path": _relative(record.image_path),
                    "original_mask_path": _relative(record.mask_path),
                    "original_filename": record.image_path.name,
                    "width": record.width,
                    "height": record.height,
                    "has_mask": True,
                    "has_tumor": record.has_tumor,
                    "mask_area_ratio": f"{record.mask_area_ratio:.6f}",
                    "note": f"contrast={record.contrast:.2f}; seed={RANDOM_SEED}",
                }
            )

    write_manifest(manifest_rows)
    write_readme(split_counts, tumor_counts)
    return split_counts


def main() -> None:
    counts = prepare_demo_datasets()
    total = sum(counts.values())
    print(f"已整理 {total} 对 MRI 图像和 mask 到 {OUTPUT_ROOT.name}/")
    print(f"train_samples: {counts.get('train', 0)}")
    print(f"val_samples: {counts.get('val', 0)}")
    print(f"exam_samples: {counts.get('exam', 0)}")
    print("已生成 manifest.csv 和 README.md")
    print("注意：脚本不会删除旧的 test_samples 或 realworld_samples；如确认不再需要，可手动清理。")


if __name__ == "__main__":
    main()
