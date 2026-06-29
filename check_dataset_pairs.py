from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageDraw


BASE_DIR = Path(__file__).resolve().parent
DATASET_ROOT = BASE_DIR / "demo_datasets"
MANIFEST_PATH = DATASET_ROOT / "manifest.csv"
OUTPUT_DIR = BASE_DIR / "sanity_checks"
SPLITS = ("train", "val", "exam")
RANDOM_SEED = 20260624
SAMPLE_PER_SPLIT = 20


@dataclass
class PairCheck:
    split: str
    image_path: Path
    mask_path: Path
    image_exists: bool
    mask_exists: bool
    same_name: bool
    same_size: bool
    mask_empty: bool
    suspicious_alignment: bool
    note: str


@dataclass
class DatasetCheckSummary:
    total_pairs: int
    split_counts: dict[str, int]
    positive_samples: int
    negative_samples: int
    missing_paths: int
    name_mismatch: int
    size_mismatch: int
    suspicious_alignment: int
    conclusion: str
    conclusion_detail: str
    report_path: Path
    visual_paths: list[Path]


def _relative(path: Path) -> str:
    try:
        return path.relative_to(BASE_DIR).as_posix()
    except ValueError:
        return path.as_posix()


def _read_manifest_rows() -> list[dict[str, str]]:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"未找到 manifest：{MANIFEST_PATH}")
    with MANIFEST_PATH.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _open_gray(path: Path) -> Image.Image:
    return Image.open(path).convert("L")


def _suspicious_alignment(image: Image.Image, mask: Image.Image) -> tuple[bool, str]:
    image_arr = np.asarray(image).astype(np.float32)
    mask_arr = np.asarray(mask) > 0
    if not mask_arr.any():
        return False, "empty_mask"

    threshold = max(5.0, float(np.percentile(image_arr, 5)))
    background_inside_mask = (image_arr[mask_arr] <= threshold).mean()
    ys, xs = np.where(mask_arr)
    touches_border = bool(xs.min() == 0 or ys.min() == 0 or xs.max() == mask_arr.shape[1] - 1 or ys.max() == mask_arr.shape[0] - 1)

    suspicious = bool(background_inside_mask > 0.50 or touches_border)
    note = f"mask_on_dark_background={background_inside_mask:.3f}; touches_border={touches_border}"
    return suspicious, note


def check_pair(split: str, image_path: Path, mask_path: Path) -> PairCheck:
    image_exists = image_path.exists()
    mask_exists = mask_path.exists()
    same_name = image_path.name == mask_path.name
    same_size = False
    mask_empty = True
    suspicious = False
    notes = []

    if image_exists and mask_exists:
        image = _open_gray(image_path)
        mask = _open_gray(mask_path)
        same_size = image.size == mask.size
        mask_arr = np.asarray(mask)
        mask_empty = not bool((mask_arr > 0).any())
        if same_size:
            suspicious, alignment_note = _suspicious_alignment(image, mask)
            notes.append(alignment_note)
        else:
            notes.append("size_mismatch")
    else:
        if not image_exists:
            notes.append("image_missing")
        if not mask_exists:
            notes.append("mask_missing")

    return PairCheck(
        split=split,
        image_path=image_path,
        mask_path=mask_path,
        image_exists=image_exists,
        mask_exists=mask_exists,
        same_name=same_name,
        same_size=same_size,
        mask_empty=mask_empty,
        suspicious_alignment=suspicious,
        note="; ".join(notes),
    )


def collect_checks() -> list[PairCheck]:
    checks: list[PairCheck] = []
    manifest_rows = _read_manifest_rows()

    for row in manifest_rows:
        image_value = row.get("image_output_path")
        mask_value = row.get("mask_output_path")
        split = row.get("split", "")
        image_path = BASE_DIR / image_value if image_value else BASE_DIR / "__missing_image_path__"
        mask_path = BASE_DIR / mask_value if mask_value else BASE_DIR / "__missing_mask_path__"
        checks.append(check_pair(split, image_path, mask_path))

    return checks


def _make_overlay(image: Image.Image, mask: Image.Image) -> Image.Image:
    base = ImageOps.autocontrast(image.convert("L")).convert("RGB")
    mask_arr = np.asarray(mask.convert("L")) > 0
    base_arr = np.asarray(base).astype(np.float32)
    overlay = base_arr.copy()
    overlay[mask_arr] = overlay[mask_arr] * 0.35 + np.array([255, 0, 0], dtype=np.float32) * 0.65
    return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))


def save_overlay_grid(check: PairCheck, output_path: Path) -> None:
    image = _open_gray(check.image_path)
    mask = _open_gray(check.mask_path)
    mask_display = Image.fromarray(((np.asarray(mask) > 0).astype(np.uint8) * 255), mode="L").convert("RGB")
    overlay = _make_overlay(image, mask)
    image_display = ImageOps.autocontrast(image).convert("RGB")

    width, height = image_display.size
    canvas = Image.new("RGB", (width * 3, height + 28), "white")
    canvas.paste(image_display, (0, 28))
    canvas.paste(mask_display, (width, 28))
    canvas.paste(overlay, (width * 2, 28))

    draw = ImageDraw.Draw(canvas)
    draw.text((6, 6), "image", fill=(0, 0, 0))
    draw.text((width + 6, 6), "mask", fill=(0, 0, 0))
    draw.text((width * 2 + 6, 6), "overlay", fill=(0, 0, 0))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def write_reports(checks: list[PairCheck]) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    summary_path = OUTPUT_DIR / "pair_check_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        fieldnames = [
            "split",
            "image_path",
            "mask_path",
            "image_exists",
            "mask_exists",
            "same_name",
            "same_size",
            "mask_empty",
            "suspicious_alignment",
            "note",
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for check in checks:
            writer.writerow(
                {
                    "split": check.split,
                    "image_path": _relative(check.image_path),
                    "mask_path": _relative(check.mask_path),
                    "image_exists": check.image_exists,
                    "mask_exists": check.mask_exists,
                    "same_name": check.same_name,
                    "same_size": check.same_size,
                    "mask_empty": check.mask_empty,
                    "suspicious_alignment": check.suspicious_alignment,
                    "note": check.note,
                }
            )


def create_sanity_visuals(checks: list[PairCheck]) -> None:
    rng = random.Random(RANDOM_SEED)
    for split in SPLITS:
        split_checks = [
            check for check in checks
            if check.split == split and check.image_exists and check.mask_exists and check.same_size
        ]
        positives = [check for check in split_checks if not check.mask_empty]
        negatives = [check for check in split_checks if check.mask_empty]
        rng.shuffle(positives)
        rng.shuffle(negatives)
        selected = (positives[: SAMPLE_PER_SPLIT // 2] + negatives[: SAMPLE_PER_SPLIT // 2])[:SAMPLE_PER_SPLIT]
        if len(selected) < SAMPLE_PER_SPLIT:
            remaining = [check for check in split_checks if check not in selected]
            selected.extend(remaining[: SAMPLE_PER_SPLIT - len(selected)])

        for index, check in enumerate(selected, start=1):
            output_path = OUTPUT_DIR / split / f"{split}_{index:02d}_{check.image_path.stem}_overlay.png"
            save_overlay_grid(check, output_path)


def get_sanity_visual_paths(max_items: int = 9) -> list[Path]:
    if max_items <= 0 or not OUTPUT_DIR.exists():
        return []

    selected: list[Path] = []
    per_split = max(1, max_items // len(SPLITS))
    for split in SPLITS:
        selected.extend(sorted((OUTPUT_DIR / split).glob("*_overlay.png"))[:per_split])

    if len(selected) < max_items:
        remaining = [
            path
            for path in sorted(OUTPUT_DIR.glob("*/*_overlay.png"))
            if path not in selected
        ]
        selected.extend(remaining[: max_items - len(selected)])
    return selected[:max_items]


def summarize_checks(checks: list[PairCheck]) -> DatasetCheckSummary:
    split_counts = {split: sum(1 for check in checks if check.split == split) for split in SPLITS}
    valid_pairs = [check for check in checks if check.image_exists and check.mask_exists]
    missing = sum(1 for check in checks if not check.image_exists or not check.mask_exists)
    name_mismatch = sum(1 for check in checks if not check.same_name)
    size_mismatch = sum(1 for check in valid_pairs if not check.same_size)
    suspicious = sum(1 for check in checks if check.suspicious_alignment)
    positive = sum(1 for check in valid_pairs if not check.mask_empty)
    negative = sum(1 for check in valid_pairs if check.mask_empty)

    if missing or name_mismatch or size_mismatch:
        conclusion = "失败"
        conclusion_detail = "发现缺失路径、文件名不匹配或尺寸不匹配，请先修复数据问题。"
    elif suspicious:
        conclusion = "警告"
        conclusion_detail = "基础配对检查通过，但存在需要人工复核的可疑空间对齐样本。"
    else:
        conclusion = "通过"
        conclusion_detail = "图像与 Mask 的路径、文件名、尺寸和基础空间对齐检查均通过。"

    return DatasetCheckSummary(
        total_pairs=len(checks),
        split_counts=split_counts,
        positive_samples=positive,
        negative_samples=negative,
        missing_paths=missing,
        name_mismatch=name_mismatch,
        size_mismatch=size_mismatch,
        suspicious_alignment=suspicious,
        conclusion=conclusion,
        conclusion_detail=conclusion_detail,
        report_path=OUTPUT_DIR / "pair_check_summary.csv",
        visual_paths=get_sanity_visual_paths(),
    )


def run_dataset_checks(generate_visuals: bool = True) -> DatasetCheckSummary:
    checks = collect_checks()
    write_reports(checks)
    if generate_visuals:
        create_sanity_visuals(checks)
    return summarize_checks(checks)


def main() -> None:
    summary = run_dataset_checks()
    print(f"total_pairs={summary.total_pairs}")
    for split in SPLITS:
        print(f"{split}_samples={summary.split_counts[split]}")
    print(f"positive_samples={summary.positive_samples}")
    print(f"negative_samples={summary.negative_samples}")
    print(f"missing_paths={summary.missing_paths}")
    print(f"name_mismatch={summary.name_mismatch}")
    print(f"size_mismatch={summary.size_mismatch}")
    print(f"empty_masks={summary.negative_samples}")
    print(f"suspicious_alignment={summary.suspicious_alignment}")
    print(f"conclusion={summary.conclusion}")
    print(f"sanity_outputs={OUTPUT_DIR}")


if __name__ == "__main__":
    main()
