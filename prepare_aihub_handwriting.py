#!/usr/bin/env python3
"""Prepare AI Hub dataset 91 handwriting images for PaddleOCR recognition training.

Dataset 91 is already cropped into handwritten letters/words, so this script
creates recognition manifests and does not create text-detection labels.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from pathlib import Path
from typing import Any


def norm_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def get_key(obj: dict[str, Any], *names: str) -> Any:
    indexed = {norm_key(str(k)): v for k, v in obj.items()}
    for name in names:
        if norm_key(name) in indexed:
            return indexed[norm_key(name)]
    return None


def dicts(value: Any):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from dicts(child)
    elif isinstance(value, list):
        for child in value:
            yield from dicts(child)


def extract_sample(data: Any) -> tuple[str | None, str | None, str | None]:
    objects = list(dicts(data))
    filename = label = writer = output = None
    for obj in objects:
        candidate = get_key(obj, "File_Name", "filename", "file_name")
        if isinstance(candidate, str) and candidate.strip():
            filename = candidate.strip()
            break
    for obj in objects:
        text_type = get_key(obj, "Type")
        candidate = get_key(obj, "Value")
        if isinstance(text_type, str) and text_type.lower() in {"letter", "word"} and isinstance(candidate, str):
            label = candidate.strip()
            break
    for obj in objects:
        candidate = get_key(obj, "Writer_NO", "Writer_No", "writer_no")
        if candidate is not None:
            writer = str(candidate)
        candidate_output = get_key(obj, "Output")
        if isinstance(candidate_output, str):
            output = candidate_output.strip().lower()
    return filename, label, writer or None if output == "hw" else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Unpacked AI Hub dataset 91 directory")
    parser.add_argument("--output", type=Path, default=Path("train_data/aihub91_handwriting"))
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy-images", action="store_true", help="Copy images instead of referencing source files")
    args = parser.parse_args()

    dataset = args.dataset.resolve()
    output = args.output.resolve()
    if not dataset.is_dir():
        parser.error(f"dataset directory not found: {dataset}")
    if not 0 < args.val_ratio < 0.5:
        parser.error("--val-ratio must be between 0 and 0.5")

    by_name: dict[str, list[Path]] = {}
    for path in dataset.rglob("*"):
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
            by_name.setdefault(path.name.lower(), []).append(path)

    samples: list[tuple[Path, str, str | None]] = []
    seen: set[Path] = set()
    missing_images = missing_labels = ignored_non_handwriting = bad_json = 0
    for json_path in dataset.rglob("*.json"):
        try:
            data = json.loads(json_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            bad_json += 1
            continue
        filename, label, writer = extract_sample(data)
        if not filename or not label:
            missing_labels += 1
            continue
        matches = by_name.get(Path(filename.replace("\\", "/")).name.lower(), [])
        if not matches:
            missing_images += 1
            continue
        # The dataset contains both print and handwriting; only use records marked hw.
        objects = list(dicts(data))
        is_handwriting = any(
            isinstance(get_key(obj, "Output"), str) and get_key(obj, "Output").strip().lower() == "hw"
            for obj in objects
        )
        if not is_handwriting:
            ignored_non_handwriting += 1
            continue
        image_path = matches[0]
        if image_path in seen:
            continue
        seen.add(image_path)
        samples.append((image_path, label, writer))

    if not samples:
        parser.error("no handwriting image/label pairs found; inspect the extracted sample JSON structure")

    rng = random.Random(args.seed)
    # Keep each writer in one split where writer IDs are present, reducing writer leakage.
    writer_ids = {writer for _, _, writer in samples if writer}
    if len(writer_ids) >= 2:
        shuffled_writers = list(writer_ids)
        rng.shuffle(shuffled_writers)
        val_writers = set(shuffled_writers[:max(1, round(len(shuffled_writers) * args.val_ratio))])
        validation = [s for s in samples if s[2] in val_writers]
        training = [s for s in samples if s[2] not in val_writers]
        # Keep records without writer metadata in training; they cannot be grouped safely.
        split_method = "writer"
    else:
        rng.shuffle(samples)
        count = max(1, round(len(samples) * args.val_ratio))
        validation, training = samples[:count], samples[count:]
        split_method = "image"

    image_dir = output / "images"
    if args.copy_images:
        image_dir.mkdir(parents=True, exist_ok=True)

    def write_split(name: str, rows: list[tuple[Path, str, str | None]]) -> None:
        lines = []
        for index, (source, label, _) in enumerate(rows):
            if args.copy_images:
                dest = image_dir / f"{name}_{index:07d}{source.suffix.lower()}"
                if not dest.exists():
                    shutil.copy2(source, dest)
                image_ref = dest.relative_to(output).as_posix()
            else:
                image_ref = source.as_posix()
            lines.append(f"{image_ref}\t{label.replace(chr(9), ' ')}")
        (output / f"rec_gt_{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    output.mkdir(parents=True, exist_ok=True)
    write_split("train", training)
    write_split("val", validation)
    print(json.dumps({
        "dataset": "AI Hub 다양한 형태의 한글 문자 OCR (dataSetSn=91)",
        "train_samples": len(training),
        "val_samples": len(validation),
        "split_method": split_method,
        "matched_images": len(samples),
        "missing_images": missing_images,
        "missing_or_unsupported_labels": missing_labels,
        "ignored_non_handwriting": ignored_non_handwriting,
        "unreadable_json_files": bad_json,
        "copied_images": args.copy_images,
        "output": str(output),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
