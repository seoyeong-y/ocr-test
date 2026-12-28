#!/usr/bin/env python3
"""Evaluate the Korean handwriting recognizer on Korean handwritten/document images."""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from app import OCR_MODEL, ocr

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def load_ground_truth(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    result: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if not row.get("file") or row.get("ground_truth") is None:
                raise ValueError("ground_truth.csv에는 file,ground_truth 열이 필요합니다.")
            result[row["file"].replace("\\", "/")] = row["ground_truth"]
    return result


def edit_distance(reference: str, hypothesis: str) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, start=1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, start=1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (ref_char != hyp_char)))
        previous = current
    return previous[-1]


def error_rate(reference: str, hypothesis: str) -> float | None:
    ref, hyp = normalize(reference), normalize(hypothesis)
    if not ref:
        return 0.0 if not hyp else None
    return edit_distance(ref, hyp) / len(ref)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="이미지 폴더")
    parser.add_argument("--output", type=Path, default=Path("ocr-results"), help="결과 폴더")
    parser.add_argument("--ground-truth", type=Path, help="file,ground_truth CSV")
    args = parser.parse_args()

    input_dir = args.input.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()
    if not input_dir.is_dir():
        parser.error(f"입력 폴더가 없습니다: {input_dir}")
    files = sorted(p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not files:
        parser.error(f"이미지 파일을 찾지 못했습니다: {input_dir}")
    ground_truth = load_ground_truth(args.ground_truth)

    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    full_results: list[dict[str, Any]] = []
    for index, image_path in enumerate(files, start=1):
        relative = image_path.relative_to(input_dir).as_posix()
        print(f"[{index}/{len(files)}] {relative}", flush=True)
        started = time.perf_counter()
        try:
            prediction = ocr(str(image_path), use_cls=False)
            elapsed = time.perf_counter() - started
            texts_raw = getattr(prediction, "txts", None) if prediction is not None else None
            scores_raw = getattr(prediction, "scores", None) if prediction is not None else None
            boxes_raw = getattr(prediction, "boxes", None) if prediction is not None else None
            texts = list(texts_raw) if texts_raw is not None else []
            scores = list(scores_raw) if scores_raw is not None else []
            boxes = list(boxes_raw) if boxes_raw is not None else []
            lines = [{
                "text": str(texts[line_index]),
                "score": float(scores[line_index]) if line_index < len(scores) and scores[line_index] is not None else None,
                "box": boxes[line_index].tolist() if line_index < len(boxes) and hasattr(boxes[line_index], "tolist") else (
                    boxes[line_index] if line_index < len(boxes) else None
                ),
            } for line_index in range(len(texts))]
            text = "\n".join(line["text"] for line in lines)
            line_scores = [line["score"] for line in lines if line["score"] is not None]
            truth = ground_truth.get(relative)
            row = {
                "file": relative,
                "text": text,
                "avg_confidence": statistics.mean(line_scores) if line_scores else None,
                "elapsed_seconds": round(elapsed, 3),
                "ground_truth": truth,
                "cer": error_rate(truth, text) if truth is not None else None,
                "wer": error_rate(" ".join(normalize(truth).split()), " ".join(normalize(text).split()))
                if truth is not None else None,
                "error": None,
            }
            full_results.append({**row, "lines": lines})
        except Exception as exc:
            row = {"file": relative, "text": "", "avg_confidence": None,
                   "elapsed_seconds": round(time.perf_counter() - started, 3),
                   "ground_truth": ground_truth.get(relative), "cer": None, "wer": None,
                   "error": f"{type(exc).__name__}: {exc}"}
            full_results.append({**row, "lines": []})
            print(f"  오류: {row['error']}", file=sys.stderr)
        rows.append(row)

    csv_fields = ["file", "text", "avg_confidence", "elapsed_seconds", "ground_truth", "cer", "wer", "error"]
    with (output_dir / "results.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "results.json").write_text(json.dumps(full_results, ensure_ascii=False, indent=2), encoding="utf-8")

    evaluated = [row for row in rows if row["ground_truth"] is not None and row["error"] is None]
    summary = {
        "image_count": len(rows),
        "success_count": sum(row["error"] is None for row in rows),
        "ground_truth_count": len(evaluated),
        "mean_cer": statistics.mean(row["cer"] for row in evaluated) if evaluated else None,
        "mean_wer": statistics.mean(row["wer"] for row in evaluated) if evaluated else None,
        "mean_elapsed_seconds": statistics.mean(row["elapsed_seconds"] for row in rows) if rows else None,
        "model_version": OCR_MODEL,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["success_count"] == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
