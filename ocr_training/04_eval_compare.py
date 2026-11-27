# -*- coding: utf-8 -*-
"""
04_eval_compare.py — So sánh parseq.onnx gốc vs model fine-tuned.

Đo exact-match và tỷ lệ output hợp lệ TCVN trên tập train_ready (hoặc review_needed).
Dùng để xác nhận fine-tune cải thiện độ chính xác trước khi triển khai.

Cách dùng:
  python 04_eval_compare.py --dataset dataset_out --finetuned parseq_vn_finetuned.onnx --limit 500
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from ocr_common import format_single_line, imread_unicode, load_session, ocr_crop


def evaluate(session, rows, limit: int = 0):
    total = correct = valid = 0
    samples = []
    for row in rows:
        img = imread_unicode(row["image_path"])
        if img is None:
            continue
        text, conf = ocr_crop(session, img)
        plate = format_single_line(text)
        total += 1
        if plate:
            valid += 1
            if plate.replace(" ", "").upper() == row["label"].replace(" ", "").upper():
                correct += 1
        if len(samples) < 20:
            samples.append((os.path.basename(row["image_path"]), row["label"], plate, conf))
    return correct, valid, total, samples


def main() -> int:
    ap = argparse.ArgumentParser(description="So sánh base vs fine-tuned PARSeq")
    ap.add_argument("--dataset", default="dataset_out")
    ap.add_argument("--base", default=os.path.join("backup_model", "parseq.onnx.bak"))
    ap.add_argument("--finetuned", default="parseq_vn_finetuned.onnx")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--source", choices=["train", "review"], default="train")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    csv_path = os.path.join(args.dataset, "labels.csv") if args.source == "train" else os.path.join(
        args.dataset, "review_needed", "labels_review.csv"
    )
    if not os.path.isfile(csv_path):
        print(f"[LỖI] Không thấy {csv_path}")
        return 1
    for p in (args.base, args.finetuned):
        if not os.path.isfile(p):
            print(f"[LỖI] Không thấy model: {p}")
            return 1

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("label") and r.get("image_path")]
    if not rows:
        print("[LỖI] Không có mẫu có nhãn.")
        return 1
    random.seed(args.seed)
    random.shuffle(rows)
    if args.limit > 0:
        rows = rows[: args.limit]
    print(f"[INFO] Đánh giá {len(rows)} mẫu từ {csv_path}")

    for name, path in (("BASE", args.base), ("FINETUNED", args.finetuned)):
        sess = load_session(path)
        correct, valid, total, samples = evaluate(sess, rows)
        print("=" * 60)
        print(f"[{name}] {path}")
        print(f"  exact-match: {correct}/{total} ({100.0 * correct / max(total, 1):.2f}%)")
        print(f"  valid TCVN : {valid}/{total} ({100.0 * valid / max(total, 1):.2f}%)")
        for s in samples[:8]:
            print(f"    {s[0]}: label={s[1]!r} -> pred={s[2]!r} conf={s[3]:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
