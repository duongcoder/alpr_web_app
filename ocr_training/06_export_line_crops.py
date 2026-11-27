# -*- coding: utf-8 -*-
"""
06_export_line_crops.py — Sinh thêm line crops (top/bottom) cho biển 2 dòng.

C# tách dòng tại 49%/47% (xe máy) hoặc 49%/38% (ô tô vuông) rồi OCR từng dòng.
Fine-tune chỉ trên dải ghép sẽ làm giảm độ chính xác tách dòng. Script này tạo
thêm mẫu single-line từ chính nhãn đã pseudo-label để model học cả hai kiểu.

Cách dùng:
  python 06_export_line_crops.py --dataset dataset_out
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from ocr_common import deskew_plate, imread_unicode, imwrite_unicode


def split_label(label: str):
    label = (label or "").strip()
    if " " not in label:
        return None, None
    top, bottom = label.split(" ", 1)
    top = top.strip()
    bottom = bottom.strip()
    if not top or not bottom:
        return None, None
    return top, bottom


def main() -> int:
    ap = argparse.ArgumentParser(description="Sinh line crops cho biển 2 dòng")
    ap.add_argument("--dataset", default="dataset_out")
    args = ap.parse_args()

    csv_path = os.path.join(args.dataset, "labels.csv")
    rows = list(csv.DictReader(open(csv_path, "r", encoding="utf-8-sig", newline="")))
    two_line_rows = [r for r in rows if r.get("is_two_line") == "1" and r.get("label") and r.get("source_image")]

    lines_dir = os.path.join(args.dataset, "train_ready_lines")
    os.makedirs(lines_dir, exist_ok=True)
    out_rows = []
    errors = 0
    for i, row in enumerate(two_line_rows):
        img = imread_unicode(row["source_image"])
        if img is None:
            errors += 1
            continue
        top_label, bottom_label = split_label(row["label"])
        if not top_label or not bottom_label:
            continue
        work = deskew_plate(img)
        h, w = work.shape[:2]
        is_car = "-" not in top_label  # 30H -> ô tô; 99-E1 -> xe máy
        bot_y = 0.38 if is_car else 0.47
        top_h = max(1, int(round(h * 0.49)))
        top = work[0:top_h, :]
        bottom = work[max(0, int(round(h * bot_y))):h, :]
        if top.size == 0 or bottom.size == 0:
            continue
        name_top = f"{i:06d}_top.jpg"
        name_bot = f"{i:06d}_bot.jpg"
        p_top = os.path.abspath(os.path.join(lines_dir, name_top))
        p_bot = os.path.abspath(os.path.join(lines_dir, name_bot))
        if not imwrite_unicode(p_top, top) or not imwrite_unicode(p_bot, bottom):
            errors += 1
            continue
        base = {"confidence": row.get("confidence", "0"), "source_image": row["source_image"], "is_two_line": "0", "status": "train"}
        out_rows.append({"image_path": p_top, "label": top_label, **base})
        out_rows.append({"image_path": p_bot, "label": bottom_label, **base})

    fields = ["image_path", "label", "confidence", "source_image", "is_two_line", "status"]
    lines_csv = os.path.join(args.dataset, "labels_lines.csv")
    with open(lines_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)
    print(f"[DONE] 2-line rows={len(two_line_rows)} | line samples={len(out_rows)} | errors={errors}")
    print(f"[DONE] {lines_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
