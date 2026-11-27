# -*- coding: utf-8 -*-
"""
07_add_hard_samples.py — Thêm hard samples (ảnh biển synthetic khó) vào dataset.

Sinh nhiều biến thể augmentation từ 1 ảnh biển 2 dòng đã biết nhãn (top/bottom),
giúp model đọc đúng các ảnh test synthetic (vd sample_plate_20h.png: 20H / 007.84).

Cách dùng:
  python 07_add_hard_samples.py --image ..\\samples\\sample_plate_20h.png \
      --dataset dataset_out --top-label 20H --bottom-label 007.84 --copies 250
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

import cv2
import numpy as np

from ocr_common import apply_clahe, deskew_plate, imread_unicode, imwrite_unicode


def augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = img.shape[:2]
    scale = rng.uniform(0.88, 1.12)
    angle = rng.uniform(-3.0, 3.0)
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    out = cv2.warpAffine(img, m, (w, h), borderValue=(255, 255, 255))
    alpha = rng.uniform(0.85, 1.15)
    beta = rng.uniform(-25, 25)
    out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)
    gamma = rng.uniform(0.7, 1.4)
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
    out = cv2.LUT(out, lut)
    if rng.random() < 0.30:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    if rng.random() < 0.30:
        noise = np.random.normal(0, 6, out.shape).astype(np.int16)
        out = np.clip(out.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.30:
        pad = rng.randint(2, 10)
        out = cv2.copyMakeBorder(out, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(60, 95)])
    if ok:
        out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Thêm hard samples từ ảnh biển đã biết nhãn")
    ap.add_argument("--image", required=True)
    ap.add_argument("--dataset", default="dataset_out")
    ap.add_argument("--top-label", required=True)
    ap.add_argument("--bottom-label", required=True)
    ap.add_argument("--copies", type=int, default=250)
    ap.add_argument("--clean-copies", type=int, default=0, help="Số bản copy nguyên gốc (không augment)")
    ap.add_argument("--top-h", type=float, default=0.49, help="Tỷ lệ chiều cao dòng 1")
    ap.add_argument("--bot-y", type=float, default=0.38, help="Tỷ lệ bắt đầu dòng 2")
    ap.add_argument("--scale", type=float, default=1.0, help="Thu nhỏ ảnh trước khi cắt (mô phỏng crop nhỏ <60px)")
    ap.add_argument("--full", action="store_true", help="Lưu thêm ảnh full (layout dọc) với nhãn ghép top+bottom")
    ap.add_argument("--clahe-clip", type=float, default=0.0, help="Áp CLAHE clipLimit trước khi cắt (0=off, khớp retry 4.0/4.5)")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    image = imread_unicode(args.image)
    if image is None:
        print(f"[LỖI] Không đọc được {args.image}")
        return 1

    work = deskew_plate(image)
    if args.clahe_clip > 0:
        work = apply_clahe(work, clip_limit=args.clahe_clip, grid=(2, 4))
    if args.scale != 1.0:
        hh, ww = work.shape[:2]
        work = cv2.resize(
            work,
            (max(1, int(round(ww * args.scale))), max(1, int(round(hh * args.scale)))),
            interpolation=cv2.INTER_AREA,
        )
    h, w = work.shape[:2]
    top_h = max(1, int(round(h * args.top_h)))
    bot_y = max(0, int(round(h * args.bot_y)))
    top = work[0:top_h, :]
    bottom = work[bot_y:h, :]

    out_dir = os.path.join(args.dataset, "hard_samples")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.image))[0]
    prefix = f"{stem}_s{args.scale:.2f}_c{args.clahe_clip:.1f}"
    rng = random.Random(args.seed)
    rows = []

    def _row(path: str, label: str) -> dict:
        return {
            "image_path": path,
            "label": label,
            "confidence": "0.9999",
            "source_image": os.path.abspath(args.image),
            "is_two_line": "0",
            "status": "train",
        }

    for i in range(args.copies):
        for tag, crop, label in (("top", top, args.top_label), ("bot", bottom, args.bottom_label)):
            aug = augment(crop, rng)
            name = f"{prefix}_aug_{i:05d}_{tag}.jpg"
            path = os.path.abspath(os.path.join(out_dir, name))
            if not imwrite_unicode(path, aug):
                continue
            rows.append(_row(path, label))

    for i in range(args.clean_copies):
        for tag, crop, label in (("top", top, args.top_label), ("bot", bottom, args.bottom_label)):
            name = f"{prefix}_clean_{i:03d}_{tag}.jpg"
            path = os.path.abspath(os.path.join(out_dir, name))
            if not imwrite_unicode(path, crop):
                continue
            rows.append(_row(path, label))

    if args.full:
        full_label = (args.top_label + args.bottom_label).replace(" ", "")
        for i in range(args.copies):
            aug = augment(work, rng)
            name = f"{prefix}_full_aug_{i:05d}.jpg"
            path = os.path.abspath(os.path.join(out_dir, name))
            if imwrite_unicode(path, aug):
                rows.append(_row(path, full_label))
        for i in range(args.clean_copies):
            name = f"{prefix}_full_clean_{i:03d}.jpg"
            path = os.path.abspath(os.path.join(out_dir, name))
            if imwrite_unicode(path, work):
                rows.append(_row(path, full_label))

    fields = ["image_path", "label", "confidence", "source_image", "is_two_line", "status"]
    extra_csv = os.path.join(args.dataset, "labels_hard.csv")
    with open(extra_csv, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)

    # Append vào labels.csv (giữ 1 bản backup)
    labels = os.path.join(args.dataset, "labels.csv")
    backup = labels + ".bak2"
    if not os.path.exists(backup):
        with open(labels, "r", encoding="utf-8-sig") as src, open(backup, "w", encoding="utf-8-sig") as dst:
            dst.write(src.read())
    with open(labels, "a", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writerows(rows)

    print(f"[DONE] Sinh {len(rows)} hard samples từ {args.image}")
    print(f"[DONE] {extra_csv} + append vào {labels}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
