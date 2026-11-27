# -*- coding: utf-8 -*-
"""
01_prepare_dataset.py — Pseudo-labeling + chia dataset cho PARSeq fine-tune.

Đọc toàn bộ ảnh biển số trong thư mục, phân loại 1 dòng / 2 dòng,
deskew, OCR bằng parseq.onnx, áp luật TCVN, rồi:
  - Ảnh conf >= threshold & hợp lệ  -> train_ready/  + labels.csv
  - Ảnh còn lại                     -> review_needed/ + labels_review.csv

Cách dùng:
  python 01_prepare_dataset.py ^
    --images-dir "C:\\Users\\tranm\\Downloads\\Image_CarParking\\ImagePlateIn" ^
    --output-dir "D:\\alpr_web_app\\ocr_training\\dataset" ^
    --model "D:\\alpr_web_app\\models\\parseq.onnx" ^
    --conf-threshold 0.85 --save-lines
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:  # console Windows mặc định cp1252 -> ép UTF-8 để in tiếng Việt
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from ocr_common import (
    apply_clahe,
    format_single_line,
    format_tcvn,
    imread_unicode,
    imwrite_unicode,
    is_valid_vn_plate,
    iter_images,
    load_session,
    normalize_ocr_text,
    ocr_crop,
    ocr_two_line,
)


def _try_single(session, img) -> Tuple[Optional[str], float]:
    """OCR 1 dòng + fallback CLAHE khi nhãn chưa hợp lệ."""
    text, conf = ocr_crop(session, img)
    plate = format_single_line(text)
    if plate is not None:
        return plate, float(conf)
    try:
        text2, conf2 = ocr_crop(session, apply_clahe(img))
        plate2 = format_single_line(text2)
        if plate2 is not None:
            return plate2, float(max(conf, conf2))
    except Exception:
        pass
    return None, float(conf)


def process_image(path: str, session, save_lines: bool) -> Optional[Dict]:
    """Xử lý 1 ảnh, trả về dict kết quả hoặc None nếu lỗi."""
    img = imread_unicode(path)
    if img is None or img.size == 0:
        return None
    h, w = img.shape[:2]
    if h < 8 or w < 8:
        return None
    ratio = float(w) / float(h)
    is_two_line = ratio < 2.2

    if not is_two_line:
        plate, conf = _try_single(session, img)
        return {
            "source": path,
            "plate": plate,
            "conf": float(conf),
            "is_two_line": False,
            "image": img,
            "merged": None,
            "top": None,
            "bottom": None,
        }

    plate, conf, merged, top, bottom = ocr_two_line(session, img)

    # Fallback 1: OCR dải ghép ngang (mô hình đọc cả 2 dòng trong 1 lượt)
    if plate is None and merged is not None and merged.size > 0:
        p2, c2 = _try_single(session, merged)
        if p2 is not None:
            plate, conf = p2, c2

    # Fallback 2: ảnh thực chất là biển 1 dòng nhưng bị crop làm ratio < 2.2
    if plate is None:
        p3, c3 = _try_single(session, img)
        if p3 is not None:
            return {
                "source": path,
                "plate": p3,
                "conf": float(c3),
                "is_two_line": False,
                "image": img,
                "merged": None,
                "top": None,
                "bottom": None,
            }

    return {
        "source": path,
        "plate": plate,
        "conf": float(conf),
        "is_two_line": True,
        "image": img,
        "merged": merged,
        "top": top,
        "bottom": bottom,
    }


def save_result(res: Dict, out_dir: str, idx: int, save_lines: bool, conf_threshold: float) -> Dict:
    """Lưu ảnh + trả về dòng CSV."""
    name = f"{idx:06d}.jpg"
    plate = res["plate"]
    conf = res["conf"]
    valid = bool(plate) and is_valid_vn_plate(plate)
    ok = valid and conf >= conf_threshold

    sub = "train_ready" if ok else "review_needed"
    target_dir = os.path.join(out_dir, sub)
    os.makedirs(target_dir, exist_ok=True)
    target_path = os.path.join(target_dir, name)

    if res["is_two_line"]:
        merged = res["merged"]
        if merged is None:
            merged = res["image"]
        imwrite_unicode(target_path, merged)
        if save_lines and ok:
            lines_dir = os.path.join(out_dir, "train_ready_lines")
            os.makedirs(lines_dir, exist_ok=True)
            if res["top"] is not None:
                imwrite_unicode(os.path.join(lines_dir, f"{idx:06d}_top.jpg"), res["top"])
            if res["bottom"] is not None:
                imwrite_unicode(os.path.join(lines_dir, f"{idx:06d}_bot.jpg"), res["bottom"])
    else:
        # 1-line: copy nguyên ảnh gốc để giữ chất lượng
        shutil.copy2(res["source"], target_path)

    return {
        "image_path": target_path,
        "label": plate or "",
        "confidence": f"{conf:.4f}",
        "source_image": res["source"],
        "is_two_line": "1" if res["is_two_line"] else "0",
        "status": "train" if ok else "review",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Pseudo-labeling dataset cho PARSeq VN")
    ap.add_argument("--images-dir", "--input-dir", dest="images_dir", required=True, help="Thư mục ảnh đầu vào")
    ap.add_argument("--output-dir", default="./dataset", help="Thư mục dataset đầu ra")
    ap.add_argument("--model", "--onnx-path", dest="model", default="D:\\alpr_web_app\\models\\parseq.onnx", help="Đường dẫn parseq.onnx")
    ap.add_argument("--conf-threshold", type=float, default=0.85, help="Ngưỡng confidence cho train_ready")
    ap.add_argument("--limit", type=int, default=0, help="Giới hạn số ảnh (0 = tất cả)")
    ap.add_argument("--start", type=int, default=0, help="Bỏ qua N ảnh đầu (resume)")
    ap.add_argument("--save-lines", action="store_true", help="Lưu thêm từng dòng cắt cho 2-line")
    args = ap.parse_args()

    if not os.path.isdir(args.images_dir):
        print(f"[LỖI] Không tìm thấy thư mục: {args.images_dir}")
        return 1

    model_path = args.model
    if not os.path.isfile(model_path):
        alt = r"D:\alpr_web_app\models\parseq.onnx"
        if os.path.isfile(alt):
            print(f"[WARN] Không thấy '{model_path}', dùng fallback: {alt}")
            model_path = alt
        else:
            print(f"[LỖI] Không tìm thấy model: {args.model}")
            return 1

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "train_ready"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "review_needed"), exist_ok=True)

    print(f"[INFO] Đang tải model: {model_path}")
    session = load_session(model_path)

    all_paths = list(iter_images(args.images_dir))
    total = len(all_paths)
    print(f"[INFO] Tìm thấy {total} ảnh trong {args.images_dir}")
    if args.start > 0:
        all_paths = all_paths[args.start:]
    if args.limit > 0:
        all_paths = all_paths[: args.limit]

    rows: List[Dict] = []
    errors = 0
    t0 = time.time()
    for i, path in enumerate(all_paths):
        try:
            res = process_image(path, session, args.save_lines)
            if res is None:
                errors += 1
                continue
            idx = args.start + i + 1
            row = save_result(res, args.output_dir, idx, args.save_lines, args.conf_threshold)
            rows.append(row)
            if (i + 1) % 50 == 0:
                elapsed = time.time() - t0
                speed = (i + 1) / max(elapsed, 1e-6)
                print(f"[{i+1}/{len(all_paths)}] {speed:.1f} img/s | train={sum(1 for r in rows if r['status']=='train')} review={sum(1 for r in rows if r['status']=='review')}")
        except Exception as exc:  # noqa: BLE001
            errors += 1
            print(f"[WARN] {path}: {exc}")

    fields = ["image_path", "label", "confidence", "source_image", "is_two_line", "status"]
    train_rows = [r for r in rows if r["status"] == "train"]
    review_rows = [r for r in rows if r["status"] == "review"]

    with open(os.path.join(args.output_dir, "labels.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in train_rows:
            w.writerow(r)
    with open(os.path.join(args.output_dir, "review_needed", "labels_review.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in review_rows:
            w.writerow(r)

    def _dist(rs: List[Dict]) -> Tuple[int, int]:
        two = sum(1 for r in rs if r["is_two_line"] == "1")
        return len(rs) - two, two

    one_tr, two_tr = _dist(train_rows)
    one_rv, two_rv = _dist(review_rows)
    print("=" * 60)
    print(f"[DONE] Tổng xử lý : {len(rows)} ảnh")
    print(f"[DONE] train_ready: {len(train_rows)} ảnh (1 dòng={one_tr}, 2 dòng={two_tr})")
    print(f"[DONE] review_needed: {len(review_rows)} ảnh (1 dòng={one_rv}, 2 dòng={two_rv})")
    print(f"[DONE] Lỗi        : {errors}")
    print(f"[DONE] Thời gian  : {time.time() - t0:.1f}s")
    print(f"[DONE] Dataset    : {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
