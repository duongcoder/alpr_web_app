# -*- coding: utf-8 -*-
"""
02_quick_verify_ui.py — Duyệt & sửa nhãn nhanh bằng OpenCV.

Đọc labels_review.csv (từ 01_prepare_dataset.py), hiển thị từng ảnh,
cho phép chấp nhận / sửa nhãn / bỏ qua bằng phím tắt.

Phím tắt:
  Enter : chấp nhận nhãn hiện tại (nếu hợp lệ TCVN)
  e     : sửa nhãn (nhập ở console)
  s     : bỏ qua
  q     : thoát

Cách dùng:
  python 02_quick_verify_ui.py --csv "D:\\alpr_web_app\\ocr_training\\dataset\\review_needed\\labels_review.csv"
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys

import cv2

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from ocr_common import imread_unicode, is_valid_vn_plate


def show_image(path: str, label: str, conf: str):
    img = imread_unicode(path)
    if img is None:
        return None
    h, w = img.shape[:2]
    max_w = 900
    if w > max_w:
        scale = max_w / w
        img = cv2.resize(img, (max_w, int(h * scale)), interpolation=cv2.INTER_AREA)
    canvas = cv2.copyMakeBorder(img, 60, 10, 10, 10, cv2.BORDER_CONSTANT, value=(32, 32, 32))
    cv2.putText(canvas, f"Label: {label}  (conf={conf})", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Enter=accept  e=edit  s=skip  q=quit", (12, 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    return canvas


def main() -> int:
    ap = argparse.ArgumentParser(description="Duyệt nhãn nhanh")
    ap.add_argument("--csv", required=True, help="Đường dẫn labels_review.csv")
    ap.add_argument("--output-dir", default="", help="Thư mục train_ready (mặc định: ../train_ready)")
    ap.add_argument("--out-csv", default="", help="File CSV đầu ra (mặc định: labels_verified.csv)")
    args = ap.parse_args()

    if not os.path.isfile(args.csv):
        print(f"[LỖI] Không tìm thấy CSV: {args.csv}")
        return 1

    base_dir = os.path.dirname(os.path.abspath(args.csv))
    out_dir = args.output_dir or os.path.join(os.path.dirname(base_dir), "train_ready")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = args.out_csv or os.path.join(base_dir, "labels_verified.csv")

    with open(args.csv, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("[INFO] CSV rỗng.")
        return 0

    accepted = []
    print(f"[INFO] {len(rows)} ảnh cần duyệt. Mở cửa sổ OpenCV...")
    for i, row in enumerate(rows):
        path = row.get("image_path", "")
        label = row.get("label", "")
        conf = row.get("confidence", "0")
        if not os.path.isfile(path):
            print(f"[WARN] Thiếu ảnh: {path}")
            continue
        canvas = show_image(path, label, conf)
        if canvas is None:
            continue
        cv2.imshow("Verify Label", canvas)
        key = cv2.waitKey(0) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            continue
        if key == ord("e"):
            cv2.destroyAllWindows()
            new_label = input(f"[{i+1}/{len(rows)}] Nhập nhãn mới (Enter để giữ '{label}'): ").strip()
            if new_label:
                label = new_label.upper()
        # Enter hoặc sau khi sửa
        if not is_valid_vn_plate(label):
            print(f"[WARN] Nhãn không hợp lệ TCVN: '{label}' -> bỏ qua")
            continue
        # Copy ảnh sang train_ready
        name = os.path.basename(path)
        dst = os.path.join(out_dir, name)
        if not os.path.isfile(dst):
            shutil.copy2(path, dst)
        row = dict(row)
        row["label"] = label
        row["image_path"] = dst
        row["status"] = "train"
        accepted.append(row)
        print(f"[OK] {name} -> {label}")

    cv2.destroyAllWindows()

    if accepted:
        fields = list(accepted[0].keys())
        with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(accepted)
        print(f"[DONE] Đã chấp nhận {len(accepted)} ảnh -> {out_csv}")
    else:
        print("[DONE] Không có ảnh nào được chấp nhận.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
