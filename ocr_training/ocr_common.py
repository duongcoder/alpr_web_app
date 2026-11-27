# -*- coding: utf-8 -*-
"""
ocr_common.py — Thư viện dùng chung cho pipeline OCR biển số Việt Nam.

Mô phỏng 1:1 các hàm trong ParseqRecognizer.cs / PlatePostProcessor.cs:
  - ITOS 97 token (đúng thứ tự C#)
  - SharpenPlate / ApplyClahe / DeskewSquarePlate
  - PreprocessDirect (BGR->RGB, resize 128x32, unsharp, ImageNet normalize)
  - Decode logits (greedy + softmax confidence)
  - Luật hậu xử lý TCVN (ghép 2 dòng, validate)
  - Ghép ngang 2 dòng thành 1 dải cho PARSeq
"""

from __future__ import annotations

import os
import re
from typing import List, Optional, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# ITOS — phải trùng khớp 100% với ParseqRecognizer.cs (97 token)
# ---------------------------------------------------------------------------
ITOS: List[str] = (
    ["[E]"]
    + [str(d) for d in range(10)]
    + [chr(c) for c in range(ord("a"), ord("z") + 1)]
    + [chr(c) for c in range(ord("A"), ord("Z") + 1)]
    + list("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
    + ["[B]", "[P]"]
)
EOS_INDEX = 0

# ---------------------------------------------------------------------------
# Hằng số tiền xử lý (khớp C#)
# ---------------------------------------------------------------------------
TARGET_W = 128
TARGET_H = 32
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


# ---------------------------------------------------------------------------
# I/O ảnh hỗ trợ đường dẫn Unicode (Windows)
# ---------------------------------------------------------------------------
def imread_unicode(path: str) -> Optional[np.ndarray]:
    """Đọc ảnh BGR, hỗ trợ đường dẫn có dấu tiếng Việt."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_unicode(path: str, img: np.ndarray) -> bool:
    """Ghi ảnh, hỗ trợ đường dẫn Unicode."""
    try:
        ext = os.path.splitext(path)[1].lower()
        if ext not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            ext = ".jpg"
        ok, buf = cv2.imencode(ext, img)
        if not ok:
            return False
        buf.tofile(path)
        return True
    except Exception:
        return False


def iter_images(folder: str):
    """Duyệt đệ quy tất cả ảnh trong thư mục."""
    for root, _dirs, files in os.walk(folder):
        for name in files:
            if os.path.splitext(name)[1].lower() in IMAGE_EXTS:
                yield os.path.join(root, name)


# ---------------------------------------------------------------------------
# Tiền xử lý ảnh (khớp C#)
# ---------------------------------------------------------------------------
def apply_clahe(bgr: np.ndarray, clip_limit: float = 1.5, grid=(2, 4)) -> np.ndarray:
    """CLAHE trên kênh L (YCrCb), tileGridSize mặc định (2,4) — khớp ParseqRecognizer.ApplyClahe.cs."""
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    l, cr, cb = cv2.split(ycrcb)
    l2 = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid).apply(l)
    return cv2.cvtColor(cv2.merge([l2, cr, cb]), cv2.COLOR_YCrCb2BGR)


def sharpen_plate(bgr: np.ndarray) -> np.ndarray:
    """Unsharp mask: GaussianBlur(0,0,sigma=0.8) rồi AddWeighted(1.2, -0.2)."""
    blurred = cv2.GaussianBlur(bgr, (0, 0), sigmaX=0.8)
    return cv2.addWeighted(bgr, 1.2, blurred, -0.2, 0)


def deskew_plate(bgr: np.ndarray) -> np.ndarray:
    """
    Tự động xoay thẳng biển nghiêng 6.5°–28° (khớp DeskewSquarePlate.cs).
    Trả về ảnh mới; nếu không đủ điều kiện thì trả bản copy.
    """
    if bgr is None or bgr.size == 0:
        return bgr.copy() if bgr is not None else bgr
    try:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(blurred, 50, 150)
        _th, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        combined = cv2.bitwise_or(edges, otsu)
        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        h, w = bgr.shape[:2]
        img_area = float(h * w)
        angles: List[float] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < img_area * 0.002 or area > img_area * 0.25:
                continue
            (_cx, _cy), (rw, rh), ang = cv2.minAreaRect(cnt)
            if min(rw, rh) < 3:
                continue
            long_side = max(rw, rh)
            short_side = min(rw, rh)
            if short_side <= 0 or long_side / short_side > 6.0:
                continue
            a = ang
            if a > 45:
                a -= 90
            elif a < -45:
                a += 90
            angles.append(a)

        if len(angles) < 3:
            return bgr.copy()

        angles.sort()
        median_angle = float(angles[len(angles) // 2])
        if abs(median_angle) < 6.5 or abs(median_angle) > 28.0:
            return bgr.copy()

        center = (w / 2.0, h / 2.0)
        m = cv2.getRotationMatrix2D(center, median_angle, 1.0)
        rotated = cv2.warpAffine(
            bgr, m, (w, h),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return rotated
    except Exception:
        return bgr.copy()


def preprocess_direct(bgr: np.ndarray) -> np.ndarray:
    """
    Tiền xử lý Direct cho PARSeq (khớp PreprocessDirect.cs):
    CLAHE nếu cao < 60, BGR->RGB, resize 128x32 Cubic, unsharp, ImageNet normalize.
    Trả về tensor NCHW float32 [1,3,32,128].
    """
    if bgr is None or bgr.size == 0:
        raise ValueError("Ảnh rỗng")
    eff = apply_clahe(bgr) if bgr.shape[0] < 60 else bgr
    rgb = cv2.cvtColor(eff, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (TARGET_W, TARGET_H), interpolation=cv2.INTER_CUBIC)
    sharp = sharpen_plate(resized)
    arr = sharp.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.transpose(arr, (2, 0, 1))  # HWC -> CHW
    return np.expand_dims(arr, axis=0).astype(np.float32)

# ---------------------------------------------------------------------------
# ONNX inference + decode (khớp RunInferenceOnTensor.cs)
# ---------------------------------------------------------------------------
def load_session(model_path: str):
    """Tạo onnxruntime.InferenceSession (CPU)."""
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, (os.cpu_count() or 4) - 1)
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])


def decode_logits(logits: np.ndarray, itos: List[str] = ITOS) -> Tuple[str, float]:
    """
    Greedy argmax + softmax confidence (khớp RunInferenceOnTensor.cs).
    logits: [1, T, V] hoặc [T, V].
    """
    arr = np.asarray(logits)
    if arr.ndim == 3:
        arr = arr[0]
    vocab = arr.shape[-1]
    chars: List[str] = []
    probs: List[float] = []
    for t in range(arr.shape[0]):
        step = arr[t]
        best = int(np.argmax(step))
        if best == EOS_INDEX:
            break
        # softmax ổn định
        m = float(np.max(step))
        ex = np.exp(step - m)
        prob = float(ex[best] / np.sum(ex))
        if 0 <= best < len(itos) and best < vocab:
            tok = itos[best]
            if tok not in ("[B]", "[P]"):
                chars.append(tok)
                probs.append(prob)
    conf = float(np.mean(probs)) if probs else 0.95
    return "".join(chars), conf


def ocr_crop(session, bgr: np.ndarray) -> Tuple[str, float]:
    """OCR 1 crop biển (1 dòng) bằng PARSeq ONNX."""
    tensor = preprocess_direct(bgr)
    input_name = session.get_inputs()[0].name
    out = session.run(None, {input_name: tensor})[0]
    return decode_logits(out)


# ---------------------------------------------------------------------------
# Luật hậu xử lý TCVN (port tinh gọn từ PlatePostProcessor.cs)
# ---------------------------------------------------------------------------
def normalize_ocr_text(s: str) -> str:
    """Chỉ giữ A-Z, 0-9, '-', '.'; chuyển uppercase."""
    s = (s or "").upper()
    s = re.sub(r"[^A-Z0-9\-\.]", "", s)
    return s


def is_valid_vn_plate(plate: str) -> bool:
    """Kiểm tra định dạng biển Việt Nam (ô tô / xe máy / xe tải)."""
    if not plate:
        return False
    p = plate.strip().upper()
    try:
        prov = int(re.match(r"^(\d{2})", p).group(1))  # type: ignore[union-attr]
    except Exception:
        return False
    if prov < 11 or prov > 99:
        return False
    patterns = [
        # Xe máy: XX-<series><số phụ 1-9> <3-4 số>[.XX]
        r"^\d{2}-[A-ZĐ]{1,2}[1-9]?\s\d{3,4}(\.\d{2})?$",
        # Ô tô: XX<series><số phụ 1-9>-<3 số>.<2 số>
        r"^\d{2}[A-ZĐ]{1,2}[1-9]?-\d{3}\.\d{2}$",
        # Ô tô 4 số cũ: XX<series><số phụ 1-9>-<4 số>
        r"^\d{2}[A-ZĐ]{1,2}[1-9]?-\d{4}$",
    ]
    return any(re.match(pat, p) for pat in patterns)


CAR_TWO_LETTER_SERIES = {"LD", "DA", "MK", "KT", "NG", "QT", "CV", "NN", "CD", "TD", "HC"}


def _format_by_vehicle(prov: str, series: str, extra: str, digits: str) -> str:
    """
    Sinh chuỗi TCVN theo đúng kiểu phương tiện:
      - Ô tô: dòng 1 là 3 ký tự (1 chữ cái, không số phụ) -> XXY-ZZZ.ZZ
      - Xe máy: dòng 1 có số phụ hoặc 2 chữ cái (trừ sê-ri ô tô đặc biệt) -> XX-YY ZZZ.ZZ
    """
    is_car = (len(series) == 1 and not extra) or (len(series) == 2 and series in CAR_TWO_LETTER_SERIES)
    if is_car:
        body = f"{digits[:3]}.{digits[3:]}" if len(digits) == 5 else digits
        return f"{prov}{series}{extra}-{body}"
    head = series + (extra or "")
    body = f"{digits[:3]}.{digits[3:]}" if len(digits) == 5 else digits
    return f"{prov}-{head} {body}"


def format_tcvn(top_raw: str, bottom_raw: str) -> Optional[str]:
    """
    Ghép dòng trên + dòng dưới thành biển TCVN chuẩn.
    Trả về None nếu không đủ điều kiện.
    """
    top = normalize_ocr_text(top_raw)
    bottom = normalize_ocr_text(bottom_raw)
    if not top or not bottom:
        return None

    # Dòng trên: 2 số + 1-2 chữ + (tuỳ chọn 1 số)
    m = re.match(r"^(\d{2})-?([A-ZĐ]{1,2})(\d?)$", top)
    if not m:
        # thử dạng có dấu '-' chen giữa
        m = re.match(r"^(\d{2})([A-ZĐ]{1,2})(\d?)$", top)
    if not m:
        return None
    prov, series, extra = m.group(1), m.group(2), m.group(3)

    # Dòng dưới: 4-5 số, có thể có dấu chấm XXX.XX
    digits = re.sub(r"[^0-9]", "", bottom)
    if len(digits) not in (4, 5):
        return None

    candidate = _format_by_vehicle(prov, series, extra or "", digits)
    return candidate if is_valid_vn_plate(candidate) else None


# ---------------------------------------------------------------------------
# Ghép ngang 2 dòng thành 1 dải cho PARSeq
# ---------------------------------------------------------------------------
def stitch_two_lines(top: np.ndarray, bottom: np.ndarray, gap: int = 8) -> np.ndarray:
    """
    Resize mỗi dòng về cùng chiều cao, ghép ngang (top | bottom) thành 1 dải.
    """
    target_h = max(top.shape[0], bottom.shape[0])
    def _fit(img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        if h == 0 or w == 0:
            return np.full((target_h, 8, 3), 255, dtype=np.uint8)
        nw = max(1, int(round(w * target_h / h)))
        return cv2.resize(img, (nw, target_h), interpolation=cv2.INTER_CUBIC)
    t = _fit(top)
    b = _fit(bottom)
    spacer = np.full((target_h, gap, 3), 255, dtype=np.uint8)
    return np.hstack([t, spacer, b])


def ocr_two_line(session, bgr: np.ndarray) -> Tuple[Optional[str], float, np.ndarray, np.ndarray, np.ndarray]:
    """
    OCR biển 2 dòng:
      1. Deskew
      2. Thử 2 tỉ lệ cắt (49/47 xe máy, 49/38 ô tô vuông)
      3. Ghép ngang 2 dòng thành 1 dải
    Trả về (plate, conf, merged, top, bottom).
    """
    work = deskew_plate(bgr)
    h, w = work.shape[:2]
    best = (None, 0.0, None, None, None)
    for top_ratio, bot_ratio in ((0.49, 0.47), (0.49, 0.38)):
        top_h = max(1, int(round(h * top_ratio)))
        bot_y = max(0, int(round(h * bot_ratio)))
        top = work[0:top_h, :]
        bottom = work[bot_y:h, :]
        if top.size == 0 or bottom.size == 0:
            continue
        t_text, t_conf = ocr_crop(session, top)
        b_text, b_conf = ocr_crop(session, bottom)
        plate = format_tcvn(t_text, b_text)
        conf = float(min(t_conf, b_conf))
        if plate is not None and conf > best[1]:
            merged = stitch_two_lines(top, bottom)
            best = (plate, conf, merged, top, bottom)
    if best[0] is not None:
        return best  # type: ignore[return-value]
    # fallback: ghép dải dù nhãn không hợp lệ
    top_h = max(1, int(round(h * 0.49)))
    top = work[0:top_h, :]
    bottom = work[top_h:h, :]
    merged = stitch_two_lines(top, bottom) if bottom.size else work.copy()
    return None, 0.0, merged, top, bottom


def format_single_line(raw: str) -> Optional[str]:
    """Định dạng chuỗi OCR thô của biển 1 dòng thành TCVN chuẩn."""
    s = normalize_ocr_text(raw)
    if not s:
        return None
    if is_valid_vn_plate(s):
        return s
    compact = re.sub(r"[^A-Z0-9]", "", s)
    # 1) Biển xe máy 4 số cũ: XX + 1 chữ + 1 số + 4 số (vd 30L72560)
    m = re.match(r"^(\d{2})([A-ZĐ])(\d)(\d{4})$", compact)
    if m:
        cand = _format_by_vehicle(m.group(1), m.group(2), m.group(3), m.group(4))
        if is_valid_vn_plate(cand):
            return cand
    # 2) Biển 5 số: XX + series(1-2) + optional digit + 5 số
    m = re.match(r"^(\d{2})([A-ZĐ]{1,2})(\d?)(\d{5})$", compact)
    if m:
        cand = _format_by_vehicle(m.group(1), m.group(2), m.group(3) or "", m.group(4))
        if is_valid_vn_plate(cand):
            return cand
    # 3) Biển ô tô 4 số cũ: XX + series(1-2) + 4 số (vd 29P7063)
    m = re.match(r"^(\d{2})([A-ZĐ]{1,2})(\d{4})$", compact)
    if m:
        cand = _format_by_vehicle(m.group(1), m.group(2), "", m.group(3))
        if is_valid_vn_plate(cand):
            return cand
    return None
