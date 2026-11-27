# -*- coding: utf-8 -*-
"""Smoke test nhanh cho ocr_common (không cần torch/onnxruntime)."""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import ocr_common as oc

print("ITOS count:", len(oc.ITOS))
print("ITOS[0..3]:", oc.ITOS[:4])
print("ITOS last 3:", oc.ITOS[-3:])

cases = [
    ("18-BA", "028.46", "18-BA 028.46"),
    ("18-BA", "02846", "18-BA 028.46"),
    ("36-AF", "759.46", "36-AF 759.46"),
    ("99-E1", "222.68", "99-E1 222.68"),
    ("29-AL", "123.45", "29-AL 123.45"),
    ("20H", "007.84", "20H-007.84"),
    ("20C", "227.17", "20C-227.17"),
    ("29LD", "123.45", "29LD-123.45"),
    ("30L7", "2560", "30-L7 2560"),
]
for top, bot, expect in cases:
    got = oc.format_tcvn(top, bot)
    print(f"format_tcvn({top!r},{bot!r}) = {got!r} | expect {expect!r} | {'OK' if got == expect else 'FAIL'}")

for plate in ["18-BA 028.46", "36-AF 759.46", "20H-007.84", "29-AL 123.45", "99-E1 222.68", "29LD-123.45", "29P-7063"]:
    print(f"is_valid_vn_plate({plate!r}) = {oc.is_valid_vn_plate(plate)}")

for raw in ["29AL123.45", "18BA02846", "20H007.84", "29LD123.45", "30L72560"]:
    print(f"format_single_line({raw!r}) = {oc.format_single_line(raw)!r}")

img = np.zeros((40, 120, 3), dtype=np.uint8)
print("deskew_plate shape:", oc.deskew_plate(img).shape)
print("preprocess_direct shape:", oc.preprocess_direct(img).shape)
print("normalize_ocr_text:", oc.normalize_ocr_text(" 18-ba 028.46 "))
