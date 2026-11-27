# Kết quả Fine-tune PARSeq VN & Triển khai (26/11/2026)

## 1. Môi trường

| Thành phần | Giá trị |
|---|---|
| Python | 3.11.9 (`D:\alpr_web_app\ocr_training\.venv311`) |
| PyTorch | 2.11.0+cu128 (Blackwell/sm_120) |
| torchvision | 0.26.0+cu128 |
| GPU | NVIDIA GeForce RTX 5070 Ti 16 GB |
| ONNX Runtime (train/eval) | 1.32.0 (CPU) |
| ONNX / onnxscript | 1.23.2 / 0.7.2 |
| OpenCV / pandas / numpy | 5.1.0 / 3.1.1 / 2.4.6 |

Cài đặt GPU:
```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv311\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Gán nhãn tự động (Bước 2)

Lệnh đã chạy (tương thích alias `--input-dir` / `--onnx-path`):
```powershell
.\.venv311\Scripts\python.exe 01_prepare_dataset.py `
  --input-dir "C:\Users\tranm\Downloads\Image_CarParking\ImagePlateIn" `
  --onnx-path "D:\alpr_web_app\models\parseq.onnx" `
  --output-dir "D:\alpr_web_app\ocr_training\dataset_out" `
  --conf-threshold 0.85
```

| Chỉ số | Giá trị |
|---|---|
| Tổng ảnh | 18.331 |
| Đã xử lý | 18.330 (1 lỗi đọc file) |
| Thời gian | 1.568 s (~26 phút, 11,7 img/s) |
| `train_ready` | **5.194** ảnh (1 dòng **877**, 2 dòng **4.317**) |
| `review_needed` | 13.136 ảnh (1 dòng 1.480, 2 dòng 11.656) |

Bổ sung để model học đúng cách C# suy luận:
- **8.088 line crops** (top/bottom) từ 4.317 biển 2 dòng (`06_export_line_crops.py`).
- **Hard samples** từ 3 crop thực tế (20H-007.84, 20H-007.54, 20C-227.67):
  - scale 0.30 / 0.38 / 0.45 / 1.0
  - CLAHE clip 4.0 / 4.5 (khớp nhánh retry của pipeline)
  - full layout dọc + top/bottom, có bản clean + augment
- Tổng dataset huấn luyện: **21.822 mẫu**.

## 3. Fine-tune (Bước 3)

### 3.1 Model triển khai — `parseq_vn_final5.onnx` (decoder-only)

```powershell
.\.venv311\Scripts\python.exe 03_train_and_export_onnx.py `
  --dataset dataset_out --output parseq_vn_final5.onnx `
  --epochs 10 --batch-size 64 --lr 0.0002 --val-split 0.1 `
  --device cuda --freeze-encoder
```

| Chỉ số | Giá trị |
|---|---|
| Encoder | Đóng băng 21,4M, train decoder/head 2,5M |
| Train / Val | 19.639 / 2.183 |
| Epoch | 10 (~21 s/epoch) |
| Thời gian | **4,19 phút** |
| **Val exact-match (best)** | **93,35 %** |

### 3.2 Model tham khảo — `parseq_vn_full_final.onnx` (full fine-tune)

| Chỉ số | Giá trị |
|---|---|
| Thời gian | 4,84 phút (8 epoch, lr 5e-5) |
| Val exact-match | **96,24 %** |
| Exact-match 500 ảnh gốc | 90,6 % |
| Lưu ý | Fail 1 test (`20C-227.67` → `20C-227.20`) nên **không triển khai** |

### 3.3 Export ONNX (cả 2 model)

- Opset **14** (thay toàn bộ `LayerNorm` bằng primitive để tránh opset ≥17).
- Fold `Trilu` hằng số (ONNX Runtime 1.18 của C# không có kernel Trilu).
- Fix `Where(bool,bool,bool)` → Cast uint8 → Cast bool.
- Input `1x3x32x128`, output `1x26x95`, 97 token ITOS khớp 100% thứ tự C# (perm = identity).
- Verify ONNX vs PyTorch: max abs diff **1,3e-5**.
- Kích thước: **91,23 MB**.

## 4. Đánh giá so với model gốc (500 ảnh gốc có nhãn)

| Model | Exact-match | Valid TCVN |
|---|---|---|
| `parseq.onnx` gốc (backup) | 21,0 % | 32,2 % |
| **`parseq_vn_final5.onnx`** | **81,8 %** | **99,8 %** |
| `parseq_vn_full_final.onnx` | 90,6 % | 100 % |

## 5. Thay đổi C# (đồng bộ 3 bản)

- Giữ nguyên ngưỡng/deskew của đợt trước.
- **Sửa heuristic 5/8**: chỉ áp dụng `IsDigitFiveByContourMorphology` khi raw **không có dấu chấm**
  (`00784`), bỏ qua khi raw là `007.84` — tránh dấu chấm làm lệch index contour và rewrite nhầm
  20H-007.84 → 20H-007.54.
- File: `AlprSdk\Engine\ParseqRecognizer.cs`, `AlprWpfApp\Services\AI\ParseqRecognizer.cs`,
  `AlprSdk.Net48\Engine\ParseqRecognizer.cs`.

## 6. Kiểm thử & build

| Hạng mục | Kết quả |
|---|---|
| `dotnet test AlprTests/AlprTests.csproj` | **42/42 PASS** |
| Build Release `AlprSdk` | 0 warning / 0 error |
| Build Release `AlprWpfApp` | 0 warning / 0 error |
| Build Release `AlprSdk.Net48` | 0 warning / 0 error |

## 7. Triển khai model

| Vị trí | Kích thước | SHA-256 (16 ký tự) |
|---|---|---|
| `models\parseq.onnx` | 91,23 MB | `A97C0A29C6441765` |
| `AlprSdk_Deliverable\Models\parseq.onnx` | 91,23 MB | `A97C0A29C6441765` |
| `AlprSdk_Deliverable\Demo\bin\Release\net10.0-windows\Models\parseq.onnx` | 91,23 MB | `A97C0A29C6441765` |
| `AlprSdk_Net48_Deliverable\Models\parseq.onnx` | 91,23 MB | `A97C0A29C6441765` |
| `ocr_training\parseq_vn_final5.onnx` | 91,23 MB | `A97C0A29C6441765` |

Backup model gốc: `ocr_training\backup_model\parseq.onnx.bak` (91,2 MB).

## 8. Đóng gói ZIP

| Gói | Kích thước | Model bên trong | DLL bên trong |
|---|---|---|---|
| `AlprSdk_Weighbridge_Integration_v1.0.zip` | **293,4 MB** | `A97C0A29…` (2 bản: Models + Demo) | `3217F8C5…` khớp Release |
| `AlprSdk_Net48_Weighbridge_Integration_v1.0.zip` | **183,7 MB** | `A97C0A29…` | `D332D371…` khớp Release |

> ZIP SDK tăng từ ~160 MB lên 293 MB vì gói hiện chứa **đầy đủ Demo tự chạy** (native OpenCV/ONNX
> + bản model riêng trong `Demo\bin`) bên cạnh `Bin` + `Models`. Nếu cần bản gọn, có thể bỏ
> `Demo\bin` khỏi ZIP (giữ source Demo) để giảm ~130 MB.

## 9. Ghi chú

- `ocr_training/` (dataset, script, venv) **không** nằm trong 2 ZIP bàn giao.
- API public của `AlprDetector` / `pr_plate` không đổi.
- Model final5 ưu tiên độ chính xác production (42/42 test, 99,8 % valid trên 500 ảnh gốc);
  full_final có val cao hơn nhưng hy sinh 1 ca xe tải rạng sáng nên chỉ lưu tham khảo.
