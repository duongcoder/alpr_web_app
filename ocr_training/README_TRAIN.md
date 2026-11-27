# ALPR OCR Training Pipeline — PARSeq Vietnamese License Plate

Pipeline tự động gán nhãn (pseudo-labeling) và fine-tune mô hình **PARSeq ONNX**
cho biển số Việt Nam, xuất ra `parseq_vn_finetuned.onnx` tương thích 100% với
`ParseqRecognizer.cs` (input `1x3x32x128`, opset 14, ITOS 97 token).

---

## 1. Yêu cầu môi trường

| Thành phần | Phiên bản khuyến nghị |
|---|---|
| Python | 3.9 – 3.11 (torch chưa hỗ trợ tốt 3.13+) |
| GPU | NVIDIA + CUDA 11.8/12.1 (khuyến nghị), hoặc CPU |
| RAM | >= 8 GB (CPU), >= 12 GB (GPU) |
| Dung lượng | >= 10 GB cho dataset + checkpoint |

```bash
# Tạo môi trường ảo (khuyến nghị)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

pip install --upgrade pip
pip install -r requirements.txt

# Cài PARSeq (strhub) — bắt buộc cho script 03
pip install git+https://github.com/baudm/parseq.git
```

> Nếu không cài được `strhub`, script `03` vẫn chạy được bằng
> `torch.hub.load('baudm/parseq', 'parseq', pretrained=True)` (cần Internet lần đầu).

---

## 2. Cấu trúc thư mục

```
D:\alpr_web_app\ocr_training\
├── requirements.txt
├── README_TRAIN.md
├── ocr_common.py              # ITOS, tiền xử lý, decode, TCVN rules (dùng chung)
├── 01_prepare_dataset.py      # Pseudo-labeling + chia train_ready / review_needed
├── 02_quick_verify_ui.py      # Duyệt & sửa nhãn nhanh bằng phím tắt
├── 03_train_and_export_onnx.py# Fine-tune PARSeq + export ONNX
└── dataset/                   # (tự sinh)
    ├── train_ready/           # ảnh + labels.csv (conf >= 0.85 & hợp lệ TCVN)
    ├── review_needed/         # ảnh khó + labels_review.csv
    └── train_ready_lines/     # (tuỳ chọn) từng dòng cắt riêng cho 2-line
```

---

## 3. Quy trình 4 bước

### Bước 1 — Chuẩn bị dataset (pseudo-labeling)

```bash
python 01_prepare_dataset.py ^
  --images-dir "C:\Users\tranm\Downloads\Image_CarParking\ImagePlateIn" ^
  --output-dir "D:\alpr_web_app\ocr_training\dataset" ^
  --model "D:\alpr_web_app\models\parseq.onnx" ^
  --conf-threshold 0.85 ^
  --save-lines
```

Script sẽ:
- Đọc **toàn bộ** ảnh (jpg/jpeg/png/bmp/webp) trong thư mục (đệ quy).
- Phân loại **1 dòng** (`W/H >= 2.2`) và **2 dòng** (`W/H < 2.2`).
- 2 dòng: tự động **deskew** (góc 3°–28°, Border Replicate) rồi thử 2 tỉ lệ cắt
  (`top 49% / bottom 47%` cho xe máy và `top 49% / bottom 38%` cho ô tô vuông),
  chọn kết quả OCR hợp lệ & tin cậy cao hơn.
- **Ghép ngang** dòng trên + dòng dưới thành 1 dải duy nhất (đúng yêu cầu
  “merge into a single strip” cho PARSeq).
- Gán nhãn bằng `parseq.onnx` + luật hậu xử lý TCVN (port từ `PlatePostProcessor.cs`).
- Ảnh **conf >= 0.85 và hợp lệ TCVN** → `train_ready/` + `labels.csv`.
- Ảnh còn lại → `review_needed/` + `labels_review.csv`.
- `--save-lines`: lưu thêm từng dòng cắt riêng (tăng dữ liệu huấn luyện).

### Bước 2 — Duyệt & sửa nhãn (khuyến nghị)

```bash
python 02_quick_verify_ui.py --csv "D:\alpr_web_app\ocr_training\dataset\review_needed\labels_review.csv"
```

Phím tắt: `Enter` = chấp nhận, `e` = sửa nhãn, `s` = bỏ qua, `q` = thoát.
Ảnh được chấp nhận sẽ được copy sang `train_ready/` và ghi vào `labels_verified.csv`.

### Bước 3 — Fine-tune + export ONNX

```bash
python 03_train_and_export_onnx.py ^
  --dataset "D:\alpr_web_app\ocr_training\dataset" ^
  --output "D:\alpr_web_app\ocr_training\parseq_vn_finetuned.onnx" ^
  --epochs 15 ^
  --batch-size 64 ^
  --lr 1e-4
```

Script sẽ:
- Load base PARSeq (torch.hub hoặc strhub), fine-tune trên `train_ready/`.
- Data augmentation: xoay ±22°, đổ bóng, lóa đèn phanh, downsample, motion blur.
- Validate mỗi epoch (exact-match accuracy), lưu checkpoint tốt nhất.
- Export ONNX `opset=14`, input `1x3x32x128`, **permute vocab về đúng ITOS của C#**.
- Kiểm tra output ONNX vs PyTorch (max abs diff) nếu có `onnxruntime`.

### Bước 4 — Tích hợp vào C#

```powershell
# Backup model cũ
Copy-Item "D:\alpr_web_app\models\parseq.onnx" "D:\alpr_web_app\models\parseq_backup.onnx" -Force

# Chép model mới
Copy-Item "D:\alpr_web_app\ocr_training\parseq_vn_finetuned.onnx" "D:\alpr_web_app\models\parseq.onnx" -Force
```

Không cần sửa code C# — `ParseqRecognizer.cs` tự load `models/parseq.onnx`.

Không cần sửa code C# — `ParseqRecognizer.cs` tự load `models/parseq.onnx`.

---

## 4. Ghi chú kỹ thuật quan trọng

### 4.1 ITOS / Vocab compatibility
`ParseqRecognizer.cs` hardcode 97 token theo thứ tự:
`[EOS] + 0-9 + a-z + A-Z + dấu câu + [B] + [P]`.
Script `03` tự động **permute** lớp output của model PyTorch về đúng thứ tự này
trước khi export. Nếu model gốc đã đúng thứ tự, script bỏ qua bước permute.

### 4.2 Tiền xử lý (khớp 1:1 với C#)
- BGR → RGB, resize thẳng 128×32 (Cubic), unsharp mask (σ=0.8, amount 1.2/−0.2).
- Normalize ImageNet: mean `[0.485,0.456,0.406]`, std `[0.229,0.224,0.225]`.
- Không letterbox, không pad đen (tránh nhiễu OCR).

### 4.3 Biển 2 dòng
- Deskew: Gray → GaussianBlur(3×3) → Canny(50,150) | Otsu Inverse → MinAreaRect
  → median angle; chỉ xoay khi `6.5° <= |angle| <= 28°` (khớp Part A mới nhất),
  `BorderTypes.REPLICATE`.
- Cắt dòng: thử cả 47% (xe máy) và 38% (ô tô vuông), chọn kết quả tốt hơn.
- Ghép ngang: resize mỗi dòng về cao 32px, concat theo trục X, sau đó lưu ảnh.
- Khi train, ảnh được resize về 128×32.

### 4.4 Chạy trên Google Colab
1. Nén `ocr_training/` + dataset thành `alpr_ocr_training.zip`, upload lên Drive.
2. Mở Colab, chọn GPU (T4/A100).
3. ```bash
   !unzip -q /content/drive/MyDrive/alpr_ocr_training.zip -d /content/
   %cd /content/ocr_training
   !pip install -r requirements.txt
   !pip install git+https://github.com/baudm/parseq.git
   !python 01_prepare_dataset.py --images-dir /content/ImagePlateIn --output-dir /content/dataset
   !python 03_train_and_export_onnx.py --dataset /content/dataset --output /content/parseq_vn_finetuned.onnx --epochs 15
   ```
4. Tải `parseq_vn_finetuned.onnx` về và chép vào `D:\alpr_web_app\models\parseq.onnx`.

### 4.5 Troubleshooting
| Lỗi | Cách xử lý |
|---|---|
| `torch.hub` không tải được | Cài `pip install git+https://github.com/baudm/parseq.git` |
| `CUDA out of memory` | Giảm `--batch-size` (32/16/8) |
| `Không tìm thấy ảnh` | Kiểm tra `--images-dir`, dùng đường dẫn tuyệt đối |
| Nhãn rỗng nhiều | Tăng `--conf-threshold` lên 0.9 hoặc duyệt tay ở bước 2 |
| ONNX output sai kích thước | Kiểm tra `--opset 14`, input phải là `1x3x32x128` |
