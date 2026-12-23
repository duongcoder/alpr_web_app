================================================================================
  ALPR SDK (.NET FRAMEWORK 4.8 x64) - GÓI BÀN GIAO TRẠM CÂN XE TẢI
  Version: 1.0 Release
  Target: .NET Framework 4.8 / Windows x64 (WinForms / WPF / C#)
================================================================================

1. YÊU CẦU BẮT BUỘC KHI CẤU HÌNH TRONG VISUAL STUDIO:
------------------------------------------------------
Vào Project Properties của phần mềm cân -> Tab 'Build':
- Chuyển 'Platform target' thành 'x64'
- BỎ CHỌN mục 'Prefer 32-bit'

2. CẤU TRÚC & CÁCH SỬ DỤNG:
---------------------------
- Add Reference file: Bin\AlprSdk.Net48.dll
- Copy toàn bộ file trong thư mục Bin\ và đủ 3 mô hình trong Models\ vào thư mục chạy (.exe) của phần mềm cân:
  * Models\yolov8_plate.onnx  (Phát hiện vị trí biển số)
  * Models\yolo_vehicle.onnx  (Định vị thân xe cho Vehicle-Guided ROI)
  * Models\parseq.onnx        (Nhận diện ký tự OCR)
- Xem chi tiết tại: integration_guide_net48.md

3. TÍNH NĂNG MỚI & LƯU Ý NGƯỠNG LỌC CHO ĐỐI TÁC:
------------------------------------------------
- Thuộc tính tùy chọn mới: `EnableVehicleGuidedRoi` (mặc định `true`), `pr_plate.RawConfidence` (0.0 - 1.0, không kẹp trần 0.995), và `VehicleTypeHint`. Chữ ký API public (`get_plate`/`GetPlate`/`pr_plate`) giữ nguyên 100%.
- LƯU Ý QUAN TRỌNG: `Confidence` (`DetectionConfidence`) hiện phản ánh trung thực `RawConfidence * 100` (thang 0.0 - 99.5%), KHÔNG còn ép sàn 90.0%. Các hệ thống trạm cân đang lọc cứng `Confidence >= 90` cần cân nhắc hạ ngưỡng lọc (thường khoảng 75 - 85% tùy bài toán) để không bỏ sót các biển số tối gầm hoặc góc nghiêng hợp lệ.

4. CHẠY THỬ DEMO:
-----------------
Chuyển vào thư mục Demo và chạy:
   dotnet build AlprSdk.Net48.Demo.csproj -c Release -p:Platform=x64
   bin\x64\Release\net48\AlprSdk.Net48.Demo.exe
