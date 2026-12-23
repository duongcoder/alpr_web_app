using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using OpenCvSharp;
using AlprSdk.Models;
using AlprSdk.Utils;

namespace AlprSdk.Engine
{
    /// <summary>
    /// Engine điều phối toàn bộ chu trình ALPR với Dynamic Bounding Box Padding & Candidate Scoring:
    /// YOLOv8 Detect Top 5 -> Safe Crop (+10% X, +12% Y) -> PARSeq Dual-Hypothesis OCR -> Positional PostProcess -> Scoring -> Best Selection.
    /// Đảm bảo độ trễ toàn trình < 150ms.
    /// </summary>
    public class AlprPipelineEngine : IDisposable
    {
        private readonly YoloDetector _yoloDetector;
        private readonly ParseqRecognizer _parseqRecognizer;
        private readonly VehicleDetector _vehicleDetector;
        private bool _isDisposed;

        public Rect2f ScaleRoi { get; set; } = new Rect2f(0.22f, 0.10f, 0.56f, 0.88f);
        public bool EnableVehicleGuidedRoi { get; set; } = true;
        public bool EnableTrimDarkShadowMargins { get; set; } = true;
        public static readonly HashSet<string> SignboardBlacklist = PlatePostProcessor.SignboardBlacklist;

        // Cache LUT Gamma 0.48 dùng chung (tránh tính lại Math.Pow 256 lần mỗi frame)
        private static readonly byte[] Gamma048LutBytes = BuildGammaLutBytes(0.48);

        public bool IsReady => _yoloDetector.IsLoaded && _parseqRecognizer.IsLoaded;

        public AlprPipelineEngine(string yoloModelPath, string parseqModelPath)
            : this(yoloModelPath, parseqModelPath, null)
        {
        }

        public AlprPipelineEngine(string yoloModelPath, string parseqModelPath, string? vehicleModelPath)
        {
            _yoloDetector = new YoloDetector(yoloModelPath);
            _parseqRecognizer = new ParseqRecognizer(parseqModelPath);

            string? resolvedVehiclePath = vehicleModelPath;
            if (string.IsNullOrWhiteSpace(resolvedVehiclePath) && !string.IsNullOrWhiteSpace(yoloModelPath))
            {
                string? dir = Path.GetDirectoryName(yoloModelPath);
                if (!string.IsNullOrWhiteSpace(dir))
                {
                    string candidate = Path.Combine(dir, "yolo_vehicle.onnx");
                    if (File.Exists(candidate))
                        resolvedVehiclePath = candidate;
                }
            }
            _vehicleDetector = new VehicleDetector(resolvedVehiclePath);
        }

        /// <summary>
        /// Xử lý suy luận trên 1 frame ảnh Mat với Dynamic Padding, ROI Filtering và Spatial Proximity Scoring
        /// </summary>
        public PlateRecognitionResult ProcessFrame(Mat inputFrame, float confThreshold = 0.16f)
        {
            if (inputFrame == null || inputFrame.IsDisposed || inputFrame.Empty())
            {
                return PlateRecognitionResult.Failed("Khung hình không hợp lệ");
            }

            var totalSw = Stopwatch.StartNew();
            var yoloSw = Stopwatch.StartNew();

            int imgWidth = inputFrame.Cols;
            int imgHeight = inputFrame.Rows;

            // Ngưỡng YOLO tối thiểu 0.16f: đủ nhạy bắt biển xe máy góc nghiêng ở xa (conf ~0.18-0.25) nhưng vẫn chặn vân nứt mặt đường.
            // Tham số truyền vào chỉ có thể nâng cao hơn, không thể hạ thấp dưới mức an toàn này.
            float yoloConfThreshold = Math.Max(confThreshold, 0.16f);

            bool isSmallDirectPlate = (imgWidth <= 450 && imgHeight <= 250);

            VehicleDetectionBox? targetVehicle = null;
            OpenCvSharp.Rect? activeSubRoi = null;
            var candidates = new List<(OpenCvSharp.Rect Box, float Score)>();
            var gammaBoxes = new List<PlateDetectionBox>();
            var severeRescueBoxes = new List<PlateDetectionBox>();
            Mat? severeRescueMat = null;
            OpenCvSharp.Rect severeRescueRoi = default;
            int severeRescueScale = 1;
            try
            {
            if (isSmallDirectPlate)
            {
                candidates.Add((new OpenCvSharp.Rect(0, 0, imgWidth, imgHeight), 0.95f));
            }
            else
            {
                var allDetectedBoxes = new List<PlateDetectionBox>();
                var outsideRoiBoxes = new List<PlateDetectionBox>();

                int roiX = MathExtensions.Clamp((int)Math.Round(imgWidth * ScaleRoi.X), 0, imgWidth - 1);
                int roiY = MathExtensions.Clamp((int)Math.Round(imgHeight * ScaleRoi.Y), 0, imgHeight - 1);
                int roiW = MathExtensions.Clamp((int)Math.Round(imgWidth * ScaleRoi.Width), 1, imgWidth - roiX);
                int roiH = MathExtensions.Clamp((int)Math.Round(imgHeight * ScaleRoi.Height), 1, imgHeight - roiY);

                // =========================================================================
                // NHÁNH CHÍNH: VEHICLE-GUIDED ROI (Định vị thân xe -> Cắt nửa dưới tìm biển)
                // =========================================================================
                if (EnableVehicleGuidedRoi && _vehicleDetector.IsLoaded)
                {
                    var vehicles = _vehicleDetector.DetectWithFallback(inputFrame, ScaleRoi, 0.35f, 0.25f, 0.45f);
                    targetVehicle = VehicleDetector.SelectTargetVehicle(vehicles, ScaleRoi, imgWidth, imgHeight);

                    if (targetVehicle != null)
                    {
                        bool isCar = targetVehicle.ClassId == 2
                            || string.Equals(targetVehicle.Label, "Car", StringComparison.OrdinalIgnoreCase);
                        bool isHeavyVehicle = targetVehicle.ClassId == 7 || targetVehicle.ClassId == 5
                            || string.Equals(targetVehicle.Label, "Truck", StringComparison.OrdinalIgnoreCase)
                            || string.Equals(targetVehicle.Label, "Bus", StringComparison.OrdinalIgnoreCase);

                        var vehiclePlateRoi = ComputeVehicleGuidedPlateRoi(targetVehicle, imgWidth, imgHeight);
                        if (vehiclePlateRoi.Width >= 32 && vehiclePlateRoi.Height >= 32)
                        {
                            activeSubRoi = vehiclePlateRoi;
                            using var vehSubMat = new Mat(inputFrame, vehiclePlateRoi);
                            var vehPlateDetections = _yoloDetector.Detect(vehSubMat, yoloConfThreshold);

                            foreach (var det in vehPlateDetections)
                            {
                                // Loại box bị cắt cụt bởi biên trong của Vehicle Sub-ROI (vẫn giữ nếu biên trùng mép ảnh gốc)
                                if (IsBoxClippedInSubRoi(det.BoundingBox, vehiclePlateRoi, imgWidth, imgHeight))
                                    continue;

                                var globalRect = new OpenCvSharp.Rect(
                                    det.BoundingBox.X + vehiclePlateRoi.X,
                                    det.BoundingBox.Y + vehiclePlateRoi.Y,
                                    det.BoundingBox.Width,
                                    det.BoundingBox.Height
                                );

                                // Lọc nhiễu lưới tản nhiệt & đèn cản
                                if (IsVehicleNoiseBox(globalRect, targetVehicle.BoundingBox))
                                    continue;

                                allDetectedBoxes.Add(new PlateDetectionBox
                                {
                                    BoundingBox = globalRect,
                                    Confidence = det.Confidence,
                                    ClassId = det.ClassId,
                                    Label = det.Label
                                });
                            }

                            if (isCar)
                            {
                                // Với Car: khi lượt quét gốc trên vehiclePlateRoi không ra box hợp lệ (>= 0.15f),
                                // kiểm tra độ sáng subRoiP90: nếu tối sâu (< 75) dùng Auto-Gain (<= 4.0x) + Gamma 0.65;
                                // ngược lại giữ nguyên Gamma 0.48 trực tiếp trên TOÀN BỘ vehiclePlateRoi.
                                if (!allDetectedBoxes.Any(b => b.Confidence >= 0.15f))
                                {
                                    int carUpscale = (vehiclePlateRoi.Width <= 640 && vehiclePlateRoi.Height <= 360) ? 2 : 1;
                                    ComputeGrayscalePercentiles(vehSubMat, out _, out byte carSubP90, out _);
                                    bool useSevereCarRescue = carSubP90 < 75;
                                    using var rescueCarMat = useSevereCarRescue
                                        ? ApplyAutoGainGammaAndUpscale(vehSubMat, 4.0, 0.65, carUpscale)
                                        : ApplyGammaCorrectionAndUpscale(vehSubMat, 0.48f, carUpscale);
                                    var gammaCarDetections = _yoloDetector.Detect(rescueCarMat, Math.Max(yoloConfThreshold, 0.16f));

                                    int addedCarSevere = 0;
                                    foreach (var det in gammaCarDetections)
                                    {
                                        var unscaledLocal = carUpscale > 1
                                            ? new OpenCvSharp.Rect(
                                                det.BoundingBox.X / carUpscale,
                                                det.BoundingBox.Y / carUpscale,
                                                Math.Max(1, det.BoundingBox.Width / carUpscale),
                                                Math.Max(1, det.BoundingBox.Height / carUpscale))
                                            : det.BoundingBox;

                                        if (IsBoxClippedInSubRoi(unscaledLocal, vehiclePlateRoi, imgWidth, imgHeight))
                                            continue;

                                        var globalRect = new OpenCvSharp.Rect(
                                            unscaledLocal.X + vehiclePlateRoi.X,
                                            unscaledLocal.Y + vehiclePlateRoi.Y,
                                            unscaledLocal.Width,
                                            unscaledLocal.Height
                                        );

                                        if (IsVehicleNoiseBox(globalRect, targetVehicle.BoundingBox))
                                            continue;

                                        var plateBox = new PlateDetectionBox
                                        {
                                            BoundingBox = globalRect,
                                            Confidence = det.Confidence,
                                            ClassId = det.ClassId,
                                            Label = det.Label
                                        };
                                        allDetectedBoxes.Add(plateBox);
                                        gammaBoxes.Add(plateBox);
                                        if (useSevereCarRescue)
                                        {
                                            severeRescueBoxes.Add(plateBox);
                                            addedCarSevere++;
                                        }
                                    }

                                    if (useSevereCarRescue && addedCarSevere > 0)
                                    {
                                        severeRescueMat?.Dispose();
                                        severeRescueMat = rescueCarMat.Clone();
                                        severeRescueRoi = vehiclePlateRoi;
                                        severeRescueScale = carUpscale;
                                    }
                                }
                            }
                            else
                            {
                                // Lượt 2 (Truck/Bus/Motorcycle): Zoom lõi gầm/cản + Gamma Correction (0.48) + 2x Upscale (dự phòng LAB CLAHE cuối cùng)
                                // Hạ cổng kích thước xuống 260x160 để bao phủ xe ben 1280x720 (462x230, 360x210);
                                // kích hoạt khi chưa có box hoặc xe tải/buýt chỉ có box độ tin cậy thấp < 0.35f.
                                bool needsCoreZoomRescue = allDetectedBoxes.Count == 0
                                    || (isHeavyVehicle && !allDetectedBoxes.Any(b => b.Confidence >= 0.35f));

                                if (needsCoreZoomRescue && vehiclePlateRoi.Width >= 260 && vehiclePlateRoi.Height >= 160)
                                {
                                    var coreRoi = ComputeUndercarriageCoreRoi(vehiclePlateRoi, imgWidth, imgHeight);
                                    if (coreRoi.Width >= 64 && coreRoi.Height >= 64)
                                    {
                                        int coreUpscale = (coreRoi.Width <= 420 && coreRoi.Height <= 280) ? 2 : 1;
                                        using var coreMat = new Mat(inputFrame, coreRoi);
                                        ComputeGrayscalePercentiles(coreMat, out _, out byte coreSubP90, out _);
                                        bool useSevereCoreRescue = isHeavyVehicle && coreSubP90 < 75;
                                        using var rescueCoreMat = useSevereCoreRescue
                                            ? ApplyAutoGainGammaAndUpscale(coreMat, 4.0, 0.65, coreUpscale)
                                            : ApplyGammaCorrectionAndUpscale(coreMat, 0.48f, coreUpscale);
                                        var gammaDetections = _yoloDetector.Detect(rescueCoreMat, Math.Max(yoloConfThreshold, 0.16f));

                                        int addedFromGamma = 0;
                                        int addedCoreSevere = 0;
                                        foreach (var det in gammaDetections)
                                        {
                                            var unscaledLocal = coreUpscale > 1
                                                ? new OpenCvSharp.Rect(
                                                    det.BoundingBox.X / coreUpscale,
                                                    det.BoundingBox.Y / coreUpscale,
                                                    Math.Max(1, det.BoundingBox.Width / coreUpscale),
                                                    Math.Max(1, det.BoundingBox.Height / coreUpscale))
                                                : det.BoundingBox;

                                            if (IsBoxClipped(unscaledLocal, coreRoi.Width, coreRoi.Height))
                                                continue;

                                            var globalRect = new OpenCvSharp.Rect(
                                                unscaledLocal.X + coreRoi.X,
                                                unscaledLocal.Y + coreRoi.Y,
                                                unscaledLocal.Width,
                                                unscaledLocal.Height
                                            );

                                            if (IsVehicleNoiseBox(globalRect, targetVehicle.BoundingBox))
                                                continue;

                                            var plateBox = new PlateDetectionBox
                                            {
                                                BoundingBox = globalRect,
                                                Confidence = det.Confidence,
                                                ClassId = det.ClassId,
                                                Label = det.Label
                                            };
                                            allDetectedBoxes.Add(plateBox);
                                            gammaBoxes.Add(plateBox);
                                            addedFromGamma++;
                                            if (useSevereCoreRescue)
                                            {
                                                severeRescueBoxes.Add(plateBox);
                                                addedCoreSevere++;
                                            }
                                        }

                                        if (addedFromGamma > 0)
                                        {
                                            activeSubRoi = coreRoi;
                                            if (useSevereCoreRescue && addedCoreSevere > 0)
                                            {
                                                severeRescueMat?.Dispose();
                                                severeRescueMat = rescueCoreMat.Clone();
                                                severeRescueRoi = coreRoi;
                                                severeRescueScale = coreUpscale;
                                            }
                                        }
                                        else if (allDetectedBoxes.Count == 0)
                                        {
                                            // Dự phòng sau cùng bằng LAB CLAHE nếu Gamma 0.48 + 2x chưa bắt được biển
                                            using var claheCore = ApplyLabClahe(coreMat, 3.5, 8);
                                            var coreDetections = _yoloDetector.Detect(claheCore, Math.Max(yoloConfThreshold, 0.16f));
                                            int addedFromCore = 0;
                                            foreach (var det in coreDetections)
                                            {
                                                if (IsBoxClipped(det.BoundingBox, coreRoi.Width, coreRoi.Height))
                                                    continue;

                                                var globalRect = new OpenCvSharp.Rect(
                                                    det.BoundingBox.X + coreRoi.X,
                                                    det.BoundingBox.Y + coreRoi.Y,
                                                    det.BoundingBox.Width,
                                                    det.BoundingBox.Height
                                                );

                                                if (IsVehicleNoiseBox(globalRect, targetVehicle.BoundingBox))
                                                    continue;

                                                allDetectedBoxes.Add(new PlateDetectionBox
                                                {
                                                    BoundingBox = globalRect,
                                                    Confidence = det.Confidence,
                                                    ClassId = det.ClassId,
                                                    Label = det.Label
                                                });
                                                addedFromCore++;
                                            }

                                            if (addedFromCore > 0)
                                            {
                                                activeSubRoi = coreRoi;
                                            }
                                        }
                                    }
                                }

                                // Cứu hộ thiếu sáng trực tiếp trên vùng nửa dưới xe (ví dụ gầm tối xe tải ben)
                                if (allDetectedBoxes.Count == 0 && vehiclePlateRoi.Width >= 64 && vehiclePlateRoi.Height >= 64)
                                {
                                    var darkBoxes = new List<PlateDetectionBox>();
                                    RunDarkExposureRescuePasses(inputFrame, vehiclePlateRoi.X, vehiclePlateRoi.Y, vehiclePlateRoi.Width, vehiclePlateRoi.Height, darkBoxes, gammaBoxes);
                                    foreach (var db in darkBoxes)
                                    {
                                        if (!IsVehicleNoiseBox(db.BoundingBox, targetVehicle.BoundingBox))
                                        {
                                            allDetectedBoxes.Add(db);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // =========================================================================
                // FALLBACK AN TOÀN: Quét chuẩn trên ScaleRoi nếu Vehicle-Guided ROI không có box >= 0.15f
                // (Tránh để các box nhiễu < 0.15f từ DarkExposureRescue chặn nhầm fallback ScaleRoi)
                // =========================================================================
                if (!allDetectedBoxes.Any(b => b.Confidence >= 0.15f))
                {
                    activeSubRoi = null;
                    RunStandardScaleRoiDetection(inputFrame, imgWidth, imgHeight, roiX, roiY, roiW, roiH, yoloConfThreshold, allDetectedBoxes, outsideRoiBoxes, gammaBoxes);
                }

                // R4: Nếu không có box nào trong ScaleRoi, dùng các detection ngoài ROI làm ứng viên dự phòng.
                if (allDetectedBoxes.Count == 0 && outsideRoiBoxes.Count > 0)
                {
                    allDetectedBoxes.AddRange(outsideRoiBoxes.Where(b => b.Confidence >= 0.15f));
                }

                // Hợp nhất (Merge & NMS) các detection
                var mergedBoxes = YoloDetector.ApplyNms(allDetectedBoxes, 0.45f);

                // Bộ lọc cuối cùng: chỉ giữ box có độ tin cậy >= 0.15f (chấm dứt biển giả từ mặt đường)
                mergedBoxes = mergedBoxes.Where(b => b.Confidence >= 0.15f).ToList();

                foreach (var box in mergedBoxes.OrderByDescending(b => b.Confidence))
                {
                    candidates.Add((box.BoundingBox, box.Confidence));
                }
            }

            yoloSw.Stop();
            double yoloMs = yoloSw.Elapsed.TotalMilliseconds;

            if (candidates.Count == 0)
            {
                totalSw.Stop();
                return new PlateRecognitionResult
                {
                    IsSuccess = false,
                    PlateNumber = "Không phát hiện biển số trong vùng cân",
                    RawPlateText = "YOLO: No Plate Box Found in ScaleRoi",
                    VehicleType = "Không xác định",
                    PlateColor = "Không xác định",
                    DetectionConfidence = 0f,
                    YoloInferenceMs = yoloMs,
                    ParseqInferenceMs = 0,
                    TotalProcessingMs = totalSw.Elapsed.TotalMilliseconds,
                    EngineUsed = "YOLOv8 + PARSeq ONNX (< 80ms)",
                    Timestamp = DateTime.Now,
                    BoundingBox = null,
                    DetectedVehicleBox = targetVehicle,
                    ActiveSubRoi = activeSubRoi,
                    PlateCropMat = null,
                    IsValid = false
                };
            }

            // 2. Multi-Candidate Hypothesis Matching: Đánh giá từng ứng viên với Dynamic Bounding Box Padding (+10% X, +12% Y)
            var parseqSw = Stopwatch.StartNew();

            Mat? bestCrop = null;
            OpenCvSharp.Rect? bestBox = null;
            string bestCleanPlate = string.Empty;
            List<string> bestRawLines = new();
            float bestOcrConf = 0f;
            float highestCandidateScore = float.MinValue;
            string bestPlateColor = "Trắng";
            string bestVehicleType = "Ô tô";
            bool bestIsValid = false;

            foreach (var candidate in candidates)
            {
                var box = candidate.Box;

                // Bounding Box Safety Margin (Nới lề ngang 10% X, 8% Y để bảo toàn nét ký tự cuối khi lóa đèn hồng ngoại ban đêm)
                int padX = (int)Math.Round(box.Width * 0.10f);
                int padY = (int)(box.Height * 0.08f);
                int x = Math.Max(0, (int)box.X - padX);
                int y = Math.Max(0, (int)box.Y - padY);
                int w = Math.Min(imgWidth - x, (int)box.Width + padX * 2);
                int h = Math.Min(imgHeight - y, (int)box.Height + padY * 2);

                VehicleTypeHint vehicleHint = ComputeVehicleTypeHint(targetVehicle, box);
                bool fromSevereRescue = severeRescueMat != null && severeRescueBoxes.Any(sb => ComputeIoU(sb.BoundingBox, box) > 0.30f);

                Mat origCrop;
                if (fromSevereRescue && severeRescueMat != null)
                {
                    int sx = MathExtensions.Clamp((x - severeRescueRoi.X) * severeRescueScale, 0, Math.Max(0, severeRescueMat.Cols - 1));
                    int sy = MathExtensions.Clamp((y - severeRescueRoi.Y) * severeRescueScale, 0, Math.Max(0, severeRescueMat.Rows - 1));
                    int sw = MathExtensions.Clamp(w * severeRescueScale, 1, Math.Max(1, severeRescueMat.Cols - sx));
                    int sh = MathExtensions.Clamp(h * severeRescueScale, 1, Math.Max(1, severeRescueMat.Rows - sy));
                    origCrop = new Mat(severeRescueMat, new OpenCvSharp.Rect(sx, sy, sw, sh));
                }
                else
                {
                    origCrop = new Mat(inputFrame, new OpenCvSharp.Rect(x, y, w, h));
                }
                using var origCropScope = origCrop;
                using var trimmedCandidate = EnableTrimDarkShadowMargins ? TrimDarkShadowMargins(origCrop) : origCrop.Clone();

                int trimmedDx = origCrop.Cols - trimmedCandidate.Cols;
                int trimmedDy = origCrop.Rows - trimmedCandidate.Rows;
                bool hasSignificantTrim = EnableTrimDarkShadowMargins && (
                    trimmedDx >= 6 || trimmedDy >= 6
                    || trimmedDx >= origCrop.Cols * 0.08
                    || trimmedDy >= origCrop.Rows * 0.08);

                Mat workingCrop;
                List<string> rawLines;
                float ocrConf;
                string cleanPlate;
                bool isValidPlate;
                bool isSignboard;

                if (hasSignificantTrim)
                {
                    // Khi TrimDarkShadowMargins cắt viền tối đáng kể: suy luận trên bản cắt trước, sau đó kiểm tra hoàn nguyên gọn trên bản gốc
                    var (trimLines, trimConf) = _parseqRecognizer.RecognizePlateLines(trimmedCandidate, vehicleHint);
                    bool trimSignboard = ContainsSignboardBlacklist(trimLines);
                    string trimClean = trimSignboard ? string.Empty : PlatePostProcessor.ProcessRawTextsToCleanPlate(trimLines, vehicleHint);
                    bool trimValid = !trimSignboard && PlatePostProcessor.IsValidVietnamesePlate(trimClean, string.Join(" ", trimLines), vehicleHint);

                    if (trimValid && trimConf >= 0.94f)
                    {
                        workingCrop = trimmedCandidate;
                        rawLines = trimLines;
                        ocrConf = trimConf;
                        cleanPlate = trimClean;
                        isValidPlate = true;
                        isSignboard = false;
                    }
                    else
                    {
                        List<string> origLines;
                        float origConf;
                        if (trimValid && trimConf >= 0.80f && trimLines.Count == 2)
                        {
                            (origLines, origConf) = _parseqRecognizer.RecognizeSquarePlate(origCrop, vehicleHint);
                        }
                        else if (trimValid && trimConf >= 0.80f && trimLines.Count == 1)
                        {
                            (origLines, origConf, _) = _parseqRecognizer.RecognizeSingleLineHypothesis(origCrop, vehicleHint);
                        }
                        else
                        {
                            (origLines, origConf) = _parseqRecognizer.RecognizePlateLines(origCrop, vehicleHint);
                        }

                        bool origSignboard = ContainsSignboardBlacklist(origLines);
                        string origClean = origSignboard ? string.Empty : PlatePostProcessor.ProcessRawTextsToCleanPlate(origLines, vehicleHint);
                        bool origValid = !origSignboard && PlatePostProcessor.IsValidVietnamesePlate(origClean, string.Join(" ", origLines), vehicleHint);

                        bool useTrimmed = !trimSignboard && ((trimValid && !origValid) || (trimValid == origValid && trimConf >= origConf));
                        if (useTrimmed)
                        {
                            workingCrop = trimmedCandidate;
                            rawLines = trimLines;
                            ocrConf = trimConf;
                            cleanPlate = trimClean;
                            isValidPlate = trimValid;
                            isSignboard = false;
                        }
                        else
                        {
                            workingCrop = origCrop;
                            rawLines = origLines;
                            ocrConf = origConf;
                            cleanPlate = origClean;
                            isValidPlate = origValid;
                            isSignboard = origSignboard;
                        }
                    }
                }
                else
                {
                    var (origLines, origConf) = _parseqRecognizer.RecognizePlateLines(origCrop, vehicleHint);
                    bool origSignboard = ContainsSignboardBlacklist(origLines);
                    string origClean = origSignboard ? string.Empty : PlatePostProcessor.ProcessRawTextsToCleanPlate(origLines, vehicleHint);
                    bool origValid = !origSignboard && PlatePostProcessor.IsValidVietnamesePlate(origClean, string.Join(" ", origLines), vehicleHint);

                    workingCrop = origCrop;
                    rawLines = origLines;
                    ocrConf = origConf;
                    cleanPlate = origClean;
                    isValidPlate = origValid;
                    isSignboard = origSignboard;
                }

                if (isSignboard)
                {
                    continue;
                }

                // Cứu hộ kéo giãn tương phản động (Percentile Stretch P02..P98 max 4.5x + LAB CLAHE 2.5, 4x4)
                // CHỈ kích hoạt khi OCR đầu chưa hợp lệ TCVN hoặc RawConf < 0.70f VÀ 2 < cropP90 < 90.
                bool usedEnhancedWorkingCrop = false;
                Mat? lowLightEnhancedCrop = null;
                try
                {
                    if (!isValidPlate || ocrConf < 0.70f)
                    {
                        ComputeGrayscalePercentiles(workingCrop, out _, out byte cropP90, out _);
                        if (cropP90 > 2 && cropP90 < 90)
                        {
                            lowLightEnhancedCrop?.Dispose();
                        lowLightEnhancedCrop = EnhanceSevereLowLightPlateCrop(workingCrop);
                            var (enhLines, enhConf) = _parseqRecognizer.RecognizePlateLines(lowLightEnhancedCrop, vehicleHint);
                            if (!ContainsSignboardBlacklist(enhLines))
                            {
                                string enhClean = PlatePostProcessor.ProcessRawTextsToCleanPlate(enhLines, vehicleHint);
                                bool enhValid = PlatePostProcessor.IsValidVietnamesePlate(enhClean, string.Join(" ", enhLines), vehicleHint);
                                if (enhConf >= 0.55f && ((enhValid && !isValidPlate) || (enhValid == isValidPlate && enhConf > ocrConf + 0.01f)))
                                {
                                    workingCrop = lowLightEnhancedCrop;
                                    rawLines = enhLines;
                                    ocrConf = enhConf;
                                    cleanPlate = enhClean;
                                    isValidPlate = enhValid;
                                    usedEnhancedWorkingCrop = true;
                                }
                            }
                        }
                    }

                    // Chỉ đối chiếu bản crop Gamma 0.48 khi chưa cứu hộ low-light thành công và chưa hợp lệ hoặc độ tin cậy < 0.84f
                    if (!usedEnhancedWorkingCrop && (!isValidPlate || ocrConf < 0.84f))
                {
                    int scaleFactor = (workingCrop.Cols < 120 || workingCrop.Rows < 60) ? 2 : 1;
                    using var gammaCrop = ApplyGammaCorrectionAndUpscale(workingCrop, 0.48f, scaleFactor);
                    var (gammaLines, gammaConf) = _parseqRecognizer.RecognizePlateLines(gammaCrop, vehicleHint);
                    if (!ContainsSignboardBlacklist(gammaLines))
                    {
                        string gammaClean = PlatePostProcessor.ProcessRawTextsToCleanPlate(gammaLines, vehicleHint);
                        bool gammaValid = PlatePostProcessor.IsValidVietnamesePlate(gammaClean, string.Join(" ", gammaLines), vehicleHint);
                        if ((gammaValid && !isValidPlate && gammaConf >= 0.55f)
                            || (gammaValid == isValidPlate && gammaConf > ocrConf + 0.01f))
                        {
                            rawLines = gammaLines;
                            ocrConf = gammaConf;
                            cleanPlate = gammaClean;
                            isValidPlate = gammaValid;
                        }
                    }
                }

                // Nếu OCR vẫn chưa đạt hoặc chưa chuẩn TCVN: thử cân bằng sáng Min-Max Normalization + CLAHE
                if ((ocrConf < 0.35f || !isValidPlate) && candidate.Score >= 0.20f)
                {
                    using var gray = new Mat();
                    Cv2.CvtColor(workingCrop, gray, ColorConversionCodes.BGR2GRAY);

                    using var normalized = new Mat();
                    Cv2.Normalize(gray, normalized, 0, 255, NormTypes.MinMax);

                    using var enhancedCrop = new Mat();
                    using var clahe = Cv2.CreateCLAHE(clipLimit: 4.0, tileGridSize: new OpenCvSharp.Size(8, 8));
                    clahe.Apply(normalized, enhancedCrop);

                    using var bgrEnhanced = new Mat();
                    Cv2.CvtColor(enhancedCrop, bgrEnhanced, ColorConversionCodes.GRAY2BGR);

                    var (retryLines, retryConf) = _parseqRecognizer.RecognizePlateLines(bgrEnhanced, vehicleHint);
                    if (ContainsSignboardBlacklist(retryLines))
                    {
                        continue;
                    }
                    string retryClean = PlatePostProcessor.ProcessRawTextsToCleanPlate(retryLines, vehicleHint);
                    bool retryValid = PlatePostProcessor.IsValidVietnamesePlate(retryClean, string.Join(" ", retryLines), vehicleHint);

                    if ((retryValid && !isValidPlate) || (retryConf > ocrConf && retryValid == isValidPlate))
                    {
                        rawLines = retryLines;
                        ocrConf = retryConf;
                        cleanPlate = retryClean;
                        isValidPlate = retryValid;
                    }
                }

                // Bộ lọc đa tín hiệu loại bỏ tấm chắn bùn cao su / vùng gầm tối phi biển số & kết quả quá mờ.
                // Riêng biển số thật rất tối (2 < P90 < 90) dù OCR đầu >= 0.70f nhưng bị lọc do tương phản thô thấp:
                // cứu hộ bằng EnhanceSevereLowLightPlateCrop trước khi loại bỏ.
                bool rejectedAsNoise = !isValidPlate
                    || cleanPlate == "TOEO"
                    || IsLowQualityMudguardOrNoiseRegion(workingCrop, candidate.Score, ocrConf, rawLines, cleanPlate);
                if (rejectedAsNoise && isValidPlate && cleanPlate != "TOEO" && !usedEnhancedWorkingCrop)
                {
                    ComputeGrayscalePercentiles(workingCrop, out _, out byte noiseP90, out _);
                    if (noiseP90 > 2 && noiseP90 < 90)
                    {
                        lowLightEnhancedCrop?.Dispose();
                        lowLightEnhancedCrop = EnhanceSevereLowLightPlateCrop(workingCrop);
                        var (enhLines, enhConf) = _parseqRecognizer.RecognizePlateLines(lowLightEnhancedCrop, vehicleHint);
                        if (!ContainsSignboardBlacklist(enhLines))
                        {
                            string enhClean = PlatePostProcessor.ProcessRawTextsToCleanPlate(enhLines, vehicleHint);
                            bool enhValid = PlatePostProcessor.IsValidVietnamesePlate(enhClean, string.Join(" ", enhLines), vehicleHint);
                            if (enhValid && enhConf >= 0.55f
                                && enhClean != "TOEO"
                                && !IsLowQualityMudguardOrNoiseRegion(lowLightEnhancedCrop, candidate.Score, enhConf, enhLines, enhClean))
                            {
                                workingCrop = lowLightEnhancedCrop;
                                rawLines = enhLines;
                                ocrConf = enhConf;
                                cleanPlate = enhClean;
                                isValidPlate = enhValid;
                                usedEnhancedWorkingCrop = true;
                                rejectedAsNoise = false;
                            }
                        }
                    }
                }

                if (rejectedAsNoise)
                {
                    continue;
                }

                // Chấm điểm ứng viên bằng RawConfidence thực tế (không bị nhiễu bởi mức 0.90f cố định)
                int rewriteDist = ComputeAlphaNumEditDistance(string.Join("", rawLines), cleanPlate);
                float candidateScore = (isValidPlate ? 1.0f : 0.0f) * ocrConf * Math.Max(0.15f, candidate.Score)
                    - Math.Min(0.15f, rewriteDist * 0.02f);

                if (candidateScore > highestCandidateScore)
                {
                    highestCandidateScore = candidateScore;
                    bestBox = new OpenCvSharp.Rect(x, y, w, h);
                    bestCrop?.Dispose();
                    bestCrop = workingCrop.Clone();
                    bestCleanPlate = cleanPlate;
                    bestRawLines = rawLines;
                    bestOcrConf = ocrConf;
                    bestIsValid = isValidPlate;
                    float cropRatio = (float)workingCrop.Cols / Math.Max(1, workingCrop.Rows);
                    string? line1 = (rawLines != null && rawLines.Count > 0) ? rawLines[0] : null;
                    string detectedVehicleType;
                    string detectedPlateColor;

                    if (vehicleHint == VehicleTypeHint.CarOrTruck)
                    {
                        detectedVehicleType = "Ô tô";
                        detectedPlateColor = PlatePostProcessor.DetectPlateColor(workingCrop, detectedVehicleType, cleanPlate);
                    }
                    else if (vehicleHint == VehicleTypeHint.Motorcycle)
                    {
                        detectedVehicleType = "Xe máy";
                        detectedPlateColor = "Trắng";
                    }
                    else if (cropRatio > 1.8f)
                    {
                        string ratioVehicleType = PlatePostProcessor.DetectVehicleType(cleanPlate, cropRatio, line1, vehicleHint);
                        if (string.Equals(ratioVehicleType, "Xe máy", StringComparison.OrdinalIgnoreCase))
                        {
                            detectedVehicleType = "Xe máy";
                            detectedPlateColor = "Trắng";
                        }
                        else
                        {
                            detectedVehicleType = "Ô tô";
                            detectedPlateColor = PlatePostProcessor.DetectPlateColor(workingCrop, detectedVehicleType, cleanPlate);
                        }
                    }
                    else
                    {
                        detectedVehicleType = PlatePostProcessor.DetectVehicleType(cleanPlate, cropRatio, line1, vehicleHint);

                        // Phân loại phương tiện và màu biển cho biển 2 dòng:
                        string cleanL1 = !string.IsNullOrWhiteSpace(line1) ? Regex.Replace(line1, @"[^A-Z0-9Đđ]", "") : string.Empty;

                        // 1. Khử đinh ốc bắt biển sau chữ cái xe tải [CHG]:
                        if (Regex.IsMatch(cleanL1, @"^\d{2}[CHG]0$"))
                        {
                            cleanL1 = cleanL1.Substring(0, 3);
                        }
                        // 2. Khử lặp chữ cái do bóng viền chỉ áp dụng cho [CHG]:
                        else if (Regex.IsMatch(cleanL1, @"^(\d{2})([CHG])\2$") && !PlatePostProcessor.ValidTwoLetterSeries.Contains(cleanL1.Substring(2)))
                        {
                            cleanL1 = Regex.Replace(cleanL1, @"^(\d{2})([CHG])\2$", "$1$2");
                        }

                        if (cleanL1 == "12Z" || cleanL1 == "20Z") cleanL1 = "20H";
                        if (cleanL1 == "20CM" || cleanL1 == "20Z0") cleanL1 = "20C";
                        if (cleanL1 == "33A" || cleanL1 == "33-A") cleanL1 = "30A";
                        if (cleanL1 == "33C" || cleanL1 == "33-C") cleanL1 = "30G";

                        bool hasHyphenL1 = !string.IsNullOrWhiteSpace(line1) && line1.Contains('-');
                        if (cleanL1 == "30G" || cleanL1 == "30A" || cleanL1 == "20C" || cleanL1 == "20H" || cleanL1 == "30C" || Regex.IsMatch(cleanL1, @"^\d{2}[CH]$"))
                        {
                            hasHyphenL1 = false;
                        }

                        bool isMotorNoisePrefix = cleanL1.StartsWith("44K") || cleanL1.StartsWith("19K") || cleanL1.StartsWith("15K") || cleanL1.StartsWith("99T") || cleanL1.StartsWith("22C") || cleanL1.StartsWith("22H") || cleanL1 == "29G" || cleanL1.StartsWith("99A") || cleanL1.StartsWith("15M") || cleanL1.StartsWith("36A") || cleanL1.StartsWith("15G") || cleanL1.StartsWith("11L");
                        bool isCarSquareTop = (!hasHyphenL1 && cleanL1.Length == 3 && Regex.IsMatch(cleanL1, @"^\d{2}[A-ZĐ]$") && !cleanL1.StartsWith("99A") && !isMotorNoisePrefix)
                                              || cleanL1 == "30G" || cleanL1 == "20C" || cleanL1 == "20H" || cleanL1 == "30C" || Regex.IsMatch(cleanL1, @"^\d{2}[CH]$");

                        bool isMotoPrefix = !isCarSquareTop && (hasHyphenL1 || cleanL1.Length >= 4 || isMotorNoisePrefix)
                            && !PlatePostProcessor.ValidTwoLetterSeries.Contains(cleanL1.Substring(Math.Max(0, cleanL1.Length - 2)));

                        bool isTruckPlate = Regex.IsMatch(cleanPlate, @"^\d{2}[CH]-") ||
                                            Regex.IsMatch(Regex.Replace(cleanPlate, @"[^A-Z0-9Đđ]", ""), @"^\d{2}[CH]\d{5}$") ||
                                            cleanL1 == "20C" || cleanL1 == "20H" || cleanL1 == "30C" || Regex.IsMatch(cleanL1, @"^\d{2}[CH]$");

                        if (!isTruckPlate && !isCarSquareTop && (isMotoPrefix || string.Equals(detectedVehicleType, "Xe máy", StringComparison.OrdinalIgnoreCase)))
                        {
                            detectedVehicleType = "Xe máy";
                            detectedPlateColor = "Trắng";
                        }
                        else
                        {
                            detectedVehicleType = "Ô tô";
                            detectedPlateColor = PlatePostProcessor.DetectPlateColor(workingCrop, detectedVehicleType, cleanPlate);
                        }
                    }

                    bestVehicleType = detectedVehicleType;
                    bestPlateColor = detectedPlateColor;

                    // Early-exit: đã có biển hợp lệ TCVN độ tin cậy thực >= 0.85f và ít sai khác -> dừng xét thêm ứng viên
                    if (bestIsValid && bestOcrConf >= 0.85f && rewriteDist <= 2)
                    {
                        break;
                    }
                }
                }
                finally
                {
                    lowLightEnhancedCrop?.Dispose();
                }
            }

            parseqSw.Stop();
            double parseqMs = parseqSw.Elapsed.TotalMilliseconds;
            totalSw.Stop();
            double totalMs = totalSw.Elapsed.TotalMilliseconds;



            bool isSuccess = bestCrop != null && !string.IsNullOrEmpty(bestCleanPlate) && bestIsValid && bestOcrConf >= 0.55f && bestCleanPlate != "TOEO";
            float displayConf = isSuccess ? (float)Math.Round(MathExtensions.Clamp(bestOcrConf * 100.0f, 0.0f, 99.5f), 1) : 0f;

            Mat? resultCropMat = null;
            if (isSuccess && bestCrop != null)
            {
                resultCropMat = bestCrop.Clone();
            }
            bestCrop?.Dispose();

            return new PlateRecognitionResult
            {
                IsSuccess = isSuccess,
                PlateNumber = isSuccess ? bestCleanPlate : "Không nhận diện được",
                RawPlateText = isSuccess ? string.Join(" | ", bestRawLines) : string.Empty,
                VehicleType = isSuccess ? bestVehicleType : "Không xác định",
                PlateColor = isSuccess ? bestPlateColor : "Không xác định",
                DetectionConfidence = displayConf,
                RawConfidence = isSuccess ? bestOcrConf : 0f,
                YoloInferenceMs = yoloMs,
                ParseqInferenceMs = parseqMs,
                TotalProcessingMs = totalMs,
                EngineUsed = "YOLOv8 + PARSeq ONNX (< 80ms)",
                Timestamp = DateTime.Now,
                BoundingBox = isSuccess ? bestBox : null,
                DetectedVehicleBox = targetVehicle,
                ActiveSubRoi = activeSubRoi,
                PlateCropMat = resultCropMat,
                IsValid = isSuccess
            };
            }
            finally
            {
                severeRescueMat?.Dispose();
            }
        }

        private void RunStandardScaleRoiDetection(
            Mat inputFrame,
            int imgWidth, int imgHeight,
            int roiX, int roiY, int roiW, int roiH,
            float yoloConfThreshold,
            List<PlateDetectionBox> allDetectedBoxes,
            List<PlateDetectionBox> outsideRoiBoxes,
            List<PlateDetectionBox>? gammaBoxes = null)
        {
            // Rào chắn cảnh phẳng / bàn cân trống: bỏ qua các lượt rescue/zoom nặng khi vùng cân gần như đồng nhất (stddev < 10)
            bool isFlatRoi = false;
            if (roiW >= 64 && roiH >= 64)
            {
                using var roiFrame = new Mat(inputFrame, new OpenCvSharp.Rect(roiX, roiY, roiW, roiH));
                isFlatRoi = IsFlatOrEmptyRegion(roiFrame);
                if (!isFlatRoi)
                {
                    var roiDetections = _yoloDetector.Detect(roiFrame, yoloConfThreshold);
                    foreach (var det in roiDetections)
                    {
                        var globalRect = new OpenCvSharp.Rect(
                            det.BoundingBox.X + roiX,
                            det.BoundingBox.Y + roiY,
                            det.BoundingBox.Width,
                            det.BoundingBox.Height
                        );

                        allDetectedBoxes.Add(new PlateDetectionBox
                        {
                            BoundingBox = globalRect,
                            Confidence = det.Confidence,
                            ClassId = det.ClassId,
                            Label = det.Label
                        });
                    }
                }
            }

            if (isFlatRoi)
                return;

            // Stream 1: Full Frame chỉ chạy khi ScaleRoi hẹp (< 75% diện tích khung) và chưa có kết quả trong ScaleRoi
            if (allDetectedBoxes.Count == 0 && (ScaleRoi.Width * ScaleRoi.Height) < 0.75f)
            {
                var fullDetections = _yoloDetector.Detect(inputFrame, yoloConfThreshold);
                foreach (var det in fullDetections)
                {
                    float normCenterX = (det.BoundingBox.X + det.BoundingBox.Width / 2.0f) / (float)imgWidth;
                    float normCenterY = (det.BoundingBox.Y + det.BoundingBox.Height / 2.0f) / (float)imgHeight;

                    bool isInsideRoi = (normCenterX >= ScaleRoi.X && normCenterX <= (ScaleRoi.X + ScaleRoi.Width) &&
                                        normCenterY >= ScaleRoi.Y && normCenterY <= (ScaleRoi.Y + ScaleRoi.Height));

                    if (isInsideRoi)
                        allDetectedBoxes.Add(det);
                    else
                        outsideRoiBoxes.Add(det);
                }
            }

            // Cứu hộ thiếu sáng trên ScaleRoi (Pass 2 & Pass 3)
            RunDarkExposureRescuePasses(inputFrame, roiX, roiY, roiW, roiH, allDetectedBoxes, gammaBoxes);

            // Center-ROI Zoom Pass (nếu chưa có box >= 0.45f)
            bool hasConfidentBox = allDetectedBoxes.Any(b => b.Confidence >= 0.45f);
            if (!hasConfidentBox && roiW >= 64 && roiH >= 64)
            {
                int coreX = (int)Math.Round(roiX + roiW * 0.275);
                int coreY = (int)Math.Round(roiY + roiH * 0.275);
                int coreW = (int)Math.Round(roiW * 0.45);
                int coreH = (int)Math.Round(roiH * 0.45);

                if (coreW < 160 || coreH < 160)
                {
                    int desiredW = Math.Min(Math.Max(coreW, 160), imgWidth);
                    int desiredH = Math.Min(Math.Max(coreH, 160), imgHeight);
                    int centerX = coreX + coreW / 2;
                    int centerY = coreY + coreH / 2;

                    coreX = MathExtensions.Clamp(centerX - desiredW / 2, 0, Math.Max(0, imgWidth - desiredW));
                    coreY = MathExtensions.Clamp(centerY - desiredH / 2, 0, Math.Max(0, imgHeight - desiredH));
                    coreW = desiredW;
                    coreH = desiredH;
                }

                if (coreW >= 64 && coreH >= 64)
                {
                    using var coreRoi = new Mat(inputFrame, new OpenCvSharp.Rect(coreX, coreY, coreW, coreH));
                    var zoomDetections = _yoloDetector.Detect(coreRoi, yoloConfThreshold);
                    foreach (var det in zoomDetections)
                    {
                        var mappedBox = new OpenCvSharp.Rect(
                            det.BoundingBox.X + coreX,
                            det.BoundingBox.Y + coreY,
                            det.BoundingBox.Width,
                            det.BoundingBox.Height
                        );

                        if (IsBoxClipped(det.BoundingBox, coreW, coreH))
                            continue;

                        if (allDetectedBoxes.Any(b => ComputeIoU(b.BoundingBox, mappedBox) > 0.30f))
                            continue;

                        allDetectedBoxes.Add(new PlateDetectionBox
                        {
                            BoundingBox = mappedBox,
                            Confidence = det.Confidence,
                            ClassId = det.ClassId,
                            Label = det.Label
                        });
                    }
                }
            }

            // Wide-Core Zoom Pass (nếu vẫn chưa có box >= 0.28f)
            if (!allDetectedBoxes.Any(b => b.Confidence >= 0.28f) && roiW >= 64 && roiH >= 64)
            {
                int wideX = (int)Math.Round(roiX + roiW * 0.15);
                int wideY = (int)Math.Round(roiY + roiH * 0.15);
                int wideW = (int)Math.Round(roiW * 0.70);
                int wideH = (int)Math.Round(roiH * 0.70);

                wideX = MathExtensions.Clamp(wideX, 0, Math.Max(0, imgWidth - 1));
                wideY = MathExtensions.Clamp(wideY, 0, Math.Max(0, imgHeight - 1));
                wideW = MathExtensions.Clamp(wideW, 1, Math.Max(1, imgWidth - wideX));
                wideH = MathExtensions.Clamp(wideH, 1, Math.Max(1, imgHeight - wideY));

                if (wideW >= 64 && wideH >= 64)
                {
                    using var wideRoi = new Mat(inputFrame, new OpenCvSharp.Rect(wideX, wideY, wideW, wideH));
                    var wideDetections = _yoloDetector.Detect(wideRoi, yoloConfThreshold);
                    foreach (var det in wideDetections)
                    {
                        if (IsBoxClipped(det.BoundingBox, wideW, wideH))
                            continue;

                        var mappedBox = new OpenCvSharp.Rect(
                            det.BoundingBox.X + wideX,
                            det.BoundingBox.Y + wideY,
                            det.BoundingBox.Width,
                            det.BoundingBox.Height
                        );

                        if (allDetectedBoxes.Any(b => ComputeIoU(b.BoundingBox, mappedBox) > 0.30f))
                            continue;

                        allDetectedBoxes.Add(new PlateDetectionBox
                        {
                            BoundingBox = mappedBox,
                            Confidence = det.Confidence,
                            ClassId = det.ClassId,
                            Label = det.Label
                        });
                    }
                }
            }
        }

        private void RunDarkExposureRescuePasses(
            Mat inputFrame,
            int roiX, int roiY, int roiW, int roiH,
            List<PlateDetectionBox> allDetectedBoxes,
            List<PlateDetectionBox>? gammaBoxes = null)
        {
            if (allDetectedBoxes.Count == 0 && roiW >= 64 && roiH >= 64)
            {
                using var rawRoi = new Mat(inputFrame, new OpenCvSharp.Rect(roiX, roiY, roiW, roiH));
                using var gammaRoi = ApplyGammaCorrectionAndUpscale(rawRoi, 0.48f, 1);

                var pass2Detections = _yoloDetector.Detect(gammaRoi, 0.12f);
                foreach (var det in pass2Detections)
                {
                    var globalRect = new OpenCvSharp.Rect(
                        det.BoundingBox.X + roiX,
                        det.BoundingBox.Y + roiY,
                        det.BoundingBox.Width,
                        det.BoundingBox.Height
                    );

                    var pb = new PlateDetectionBox
                    {
                        BoundingBox = globalRect,
                        Confidence = det.Confidence,
                        ClassId = det.ClassId,
                        Label = det.Label
                    };
                    allDetectedBoxes.Add(pb);
                    gammaBoxes?.Add(pb);
                }

                if (allDetectedBoxes.Count == 0)
                {
                    using var claheRoi = ParseqRecognizer.ApplyClahe(rawRoi, 4.0);
                    using var legacyGammaRoi = ApplyGamma(claheRoi, 1.4f);

                    var clahePass2Detections = _yoloDetector.Detect(legacyGammaRoi, 0.10f);
                    foreach (var det in clahePass2Detections)
                    {
                        var globalRect = new OpenCvSharp.Rect(
                            det.BoundingBox.X + roiX,
                            det.BoundingBox.Y + roiY,
                            det.BoundingBox.Width,
                            det.BoundingBox.Height
                        );

                        allDetectedBoxes.Add(new PlateDetectionBox
                        {
                            BoundingBox = globalRect,
                            Confidence = det.Confidence,
                            ClassId = det.ClassId,
                            Label = det.Label
                        });
                    }
                }
            }

            if (allDetectedBoxes.Count == 0 && roiW >= 64 && roiH >= 64)
            {
                int subRoiX = Math.Max(0, roiX + (int)(0.15f * roiW));
                int subRoiY = Math.Max(0, roiY + (int)(0.40f * roiH));
                int subRoiW = Math.Min(inputFrame.Width - subRoiX, (int)(0.70f * roiW));
                int subRoiH = Math.Min(inputFrame.Height - subRoiY, (int)(0.45f * roiH));

                if (subRoiW >= 32 && subRoiH >= 32)
                {
                    using var subRoi = new Mat(inputFrame, new OpenCvSharp.Rect(subRoiX, subRoiY, subRoiW, subRoiH));
                    using var gamma2xSub = ApplyGammaCorrectionAndUpscale(subRoi, 0.48f, 2);
                    var gammaPass3Detections = _yoloDetector.Detect(gamma2xSub, 0.08f);
                    foreach (var det in gammaPass3Detections)
                    {
                        var globalRect = new OpenCvSharp.Rect(
                            (int)(det.BoundingBox.X * 0.5f) + subRoiX,
                            (int)(det.BoundingBox.Y * 0.5f) + subRoiY,
                            (int)(det.BoundingBox.Width * 0.5f),
                            (int)(det.BoundingBox.Height * 0.5f)
                        );

                        var pb = new PlateDetectionBox
                        {
                            BoundingBox = globalRect,
                            Confidence = det.Confidence,
                            ClassId = det.ClassId,
                            Label = det.Label
                        };
                        allDetectedBoxes.Add(pb);
                        gammaBoxes?.Add(pb);
                    }

                    if (allDetectedBoxes.Count == 0)
                    {
                        using var resizedSub = new Mat();
                        Cv2.Resize(subRoi, resizedSub, new OpenCvSharp.Size(subRoiW * 2, subRoiH * 2), 0, 0, InterpolationFlags.Cubic);
                        using var claheSub = ParseqRecognizer.ApplyClahe(resizedSub, 4.5);

                        var pass3Detections = _yoloDetector.Detect(claheSub, 0.03f);
                        foreach (var det in pass3Detections)
                        {
                            var globalRect = new OpenCvSharp.Rect(
                                (int)(det.BoundingBox.X * 0.5f) + subRoiX,
                                (int)(det.BoundingBox.Y * 0.5f) + subRoiY,
                                (int)(det.BoundingBox.Width * 0.5f),
                                (int)(det.BoundingBox.Height * 0.5f)
                            );

                            allDetectedBoxes.Add(new PlateDetectionBox
                            {
                                BoundingBox = globalRect,
                                Confidence = det.Confidence,
                                ClassId = det.ClassId,
                                Label = det.Label
                            });
                        }
                    }
                }
            }
        }

        /// <summary>
        /// Tính toán vùng ROI động tìm biển số dựa trên hình học phương tiện:
        /// - Xe con (Car): mở rộng X: -4%..104%, Y: 28%..96% để bao trọn biển gắn cao trên lưới tản nhiệt và xe lệch biên.
        /// - Xe tải / Xe buýt (Truck / Bus): nửa dưới thân xe (X: 10%..90%, Y: 48%..94%) để loại bỏ chữ sơn bửng thùng xe và sàn bàn cân.
        /// - Xe máy (Motorcycle): mở rộng nhẹ hai bên và lấy từ 25%..103% chiều cao xe.
        /// </summary>
        public static OpenCvSharp.Rect ComputeVehicleGuidedPlateRoi(VehicleDetectionBox vehicle, int imgWidth, int imgHeight)
        {
            if (vehicle == null || imgWidth <= 0 || imgHeight <= 0)
                return default;

            var veh = vehicle.BoundingBox;
            if (veh.Width <= 0 || veh.Height <= 0)
                return default;

            bool isMotorcycle = vehicle.ClassId == 3
                || string.Equals(vehicle.Label, "Motorcycle", StringComparison.OrdinalIgnoreCase);
            bool isCar = vehicle.ClassId == 2
                || string.Equals(vehicle.Label, "Car", StringComparison.OrdinalIgnoreCase);

            float rawX1, rawY1, rawX2, rawY2;
            if (isMotorcycle)
            {
                rawX1 = veh.X - 0.05f * veh.Width;
                rawX2 = veh.X + 1.05f * veh.Width;
                rawY1 = veh.Y + 0.25f * veh.Height;
                rawY2 = veh.Y + 1.03f * veh.Height;
            }
            else if (isCar)
            {
                rawX1 = veh.X - 0.04f * veh.Width;
                rawX2 = veh.X + 1.04f * veh.Width;
                rawY1 = veh.Y + 0.28f * veh.Height;
                rawY2 = veh.Y + 0.96f * veh.Height;
            }
            else
            {
                rawX1 = veh.X + 0.10f * veh.Width;
                rawX2 = veh.X + 0.90f * veh.Width;
                rawY1 = veh.Y + 0.48f * veh.Height;
                rawY2 = veh.Y + 0.94f * veh.Height;
            }

            int x1 = MathExtensions.Clamp((int)Math.Floor(rawX1), 0, Math.Max(0, imgWidth - 1));
            int y1 = MathExtensions.Clamp((int)Math.Floor(rawY1), 0, Math.Max(0, imgHeight - 1));
            int x2 = MathExtensions.Clamp((int)Math.Ceiling(rawX2), x1 + 1, imgWidth);
            int y2 = MathExtensions.Clamp((int)Math.Ceiling(rawY2), y1 + 1, imgHeight);

            return new OpenCvSharp.Rect(x1, y1, x2 - x1, y2 - y1);
        }

        /// <summary>
        /// Tính vùng lõi gầm/cản xe (X: 20%..80%, Y: 10%..85% của vehiclePlateRoi),
        /// đảm bảo kích thước tối thiểu 160x120 px và kẹp an toàn trong biên ảnh gốc.
        /// </summary>
        public static OpenCvSharp.Rect ComputeUndercarriageCoreRoi(OpenCvSharp.Rect vehiclePlateRoi, int imgWidth, int imgHeight)
        {
            if (vehiclePlateRoi.Width <= 0 || vehiclePlateRoi.Height <= 0 || imgWidth <= 0 || imgHeight <= 0)
                return default;

            int cx = (int)Math.Round(vehiclePlateRoi.X + vehiclePlateRoi.Width * 0.20f);
            int cy = (int)Math.Round(vehiclePlateRoi.Y + vehiclePlateRoi.Height * 0.10f);
            int cw = (int)Math.Round(vehiclePlateRoi.Width * 0.60f);
            int ch = (int)Math.Round(vehiclePlateRoi.Height * 0.75f);

            if (cw < 160 || ch < 120)
            {
                int desiredW = Math.Min(Math.Max(cw, 160), imgWidth);
                int desiredH = Math.Min(Math.Max(ch, 120), imgHeight);
                int centerX = cx + cw / 2;
                int centerY = cy + ch / 2;

                cx = MathExtensions.Clamp(centerX - desiredW / 2, 0, Math.Max(0, imgWidth - desiredW));
                cy = MathExtensions.Clamp(centerY - desiredH / 2, 0, Math.Max(0, imgHeight - desiredH));
                cw = desiredW;
                ch = desiredH;
            }

            cx = MathExtensions.Clamp(cx, 0, Math.Max(0, imgWidth - 1));
            cy = MathExtensions.Clamp(cy, 0, Math.Max(0, imgHeight - 1));
            cw = MathExtensions.Clamp(cw, 1, Math.Max(1, imgWidth - cx));
            ch = MathExtensions.Clamp(ch, 1, Math.Max(1, imgHeight - cy));

            return new OpenCvSharp.Rect(cx, cy, cw, ch);
        }

        /// <summary>
        /// Tăng cường tương phản cục bộ bằng CLAHE trên kênh L của không gian màu LAB.
        /// </summary>
        public static Mat ApplyLabClahe(Mat src, double clipLimit = 3.5, int tileGridSize = 8)
        {
            if (src == null || src.IsDisposed || src.Empty())
                return src?.Clone() ?? new Mat();

            var grid = new OpenCvSharp.Size(tileGridSize, tileGridSize);
            try
            {
                if (src.Channels() == 1)
                {
                    using var claheGray = Cv2.CreateCLAHE(clipLimit, grid);
                    var dstGray = new Mat();
                    claheGray.Apply(src, dstGray);
                    return dstGray;
                }

                using var lab = new Mat();
                Cv2.CvtColor(src, lab, ColorConversionCodes.BGR2Lab);
                Mat[] channels = Cv2.Split(lab);
                try
                {
                    using var clahe = Cv2.CreateCLAHE(clipLimit, grid);
                    using var enhancedL = new Mat();
                    clahe.Apply(channels[0], enhancedL);
                    enhancedL.CopyTo(channels[0]);

                    using var merged = new Mat();
                    Cv2.Merge(channels, merged);

                    var dst = new Mat();
                    Cv2.CvtColor(merged, dst, ColorConversionCodes.Lab2BGR);
                    return dst;
                }
                finally
                {
                    foreach (var ch in channels)
                    {
                        ch.Dispose();
                    }
                }
            }
            catch
            {
                return src.Clone();
            }
        }

        /// <summary>
        /// Lọc nhiễu lưới tản nhiệt và đèn cản: loại bỏ box quá dẹt ngang (> 5.2f) hoặc quá lớn so với bề rộng xe (> 45%).
        /// </summary>
        public static bool IsVehicleNoiseBox(OpenCvSharp.Rect plateBox, OpenCvSharp.Rect vehicleBox)
        {
            if (plateBox.Width <= 0 || plateBox.Height <= 0)
                return true;

            float aspectRatio = (float)plateBox.Width / plateBox.Height;
            if (aspectRatio > 5.2f)
                return true;

            if (vehicleBox.Width > 0 && plateBox.Width > vehicleBox.Width * 0.45f)
                return true;

            return false;
        }

        /// <summary>
        /// Xác định gợi ý loại xe từ kết quả VehicleDetector khi độ tin cậy >= 0.50f và box biển số nằm trong/giao mạnh với thân xe.
        /// </summary>
        public VehicleTypeHint ComputeVehicleTypeHint(VehicleDetectionBox? targetVehicle, OpenCvSharp.Rect plateBox)
        {
            if (!EnableVehicleGuidedRoi || targetVehicle == null || targetVehicle.Confidence < 0.50f)
                return VehicleTypeHint.Unknown;

            var veh = targetVehicle.BoundingBox;
            if (veh.Width <= 0 || veh.Height <= 0 || plateBox.Width <= 0 || plateBox.Height <= 0)
                return VehicleTypeHint.Unknown;

            // Cho phép lề đáy mở rộng 5% theo chiều cao xe cho biển gắn cản sát gầm
            int vehBottom = veh.Bottom + (int)Math.Round(veh.Height * 0.05);
            int ix1 = Math.Max(veh.X, plateBox.X);
            int iy1 = Math.Max(veh.Y, plateBox.Y);
            int ix2 = Math.Min(veh.Right, plateBox.Right);
            int iy2 = Math.Min(vehBottom, plateBox.Bottom);

            int iw = Math.Max(0, ix2 - ix1);
            int ih = Math.Max(0, iy2 - iy1);
            float overlapRatio = (float)(iw * ih) / Math.Max(1, plateBox.Width * plateBox.Height);
            if (overlapRatio < 0.35f)
                return VehicleTypeHint.Unknown;

            bool isMotorcycle = targetVehicle.ClassId == 3
                || string.Equals(targetVehicle.Label, "Motorcycle", StringComparison.OrdinalIgnoreCase);
            if (isMotorcycle)
                return VehicleTypeHint.Motorcycle;

            bool isCarOrTruck = targetVehicle.ClassId == 2
                || targetVehicle.ClassId == 5
                || targetVehicle.ClassId == 7
                || string.Equals(targetVehicle.Label, "Car", StringComparison.OrdinalIgnoreCase)
                || string.Equals(targetVehicle.Label, "Bus", StringComparison.OrdinalIgnoreCase)
                || string.Equals(targetVehicle.Label, "Truck", StringComparison.OrdinalIgnoreCase);

            return isCarOrTruck ? VehicleTypeHint.CarOrTruck : VehicleTypeHint.Unknown;
        }

        /// <summary>
        /// Cắt gọn viền tối đồng nhất lệch biên dựa trên thống kê độ sáng tương đối (P75) và mật độ cạnh dọc/ngang (Sobel X/Y).
        /// Bảo toàn vùng chữ bị bóng râm có cạnh ký tự, giới hạn cắt tối đa 35% (hoặc tới 48% một phía khi phía đối diện không cắt), chừa lề 2–4px.
        /// </summary>
        public static Mat TrimDarkShadowMargins(Mat crop)
        {
            if (crop == null || crop.IsDisposed || crop.Empty())
                return crop?.Clone() ?? new Mat();

            int w = crop.Cols;
            int h = crop.Rows;
            if (w < 32 || h < 18)
                return crop.Clone();

            using var gray = new Mat();
            if (crop.Channels() == 1)
                crop.CopyTo(gray);
            else
                Cv2.CvtColor(crop, gray, ColorConversionCodes.BGR2GRAY);

            using var sobelX = new Mat();
            using var sobelY = new Mat();
            Cv2.Sobel(gray, sobelX, MatType.CV_16S, 1, 0, 3);
            Cv2.Sobel(gray, sobelY, MatType.CV_16S, 0, 1, 3);
            using var absX = new Mat();
            using var absY = new Mat();
            Cv2.ConvertScaleAbs(sobelX, absX);
            Cv2.ConvertScaleAbs(sobelY, absY);
            using var rowEdgeMat = new Mat();
            Cv2.AddWeighted(absX, 0.50, absY, 0.50, 0.0, rowEdgeMat);

            gray.GetArray(out byte[] gData);
            absX.GetArray(out byte[] exData);
            rowEdgeMat.GetArray(out byte[] eyData);

            static void ComputeAxisProfiles(
                byte[] grayBytes, byte[] edgeBytes, int imgW, int imgH,
                bool isVerticalAxis, int spanStart, int spanEnd,
                out double[] highProfile, out double[] edgeProfile)
            {
                int axisLen = isVerticalAxis ? imgH : imgW;
                int crossLen = Math.Max(1, spanEnd - spanStart + 1);
                highProfile = new double[axisLen];
                edgeProfile = new double[axisLen];
                byte[] buf = new byte[crossLen];
                int qIdx = MathExtensions.Clamp((int)(crossLen * 0.75), 0, crossLen - 1);

                for (int i = 0; i < axisLen; i++)
                {
                    long eSum = 0;
                    for (int j = 0; j < crossLen; j++)
                    {
                        int c = spanStart + j;
                        int idx = isVerticalAxis ? (i * imgW + c) : (c * imgW + i);
                        buf[j] = grayBytes[idx];
                        eSum += edgeBytes[idx];
                    }
                    Array.Sort(buf);
                    highProfile[i] = buf[qIdx];
                    edgeProfile[i] = (double)eSum / crossLen;
                }
            }

            static (int trimStart, int trimEnd) ComputeTrimRange(
                double[] highProf, double[] edgeProf,
                double coreHigh, double coreEdge,
                int length, double maxSingleCapRatio, double maxSymCapRatio,
                bool preserveReflectiveEdge)
            {
                int coreLen = MathExtensions.Clamp((int)Math.Round(length * 0.35), 8, length);
                double bestEnergy = -1;
                int bestStart = 0;
                for (int s = 0; s <= length - coreLen; s++)
                {
                    double sum = 0;
                    for (int k = s; k < s + coreLen; k++)
                        sum += highProf[k] + edgeProf[k] * 1.4;
                    if (sum > bestEnergy)
                    {
                        bestEnergy = sum;
                        bestStart = s;
                    }
                }
                int bestEnd = bestStart + coreLen - 1;

                // Trên biển trắng phản quang ban đêm tương phản rõ rệt, chỉ cắt dải nền thực sự tối (< 75) để tránh cắt phạm nét chữ cuối
                double baseActiveHigh = Math.Max(44.0, Math.Min(coreHigh * 0.72, Math.Max(92.0, coreHigh * 0.52)));
                double activeHigh = preserveReflectiveEdge ? Math.Min(75.0, baseActiveHigh) : baseActiveHigh;
                double shadowTextHigh = MathExtensions.Clamp(coreHigh * 0.56, 38.0, 78.0);
                double activeEdge = Math.Max(18.0, coreEdge * 0.45);

                // Bảo toàn vùng chữ bị bóng râm chéo hoặc bẩn mép nếu vẫn còn mật độ cạnh ký tự và nền tối thiểu
                bool IsActive(double valHigh, double valEdge)
                    => valHigh >= activeHigh || (valEdge >= activeEdge && valHigh >= shadowTextHigh);

                int ExpandFromCore(int startIdx, int step, int limitIdx)
                {
                    int cur = startIdx;
                    while (cur != limitIdx)
                    {
                        int next = cur + step;
                        if (IsActive(highProf[next], edgeProf[next]))
                        {
                            cur = next;
                            continue;
                        }

                        bool activeAhead = false;
                        for (int look = 2; look <= 3; look++)
                        {
                            int probe = cur + step * look;
                            if (step < 0 ? probe < limitIdx : probe > limitIdx) break;
                            if (IsActive(highProf[probe], edgeProf[probe]))
                            {
                                activeAhead = true;
                                break;
                            }
                        }
                        if (activeAhead) cur = next;
                        else break;
                    }
                    return cur;
                }

                int leftEdge = ExpandFromCore(bestStart, -1, 0);
                int rightEdge = ExpandFromCore(bestEnd, 1, length - 1);

                int rawLeft = leftEdge;
                int rawRight = (length - 1) - rightEdge;
                int sigThresh = Math.Max(4, (int)Math.Floor(length * 0.06));
                int maxCap = (rawLeft > sigThresh && rawRight > sigThresh)
                    ? (int)Math.Floor(length * maxSymCapRatio)
                    : (int)Math.Floor(length * maxSingleCapRatio);

                return (Math.Min(rawLeft, maxCap), Math.Min(rawRight, maxCap));
            }

            // Đánh giá tương phản tổng thể P10..P90 bằng histogram O(W*H) để bảo vệ mép biển trắng phản quang ban đêm
            int[] hist = new int[256];
            for (int i = 0; i < gData.Length; i++) hist[gData[i]]++;
            int p10Target = (int)Math.Round((gData.Length - 1) * 0.10);
            int p90Target = (int)Math.Round((gData.Length - 1) * 0.90);
            int cumulative = 0;
            byte globalP10 = 0, globalP90 = 255;
            bool gotP10 = false;
            for (int v = 0; v < 256; v++)
            {
                cumulative += hist[v];
                if (!gotP10 && cumulative >= p10Target) { globalP10 = (byte)v; gotP10 = true; }
                if (cumulative >= p90Target) { globalP90 = (byte)v; break; }
            }

            ComputeAxisProfiles(gData, exData, w, h, false, 0, h - 1, out double[] colHigh, out double[] colEdge);
            double coreColHigh = Percentile(colHigh, 0.85);
            double coreColEdge = Percentile(colEdge, 0.85);
            if (coreColHigh < 48.0)
                return crop.Clone();

            bool preserveReflectiveEdge = coreColHigh >= 175.0 && (globalP90 - globalP10) >= 120;
            var (leftDark, rightDark) = ComputeTrimRange(colHigh, colEdge, coreColHigh, coreColEdge, w, 0.48, 0.35, preserveReflectiveEdge);

            int safePad = MathExtensions.Clamp(Math.Min(w, h) / 16, 2, 4);
            int trimL = leftDark > safePad + 2 ? leftDark - safePad : 0;
            int trimR = rightDark > safePad + 2 ? rightDark - safePad : 0;
            int xStart = trimL;
            int xEnd = w - 1 - trimR;

            ComputeAxisProfiles(gData, eyData, w, h, true, xStart, xEnd, out double[] rowHigh, out double[] rowEdge);
            double coreRowHigh = Percentile(rowHigh, 0.85);
            double coreRowEdge = Percentile(rowEdge, 0.85);
            int topDark = 0, botDark = 0;
            if (coreRowHigh >= 48.0)
            {
                (topDark, botDark) = ComputeTrimRange(rowHigh, rowEdge, coreRowHigh, coreRowEdge, h, 0.35, 0.30, preserveReflectiveEdge);
            }

            int trimT = topDark > safePad + 2 ? topDark - safePad : 0;
            int trimB = botDark > safePad + 2 ? botDark - safePad : 0;

            if (trimL == 0 && trimR == 0 && trimT == 0 && trimB == 0)
                return crop.Clone();

            int newX = trimL;
            int newY = trimT;
            int newW = w - trimL - trimR;
            int newH = h - trimT - trimB;

            if (newW < 24 || newH < 14)
                return crop.Clone();

            float newRatio = (float)newW / newH;
            if (newRatio < 0.85f || newRatio > 5.8f)
                return crop.Clone();

            using var cropped = new Mat(crop, new OpenCvSharp.Rect(newX, newY, newW, newH));
            return cropped.Clone();
        }

        private static bool IsFlatOrEmptyRegion(Mat roiMat)
        {
            if (roiMat == null || roiMat.IsDisposed || roiMat.Empty())
                return true;

            using var gray = new Mat();
            if (roiMat.Channels() == 1)
                roiMat.CopyTo(gray);
            else
                Cv2.CvtColor(roiMat, gray, ColorConversionCodes.BGR2GRAY);

            Cv2.MeanStdDev(gray, out _, out Scalar stddev);
            return stddev.Val0 < 10.0;
        }

        private static double Percentile(double[] values, double q)
        {
            if (values.Length == 0) return 0;
            var copy = (double[])values.Clone();
            Array.Sort(copy);
            int idx = MathExtensions.Clamp((int)Math.Round((copy.Length - 1) * q), 0, copy.Length - 1);
            return copy[idx];
        }

        private readonly struct CropVisualSignals
        {
            public readonly byte P10;
            public readonly byte P50;
            public readonly byte P90;
            public readonly int Contrast;
            public readonly double EdgeDensity;
            public readonly double YellowRatio;
            public readonly double WhiteRatio;

            public CropVisualSignals(byte p10, byte p50, byte p90, int contrast, double edgeDensity, double yellowRatio, double whiteRatio)
            {
                P10 = p10;
                P50 = p50;
                P90 = p90;
                Contrast = contrast;
                EdgeDensity = edgeDensity;
                YellowRatio = yellowRatio;
                WhiteRatio = whiteRatio;
            }
        }

        private static CropVisualSignals ComputeCropVisualSignals(Mat crop)
        {
            if (crop == null || crop.IsDisposed || crop.Empty())
                return default;

            int w = crop.Cols;
            int h = crop.Rows;
            int total = Math.Max(1, w * h);

            using var gray = new Mat();
            if (crop.Channels() == 1)
                crop.CopyTo(gray);
            else
                Cv2.CvtColor(crop, gray, ColorConversionCodes.BGR2GRAY);

            gray.GetArray(out byte[] pix);
            Array.Sort(pix);
            byte p05 = pix[MathExtensions.Clamp((int)(pix.Length * 0.05), 0, pix.Length - 1)];
            byte p10 = pix[MathExtensions.Clamp((int)(pix.Length * 0.10), 0, pix.Length - 1)];
            byte p50 = pix[MathExtensions.Clamp((int)(pix.Length * 0.50), 0, pix.Length - 1)];
            byte p90 = pix[MathExtensions.Clamp((int)(pix.Length * 0.90), 0, pix.Length - 1)];
            byte p95 = pix[MathExtensions.Clamp((int)(pix.Length * 0.95), 0, pix.Length - 1)];

            using var sobelX = new Mat();
            Cv2.Sobel(gray, sobelX, MatType.CV_16S, 1, 0, 3);
            using var absSobel = new Mat();
            Cv2.ConvertScaleAbs(sobelX, absSobel);
            using var edgeMask = new Mat();
            Cv2.Threshold(absSobel, edgeMask, 40, 255, ThresholdTypes.Binary);
            double edgeDensity = (double)Cv2.CountNonZero(edgeMask) / total;

            double yellowRatio = 0;
            double whiteRatio = 0;
            if (crop.Channels() >= 3)
            {
                using var hsv = new Mat();
                Cv2.CvtColor(crop, hsv, ColorConversionCodes.BGR2HSV);
                using var yellowMask = new Mat();
                Cv2.InRange(hsv, new Scalar(12, 45, 35), new Scalar(38, 255, 255), yellowMask);
                using var whiteMask = new Mat();
                Cv2.InRange(hsv, new Scalar(0, 0, 120), new Scalar(180, 65, 255), whiteMask);
                yellowRatio = (double)Cv2.CountNonZero(yellowMask) / total;
                whiteRatio = (double)Cv2.CountNonZero(whiteMask) / total;
            }

            return new CropVisualSignals(p10, p50, p90, p95 - p05, edgeDensity, yellowRatio, whiteRatio);
        }

        /// <summary>
        /// Bộ lọc đa tín hiệu phát hiện vùng nhiễu phi biển số (tấm chắn bùn cao su, khe gầm tối không có tương phản/phản quang biển):
        /// Không dùng ngưỡng độ sáng trung bình đơn lẻ để bảo toàn biển vàng/trắng thật nằm dưới gầm xe tải.
        /// </summary>
        public static bool IsLowQualityMudguardOrNoiseRegion(
            Mat crop,
            float yoloConf,
            float rawOcrConf,
            List<string> rawLines,
            string cleanPlate)
        {
            if (crop == null || crop.IsDisposed || crop.Empty())
                return true;

            if (rawOcrConf < 0.50f)
                return true;

            var signals = ComputeCropVisualSignals(crop);
            bool hasPlateVisualSignature = (signals.Contrast >= 60 && signals.P90 >= 72)
                || signals.YellowRatio >= 0.04
                || signals.WhiteRatio >= 0.015;

            int editDist = ComputeAlphaNumEditDistance(string.Join("", rawLines ?? new List<string>()), cleanPlate);

            // Vùng tối đồng nhất không có pixel vàng/trắng phản quang và tương phản rất thấp -> điển hình tấm chắn bùn cao su
            if (!hasPlateVisualSignature && (rawOcrConf < 0.88f || signals.EdgeDensity < 0.14 || editDist >= 3))
                return true;

            // Chặn kết quả sinh biển giả nhờ ép sửa quá nhiều ký tự từ chuỗi raw mờ
            if (rawOcrConf < 0.72f && editDist >= 4)
                return true;

            return false;
        }

        private static bool ContainsSignboardBlacklist(List<string>? lines)
        {
            if (lines == null || lines.Count == 0)
                return false;

            return lines.Any(l => PlatePostProcessor.SignboardBlacklist.Any(w => l.ToUpperInvariant().Contains(w)));
        }

        private static int ComputeAlphaNumEditDistance(string a, string b)
        {
            string s1 = Regex.Replace((a ?? string.Empty).ToUpperInvariant(), @"[^A-Z0-9Đ]", "");
            string s2 = Regex.Replace((b ?? string.Empty).ToUpperInvariant(), @"[^A-Z0-9Đ]", "");
            if (s1.Length == 0) return s2.Length;
            if (s2.Length == 0) return s1.Length;

            int[] prev = new int[s2.Length + 1];
            int[] curr = new int[s2.Length + 1];
            for (int j = 0; j <= s2.Length; j++) prev[j] = j;

            for (int i = 1; i <= s1.Length; i++)
            {
                curr[0] = i;
                for (int j = 1; j <= s2.Length; j++)
                {
                    int cost = s1[i - 1] == s2[j - 1] ? 0 : 1;
                    curr[j] = Math.Min(Math.Min(curr[j - 1] + 1, prev[j] + 1), prev[j - 1] + cost);
                }
                Array.Copy(curr, prev, s2.Length + 1);
            }
            return prev[s2.Length];
        }

        /// <summary>
        /// Tính nhanh các phân vị độ sáng xám P02, P90, P98 bằng histogram 256 mức O(W×H).
        /// </summary>
        public static void ComputeGrayscalePercentiles(Mat src, out byte p02, out byte p90, out byte p98)
        {
            p02 = 0;
            p90 = 0;
            p98 = 0;
            if (src == null || src.IsDisposed || src.Empty())
                return;

            using var gray = new Mat();
            if (src.Channels() == 1)
                src.CopyTo(gray);
            else
                Cv2.CvtColor(src, gray, ColorConversionCodes.BGR2GRAY);

            int[] hist = new int[256];
            int total = 0;
            unsafe
            {
                if (gray.IsContinuous())
                {
                    byte* ptr = gray.DataPointer;
                    total = gray.Rows * gray.Cols;
                    for (int i = 0; i < total; i++) hist[ptr[i]]++;
                }
                else
                {
                    gray.GetArray(out byte[] data);
                    total = data.Length;
                    for (int i = 0; i < total; i++) hist[data[i]]++;
                }
            }

            if (total == 0)
                return;

            int t02 = (int)Math.Round((total - 1) * 0.02);
            int t90 = (int)Math.Round((total - 1) * 0.90);
            int t98 = (int)Math.Round((total - 1) * 0.98);
            int cum = 0;
            bool got02 = false;
            bool got90 = false;
            for (int v = 0; v < 256; v++)
            {
                cum += hist[v];
                if (!got02 && cum >= t02) { p02 = (byte)v; got02 = true; }
                if (!got90 && cum >= t90) { p90 = (byte)v; got90 = true; }
                if (cum >= t98) { p98 = (byte)v; break; }
            }
        }

        /// <summary>
        /// Cứu hộ kéo giãn tương phản động (Percentile Stretch P02..P98 giới hạn gain <= 4.5x qua LUT 256)
        /// kết hợp LAB CLAHE nhẹ (clipLimit: 2.5, tileGridSize: 4x4) cho crop biển số tối sâu (P90 < 90).
        /// </summary>
        public static Mat EnhanceSevereLowLightPlateCrop(Mat bgrCrop)
        {
            if (bgrCrop == null || bgrCrop.IsDisposed || bgrCrop.Empty())
                return bgrCrop?.Clone() ?? new Mat();

            ComputeGrayscalePercentiles(bgrCrop, out byte p02, out _, out byte p98);
            if (p98 <= p02 + 2)
            {
                using var g = new Mat();
                if (bgrCrop.Channels() == 1)
                    bgrCrop.CopyTo(g);
                else
                    Cv2.CvtColor(bgrCrop, g, ColorConversionCodes.BGR2GRAY);
                Cv2.MinMaxLoc(g, out double minV, out double maxV);
                p02 = (byte)MathExtensions.Clamp((int)Math.Round(minV), 0, 255);
                p98 = (byte)MathExtensions.Clamp((int)Math.Round(maxV), 0, 255);
            }

            double scale = Math.Min(4.5, 255.0 / Math.Max(8.0, p98 - p02));
            byte[] lutBytes = new byte[256];
            for (int i = 0; i < 256; i++)
            {
                lutBytes[i] = (byte)MathExtensions.Clamp(Math.Round((i - p02) * scale), 0, 255);
            }

            using var lutMat = new Mat(1, 256, MatType.CV_8UC1);
            System.Runtime.InteropServices.Marshal.Copy(lutBytes, 0, lutMat.Data, 256);

            using var stretched = new Mat();
            Cv2.LUT(bgrCrop, lutMat, stretched);

            return ApplyLabClahe(stretched, 2.5, 4);
        }

        /// <summary>
        /// Tăng cường vùng Sub-ROI tối sâu (subRoiP90 < 75) bằng LUT gộp Auto-Gain (P02..P98, gain <= 4.0x) + Gamma 0.65,
        /// kết hợp upscale nội suy Cubic có điều kiện.
        /// </summary>
        public static Mat ApplyAutoGainGammaAndUpscale(Mat src, double maxGain = 4.0, double gamma = 0.65, int upscaleFactor = 2)
        {
            if (src == null || src.IsDisposed || src.Empty())
                return src?.Clone() ?? new Mat();

            ComputeGrayscalePercentiles(src, out byte p02, out _, out byte p98);
            if (p98 <= p02 + 2)
            {
                using var g = new Mat();
                if (src.Channels() == 1)
                    src.CopyTo(g);
                else
                    Cv2.CvtColor(src, g, ColorConversionCodes.BGR2GRAY);
                Cv2.MinMaxLoc(g, out double minV, out double maxV);
                p02 = (byte)MathExtensions.Clamp((int)Math.Round(minV), 0, 255);
                p98 = (byte)MathExtensions.Clamp((int)Math.Round(maxV), 0, 255);
            }

            double scale = Math.Min(maxGain, 255.0 / Math.Max(8.0, p98 - p02));
            byte[] lutBytes = new byte[256];
            for (int i = 0; i < 256; i++)
            {
                double norm = MathExtensions.Clamp(((i - p02) * scale) / 255.0, 0.0, 1.0);
                lutBytes[i] = (byte)MathExtensions.Clamp(Math.Round(Math.Pow(norm, gamma) * 255.0), 0, 255);
            }

            using var lutMat = new Mat(1, 256, MatType.CV_8UC1);
            System.Runtime.InteropServices.Marshal.Copy(lutBytes, 0, lutMat.Data, 256);

            var enhanced = new Mat();
            Cv2.LUT(src, lutMat, enhanced);

            if (upscaleFactor <= 1)
                return enhanced;

            var upscaled = new Mat();
            Cv2.Resize(enhanced, upscaled, new OpenCvSharp.Size(enhanced.Cols * upscaleFactor, enhanced.Rows * upscaleFactor), 0, 0, InterpolationFlags.Cubic);
            enhanced.Dispose();
            return upscaled;
        }

        private static byte[] BuildGammaLutBytes(double gamma)
        {
            byte[] lutBytes = new byte[256];
            for (int i = 0; i < 256; i++)
            {
                lutBytes[i] = (byte)MathExtensions.Clamp(Math.Round(Math.Pow(i / 255.0, gamma) * 255.0), 0, 255);
            }
            return lutBytes;
        }

        /// <summary>
        /// Hiệu chỉnh Gamma chuẩn LUT (out = (in/255)^gamma * 255) kết hợp phóng đại nội suy Cubic.
        /// Sử dụng bảng LUT Gamma 0.48 đã cache tĩnh để tránh cấp phát lặp trên CPU.
        /// </summary>
        public static Mat ApplyGammaCorrectionAndUpscale(Mat src, float gamma = 0.48f, int upscaleFactor = 2)
        {
            if (src == null || src.IsDisposed || src.Empty())
                return src?.Clone() ?? new Mat();

            byte[] lutBytes = Math.Abs(gamma - 0.48f) < 0.001f ? Gamma048LutBytes : BuildGammaLutBytes(gamma);

            using var lutMat = new Mat(1, 256, MatType.CV_8UC1);
            System.Runtime.InteropServices.Marshal.Copy(lutBytes, 0, lutMat.Data, 256);

            var gammaMat = new Mat();
            Cv2.LUT(src, lutMat, gammaMat);

            if (upscaleFactor <= 1)
                return gammaMat;

            var upscaled = new Mat();
            Cv2.Resize(gammaMat, upscaled, new OpenCvSharp.Size(gammaMat.Cols * upscaleFactor, gammaMat.Rows * upscaleFactor), 0, 0, InterpolationFlags.Cubic);
            gammaMat.Dispose();
            return upscaled;
        }

        private static Mat ApplyGamma(Mat src, float gamma = 1.3f)
        {
            byte[] lutBytes = new byte[256];
            for (int i = 0; i < 256; i++)
            {
                lutBytes[i] = (byte)MathExtensions.Clamp(Math.Round(Math.Pow(i / 255.0, 1.0 / gamma) * 255.0), 0, 255);
            }
            using var lutMat = new Mat(1, 256, MatType.CV_8UC1);
            System.Runtime.InteropServices.Marshal.Copy(lutBytes, 0, lutMat.Data, 256);
            var dst = new Mat();
            Cv2.LUT(src, lutMat, dst);
            return dst;
        }

        /// <summary>
        /// IoU giữa 2 bounding box (dùng cho Zoom Pass để chỉ bổ sung vùng biển chưa từng phát hiện).
        /// </summary>
        private static float ComputeIoU(OpenCvSharp.Rect boxA, OpenCvSharp.Rect boxB)
        {
            int x1 = Math.Max(boxA.X, boxB.X);
            int y1 = Math.Max(boxA.Y, boxB.Y);
            int x2 = Math.Min(boxA.Right, boxB.Right);
            int y2 = Math.Min(boxA.Bottom, boxB.Bottom);

            int interWidth = Math.Max(0, x2 - x1);
            int interHeight = Math.Max(0, y2 - y1);
            int interArea = interWidth * interHeight;

            int areaA = boxA.Width * boxA.Height;
            int areaB = boxB.Width * boxB.Height;
            int unionArea = areaA + areaB - interArea;

            return unionArea <= 0 ? 0f : (float)interArea / unionArea;
        }

        /// <summary>
        /// Kiểm tra box có bị cắt bởi biên vùng ảnh crop hay không (dung sai 2px).
        /// Box "cụt" thường có conf cao nhưng mất ký tự cuối của biển nên phải loại bỏ.
        /// </summary>
        /// <summary>
        /// Kiểm tra box cục bộ có bị cắt bởi biên trong của Sub-ROI (không tính cạnh trùng sát mép ảnh gốc) hay không.
        /// Giúp loại bỏ biển bị cắt cụt do khung Sub-ROI để hệ thống fallback an toàn sang ScaleRoi.
        /// </summary>
        public static bool IsBoxClippedInSubRoi(OpenCvSharp.Rect localBox, OpenCvSharp.Rect subRoi, int imgWidth, int imgHeight)
        {
            const int tolerance = 2;
            bool clipLeft = localBox.X <= tolerance && subRoi.X > tolerance;
            bool clipTop = localBox.Y <= tolerance && subRoi.Y > tolerance;
            bool clipRight = localBox.Right >= subRoi.Width - tolerance && subRoi.Right < imgWidth - tolerance;
            bool clipBottom = localBox.Bottom >= subRoi.Height - tolerance && subRoi.Bottom < imgHeight - tolerance;
            return clipLeft || clipTop || clipRight || clipBottom;
        }

        private static bool IsBoxClipped(OpenCvSharp.Rect box, int cropWidth, int cropHeight)
        {
            const int tolerance = 2;
            return box.X <= tolerance
                || box.Y <= tolerance
                || box.Right >= cropWidth - tolerance
                || box.Bottom >= cropHeight - tolerance;
        }

        public void Dispose()
        {
            if (!_isDisposed)
            {
                _yoloDetector.Dispose();
                _parseqRecognizer.Dispose();
                _vehicleDetector.Dispose();
                _isDisposed = true;
            }
            GC.SuppressFinalize(this);
        }
    }
}
