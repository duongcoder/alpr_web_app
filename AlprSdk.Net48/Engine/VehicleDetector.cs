using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using AlprSdk.Utils;
using AlprSdk.Models;

namespace AlprSdk.Engine
{
    /// <summary>
    /// Module phát hiện phương tiện giao thông (Car, Motorcycle, Bus, Truck) bằng YOLO ONNX Runtime.
    /// Dùng để xác định khung xe mục tiêu trong vùng bàn cân (Vehicle-Guided ROI).
    /// An toàn fallback: nếu không tìm thấy file yolo_vehicle.onnx, IsLoaded = false và không ném ngoại lệ.
    /// </summary>
    public class VehicleDetector : IDisposable
    {
        private static readonly int[] TargetClassIds = { 2, 3, 5, 7 }; // car, motorcycle, bus, truck

        private readonly InferenceSession? _session;
        private readonly string _inputName;
        private readonly int _inputWidth = 640;
        private readonly int _inputHeight = 640;
        private readonly float[] _inputBuffer = new float[1 * 3 * 640 * 640];
        private readonly float _confThreshold = 0.35f;
        private readonly float _nmsThreshold = 0.45f;
        private bool _isDisposed;

        public bool IsLoaded => _session != null;

        public VehicleDetector(string? modelPath = null)
        {
            string? resolvedPath = ResolveModelPath(modelPath);
            if (!string.IsNullOrEmpty(resolvedPath) && File.Exists(resolvedPath))
            {
                try
                {
                    var options = new SessionOptions
                    {
                        GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
                        ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
                        IntraOpNumThreads = Math.Min(4, Environment.ProcessorCount),
                        InterOpNumThreads = 1
                    };

                    _session = new InferenceSession(resolvedPath, options);
                    _inputName = _session.InputMetadata.Keys.FirstOrDefault() ?? "images";
                }
                catch
                {
                    _session = null;
                    _inputName = "images";
                }
            }
            else
            {
                _inputName = "images";
            }
        }

        private static string? ResolveModelPath(string? modelPath)
        {
            if (!string.IsNullOrWhiteSpace(modelPath))
            {
                if (File.Exists(modelPath))
                    return Path.GetFullPath(modelPath);

                if (Directory.Exists(modelPath))
                {
                    string[] subCandidates =
                    {
                        Path.Combine(modelPath, "yolo_vehicle.onnx"),
                        Path.Combine(modelPath, "Models", "yolo_vehicle.onnx"),
                        Path.Combine(modelPath, "models", "yolo_vehicle.onnx")
                    };
                    string? found = subCandidates.FirstOrDefault(File.Exists);
                    if (found != null)
                        return Path.GetFullPath(found);
                }
            }

            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string[] altPaths =
            {
                Path.Combine(baseDir, "yolo_vehicle.onnx"),
                Path.Combine(baseDir, "Models", "yolo_vehicle.onnx"),
                Path.Combine(baseDir, "models", "yolo_vehicle.onnx"),
                Path.Combine(baseDir, "..", "..", "..", "..", "models", "yolo_vehicle.onnx"),
                Path.Combine(baseDir, "..", "..", "..", "models", "yolo_vehicle.onnx"),
                Path.Combine(baseDir, "..", "..", "models", "yolo_vehicle.onnx"),
                Path.Combine(Directory.GetCurrentDirectory(), "models", "yolo_vehicle.onnx"),
                Path.Combine(Directory.GetCurrentDirectory(), "Models", "yolo_vehicle.onnx"),
                Path.Combine(Directory.GetCurrentDirectory(), "..", "models", "yolo_vehicle.onnx")
            };

            string? resolved = altPaths.FirstOrDefault(File.Exists);
            return resolved != null ? Path.GetFullPath(resolved) : null;
        }

        public static string GetClassLabel(int classId) => classId switch
        {
            2 => "Car",
            3 => "Motorcycle",
            5 => "Bus",
            7 => "Truck",
            _ => "Vehicle"
        };

        public DenseTensor<float> Preprocess(Mat image, out float scale, out float padLeft, out float padTop, out int originalWidth, out int originalHeight)
        {
            originalWidth = image.Cols;
            originalHeight = image.Rows;

            scale = Math.Min((float)_inputWidth / originalWidth, (float)_inputHeight / originalHeight);
            int newWidth = (int)Math.Round(originalWidth * scale);
            int newHeight = (int)Math.Round(originalHeight * scale);
            padLeft = (_inputWidth - newWidth) / 2.0f;
            padTop = (_inputHeight - newHeight) / 2.0f;

            using var resizedMat = new Mat();
            Cv2.Resize(image, resizedMat, new OpenCvSharp.Size(newWidth, newHeight), 0, 0, InterpolationFlags.Linear);

            using var letterboxMat = new Mat(new OpenCvSharp.Size(_inputWidth, _inputHeight), MatType.CV_8UC3, new Scalar(114, 114, 114));
            var roiRect = new OpenCvSharp.Rect((int)padLeft, (int)padTop, newWidth, newHeight);
            using var subMat = new Mat(letterboxMat, roiRect);
            resizedMat.CopyTo(subMat);

            using var rgbMat = new Mat();
            Cv2.CvtColor(letterboxMat, rgbMat, ColorConversionCodes.BGR2RGB);

            int channelStride = _inputHeight * _inputWidth;
            unsafe
            {
                fixed (float* pDst = _inputBuffer)
                {
                    float* rChannel = pDst;
                    float* gChannel = pDst + channelStride;
                    float* bChannel = pDst + (2 * channelStride);

                    byte* pSrc = rgbMat.DataPointer;
                    const float inv255 = 1.0f / 255.0f;

                    for (int y = 0; y < _inputHeight; y++)
                    {
                        int rowOffset = y * _inputWidth * 3;
                        int idxOffset = y * _inputWidth;
                        for (int x = 0; x < _inputWidth; x++)
                        {
                            int srcIdx = rowOffset + (x * 3);
                            int index = idxOffset + x;

                            rChannel[index] = pSrc[srcIdx + 0] * inv255;
                            gChannel[index] = pSrc[srcIdx + 1] * inv255;
                            bChannel[index] = pSrc[srcIdx + 2] * inv255;
                        }
                    }
                }
            }

            return new DenseTensor<float>(_inputBuffer.AsMemory(), new[] { 1, 3, _inputHeight, _inputWidth });
        }

        public List<VehicleDetectionBox> Detect(Mat image, float? confThreshold = null, float? nmsThreshold = null)
        {
            if (_session == null || image == null || image.IsDisposed || image.Empty())
                return new List<VehicleDetectionBox>();

            float conf = confThreshold ?? _confThreshold;
            float nms = nmsThreshold ?? _nmsThreshold;

            var tensor = Preprocess(image, out float scale, out float padLeft, out float padTop, out int origW, out int origH);
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor(_inputName, tensor)
            };

            using var results = _session.Run(inputs);
            var outputTensor = (DenseTensor<float>)results.First().Value;

            return Postprocess(outputTensor, scale, padLeft, padTop, origW, origH, conf, nms);
        }

        /// <summary>
        /// Phát hiện phương tiện trong 1 lần suy luận ONNX duy nhất cho cả ngưỡng chính (0.35f) và dự phòng (0.25f).
        /// Các ứng viên trong dải [fallbackConf..primaryConf) chỉ được giữ nếu vượt qua rào chắn hình học &amp; kết cấu chống nhận nhầm bàn cân trống.
        /// </summary>
        public List<VehicleDetectionBox> DetectWithFallback(
            Mat image,
            Rect2f scaleRoi,
            float primaryConf = 0.35f,
            float fallbackConf = 0.25f,
            float nmsThreshold = 0.45f)
        {
            if (_session == null || image == null || image.IsDisposed || image.Empty())
                return new List<VehicleDetectionBox>();

            var allCandidates = Detect(image, Math.Min(primaryConf, fallbackConf), nmsThreshold);
            if (allCandidates.Count == 0)
                return allCandidates;

            var primaryInRoi = allCandidates.Where(v => v.Confidence >= primaryConf).ToList();
            if (SelectTargetVehicle(primaryInRoi, scaleRoi, image.Cols, image.Rows) != null)
                return primaryInRoi;

            int imgW = image.Cols;
            int imgH = image.Rows;
            int roiX = MathExtensions.Clamp((int)Math.Round(imgW * scaleRoi.X), 0, Math.Max(0, imgW - 1));
            int roiY = MathExtensions.Clamp((int)Math.Round(imgH * scaleRoi.Y), 0, Math.Max(0, imgH - 1));
            int roiW = MathExtensions.Clamp((int)Math.Round(imgW * scaleRoi.Width), 1, Math.Max(1, imgW - roiX));
            int roiH = MathExtensions.Clamp((int)Math.Round(imgH * scaleRoi.Height), 1, Math.Max(1, imgH - roiY));
            var roiRect = new OpenCvSharp.Rect(roiX, roiY, roiW, roiH);

            var guarded = new List<VehicleDetectionBox>();
            foreach (var veh in allCandidates)
            {
                if (veh.Confidence >= primaryConf || IsPlausibleFallbackVehicle(veh, roiRect, image))
                {
                    guarded.Add(veh);
                }
            }
            return guarded;
        }

        /// <summary>
        /// Rào chắn chống nhận diện nhầm Truck/Car giả ở ngưỡng thấp [0.25f..0.35f) trên bàn cân trống hoặc nền phẳng.
        /// </summary>
        public static bool IsPlausibleFallbackVehicle(VehicleDetectionBox veh, OpenCvSharp.Rect roiRect, Mat image)
        {
            if (veh == null || image == null || image.IsDisposed || image.Empty())
                return false;

            var box = veh.BoundingBox;
            int imgW = image.Cols;
            int imgH = image.Rows;
            if (box.Width <= 0 || box.Height <= 0 || imgW <= 0 || imgH <= 0)
                return false;

            // 1. Kích thước và tỷ lệ khung hình hợp lý (loại bỏ vệt nhỏ hoặc hộp phủ kín >98% khung hình bất thường)
            if (box.Width < imgW * 0.14 || box.Height < imgH * 0.14)
                return false;

            double frameAreaRatio = (double)(box.Width * (long)box.Height) / Math.Max(1L, (long)imgW * imgH);
            if (frameAreaRatio > 0.96 || (box.Width >= imgW * 0.98 && box.Height >= imgH * 0.98))
                return false;

            float ar = (float)box.Width / box.Height;
            if (ar < 0.40f || ar > 3.20f)
                return false;

            // 2. Giao cắt rõ ràng với vùng cân ScaleRoi
            int ix1 = Math.Max(roiRect.X, box.X);
            int iy1 = Math.Max(roiRect.Y, box.Y);
            int ix2 = Math.Min(roiRect.Right, box.Right);
            int iy2 = Math.Min(roiRect.Bottom, box.Bottom);
            long interArea = Math.Max(0, ix2 - ix1) * (long)Math.Max(0, iy2 - iy1);
            if (interArea <= 0)
                return false;

            double boxOverlap = (double)interArea / Math.Max(1L, box.Width * (long)box.Height);
            double roiOverlap = (double)interArea / Math.Max(1L, roiRect.Width * (long)roiRect.Height);
            if (boxOverlap < 0.25 || roiOverlap < 0.10)
                return false;

            // 3. Kiểm tra độ phức tạp kết cấu/cạnh tối thiểu để loại bỏ mảng bê tông/nền xám phẳng
            var safeRect = new OpenCvSharp.Rect(
                MathExtensions.Clamp(box.X, 0, Math.Max(0, imgW - 1)),
                MathExtensions.Clamp(box.Y, 0, Math.Max(0, imgH - 1)),
                MathExtensions.Clamp(box.Width, 1, Math.Max(1, imgW - MathExtensions.Clamp(box.X, 0, Math.Max(0, imgW - 1)))),
                MathExtensions.Clamp(box.Height, 1, Math.Max(1, imgH - MathExtensions.Clamp(box.Y, 0, Math.Max(0, imgH - 1)))));
            using var sub = new Mat(image, safeRect);
            using var gray = new Mat();
            if (sub.Channels() == 1)
                sub.CopyTo(gray);
            else
                Cv2.CvtColor(sub, gray, ColorConversionCodes.BGR2GRAY);

            Cv2.MeanStdDev(gray, out _, out Scalar stddev);
            return stddev.Val0 >= 14.0;
        }

        public static List<VehicleDetectionBox> Postprocess(
            DenseTensor<float> outputTensor,
            float scale,
            float padLeft,
            float padTop,
            int originalWidth,
            int originalHeight,
            float confThreshold = 0.35f,
            float nmsThreshold = 0.45f)
        {
            int numChannels = outputTensor.Dimensions[1]; // 84 (4 bbox + 80 COCO)
            int numAnchors = outputTensor.Dimensions[2];  // 8400
            var candidateBoxes = new List<VehicleDetectionBox>();

            unsafe
            {
                fixed (float* pOut = outputTensor.Buffer.Span)
                {
                    float* cxPtr = pOut + (0 * numAnchors);
                    float* cyPtr = pOut + (1 * numAnchors);
                    float* wPtr = pOut + (2 * numAnchors);
                    float* hPtr = pOut + (3 * numAnchors);

                    for (int i = 0; i < numAnchors; i++)
                    {
                        int bestClassId = -1;
                        float bestScore = 0f;

                        foreach (int clsId in TargetClassIds)
                        {
                            int ch = 4 + clsId;
                            if (ch >= numChannels)
                                continue;

                            float score = pOut[ch * numAnchors + i];
                            if (score > bestScore)
                            {
                                bestScore = score;
                                bestClassId = clsId;
                            }
                        }

                        if (bestClassId < 0 || bestScore < confThreshold)
                            continue;

                        float cx = cxPtr[i];
                        float cy = cyPtr[i];
                        float w = wPtr[i];
                        float h = hPtr[i];

                        float x1 = (cx - w / 2.0f - padLeft) / scale;
                        float y1 = (cy - h / 2.0f - padTop) / scale;
                        float x2 = (cx + w / 2.0f - padLeft) / scale;
                        float y2 = (cy + h / 2.0f - padTop) / scale;

                        x1 = MathExtensions.Clamp(x1, 0f, (float)originalWidth - 1);
                        y1 = MathExtensions.Clamp(y1, 0f, (float)originalHeight - 1);
                        x2 = MathExtensions.Clamp(x2, 0f, (float)originalWidth);
                        y2 = MathExtensions.Clamp(y2, 0f, (float)originalHeight);

                        int boxW = (int)Math.Max(1, x2 - x1);
                        int boxH = (int)Math.Max(1, y2 - y1);

                        if (boxW < 24 || boxH < 24)
                            continue;

                        candidateBoxes.Add(new VehicleDetectionBox
                        {
                            BoundingBox = new OpenCvSharp.Rect((int)x1, (int)y1, boxW, boxH),
                            Confidence = bestScore,
                            ClassId = bestClassId,
                            Label = GetClassLabel(bestClassId)
                        });
                    }
                }
            }

            return ApplyNms(candidateBoxes, nmsThreshold);
        }

        /// <summary>
        /// Chọn phương tiện mục tiêu chính nằm trong vùng cân ScaleRoi
        /// (ưu tiên xe có diện tích giao với ScaleRoi lớn nhất và độ tin cậy cao nhất).
        /// </summary>
        public static VehicleDetectionBox? SelectTargetVehicle(
            List<VehicleDetectionBox> vehicles,
            Rect2f scaleRoi,
            int imgWidth,
            int imgHeight)
        {
            if (vehicles == null || vehicles.Count == 0 || imgWidth <= 0 || imgHeight <= 0)
                return null;

            int roiX = MathExtensions.Clamp((int)Math.Round(imgWidth * scaleRoi.X), 0, imgWidth - 1);
            int roiY = MathExtensions.Clamp((int)Math.Round(imgHeight * scaleRoi.Y), 0, imgHeight - 1);
            int roiW = MathExtensions.Clamp((int)Math.Round(imgWidth * scaleRoi.Width), 1, imgWidth - roiX);
            int roiH = MathExtensions.Clamp((int)Math.Round(imgHeight * scaleRoi.Height), 1, imgHeight - roiY);
            var roiRect = new OpenCvSharp.Rect(roiX, roiY, roiW, roiH);

            VehicleDetectionBox? bestVehicle = null;
            double bestScore = 0;

            foreach (var veh in vehicles)
            {
                int ix1 = Math.Max(roiRect.X, veh.BoundingBox.X);
                int iy1 = Math.Max(roiRect.Y, veh.BoundingBox.Y);
                int ix2 = Math.Min(roiRect.Right, veh.BoundingBox.Right);
                int iy2 = Math.Min(roiRect.Bottom, veh.BoundingBox.Bottom);

                int iw = Math.Max(0, ix2 - ix1);
                int ih = Math.Max(0, iy2 - iy1);
                long interArea = (long)iw * ih;
                if (interArea <= 0)
                    continue;

                double rankScore = interArea * (double)veh.Confidence;
                if (rankScore > bestScore ||
                    (Math.Abs(rankScore - bestScore) < 1e-6 && bestVehicle != null && veh.Confidence > bestVehicle.Confidence))
                {
                    bestScore = rankScore;
                    bestVehicle = veh;
                }
            }

            return bestVehicle;
        }

        public static List<VehicleDetectionBox> ApplyNms(List<VehicleDetectionBox> boxes, float nmsThreshold)
        {
            if (boxes == null || boxes.Count == 0)
                return new List<VehicleDetectionBox>();

            var sorted = boxes.OrderByDescending(b => b.Confidence).ToList();
            var result = new List<VehicleDetectionBox>();

            while (sorted.Count > 0)
            {
                var current = sorted[0];
                result.Add(current);
                sorted.RemoveAt(0);

                for (int i = sorted.Count - 1; i >= 0; i--)
                {
                    if (CalculateIou(current.BoundingBox, sorted[i].BoundingBox) > nmsThreshold)
                    {
                        sorted.RemoveAt(i);
                    }
                }
            }

            return result;
        }

        private static float CalculateIou(OpenCvSharp.Rect boxA, OpenCvSharp.Rect boxB)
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

        public void Dispose()
        {
            if (!_isDisposed)
            {
                _session?.Dispose();
                _isDisposed = true;
            }
            GC.SuppressFinalize(this);
        }
    }
}
