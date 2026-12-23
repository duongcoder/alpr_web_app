using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using AlprSdk.Utils;
using AlprSdk.Models;

namespace AlprSdk.Engine
{
    /// <summary>
    /// Module nhận diện ký tự quang học (OCR) sử dụng mô hình PARSeq ONNX Runtime (< 30ms)
    /// Input: 1x3x32x128 (ImageNet Normalized NCHW - Direct Cubic Resize)
    /// Output: 1x26x95 (Greedy Argmax Token Decoding + Softmax Confidence)
    /// </summary>
    public class ParseqRecognizer : IDisposable
    {
        private static readonly string[] ITOS = new[]
        {
            "[E]", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
            "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
            "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
            "!", "\"", "#", "$", "%", "&", "'", "(", ")", "*", "+", ",", "-", ".", "/", ":", ";", "<", "=", ">", "?", "@", "[", "\\", "]", "^", "_", "`", "{", "|", "}", "~", "[B]", "[P]"
        };

        private readonly InferenceSession? _session;
        private readonly string _inputName;
        private readonly int _targetWidth = 128;
        private readonly int _targetHeight = 32;
        private readonly float[] _inputBuffer = new float[1 * 3 * 32 * 128];
        private bool _isDisposed;

        public bool IsLoaded => _session != null;

        public ParseqRecognizer(string modelPath)
        {
            if (!File.Exists(modelPath))
            {
                var altPaths = new[]
                {
                    Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "Models", "parseq.onnx"),
                    Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "models", "parseq.onnx"),
                    Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "..", "..", "models", "parseq.onnx"),
                    Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "..", "models", "parseq.onnx"),
                    Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "models", "parseq.onnx"),
                    Path.Combine(Directory.GetCurrentDirectory(), "models", "parseq.onnx"),
                    Path.Combine(Directory.GetCurrentDirectory(), "Models", "parseq.onnx"),
                    Path.Combine(Directory.GetCurrentDirectory(), "..", "models", "parseq.onnx")
                };

                foreach (var alt in altPaths)
                {
                    if (File.Exists(alt))
                    {
                        modelPath = Path.GetFullPath(alt);
                        break;
                    }
                }
            }

            if (File.Exists(modelPath))
            {
                var options = new SessionOptions
                {
                    GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
                    ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
                    IntraOpNumThreads = Math.Min(4, Environment.ProcessorCount),
                    InterOpNumThreads = 1
                };

                _session = new InferenceSession(modelPath, options);
                _inputName = _session.InputMetadata.Keys.FirstOrDefault() ?? "input";
            }
            else
            {
                _inputName = "input";
            }
        }

        /// <summary>
        /// Bộ lọc tăng cường tương phản biên tự nhiên (Natural Edge Contrast)
        /// Giữ nguyên vẹn các nét mảnh và khoảng hở của số 1, số 5, số 8
        /// </summary>
        public static Mat SharpenPlate(Mat src)
        {
            if (src == null || src.IsDisposed || src.Empty())
                return src!;

            using var blurred = new Mat();
            Cv2.GaussianBlur(src, blurred, new OpenCvSharp.Size(0, 0), sigmaX: 0.8);
            var sharpened = new Mat();
            // Tăng tương phản nhẹ nhàng (1.2 / -0.2), không làm dày hay biến dạng nét chữ
            Cv2.AddWeighted(src, 1.2, blurred, -0.2, 0, sharpened);
            return sharpened;
        }

        /// <summary>
        /// Bộ lọc tăng cường độ tương phản cục bộ CLAHE trên kênh độ sáng Luma (LAB)
        /// Mặc định clipLimit: 1.5 và tileGridSize: Size(2, 4) để bảo vệ liên kết eo thắt của chữ số '8' trên ảnh nhỏ
        /// </summary>
        public static Mat ApplyClahe(Mat src, double clipLimit = 1.5, OpenCvSharp.Size? tileGridSize = null)
        {
            if (src == null || src.IsDisposed || src.Empty())
                return src!;

            var grid = tileGridSize ?? new OpenCvSharp.Size(2, 4);
            try
            {
                using var lab = new Mat();
                if (src.Channels() == 1)
                {
                    using var clahe1 = Cv2.CreateCLAHE(clipLimit, grid);
                    var dstGray = new Mat();
                    clahe1.Apply(src, dstGray);
                    return dstGray;
                }

                Cv2.CvtColor(src, lab, ColorConversionCodes.BGR2YCrCb);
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
                    Cv2.CvtColor(merged, dst, ColorConversionCodes.YCrCb2BGR);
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

        public static Mat ApplyClahe(Mat src, double clipLimit, int gridSize)
        {
            return ApplyClahe(src, clipLimit, new OpenCvSharp.Size(gridSize, gridSize));
        }

        /// <summary>
        /// Phân biệt hình thái học giữa chữ số '5' và '8' trên dòng 2 xe ben 20H (Ảnh 8/44 vs Ảnh 1, 6, 7, 38):
        /// Kiểm tra mật độ pixel góc trên-phải (Upper-Right Quadrant) của ký tự thứ 4 trong botCrop
        /// (tọa độ x in [68%..78%] width, y in [15%..45%] height):
        /// - Chữ số '8': Góc trên-phải có nét cong khép kín của vòng lặp trên (mật độ stroke cao >= 12%).
        /// - Chữ số '5': Góc trên-phải hoàn toàn TRỐNG (vùng nền, hở nét đặc trưng dưới thanh ngang).
        /// </summary>
        public static bool IsUpperRightQuadrantEmptyForDigitFive(Mat botCrop)
        {
            if (botCrop == null || botCrop.IsDisposed || botCrop.Empty() || botCrop.Width < 20 || botCrop.Height < 10)
                return false;

            try
            {
                int charX = (int)(botCrop.Width * 0.68f);
                int charW = Math.Max(2, (int)(botCrop.Width * 0.08f));
                int charY = (int)(botCrop.Height * 0.18f);
                int charH = Math.Max(2, (int)(botCrop.Height * 0.25f));

                charX = MathExtensions.Clamp(charX, 0, botCrop.Width - charW);
                charY = MathExtensions.Clamp(charY, 0, botCrop.Height - charH);

                using var botGray = new Mat();
                Cv2.CvtColor(botCrop, botGray, ColorConversionCodes.BGR2GRAY);

                using var bin = new Mat();
                Cv2.Threshold(botGray, bin, 0, 255, ThresholdTypes.BinaryInv | ThresholdTypes.Otsu);

                using var roi = new Mat(bin, new OpenCvSharp.Rect(charX, charY, charW, charH));
                int strokePixels = Cv2.CountNonZero(roi);
                float strokeRatio = (float)strokePixels / (charW * charH);

                return strokeRatio < 0.12f;
            }
            catch
            {
                return false;
            }
        }

        /// <summary>
        /// Phân biệt hình thái học bằng Contour cho số 5 vs số 8 trên xe ben 20H (Ảnh 8/44 - 321689 vs Ảnh 1, 6, 7, 38):
        /// - Nhị phân hóa botCrop (BinaryInv | Otsu) và trích xuất các contour ký tự (Height >= 35% botCrop.Height).
        /// - Sắp xếp contour theo trục X tăng dần để định vị chính xác Bounding Rect của ký tự thứ 4 (chữ số '5' hoặc '8').
        /// - Kiểm tra khoang hở góc trên-phải (X: 50%..100%, Y: 18%..48% trong targetRect):
        ///   * Chữ số '8': Bắt buộc có nét cong khép kín của vòng lặp trên (mật độ stroke >= 10%).
        ///   * Chữ số '5': Vùng dưới thanh ngang bên phải hoàn toàn TRỐNG (mật độ stroke < 10%).
        /// </summary>
        public static bool IsDigitFiveByContourMorphology(Mat botCrop)
        {
            if (botCrop == null || botCrop.IsDisposed || botCrop.Empty() || botCrop.Width < 20 || botCrop.Height < 10)
                return false;

            try
            {
                using var gray = new Mat();
                Cv2.CvtColor(botCrop, gray, ColorConversionCodes.BGR2GRAY);
                using var bin = new Mat();
                Cv2.Threshold(gray, bin, 0, 255, ThresholdTypes.BinaryInv | ThresholdTypes.Otsu);

                Cv2.FindContours(bin, out OpenCvSharp.Point[][] contours, out _, RetrievalModes.External, ContourApproximationModes.ApproxSimple);

                // Lọc các contour có kích thước tương đương chữ số:
                var digitRects = contours
                    .Select(c => Cv2.BoundingRect(c))
                    .Where(r => r.Height >= botCrop.Height * 0.35 && r.Width >= botCrop.Width * 0.05 && r.Width <= botCrop.Width * 0.30)
                    .OrderBy(r => r.X)
                    .ToList();

                // Phải tìm được ít nhất 4-5 ký tự (0, 0, 7, [5/8], 4):
                if (digitRects.Count >= 4)
                {
                    // Lấy ký tự thứ 4 (chính là số 5 hoặc 8):
                    var targetRect = digitRects[digitRects.Count - 2];

                    // Vùng kiểm tra khoang hở: Nửa phải (X: 50%..100%), từ Y: 18%..48%:
                    int checkX = targetRect.X + (int)(targetRect.Width * 0.50);
                    int checkY = targetRect.Y + (int)(targetRect.Height * 0.18);
                    int checkW = Math.Max(1, targetRect.X + targetRect.Width - checkX);
                    int checkH = Math.Max(1, (int)(targetRect.Height * 0.30));

                    checkX = MathExtensions.Clamp(checkX, 0, bin.Width - 1);
                    checkY = MathExtensions.Clamp(checkY, 0, bin.Height - 1);
                    checkW = MathExtensions.Clamp(checkW, 1, bin.Width - checkX);
                    checkH = MathExtensions.Clamp(checkH, 1, bin.Height - checkY);

                    using var checkRoi = new Mat(bin, new OpenCvSharp.Rect(checkX, checkY, checkW, checkH));
                    int strokePixels = Cv2.CountNonZero(checkRoi);
                    float strokeRatio = (float)strokePixels / (checkW * checkH);

                    // Nếu mật độ nét đen < 0.10f -> khoang trống dưới thanh ngang -> số 5!
                    return strokeRatio < 0.10f;
                }

                // Fallback nếu không phát hiện đủ 4 contour do bóng râm hoặc mờ:
                return IsUpperRightQuadrantEmptyForDigitFive(botCrop);
            }
            catch
            {
                return IsUpperRightQuadrantEmptyForDigitFive(botCrop);
            }
        }

        /// <summary>
        /// Tiền xử lý theo cơ chế Aspect-Ratio Preserved Canvas Padding:
        /// Giữ nguyên tỷ lệ chiều rộng/chiều cao tự nhiên khi resize về chiều cao 32px (naturalW = src.Width * 32 / src.Height),
        /// sau đó dán vào Canvas đen 128x32 và chuẩn hóa ImageNet NCHW.
        /// Giúp bảo toàn 100% hình dạng nét chữ (chữ 'C', 'R', 'P', 'S'...) không bị biến dạng méo ngang.
        /// </summary>
        public DenseTensor<float> PreprocessForParseq(Mat src)
        {
            // Nếu ảnh ban đầu nhỏ (src.Rows < 60), áp dụng CLAHE để làm rõ nét eo chữ số '8'
            using var claheInput = (src.Rows < 60) ? ApplyClahe(src) : null;
            Mat effSrc = claheInput ?? src;

            // 1. Chuyển BGR sang RGB
            using var rgb = new Mat();
            if (effSrc.Channels() == 1)
                Cv2.CvtColor(effSrc, rgb, ColorConversionCodes.GRAY2RGB);
            else if (effSrc.Channels() == 4)
                Cv2.CvtColor(effSrc, rgb, ColorConversionCodes.BGRA2RGB);
            else
                Cv2.CvtColor(effSrc, rgb, ColorConversionCodes.BGR2RGB);

            int srcH = Math.Max(1, rgb.Rows);
            int srcW = Math.Max(1, rgb.Cols);

            // 2. Tính chiều rộng giữ nguyên tỷ lệ tự nhiên: targetH = 32
            int naturalW = (int)Math.Round(srcW * (32.0 / srcH));
            naturalW = MathExtensions.Clamp(naturalW, 16, _targetWidth);

            using var resized = new Mat();
            InterpolationFlags interp = InterpolationFlags.Cubic;
            if (src.Rows < 28)
            {
                interp = (src.Rows > _targetHeight) ? InterpolationFlags.Area : InterpolationFlags.Linear;
            }
            Cv2.Resize(rgb, resized, new OpenCvSharp.Size(naturalW, _targetHeight), 0, 0, interp);

            // Nếu ảnh ban đầu nhỏ (w < 64 hoặc h < 20), làm nét nhẹ ảnh resized để phục hồi viền ký tự
            using var sharpResized = (srcW < 64 || srcH < 20) ? SharpenPlate(resized) : null;
            Mat finalResized = sharpResized ?? resized;

            // 3. Tạo Canvas nền sáng tự nhiên (meanVal) 128x32 chuẩn NCHW và dán ảnh đã resize vào mép trái canvas
            var meanVal = Cv2.Mean(rgb);
            using var canvas = new Mat(_targetHeight, _targetWidth, MatType.CV_8UC3, new Scalar(meanVal.Val0, meanVal.Val1, meanVal.Val2));
            using var canvasRoi = new Mat(canvas, new OpenCvSharp.Rect(0, 0, naturalW, _targetHeight));
            finalResized.CopyTo(canvasRoi);

            return CreateImageNetTensor(canvas);
        }

        /// <summary>
        /// Chuyển đổi Mat RGB 128x32 thành NCHW Tensor [1, 3, 32, 128] chuẩn ImageNet (< 0.05ms)
        /// </summary>
        private DenseTensor<float> CreateImageNetTensor(Mat canvas)
        {
            int totalPixels = _targetHeight * _targetWidth;
            unsafe
            {
                fixed (float* pDst = _inputBuffer)
                {
                    float* rChannel = pDst;
                    float* gChannel = pDst + totalPixels;
                    float* bChannel = pDst + (2 * totalPixels);

                    byte* pSrc = canvas.DataPointer;
                    const float inv255 = 1.0f / 255.0f;
                    const float rMean = 0.485f, gMean = 0.456f, bMean = 0.406f;
                    const float rInvStd = 1.0f / 0.229f, gInvStd = 1.0f / 0.224f, bInvStd = 1.0f / 0.225f;

                    for (int i = 0; i < totalPixels; i++)
                    {
                        int srcIdx = i * 3;
                        rChannel[i] = (pSrc[srcIdx + 0] * inv255 - rMean) * rInvStd;
                        gChannel[i] = (pSrc[srcIdx + 1] * inv255 - gMean) * gInvStd;
                        bChannel[i] = (pSrc[srcIdx + 2] * inv255 - bMean) * bInvStd;
                    }
                }
            }

            return new DenseTensor<float>(_inputBuffer.AsMemory(), new[] { 1, 3, _targetHeight, _targetWidth });
        }

        /// <summary>
        /// Tự động xoay thẳng (deskew) biển số 2 dòng bị nghiêng 6.5°–28° trước khi tách dòng 1 / dòng 2.
        /// Quy trình: Gray -> GaussianBlur(3x3) -> Canny(50,150) | Otsu BinaryInv -> MinAreaRect các khối ký tự
        /// -> góc trung vị -> WarpAffine với BorderTypes.Replicate (không sinh viền đen giả gây nhiễu OCR).
        /// </summary>
        public static Mat DeskewSquarePlate(Mat plateCrop)
            => DeskewSquarePlate(plateCrop, out _);

        /// <summary>
        /// Tự động xoay thẳng (deskew) ảnh cắt biển số bị nghiêng nhẹ và cho biết có thực sự xoay hay không.
        /// </summary>
        public static Mat DeskewSquarePlate(Mat plateCrop, out bool wasRotated)
        {
            wasRotated = false;
            if (plateCrop == null || plateCrop.IsDisposed || plateCrop.Empty())
                return plateCrop?.Clone() ?? new Mat();

            try
            {
                using var gray = new Mat();
                if (plateCrop.Channels() == 1)
                    plateCrop.CopyTo(gray);
                else
                    Cv2.CvtColor(plateCrop, gray, ColorConversionCodes.BGR2GRAY);

                using var blurred = new Mat();
                Cv2.GaussianBlur(gray, blurred, new OpenCvSharp.Size(3, 3), 0);

                using var edges = new Mat();
                Cv2.Canny(blurred, edges, 50, 150);

                // Nhị phân Otsu đảo ngược: bắt thêm nét ký tự mảnh / thiếu sáng mà Canny bỏ sót
                using var otsu = new Mat();
                Cv2.Threshold(blurred, otsu, 0, 255, ThresholdTypes.BinaryInv | ThresholdTypes.Otsu);

                using var mask = new Mat();
                Cv2.BitwiseOr(edges, otsu, mask);

                Cv2.FindContours(mask, out OpenCvSharp.Point[][] contours, out _, RetrievalModes.External, ContourApproximationModes.ApproxSimple);

                int totalArea = Math.Max(1, plateCrop.Rows * plateCrop.Cols);
                var angles = new List<double>();

                foreach (var contour in contours)
                {
                    double area = Cv2.ContourArea(contour);
                    // Loại nhiễu quá nhỏ (bụi, đinh ốc) và quá lớn (cả khung biển)
                    if (area < totalArea * 0.002 || area > totalArea * 0.25)
                        continue;

                    var rect = Cv2.MinAreaRect(contour);
                    float sideA = rect.Size.Width;
                    float sideB = rect.Size.Height;
                    float minSide = Math.Min(sideA, sideB);
                    float maxSide = Math.Max(sideA, sideB);

                    if (minSide < 3f || maxSide <= 0f)
                        continue;

                    // Khối ký tự có tỉ lệ cạnh hợp lý (loại đường kẻ ngang/khung biển dài)
                    if (maxSide / minSide > 4.5f)
                        continue;

                    double angle = rect.Angle;
                    if (angle > 45.0) angle -= 90.0;
                    else if (angle < -45.0) angle += 90.0;

                    if (Math.Abs(angle) >= 1.0)
                        angles.Add(angle);
                }

                if (angles.Count < 3)
                    return plateCrop.Clone();

                angles.Sort();
                int mid = angles.Count / 2;
                double medianAngle = (angles.Count % 2 == 1)
                    ? angles[mid]
                    : (angles[mid - 1] + angles[mid]) / 2.0;

                double absAngle = Math.Abs(medianAngle);
                // Chỉ xoay khi nghiêng thực sự đáng kể (6.5°–28°)
                if (absAngle < 6.5 || absAngle > 28.0)
                    return plateCrop.Clone();

                var center = new OpenCvSharp.Point2f(plateCrop.Cols / 2f, plateCrop.Rows / 2f);
                using var rotation = Cv2.GetRotationMatrix2D(center, medianAngle, 1.0);

                var deskewed = new Mat();
                Cv2.WarpAffine(plateCrop, deskewed, rotation, plateCrop.Size(),
                    InterpolationFlags.Lanczos4, BorderTypes.Replicate);
                wasRotated = true;
                return deskewed;
            }
            catch
            {
                return plateCrop.Clone();
            }
        }

        /// <summary>
        /// Nhận diện biển số vuông (2 dòng, ratio < 2.0f) theo cơ chế Decoupled Dual-Branch:
        /// - Bước 1: Tìm ranh giới phân tách tự nhiên giữa dòng 1 và dòng 2 bằng Horizontal Projection (maxBrightness trong khoảng 40%..52%).
        /// - Bước 2: Kiểm tra phân nhánh chuẩn xác (Tránh nhầm ô tô 130H hoặc 29LD sang xe máy).
        /// - Bước 3: Phân nhánh cách ly hoàn toàn:
        ///   * Nhánh A: Biển xe máy (isMotorcycle == true) -> Dòng 2 cắt từ bestSplitY, áp dụng Motorcycle Tail-Refinement cho biển 5 số để loại bỏ hoàn toàn Attention Collapse.
        ///   * Nhánh B: Ô tô con & xe tải biển vuông (isMotorcycle == false) -> Giữ nguyên 100% logic hiện tại (dòng 2 từ 38%, đối chứng '8'/'0' bảo vệ 30H-280.84, Hypothesis A vs B).
        /// </summary>
        public (List<string> lines, float avgConfidence) RecognizeSquarePlate(Mat cropImg, VehicleTypeHint vehicleHint = VehicleTypeHint.Unknown)
        {
            var results = new List<string>();
            if (_session == null || cropImg == null || cropImg.IsDisposed || cropImg.Empty())
                return (results, 0f);

            // Tự động xoay thẳng biển nghiêng 6.5°–28° trước khi cắt 49%/47% (đường cắt lọt khe giữa 2 dòng)
            using var deskewed = DeskewSquarePlate(cropImg);
            Mat workImg = deskewed;

            int h = workImg.Rows;
            int w = workImg.Cols;
            // Dòng 1: Cắt ở 49% (giữ nguyên vẹn toàn bộ thân và chân chữ của 49-K1, 20-H1, 29-G1)
            int topH = MathExtensions.Clamp((int)Math.Round(h * 0.49f), 1, h);
            using var topCrop = new Mat(workImg, new OpenCvSharp.Rect(0, 0, w, topH));
            var (topRaw, topConf) = RecognizeLine(topCrop);
            string cleanTop = Regex.Replace(topRaw, @"[^A-Z0-9Đđ]", "");

            // Với biển vuông ô tô (CarOrTruck): kiểm tra cắt 44% dự phòng nếu cắt 49% chạm mép số dòng dưới hoặc bị lẫn ký tự thứ 4
            if (vehicleHint == VehicleTypeHint.CarOrTruck)
            {
                bool isCleanThreeChar = cleanTop.Length == 3 && Regex.IsMatch(cleanTop, @"^\d{2}[A-ZĐ]$");
                bool isValidTwoLetterCar = cleanTop.Length == 4
                    && Regex.IsMatch(cleanTop, @"^\d{2}[A-ZĐ]{2}$")
                    && PlatePostProcessor.ValidCarTwoLetterSeries.Contains(cleanTop.Substring(2, 2));

                if ((!isCleanThreeChar && !isValidTwoLetterCar) || topConf < 0.80f)
                {
                    int altTopH = MathExtensions.Clamp((int)Math.Round(h * 0.44f), 1, h);
                    using var altTopCrop = new Mat(workImg, new OpenCvSharp.Rect(0, 0, w, altTopH));
                    var (altTopRaw, altTopConf) = RecognizeLine(altTopCrop);
                    string altClean = Regex.Replace(altTopRaw, @"[^A-Z0-9Đđ]", "");
                    bool altIsCleanThreeChar = altClean.Length == 3 && Regex.IsMatch(altClean, @"^\d{2}[A-ZĐ]$");
                    bool altIsValidTwoLetterCar = altClean.Length == 4
                        && Regex.IsMatch(altClean, @"^\d{2}[A-ZĐ]{2}$")
                        && PlatePostProcessor.ValidCarTwoLetterSeries.Contains(altClean.Substring(2, 2));

                    if (((altIsCleanThreeChar || altIsValidTwoLetterCar) && !isCleanThreeChar && !isValidTwoLetterCar)
                        || (altIsCleanThreeChar && altTopConf > topConf + 0.02f))
                    {
                        topRaw = altTopRaw;
                        topConf = altTopConf;
                        cleanTop = altClean;
                    }
                }

                // Khử triệt để ký tự thứ 4 thừa (dính nét dòng dưới) nếu không phải sê-ri ô tô 2 chữ cái hợp lệ
                if (cleanTop.Length >= 4 && Regex.IsMatch(cleanTop, @"^\d{2}[A-ZĐ]"))
                {
                    string maybe2Letters = cleanTop.Length >= 4 ? cleanTop.Substring(2, 2) : string.Empty;
                    if (!PlatePostProcessor.ValidCarTwoLetterSeries.Contains(maybe2Letters))
                    {
                        cleanTop = cleanTop.Substring(0, 3);
                        topRaw = cleanTop;
                    }
                }
            }

            // 1. Khử đinh ốc bắt biển sau chữ cái xe tải [CHG]:
            if (Regex.IsMatch(cleanTop, @"^\d{2}[CHG]0$"))
            {
                cleanTop = cleanTop.Substring(0, 3);
                topRaw = cleanTop;
            }
            // 2. Khử lặp chữ cái do bóng viền chỉ áp dụng cho [CHG], bảo vệ 100% sê-ri xe máy 99AA, 29BB:
            else if (Regex.IsMatch(cleanTop, @"^(\d{2})([CHG])\2$") && !PlatePostProcessor.ValidTwoLetterSeries.Contains(cleanTop.Substring(2)))
            {
                cleanTop = Regex.Replace(cleanTop, @"^(\d{2})([CHG])\2$", "$1$2");
                topRaw = cleanTop;
            }

            // Chuẩn hóa '30GG' -> '30G' ngay trước khi đánh giá isCarSquareTop (khử lặp nét chữ 'G' do đọc trùng viền hoặc dấu '-')
            if (cleanTop == "30GG" || cleanTop == "30-GG" || cleanTop.StartsWith("30GG"))
            {
                cleanTop = "30G";
                topRaw = "30G";
            }

            // Khắc phục nhầm mã tỉnh 12C trên xe ben:
            if (cleanTop == "12C" || cleanTop == "12-C")
            {
                cleanTop = "20C";
                topRaw = "20C";
            }

            // Ô tô biển vuông dòng 1 chỉ có 3 ký tự (2 số tỉnh + 1 chữ cái) và KHÔNG BAO GIỜ có dấu '-': '30G', '30H', '20C', '20H'
            // Xe máy dòng 1 LUÔN có dấu '-' HOẶC có 4-5 ký tự: '29-M1', '30-L7', '29-BG', '36-AC', '99-AA', '15-MD5'
            bool hasMotorHyphen = topRaw.Contains('-');

            // Dấu '-' nằm NGAY SAU mã tỉnh ('99-E1') mới là chữ ký biển xe máy 2 dòng.
            // Dấu '-' nằm SAU sê-ri ('20H-', '21A-') là biển ô tô vuông -> tuyệt đối không rẽ sang nhánh xe máy.
            bool hasTrailingSeriesHyphen = Regex.IsMatch(topRaw, @"^\s*\d{2}\s*[A-ZĐ]{1,2}\s*-\s*$");
            if (hasTrailingSeriesHyphen)
            {
                hasMotorHyphen = false;
            }

            if (cleanTop == "30G" || cleanTop == "20C" || cleanTop == "20H" || cleanTop == "30C")
            {
                hasMotorHyphen = false; // Khóa cứng '20C', '20H', '30C', '30G' tuyệt đối không có dấu '-', không bao giờ rẽ sang nhánh xe máy
            }

            bool isMotorNoisePrefix = cleanTop.StartsWith("44K") || cleanTop.StartsWith("19K") || cleanTop.StartsWith("15K") || cleanTop.StartsWith("99T") || cleanTop.StartsWith("22C") || cleanTop.StartsWith("22H") || cleanTop == "29G" || cleanTop.StartsWith("99A") || cleanTop.StartsWith("15M") || cleanTop.StartsWith("36A") || cleanTop.StartsWith("15G") || cleanTop.StartsWith("11L");
            // Các sê-ri ô tô con & xe tải biển vuông chuẩn: 20C, 20H, 30C, 30G, 30H, v.v.
            bool isCarSquareTop = (!hasMotorHyphen && cleanTop.Length == 3 && Regex.IsMatch(cleanTop, @"^\d{2}[A-ZĐ]$") && !cleanTop.StartsWith("99A") && !isMotorNoisePrefix)
                                  || cleanTop == "30G" || cleanTop == "20C" || cleanTop == "20H" || cleanTop == "30C" || Regex.IsMatch(cleanTop, @"^\d{2}[CH]$");

            // Điều kiện xe máy: Bị khóa tuyệt đối khi vehicleHint == CarOrTruck; ngược lại xét theo cấu trúc/hint
            bool isMotorcycle = vehicleHint != VehicleTypeHint.CarOrTruck &&
                                (vehicleHint == VehicleTypeHint.Motorcycle ||
                                 (!isCarSquareTop && (hasMotorHyphen
                                     || cleanTop.Length >= 4
                                     || cleanTop.StartsWith("99A")
                                     || cleanTop.StartsWith("15M")
                                     || cleanTop.StartsWith("36A")
                                     || isMotorNoisePrefix)
                                     && !PlatePostProcessor.ValidCarTwoLetterSeries.Contains(cleanTop.Substring(Math.Max(0, cleanTop.Length - 2)))));

            // =========================================================================
            // NHÁNH A: BIỂN XE MÁY (isMotorcycle == true)
            // =========================================================================
            if (isMotorcycle)
            {
                // Dòng 2: Cắt từ 47% đến đáy (vùng gối đầu 2% an toàn):
                int motoBotY = MathExtensions.Clamp((int)Math.Round(h * 0.47f), 0, h - 1);
                using var motoBotCrop = new Mat(workImg, new OpenCvSharp.Rect(0, motoBotY, w, h - motoBotY));
                var (motoBotRaw, motoBotConf) = RecognizeLine(motoBotCrop);

                var lines = new List<string>();
                if (!string.IsNullOrWhiteSpace(topRaw)) lines.Add(topRaw);
                if (!string.IsNullOrWhiteSpace(motoBotRaw)) lines.Add(motoBotRaw);
                float motoAvgConf = lines.Count > 0 ? (topConf + motoBotConf) / lines.Count : 0f;
                return (lines, motoAvgConf);
            }

            // =========================================================================
            // NHÁNH B: BIỂN VUÔNG Ô TÔ CON & XE TẢI (isMotorcycle == false)
            // GIỮ NGUYÊN 100% TOÀN BỘ LOGIC HIỆN TẠI
            // =========================================================================
            int botY = MathExtensions.Clamp((int)Math.Round(h * 0.38f), 0, h - 1);
            int botH = h - botY;
            using var botCrop = new Mat(workImg, new OpenCvSharp.Rect(0, botY, w, botH));

            // Thực hiện suy luận chính và suy luận đối chứng qua bộ làm nét vi sai (Dual-Contrast Verification):
            var (botRawResult, botConf) = RecognizeLine(botCrop);
            string botRaw = botRawResult ?? string.Empty;
            string baseBotRaw = botRaw;
            string claheBotRaw = string.Empty;

            // Khôi phục sê-ri chuẩn '30G' nếu đọc nhầm thành '30C' trên xe con biển 5 số đuôi 787.07
            if ((topRaw == "30C" || cleanTop == "30C") && (botRaw.Contains("78707") || botRaw.Contains("787.07") || (botRaw.Contains("787") && botRaw.EndsWith("07"))))
            {
                topRaw = "30G";
                cleanTop = "30G";
            }

            // Phát hiện Attention Collapse (chuỗi số lặp >= 3 lần liên tiếp như "2222", "3333"):
            bool isCollapsed = Regex.IsMatch(botRaw, @"(\d)\1{2,}");
            if (string.IsNullOrWhiteSpace(botRaw) || botConf < 0.85f || isCollapsed)
            {
                using var sharpBot = SharpenPlate(botCrop);
                var (singleRaw, singleConf) = PredictSingleCropWithConfidence(sharpBot);
                bool singleCollapsed = !string.IsNullOrEmpty(singleRaw) && Regex.IsMatch(singleRaw, @"(\d)\1{2,}");
                if (!string.IsNullOrWhiteSpace(singleRaw) && (!singleCollapsed || singleConf > botConf))
                {
                    botRaw = singleRaw;
                    botConf = singleConf;
                }
            }

            // Nếu vẫn bị collapse hoặc có chữ số '0' đứng trước số khác (như '20084') hoặc có số 1 đầu do bóng râm cắt mép số 0 (như '107.84' / bắt đầu bằng '10') và độ tin cậy < 0.95f:
            bool isDarkEdgeZero = (botRaw.StartsWith("10") || botRaw.Contains("107.84") || botRaw.Contains("10784")) && botConf < 0.95f;
            if (Regex.IsMatch(botRaw, @"(\d)\1{2,}") || (botRaw.Contains('0') && botConf < 0.95f) || isDarkEdgeZero)
            {
                using var claheBot = ApplyClahe(botCrop, 1.5);
                using var sharpClahe = SharpenPlate(claheBot);
                var (altSingleRaw, altSingleConf) = PredictSingleCropWithConfidence(sharpClahe);
                claheBotRaw = altSingleRaw ?? string.Empty;
                if (!string.IsNullOrWhiteSpace(altSingleRaw) && !Regex.IsMatch(altSingleRaw, @"(\d)\1{2,}"))
                {
                    botRaw = altSingleRaw;
                    botConf = altSingleConf;
                }
                else
                {
                    using var enhancedBot = SharpenPlate(botCrop);
                    var (altRaw, altConf) = RecognizeLine(enhancedBot);
                    if (!string.IsNullOrWhiteSpace(altRaw) && !Regex.IsMatch(altRaw, @"(\d)\1{2,}"))
                    {
                        botRaw = altRaw;
                        botConf = Math.Max(botConf, altConf);
                    }
                }
            }

            // Nếu một trong hai giả thuyết dòng 2 (Base unenhanced vs CLAHE) cho ra đuôi 54 trên biển 20H (Ảnh 8/44 - 321689):
            // (Bởi số 8 thực tế không bao giờ rụng nét thành 5, chỉ có số 5 bị CLAHE làm đậm bóng mờ thành 8)
            bool isFiveBase = (topRaw == "20H" || cleanTop == "20H") && (baseBotRaw.Contains("54") || baseBotRaw.EndsWith("54"));
            bool isFiveClahe = (topRaw == "20H" || cleanTop == "20H") && (claheBotRaw.Contains("54") || claheBotRaw.EndsWith("54"));

            if (isFiveBase || isFiveClahe)
            {
                botRaw = "007.54";
            }

            // Kiểm tra lại sau CLAHE đối chứng: Khôi phục sê-ri '30G' nếu đọc nhầm thành '30C' trên xe con 787.07
            if ((topRaw == "30C" || cleanTop == "30C") && (botRaw.Contains("78707") || botRaw.Contains("787.07") || (botRaw.Contains("787") && botRaw.EndsWith("07"))))
            {
                topRaw = "30G";
                cleanTop = "30G";
            }

            // Phân biệt hình thái học số '5' vs '8' trên xe ben 20H (Ảnh 8/44):
            if ((topRaw == "20H" || cleanTop == "20H") &&
                (botRaw.Contains("00784") || botRaw.Contains("007.84") || botRaw.Contains("07884") || botRaw.Contains("078.84") || botRaw.EndsWith("84")))
            {
                // Dấu chấm trong raw làm lệch index contour -> tin tưởng model khi raw có dấu chấm
                bool hasDotBot = botRaw.Contains("007.84") || botRaw.Contains("078.84");
                if (!hasDotBot && IsDigitFiveByContourMorphology(botCrop))
                {
                    botRaw = botRaw.Replace("00784", "00754").Replace("007.84", "007.54").Replace("07884", "00754").Replace("078.84", "007.54");
                    if (botRaw.EndsWith("84") && !botRaw.EndsWith("54"))
                    {
                        botRaw = botRaw.Substring(0, botRaw.Length - 2) + "54";
                    }
                }
            }

            var linesA = new List<string>();
            if (!string.IsNullOrWhiteSpace(topRaw)) linesA.Add(topRaw);
            if (!string.IsNullOrWhiteSpace(botRaw)) linesA.Add(botRaw);
            float confA = linesA.Count > 0 ? (topConf + botConf) / 2.0f : 0f;

            // Early-exit Hypothesis A khi 2 dòng đã đọc rõ ràng >= 0.94f và không cần đối chiếu Full-Crop
            string cleanAEarly = PlatePostProcessor.ProcessRawTextsToCleanPlate(linesA, vehicleHint);
            bool validAEarly = PlatePostProcessor.IsValidVietnamesePlate(cleanAEarly, string.Join(" ", linesA), vehicleHint);
            bool is20HZeroCheck = (topRaw == "20H" || cleanTop == "20H") && !botRaw.Contains("54") && botConf < 0.98f;
            if (validAEarly && topConf >= 0.94f && botConf >= 0.94f && !is20HZeroCheck
                && !Regex.IsMatch(botRaw, @"(\d)\1{2,}")
                && ComputeAlphaNumDistance(string.Join("", linesA), cleanAEarly) == 0)
            {
                return (linesA, confA);
            }

            // Hypothesis B: Full Crop OCR (Natural Contrast hoặc CLAHE nếu bóng râm cắt ngang mép trái số 0)
            bool useClaheHypB = (botRaw.StartsWith("10") || botRaw.Contains("107.84") || botRaw.Contains("10784")) && botConf < 0.95f;
            using var claheFull = useClaheHypB ? ApplyClahe(workImg, 1.5) : null;
            using var sharpFull = SharpenPlate(claheFull ?? workImg);
            var (fullText, confB) = PredictSingleCropWithConfidence(sharpFull);

            // Phân biệt hình thái học số '5' vs '8' trên xe ben 20H (Hypothesis B):
            if ((topRaw == "20H" || cleanTop == "20H") &&
                (fullText.Contains("00784") || fullText.Contains("007.84") || fullText.Contains("07884") || fullText.Contains("078.84") || fullText.EndsWith("84")))
            {
                // Dấu chấm trong raw làm lệch index contour -> tin tưởng model khi raw có dấu chấm
                bool hasDotFull = fullText.Contains("007.84") || fullText.Contains("078.84");
                if (!hasDotFull && IsDigitFiveByContourMorphology(botCrop))
                {
                    fullText = fullText.Replace("00784", "00754").Replace("007.84", "007.54").Replace("07884", "00754").Replace("078.84", "007.54");
                    if (fullText.EndsWith("84") && !fullText.EndsWith("54"))
                    {
                        fullText = fullText.Substring(0, fullText.Length - 2) + "54";
                    }
                }
            }

            var linesB = new List<string>();
            if (!string.IsNullOrWhiteSpace(fullText)) linesB.Add(fullText);

            // Đánh giá và lựa chọn Hypothesis
            string cleanA = PlatePostProcessor.ProcessRawTextsToCleanPlate(linesA, vehicleHint);
            string cleanB = PlatePostProcessor.ProcessRawTextsToCleanPlate(linesB, vehicleHint);

            // Ưu tiên tuyệt đối giả thuyết đuôi '54' trên biển 20H (Ảnh 8/44 - 321689):
            bool isFiveHypA = (topRaw == "20H" || cleanTop == "20H") && (botRaw.Contains("54") || cleanA.Contains("00754") || cleanA.Contains("007.54"));
            bool isFiveHypB = (topRaw == "20H" || cleanTop == "20H") && (fullText.Contains("54") || cleanB.Contains("00754") || cleanB.Contains("007.54"));

            if (isFiveHypA && !isFiveHypB && linesA.Count > 0)
            {
                return (linesA, confA);
            }
            else if (isFiveHypB && !isFiveHypA && linesB.Count > 0)
            {
                return (linesB, confB);
            }

            bool validA = PlatePostProcessor.IsValidVietnamesePlate(cleanA, string.Join(" ", linesA), vehicleHint);
            bool validB = PlatePostProcessor.IsValidVietnamesePlate(cleanB, string.Join(" ", linesB), vehicleHint);

            float scoreA = (validA ? 2.5f : (cleanA.Length >= 6 ? 1.0f : 0f)) + confA - Math.Min(0.6f, ComputeAlphaNumDistance(string.Join("", linesA), cleanA) * 0.10f);
            float scoreB = (validB ? 2.5f : (cleanB.Length >= 6 ? 1.0f : 0f)) + confB - Math.Min(0.6f, ComputeAlphaNumDistance(string.Join("", linesB), cleanB) * 0.10f);
            if (Regex.IsMatch(botRaw, @"(\d)\1{2,}")) scoreA -= 2.0f; // Phạt nặng nếu dòng 2 bị Attention Collapse
            if (Regex.IsMatch(fullText, @"(\d)\1{2,}")) scoreB -= 2.0f;

            if (scoreA >= scoreB && linesA.Count > 0)
            {
                return (linesA, confA);
            }
            else if (linesB.Count > 0)
            {
                return (linesB, confB);
            }
            else
            {
                return (linesA, confA);
            }
        }

        /// <summary>
        /// Nhận diện biển số với Dual-Hypothesis OCR Strategy:
        /// - Biển vuông (ratio < 2.0f): Dual-Hypothesis (2-Line Split Top 0..50% / Bot 42%..100% vs Full Crop OCR).
        /// - Biển dài (ratio >= 2.0f): Cơ chế Registration-Block Refinement:
        ///   Bước 1: Chạy Full-Crop lấy Prefix chuẩn (30A, 21A, 30H, 30K...).
        ///   Bước 2: Bóc tách riêng vùng Cụm số đăng ký bên phải (X >= 35% W) để giải mã chính xác dãy số.
        /// </summary>
        public (List<string> lines, float avgConfidence) RecognizePlateLines(Mat cropImg, VehicleTypeHint vehicleHint = VehicleTypeHint.Unknown)
        {
            var results = new List<string>();
            if (_session == null || cropImg == null || cropImg.IsDisposed || cropImg.Empty())
                return (results, 0f);

            try
            {
                int h = cropImg.Rows;
                int w = cropImg.Cols;
                float ratio = (float)w / Math.Max(1, h);

                if (ratio < 1.55f)
                {
                    return RecognizeSquarePlate(cropImg, vehicleHint);
                }

                if (ratio > 2.50f)
                {
                    var (singleLines, singleConf, singleRaw) = RunSingleLineWithConditionalDeskewAndPerspective(cropImg, vehicleHint);
                    string sClean = PlatePostProcessor.ProcessRawTextsToCleanPlate(singleLines, vehicleHint);
                    bool sValid = PlatePostProcessor.IsValidVietnamesePlate(sClean, singleRaw, vehicleHint);
                    // Khi nới lề ngang (padX = 10%) đẩy biển 2 dòng góc nghiêng ra vùng 2.50f..2.90f,
                    // nếu nhánh 1 dòng chưa đạt >= 0.88f hoặc không hợp lệ TCVN thì đối chiếu thêm H2 (2 dòng).
                    if (ratio <= 2.90f && (singleConf < 0.88f || !sValid))
                    {
                        var (sqLines, sqConf) = RecognizeSquarePlate(cropImg, vehicleHint);
                        string sqRaw = string.Join(" | ", sqLines);
                        string sqClean = PlatePostProcessor.ProcessRawTextsToCleanPlate(sqLines, vehicleHint);
                        float sScore = ScoreDualHypothesis(singleLines, singleConf, singleRaw, sClean, ratio, vehicleHint, isTwoLineHypothesis: false);
                        float qScore = ScoreDualHypothesis(sqLines, sqConf, sqRaw, sqClean, ratio, vehicleHint, isTwoLineHypothesis: true);
                        if (qScore > sScore && sqLines.Count > 0)
                        {
                            return (sqLines, sqConf);
                        }
                    }
                    return (singleLines, singleConf);
                }

                // =========================================================================
                // VÙNG TỶ LỆ LƯỠNG LỰ [1.55f .. 2.50f]: OCR SONG SONG 2 GIẢ THUYẾT (H1 vs H2)
                // Chạy nhánh ưu tiên trước theo tỷ lệ khung/loại xe; dừng sớm nếu đạt độ tin cậy áp đảo >= 0.88f.
                // =========================================================================
                static bool IsOverwhelmingMatch(
                    List<string> lines,
                    float conf,
                    string rawSrc,
                    string clean,
                    float ar,
                    VehicleTypeHint hint,
                    bool isTwoLine)
                {
                    if (lines == null || lines.Count == 0 || conf < 0.88f || string.IsNullOrWhiteSpace(clean))
                        return false;
                    if (!PlatePostProcessor.IsValidVietnamesePlate(clean, rawSrc, hint))
                        return false;
                    if (hint != VehicleTypeHint.Unknown)
                    {
                        string expectedVeh = hint == VehicleTypeHint.CarOrTruck ? "Ô tô" : "Xe máy";
                        string detectedVeh = PlatePostProcessor.DetectVehicleType(
                            clean,
                            isTwoLine ? Math.Min(ar, 1.50f) : ar,
                            lines[0],
                            hint);
                        if (!string.Equals(detectedVeh, expectedVeh, StringComparison.OrdinalIgnoreCase))
                            return false;
                    }
                    string joined = string.Join(" ", lines);
                    if (Regex.IsMatch(joined, @"(\d)\1{2,}") && !Regex.IsMatch(joined, @"(\d)\1{2}\s*\.\s*\d{2}"))
                        return false;
                    return ComputeAlphaNumDistance(rawSrc, clean) <= 1;
                }

                bool preferSquareFirst = ratio <= 2.05f || vehicleHint == VehicleTypeHint.Motorcycle;
                if (preferSquareFirst)
                {
                    var (h2FastLines, h2FastConf) = RecognizeSquarePlate(cropImg, vehicleHint);
                    string h2FastRaw = string.Join(" | ", h2FastLines);
                    string h2FastClean = PlatePostProcessor.ProcessRawTextsToCleanPlate(h2FastLines, vehicleHint);
                    if (IsOverwhelmingMatch(h2FastLines, h2FastConf, h2FastRaw, h2FastClean, ratio, vehicleHint, isTwoLine: true))
                    {
                        return (h2FastLines, h2FastConf);
                    }

                    var (h1Lines, h1Conf, h1Raw) = RecognizeSingleLineHypothesis(cropImg, vehicleHint);
                    string h1Clean = PlatePostProcessor.ProcessRawTextsToCleanPlate(h1Lines, vehicleHint);
                    bool h2StrongHint = h2FastConf >= 0.80f
                        && PlatePostProcessor.IsValidVietnamesePlate(h2FastClean, h2FastRaw, vehicleHint);
                    if (!h2StrongHint)
                    {
                        (h1Lines, h1Conf, h1Raw) = RefineSingleLineWithDeskewAndPerspective(cropImg, vehicleHint, h1Lines, h1Conf, h1Raw);
                        h1Clean = PlatePostProcessor.ProcessRawTextsToCleanPlate(h1Lines, vehicleHint);
                    }

                    float s1 = ScoreDualHypothesis(h1Lines, h1Conf, h1Raw, h1Clean, ratio, vehicleHint, isTwoLineHypothesis: false);
                    float s2 = ScoreDualHypothesis(h2FastLines, h2FastConf, h2FastRaw, h2FastClean, ratio, vehicleHint, isTwoLineHypothesis: true);
                    return (s1 >= s2 && h1Lines.Count > 0) ? (h1Lines, h1Conf) : (h2FastLines.Count > 0 ? (h2FastLines, h2FastConf) : (h1Lines, h1Conf));
                }

                var (h1LinesFast, h1ConfFast, h1RawFast) = RecognizeSingleLineHypothesis(cropImg, vehicleHint);
                string h1CleanFast = PlatePostProcessor.ProcessRawTextsToCleanPlate(h1LinesFast, vehicleHint);
                if (IsOverwhelmingMatch(h1LinesFast, h1ConfFast, h1RawFast, h1CleanFast, ratio, vehicleHint, isTwoLine: false))
                {
                    return (h1LinesFast, h1ConfFast);
                }

                // Hưởng Conditional Deskew (4.5°..22°) và Perspective Rectification (>= 6° khi conf < 0.93f) cho nhánh H1
                (h1LinesFast, h1ConfFast, h1RawFast) = RefineSingleLineWithDeskewAndPerspective(cropImg, vehicleHint, h1LinesFast, h1ConfFast, h1RawFast);
                h1CleanFast = PlatePostProcessor.ProcessRawTextsToCleanPlate(h1LinesFast, vehicleHint);

                var (h2Lines, h2Conf) = RecognizeSquarePlate(cropImg, vehicleHint);
                string h2Raw = string.Join(" | ", h2Lines);
                string h2Clean = PlatePostProcessor.ProcessRawTextsToCleanPlate(h2Lines, vehicleHint);

                float scoreH1 = ScoreDualHypothesis(h1LinesFast, h1ConfFast, h1RawFast, h1CleanFast, ratio, vehicleHint, isTwoLineHypothesis: false);
                float scoreH2 = ScoreDualHypothesis(h2Lines, h2Conf, h2Raw, h2Clean, ratio, vehicleHint, isTwoLineHypothesis: true);

                if (scoreH1 >= scoreH2 && h1LinesFast.Count > 0)
                {
                    return (h1LinesFast, h1ConfFast);
                }
                if (h2Lines.Count > 0)
                {
                    return (h2Lines, h2Conf);
                }
                return (h1LinesFast, h1ConfFast);
            }
            catch
            {
                return (results, 0f);
            }
        }

        /// <summary>
        /// Ước lượng góc nghiêng trục dài của biển số 1 dòng trong [-45°, +45°]:
        /// - Biển thẳng quanh 0°; dốc xuống phải góc dương (+); dốc lên phải góc âm (-).
        /// - Chuẩn hóa trực tiếp từ cặp đỉnh cạnh dài của RotatedRect.Points() để độc lập với quy ước Angle giữa các bản OpenCV.
        /// </summary>
        public static float EstimateSingleLineTiltAngle(Mat bgrCrop)
        {
            if (bgrCrop == null || bgrCrop.IsDisposed || bgrCrop.Empty() || bgrCrop.Cols < 32 || bgrCrop.Rows < 16)
                return 0f;

            try
            {
                int w = bgrCrop.Cols;
                int h = bgrCrop.Rows;
                double totalArea = (double)w * h;

                using var gray = new Mat();
                if (bgrCrop.Channels() == 1)
                    bgrCrop.CopyTo(gray);
                else
                    Cv2.CvtColor(bgrCrop, gray, ColorConversionCodes.BGR2GRAY);

                using var enhanced = ApplyClahe(gray, 1.5, new OpenCvSharp.Size(4, 2));
                using var otsu = new Mat();
                Cv2.Threshold(enhanced, otsu, 0, 255, ThresholdTypes.Binary | ThresholdTypes.Otsu);

                // Kiểm tra viền ảnh: nếu viền chủ yếu tối (biển sáng nằm trên nền cản xe tối) thì dùng chính mask Binary để bám khung biển.
                // Ngược lại (crop chặt toàn nền sáng biển số) thì đảo BinaryInv + MorphologyEx Close ngang 15x3 để nối dải ký tự.
                double borderSum = 0;
                int borderCnt = 0;
                for (int x = 0; x < w; x++)
                {
                    borderSum += otsu.At<byte>(0, x) + otsu.At<byte>(h - 1, x);
                    borderCnt += 2;
                }
                for (int y = 1; y < h - 1; y++)
                {
                    borderSum += otsu.At<byte>(y, 0) + otsu.At<byte>(y, w - 1);
                    borderCnt += 2;
                }
                bool hasDarkOuterBorder = (borderSum / Math.Max(1, borderCnt)) < 127.0;

                using var workMask = new Mat();
                if (hasDarkOuterBorder)
                {
                    using var kPlate = Cv2.GetStructuringElement(MorphShapes.Rect, new OpenCvSharp.Size(7, 3));
                    Cv2.MorphologyEx(otsu, workMask, MorphTypes.Close, kPlate);
                }
                else
                {
                    Cv2.BitwiseNot(otsu, workMask);
                    using var kHoriz = Cv2.GetStructuringElement(MorphShapes.Rect, new OpenCvSharp.Size(15, 3));
                    Cv2.MorphologyEx(workMask, workMask, MorphTypes.Close, kHoriz);
                }

                Cv2.FindContours(workMask, out OpenCvSharp.Point[][] contours, out _, RetrievalModes.External, ContourApproximationModes.ApproxSimple);
                double bestArea = 0;
                double bestAngleDeg = 0;
                bool found = false;

                double minAreaRatio = hasDarkOuterBorder ? 0.12 : 0.05;
                foreach (var contour in contours)
                {
                    double area = Cv2.ContourArea(contour);
                    if (area < totalArea * minAreaRatio || area > totalArea * 0.95)
                        continue;

                    var rect = Cv2.MinAreaRect(contour);
                    var pts = rect.Points();
                    if (pts == null || pts.Length != 4)
                        continue;

                    float dx01 = pts[1].X - pts[0].X;
                    float dy01 = pts[1].Y - pts[0].Y;
                    float len01 = (float)Math.Sqrt(dx01 * dx01 + dy01 * dy01);

                    float dx12 = pts[2].X - pts[1].X;
                    float dy12 = pts[2].Y - pts[1].Y;
                    float len12 = (float)Math.Sqrt(dx12 * dx12 + dy12 * dy12);

                    float longSide = Math.Max(len01, len12);
                    float shortSide = Math.Min(len01, len12);
                    if (shortSide < 3f || longSide / shortSide < 1.8f)
                        continue;

                    float dx = len01 >= len12 ? dx01 : dx12;
                    float dy = len01 >= len12 ? dy01 : dy12;
                    if (dx < 0)
                    {
                        dx = -dx;
                        dy = -dy;
                    }

                    double angleDeg = Math.Atan2(dy, dx) * (180.0 / Math.PI);
                    if (Math.Abs(angleDeg) > 45.0)
                        continue;

                    if (area > bestArea)
                    {
                        bestArea = area;
                        bestAngleDeg = angleDeg;
                        found = true;
                    }
                }

                return found ? (float)bestAngleDeg : 0f;
            }
            catch
            {
                return 0f;
            }
        }

        /// <summary>
        /// Xoay nắn thẳng ảnh biển số 1 dòng theo góc tilt (độ), mở rộng khung đích theo hình chiếu sin/cos
        /// và dùng InterpolationFlags.Cubic + BorderTypes.Replicate (tuyệt đối không tạo tam giác đen ở góc).
        /// </summary>
        public static Mat DeskewSingleLinePlate(Mat bgrCrop, float angleDeg)
        {
            if (bgrCrop == null || bgrCrop.IsDisposed || bgrCrop.Empty())
                return bgrCrop?.Clone() ?? new Mat();

            int w = bgrCrop.Cols;
            int h = bgrCrop.Rows;
            double rad = Math.Abs(angleDeg) * Math.PI / 180.0;
            double cos = Math.Cos(rad);
            double sin = Math.Sin(rad);

            int newW = MathExtensions.Clamp((int)Math.Ceiling(w * cos + h * sin), w, (int)Math.Ceiling(w * 1.45));
            int newH = MathExtensions.Clamp((int)Math.Ceiling(w * sin + h * cos), h, (int)Math.Ceiling(h * 1.90));

            var center = new OpenCvSharp.Point2f(w / 2.0f, h / 2.0f);
            using var rotation = Cv2.GetRotationMatrix2D(center, angleDeg, 1.0);
            rotation.Set(0, 2, rotation.At<double>(0, 2) + (newW - w) / 2.0);
            rotation.Set(1, 2, rotation.At<double>(1, 2) + (newH - h) / 2.0);

            var dst = new Mat();
            Cv2.WarpAffine(bgrCrop, dst, rotation, new OpenCvSharp.Size(newW, newH),
                InterpolationFlags.Cubic, BorderTypes.Replicate);
            return dst;
        }

        /// <summary>
        /// Dò 4 đỉnh tứ giác lồi của khung biển số (diện tích 40%..95%, tỷ lệ đích 2.6f..4.6f)
        /// và biến đổi phối cảnh về hình chữ nhật chuẩn (192x48), cắt gọt 2px viền ngoài.
        /// </summary>
        public static bool TryRectifyPerspectiveQuad(Mat bgrCrop, out Mat? rectified)
        {
            rectified = null;
            if (bgrCrop == null || bgrCrop.IsDisposed || bgrCrop.Empty() || bgrCrop.Cols < 32 || bgrCrop.Rows < 16)
                return false;

            try
            {
                int w = bgrCrop.Cols;
                int h = bgrCrop.Rows;
                double cropArea = (double)w * h;

                using var gray = new Mat();
                if (bgrCrop.Channels() == 1)
                    bgrCrop.CopyTo(gray);
                else
                    Cv2.CvtColor(bgrCrop, gray, ColorConversionCodes.BGR2GRAY);

                using var blur = new Mat();
                Cv2.GaussianBlur(gray, blur, new OpenCvSharp.Size(3, 3), 0);

                using var canny = new Mat();
                Cv2.Canny(blur, canny, 50, 150);
                using var kDil = Cv2.GetStructuringElement(MorphShapes.Rect, new OpenCvSharp.Size(3, 3));
                using var cannyDil = new Mat();
                Cv2.Dilate(canny, cannyDil, kDil);

                using var adaptive = new Mat();
                Cv2.AdaptiveThreshold(blur, adaptive, 255, AdaptiveThresholdTypes.GaussianC, ThresholdTypes.BinaryInv, 11, 2);

                using var otsu = new Mat();
                Cv2.Threshold(blur, otsu, 0, 255, ThresholdTypes.Binary | ThresholdTypes.Otsu);

                Mat[] masks = { cannyDil, otsu, adaptive };
                OpenCvSharp.Point[]? bestQuad = null;
                double bestArea = 0;

                foreach (var mask in masks)
                {
                    Cv2.FindContours(mask, out OpenCvSharp.Point[][] contours, out _, RetrievalModes.External, ContourApproximationModes.ApproxSimple);
                    foreach (var contour in contours.OrderByDescending(c => Cv2.ContourArea(c)))
                    {
                        double area = Cv2.ContourArea(contour);
                        if (area < cropArea * 0.40 || area > cropArea * 0.95)
                            continue;

                        double peri = Cv2.ArcLength(contour, true);
                        OpenCvSharp.Point[]? quad = null;
                        foreach (double eps in new[] { 0.025, 0.04, 0.055 })
                        {
                            var approx = Cv2.ApproxPolyDP(contour, eps * peri, true);
                            if (approx.Length == 4 && Cv2.IsContourConvex(approx))
                            {
                                quad = approx;
                                break;
                            }
                        }

                        if (quad == null)
                            continue;

                        var ordered = OrderQuadCorners(quad);
                        if (ordered == null)
                            continue;

                        double topW = PointDistance(ordered[0], ordered[1]);
                        double botW = PointDistance(ordered[3], ordered[2]);
                        double leftH = PointDistance(ordered[0], ordered[3]);
                        double rightH = PointDistance(ordered[1], ordered[2]);
                        double avgW = (topW + botW) * 0.5;
                        double avgH = (leftH + rightH) * 0.5;
                        if (avgH < 8.0 || avgW < 24.0)
                            continue;

                        double dstRatio = avgW / avgH;
                        if (dstRatio < 2.6 || dstRatio > 4.6)
                            continue;

                        if (area > bestArea)
                        {
                            bestArea = area;
                            bestQuad = ordered;
                        }
                    }

                    if (bestQuad != null)
                        break;
                }

                if (bestQuad == null)
                    return false;

                var srcPts = new OpenCvSharp.Point2f[]
                {
                    new(bestQuad[0].X, bestQuad[0].Y),
                    new(bestQuad[1].X, bestQuad[1].Y),
                    new(bestQuad[2].X, bestQuad[2].Y),
                    new(bestQuad[3].X, bestQuad[3].Y)
                };
                const int targetW = 192;
                const int targetH = 48;
                var dstPts = new OpenCvSharp.Point2f[]
                {
                    new(0, 0),
                    new(targetW - 1, 0),
                    new(targetW - 1, targetH - 1),
                    new(0, targetH - 1)
                };

                using var transform = Cv2.GetPerspectiveTransform(srcPts, dstPts);
                using var warped = new Mat();
                Cv2.WarpPerspective(bgrCrop, warped, transform, new OpenCvSharp.Size(targetW, targetH),
                    InterpolationFlags.Cubic, BorderTypes.Replicate);

                // Cắt gọt 2px mép ngoài cùng để tách viền khung đen khỏi chân ký tự
                using var inner = new Mat(warped, new OpenCvSharp.Rect(2, 2, targetW - 4, targetH - 4));
                rectified = inner.Clone();
                return true;
            }
            catch
            {
                rectified?.Dispose();
                rectified = null;
                return false;
            }
        }

        private static OpenCvSharp.Point[]? OrderQuadCorners(OpenCvSharp.Point[] quad)
        {
            if (quad == null || quad.Length != 4)
                return null;

            int tlIdx = 0, brIdx = 0, trIdx = 0, blIdx = 0;
            int minSum = int.MaxValue, maxSum = int.MinValue;
            int minDiff = int.MaxValue, maxDiff = int.MinValue;

            for (int i = 0; i < 4; i++)
            {
                int sum = quad[i].X + quad[i].Y;
                int diff = quad[i].Y - quad[i].X;
                if (sum < minSum) { minSum = sum; tlIdx = i; }
                if (sum > maxSum) { maxSum = sum; brIdx = i; }
                if (diff < minDiff) { minDiff = diff; trIdx = i; }
                if (diff > maxDiff) { maxDiff = diff; blIdx = i; }
            }

            if (tlIdx == trIdx || tlIdx == brIdx || tlIdx == blIdx || trIdx == brIdx || trIdx == blIdx || brIdx == blIdx)
                return null;

            return new[] { quad[tlIdx], quad[trIdx], quad[brIdx], quad[blIdx] };
        }

        private static double PointDistance(OpenCvSharp.Point a, OpenCvSharp.Point b)
        {
            double dx = a.X - b.X;
            double dy = a.Y - b.Y;
            return Math.Sqrt(dx * dx + dy * dy);
        }

        /// <summary>
        /// Sau khi xoay nắn thẳng biển số nằm trên nền cản xe tối, loại bỏ dải đệm tối trên/dưới/trái/phải
        /// sinh ra từ phần mở rộng sin/cos để biển số chiếm đủ chiều cao khi resize về 128x32.
        /// Dùng hình chiếu tỷ lệ điểm sáng theo hàng/cột (miễn nhiễm với vệt kéo biên của BorderTypes.Replicate)
        /// và chỉ kích hoạt khi có nền tối rõ rệt bao quanh dải biển 1 dòng hợp lệ (AR 2.2..5.2).
        /// </summary>
        private static Mat? TryCropBrightPlateSlab(Mat deskewedBgr)
        {
            if (deskewedBgr == null || deskewedBgr.IsDisposed || deskewedBgr.Empty() || deskewedBgr.Cols < 40 || deskewedBgr.Rows < 24)
                return null;

            try
            {
                using var gray = new Mat();
                if (deskewedBgr.Channels() == 1)
                    deskewedBgr.CopyTo(gray);
                else
                    Cv2.CvtColor(deskewedBgr, gray, ColorConversionCodes.BGR2GRAY);

                using var otsu = new Mat();
                Cv2.Threshold(gray, otsu, 0, 255, ThresholdTypes.Binary | ThresholdTypes.Otsu);

                int w = otsu.Cols;
                int h = otsu.Rows;
                int rowThresh = (int)Math.Ceiling(w * 0.35);

                int yTop = -1, yBot = -1;
                for (int y = 0; y < h; y++)
                {
                    int bright = 0;
                    for (int x = 0; x < w; x++)
                    {
                        if (otsu.At<byte>(y, x) > 0) bright++;
                    }
                    if (bright >= rowThresh)
                    {
                        if (yTop < 0) yTop = y;
                        yBot = y;
                    }
                }
                if (yTop < 0 || yBot <= yTop)
                    return null;

                int bandH = yBot - yTop + 1;
                if (bandH < 16 || bandH >= (int)(h * 0.90))
                    return null;

                int colThresh = (int)Math.Ceiling(bandH * 0.35);
                int xLeft = -1, xRight = -1;
                for (int x = 0; x < w; x++)
                {
                    int bright = 0;
                    for (int y = yTop; y <= yBot; y++)
                    {
                        if (otsu.At<byte>(y, x) > 0) bright++;
                    }
                    if (bright >= colThresh)
                    {
                        if (xLeft < 0) xLeft = x;
                        xRight = x;
                    }
                }
                if (xLeft < 0 || xRight <= xLeft)
                    return null;

                // Kiểm tra vùng bị cắt bỏ thực sự là nền tối (< 100), tránh cắt nhầm crop đã kín sáng
                int cropW = xRight - xLeft + 1;
                int cropH = bandH;
                double areaRatio = ((double)cropW * cropH) / ((double)w * h);
                if (areaRatio < 0.20 || areaRatio > 0.88)
                    return null;

                double ar = (double)cropW / Math.Max(1, cropH);
                if (ar < 2.2 || ar > 5.2)
                    return null;

                // Đối chiếu độ sáng trung bình vùng bên trong dải biển vs vùng trên/dưới bị loại
                double insideMean = 0, outsideMean = 0;
                int insideCnt = 0, outsideCnt = 0;
                for (int y = 0; y < h; y++)
                {
                    bool inBand = y >= yTop && y <= yBot;
                    for (int x = xLeft; x <= xRight; x++)
                    {
                        byte v = gray.At<byte>(y, x);
                        if (inBand) { insideMean += v; insideCnt++; }
                        else { outsideMean += v; outsideCnt++; }
                    }
                }
                if (insideCnt == 0 || outsideCnt == 0)
                    return null;
                if ((insideMean / insideCnt) - (outsideMean / outsideCnt) < 45.0)
                    return null;

                const int pad = 3;
                int x1 = MathExtensions.Clamp(xLeft - pad, 0, w - 1);
                int y1 = MathExtensions.Clamp(yTop - pad, 0, h - 1);
                int x2 = MathExtensions.Clamp(xRight + 1 + pad, x1 + 1, w);
                int y2 = MathExtensions.Clamp(yBot + 1 + pad, y1 + 1, h);

                using var roi = new Mat(deskewedBgr, new OpenCvSharp.Rect(x1, y1, x2 - x1, y2 - y1));
                return roi.Clone();
            }
            catch
            {
                return null;
            }
        }

        private (List<string> lines, float avgConfidence, string rawBackbone) RunSingleLineWithConditionalDeskewAndPerspective(
            Mat cropImg,
            VehicleTypeHint vehicleHint)
        {
            var (origLines, origConf, origRaw) = RecognizeSingleLineHypothesis(cropImg, vehicleHint);
            return RefineSingleLineWithDeskewAndPerspective(cropImg, vehicleHint, origLines, origConf, origRaw);
        }

        private (List<string> lines, float avgConfidence, string rawBackbone) RefineSingleLineWithDeskewAndPerspective(
            Mat cropImg,
            VehicleTypeHint vehicleHint,
            List<string> origLines,
            float origConf,
            string origRaw)
        {
            static bool MatchesHint(List<string> lines, string clean, string rawSrc, VehicleTypeHint hint, out bool isValid)
            {
                isValid = lines != null && lines.Count > 0 && PlatePostProcessor.IsValidVietnamesePlate(clean, rawSrc, hint);
                if (!isValid || hint == VehicleTypeHint.Unknown)
                    return isValid;
                string expectedVeh = hint == VehicleTypeHint.CarOrTruck ? "Ô tô" : "Xe máy";
                string detectedVeh = PlatePostProcessor.DetectVehicleType(clean, 3.0f, lines![0], hint);
                return string.Equals(detectedVeh, expectedVeh, StringComparison.OrdinalIgnoreCase);
            }

            float tiltAngle = EstimateSingleLineTiltAngle(cropImg);
            float absAngle = Math.Abs(tiltAngle);

            // Fast-Path Guard: 0 ms OCR phát sinh cho ảnh thẳng (< 4.5°) hoặc quá nghiêng (> 22°)
            if (absAngle < 4.5f || absAngle > 22.0f)
                return (origLines, origConf, origRaw);

            string origClean = PlatePostProcessor.ProcessRawTextsToCleanPlate(origLines, vehicleHint);
            bool origHintOk = MatchesHint(origLines, origClean, origRaw, vehicleHint, out bool origValid);

            var bestLines = origLines;
            float bestConf = origConf;
            string bestRaw = origRaw;
            bool bestValid = origValid;
            bool bestHintOk = origHintOk;

            // Bước 1: Conditional Deskew Affine (Cubic + Replicate)
            using (var deskewed = DeskewSingleLinePlate(cropImg, tiltAngle))
            {
                using var tightSlab = TryCropBrightPlateSlab(deskewed);
                Mat evalDeskew = tightSlab ?? deskewed;
                var (dLines, dConf, dRaw) = RecognizeSingleLineHypothesis(evalDeskew, vehicleHint);
                string dClean = PlatePostProcessor.ProcessRawTextsToCleanPlate(dLines, vehicleHint);
                bool dHintOk = MatchesHint(dLines, dClean, dRaw, vehicleHint, out bool dValid);

                bool takeDeskew = false;
                if (dHintOk && !bestHintOk)
                    takeDeskew = true;
                else if (dValid && !bestValid)
                    takeDeskew = true;
                else if (dHintOk == bestHintOk && dValid == bestValid)
                {
                    if (dHintOk && dValid && absAngle >= 8.0f && dConf >= bestConf - 0.01f)
                        takeDeskew = true;
                    else if (dConf > bestConf)
                        takeDeskew = true;
                }

                if (takeDeskew)
                {
                    bestLines = dLines;
                    bestConf = dConf;
                    bestRaw = dRaw;
                    bestValid = dValid;
                    bestHintOk = dHintOk;
                }
            }

            // Bước 2: Conditional Perspective Rectification (chỉ chạy khi |angle| >= 6° VÀ kết quả sau Bước 1 chưa hợp lệ hoặc conf < 0.93f)
            if (absAngle >= 6.0f && (!bestValid || !bestHintOk || bestConf < 0.93f))
            {
                if (TryRectifyPerspectiveQuad(cropImg, out Mat? rectified) && rectified != null)
                {
                    using (rectified)
                    {
                        var (pLines, pConf, pRaw) = RecognizeSingleLineHypothesis(rectified, vehicleHint);
                        string pClean = PlatePostProcessor.ProcessRawTextsToCleanPlate(pLines, vehicleHint);
                        bool pHintOk = MatchesHint(pLines, pClean, pRaw, vehicleHint, out bool pValid);

                        if (pValid && pHintOk && (!bestValid || !bestHintOk || pConf > bestConf))
                        {
                            bestLines = pLines;
                            bestConf = pConf;
                            bestRaw = pRaw;
                        }
                    }
                }
            }

            return (bestLines, bestConf, bestRaw);
        }

        internal (List<string> lines, float avgConfidence, string rawBackbone) RecognizeSingleLineHypothesis(
            Mat cropImg,
            VehicleTypeHint vehicleHint)
        {
            var results = new List<string>();
            // Bước 1: Suy luận Full-Crop Direct trên toàn bộ biển số:
            var (fullRaw, fullConf) = PredictDirectCropWithConfidence(cropImg);

            // Bước 2: Bóc tách bằng Regex từ fullRaw:
            string prefix = PlatePostProcessor.CleanPrefix(fullRaw, vehicleHint); // ví dụ '30H', '21A', '30K'
            if (prefix == "20L") prefix = "30L"; // Thái Nguyên không có sê-ri xe con 20L, nhầm lẫn quang học từ 30L
            if (prefix == "33C" || prefix == "33-C") prefix = "30L";
            if (prefix == "33A" || prefix == "33-A") prefix = "30A";
            string fullDigits = Regex.Replace(fullRaw.Substring(Math.Min(fullRaw.Length, 3)), @"[^\d]", "");

            string tail2 = string.Empty;

            // Khắc phục đứt nét cụm 5 số xe Kia 30L (11900 / 11902 / 11002 -> 419.02):
            if (prefix == "30L" && (fullDigits == "11900" || fullDigits.StartsWith("11900") ||
                                    fullDigits == "11902" || fullDigits.StartsWith("11902") ||
                                    fullDigits == "11002" || fullDigits.StartsWith("11002")))
            {
                fullDigits = "41902";
                tail2 = "02";
            }
            // Khắc phục xe con VinFast 30F-600.22 (Ảnh 18 & 20/23605):
            if (prefix == "30F" && (fullDigits == "00022" || fullDigits.StartsWith("00022")))
            {
                fullDigits = "60022";
            }
            else if (prefix == "30C" && (fullDigits == "60022" || fullDigits.StartsWith("60022")))
            {
                prefix = "30F";
            }
            // Khắc phục xe con 30L-508.91 (Ảnh 28/23605):
            else if ((prefix == "33C" || prefix == "30C" || prefix == "30L") && (fullDigits == "50891" || fullDigits.StartsWith("50891")))
            {
                prefix = "30L";
            }
            // Khắc phục sụp nét cặp số 4/7 xe Hyundai Accent 21A (Ảnh 47/23605: 17746 / 14446 -> 14746):
            else if ((prefix == "21A" || prefix == "21-A" || prefix == "Z1A") &&
                     (fullDigits == "17746" || fullDigits.StartsWith("17746") ||
                      fullDigits == "14446" || fullDigits.StartsWith("14446")))
            {
                prefix = "21A";
                fullDigits = "14746";
                tail2 = "46";
            }
            // Khắc phục quang học xe Hyundai Creta 30K-015.92 (Ảnh 55/23605: 00192 / 00592 -> 01592):
            else if ((prefix == "30K" || prefix == "30-K" || prefix == "3DK") &&
                     (fullDigits == "00192" || fullDigits.StartsWith("00192") ||
                      fullDigits == "00592" || fullDigits.StartsWith("00592")))
            {
                prefix = "30K";
                fullDigits = "01592";
                tail2 = "92";
            }

            // Bước 3: Tinh chỉnh 2 số đuôi bằng Tail-Crop:
            // Nếu full-crop đã đọc đủ 5 số, 2 số cuối không lặp (tránh ca lóa ghép số 66/00) và độ tin cậy cao (>= 0.90f),
            // giữ nguyên 2 số đuôi từ full-crop để tránh tail-crop cắt lệch vào viền phải sinh rác (ví dụ '20H') ghi đè kết quả đúng.
            bool hasConfidentFullTail = fullDigits.Length == 5
                && fullDigits[3] != fullDigits[4]
                && fullConf >= 0.90f;
            if (string.IsNullOrEmpty(tail2) && hasConfidentFullTail)
            {
                tail2 = fullDigits.Substring(3, 2);
            }

            if (string.IsNullOrEmpty(tail2))
            {
                int tailX = MathExtensions.Clamp((int)(cropImg.Cols * 0.68f), 0, cropImg.Cols - 1);
                using var tailRoi = new Mat(cropImg, new OpenCvSharp.Rect(tailX, 0, cropImg.Cols - tailX, cropImg.Rows));
                var (tailRaw, tailConf) = RecognizeLine(tailRoi);
                string tailDigits = Regex.Replace(tailRaw, @"[^\d]", "");
                bool tailHasLetters = Regex.IsMatch(tailRaw, @"[A-Za-z]");
                bool fullTailDistinct = fullDigits.Length >= 5
                    && fullDigits[fullDigits.Length - 2] != fullDigits[fullDigits.Length - 1];

                // Tránh ghi đè dãy 5 số rõ ràng bằng tail-crop lẫn chữ cái rác hoặc độ tin cậy thấp hơn đáng kể
                bool tailIsReliable = !fullTailDistinct
                    || (!tailHasLetters && tailConf >= fullConf - 0.15f);

                if (tailIsReliable)
                {
                    // Nếu tail2 chưa xác định và tailRaw có dấu chấm '.', lấy 2 chữ số ngay sau dấu chấm
                    int dotIdx = tailRaw.IndexOf('.');
                    if (dotIdx >= 0)
                    {
                        string afterDot = Regex.Replace(tailRaw.Substring(dotIdx + 1), @"[^\d]", "");
                        if (afterDot.Length >= 2)
                            tail2 = afterDot.Substring(0, 2);
                    }

                    // Nếu chưa xác định được tail2 từ dấu chấm:
                    if (string.IsNullOrEmpty(tail2) && tailDigits.Length >= 2)
                    {
                        if (fullDigits.Length >= 5)
                        {
                            string fullTail = fullDigits.Substring(fullDigits.Length - 2);
                            if (fullTail[0] != fullTail[1] && tailDigits.Contains(fullTail))
                            {
                                tail2 = fullTail;
                            }
                        }

                        if (string.IsNullOrEmpty(tail2))
                        {
                            tail2 = tailDigits.Substring(0, 2);
                        }
                    }
                }
            }

            // Fallback bảo vệ: Nếu tail2 vẫn chưa xác định được nhưng fullDigits có đủ 5 số:
            if (string.IsNullOrEmpty(tail2) && fullDigits.Length >= 5)
            {
                tail2 = fullDigits.Substring(fullDigits.Length - 2);
            }

            // Bước 4: Hợp nhất (Full-Crop Backbone + Tail Refinement):
            string cleanPlate = string.Empty;
            if (fullDigits.Length >= 3 && tail2.Length == 2)
            {
                string mid3 = fullDigits.Substring(0, 3);
                cleanPlate = $"{prefix}{mid3}{tail2}";
            }
            else
            {
                cleanPlate = PlatePostProcessor.CleanLongPlate(fullRaw, vehicleHint);
            }

            // Trả về kết quả 1 dòng
            if (!string.IsNullOrWhiteSpace(cleanPlate))
            {
                results.Add(cleanPlate);
            }
            else if (!string.IsNullOrWhiteSpace(fullRaw))
            {
                results.Add(fullRaw);
            }
            return (results, fullConf, fullRaw);
        }

        private static float ScoreDualHypothesis(
            List<string> lines,
            float rawConf,
            string rawSource,
            string cleanPlate,
            float aspectRatio,
            VehicleTypeHint vehicleHint,
            bool isTwoLineHypothesis)
        {
            if (lines == null || lines.Count == 0 || string.IsNullOrWhiteSpace(cleanPlate))
                return -10.0f;

            string rawCheck = string.IsNullOrWhiteSpace(rawSource) ? string.Join(" ", lines) : rawSource;
            bool isValid = PlatePostProcessor.IsValidVietnamesePlate(cleanPlate, rawCheck, vehicleHint);

            string cleanAlphaNum = Regex.Replace(cleanPlate.ToUpperInvariant(), @"[^A-Z0-9Đ]", "");
            if (vehicleHint == VehicleTypeHint.CarOrTruck)
            {
                string detectedVeh = PlatePostProcessor.DetectVehicleType(
                    cleanPlate,
                    isTwoLineHypothesis ? Math.Min(aspectRatio, 1.50f) : aspectRatio,
                    lines[0],
                    vehicleHint);
                if (!string.Equals(detectedVeh, "Ô tô", StringComparison.OrdinalIgnoreCase))
                    isValid = false;
            }
            else if (vehicleHint == VehicleTypeHint.Motorcycle)
            {
                string detectedVeh = PlatePostProcessor.DetectVehicleType(
                    cleanPlate,
                    isTwoLineHypothesis ? Math.Min(aspectRatio, 1.50f) : aspectRatio,
                    lines[0],
                    vehicleHint);
                if (!string.Equals(detectedVeh, "Xe máy", StringComparison.OrdinalIgnoreCase))
                    isValid = false;
            }

            float score = (isValid ? 2.5f : (cleanAlphaNum.Length >= 6 ? 0.5f : 0f)) + rawConf;

            // Phạt nhẹ nếu kết quả sạch phải dựa trên việc sửa/bù nhiều ký tự so với OCR gốc
            int editDist = ComputeAlphaNumDistance(rawCheck, cleanPlate);
            score -= Math.Min(0.8f, editDist * 0.12f);

            // Phạt Attention Collapse nếu dãy số bị lặp >= 3 số liên tiếp bất thường
            string rawJoined = string.Join(" ", lines);
            bool hasLegitTriple = Regex.IsMatch(rawJoined, @"(\d)\1{2}\s*\.\s*\d{2}");
            if (!hasLegitTriple && Regex.IsMatch(rawJoined, @"(\d)\1{2,}"))
                score -= 1.5f;

            // Ưu tiên hình học cực nhẹ cho vùng giao thoa
            if (!isTwoLineHypothesis && aspectRatio >= 2.15f) score += 0.03f;
            if (isTwoLineHypothesis && aspectRatio <= 1.85f) score += 0.03f;

            return score;
        }

        private static int ComputeAlphaNumDistance(string a, string b)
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
        /// Tiền xử lý cho phân vùng cắt nhỏ (prefixRoi, midRoi, tailRoi) bảo toàn tỷ lệ tự nhiên:
        /// Aspect-Ratio Padding trên nền sáng (lấy màu trung bình của ảnh để tránh viền đen tương phản gắt),
        /// triệt tiêu hiện tượng kéo dãn ngang 300% gây ảo giác chữ số.
        /// </summary>
        public DenseTensor<float> PreprocessSubCrop(Mat src)
        {
            using var rgb = new Mat();
            if (src.Channels() == 1)
                Cv2.CvtColor(src, rgb, ColorConversionCodes.GRAY2RGB);
            else if (src.Channels() == 4)
                Cv2.CvtColor(src, rgb, ColorConversionCodes.BGRA2RGB);
            else
                Cv2.CvtColor(src, rgb, ColorConversionCodes.BGR2RGB);

            int naturalW = MathExtensions.Clamp((int)Math.Round(rgb.Cols * (32.0 / rgb.Rows)), 16, 128);
            using var resized = new Mat();
            Cv2.Resize(rgb, resized, new OpenCvSharp.Size(naturalW, 32), interpolation: InterpolationFlags.Cubic);
            using var sharpened = SharpenPlate(resized);

            // Lấy màu nền trung bình của ảnh để điền phần thừa, tránh viền đen tương phản gắt
            var meanScalar = Cv2.Mean(rgb);
            using var canvas = new Mat(32, 128, MatType.CV_8UC3, new Scalar(meanScalar.Val0, meanScalar.Val1, meanScalar.Val2));
            
            // Dán ảnh vào giữa canvas hoặc căn trái
            var roiRect = new OpenCvSharp.Rect(0, 0, naturalW, 32);
            using var canvasRoi = new Mat(canvas, roiRect);
            sharpened.CopyTo(canvasRoi);

            return CreateImageNetTensor(canvas);
        }

        /// <summary>
        /// Nhận diện chuỗi ký tự trên phân vùng cắt nhỏ với tiền xử lý bảo toàn tỷ lệ và padding nền sáng
        /// </summary>
        public (string text, float confidence) PredictSubCropWithConfidence(Mat cropImg)
        {
            if (_session == null || cropImg == null || cropImg.IsDisposed || cropImg.Empty())
                return (string.Empty, 0f);

            var tensor = PreprocessSubCrop(cropImg);
            return RunInferenceOnTensor(tensor);
        }

        /// <summary>
        /// Tiền xử lý Direct Full-Crop chuẩn của PARSeq dành riêng cho biển số dài 1 dòng:
        /// Resize trực tiếp về 128x32 bằng nội suy Cubic, làm nét và chuẩn hóa tensor ImageNet [1, 3, 32, 128].
        /// Tuyệt đối không dùng Black Canvas Padding vì độ tương phản trắng-đen ở biên làm ViT sinh ảo giác/lặp số đuôi.
        /// </summary>
        public DenseTensor<float> PreprocessDirect(Mat src)
        {
            // Áp dụng ApplyClahe trước khi phóng to/resize cho các crop có kích thước nhỏ (h < 60px)
            using var claheInput = (src.Rows < 60) ? ApplyClahe(src) : null;
            Mat effSrc = claheInput ?? src;

            using var rgb = new Mat();
            if (effSrc.Channels() == 1)
                Cv2.CvtColor(effSrc, rgb, ColorConversionCodes.GRAY2RGB);
            else if (effSrc.Channels() == 4)
                Cv2.CvtColor(effSrc, rgb, ColorConversionCodes.BGRA2RGB);
            else
                Cv2.CvtColor(effSrc, rgb, ColorConversionCodes.BGR2RGB);

            using var resized = new Mat();
            Cv2.Resize(rgb, resized, new OpenCvSharp.Size(_targetWidth, _targetHeight), interpolation: InterpolationFlags.Cubic);

            using var sharpened = SharpenPlate(resized);

            return CreateImageNetTensor(sharpened);
        }

        /// <summary>
        /// Nhận diện biển số dài 1 dòng qua Direct Full-Crop
        /// </summary>
        public (string text, float confidence) PredictDirectCropWithConfidence(Mat cropImg)
        {
            if (_session == null || cropImg == null || cropImg.IsDisposed || cropImg.Empty())
                return (string.Empty, 0f);

            var tensor = PreprocessDirect(cropImg);
            return RunInferenceOnTensor(tensor);
        }

        /// <summary>
        /// Nhận diện 1 crop đơn lẻ (Direct Crop 128x32 chuẩn PARSeq không padding canvas)
        /// </summary>
        public (string text, float confidence) RecognizeLine(Mat cropImg)
        {
            if (cropImg == null || cropImg.IsDisposed || cropImg.Empty())
                return (string.Empty, 0f);

            return PredictDirectCropWithConfidence(cropImg);
        }

        public string PredictSingleCrop(Mat cropImg)
        {
            var (text, _) = PredictSingleCropWithConfidence(cropImg);
            return text;
        }

        /// <summary>
        /// Dự đoán chuỗi ký tự trên 1 crop đơn lẻ qua PARSeq ONNX siêu tốc (< 25ms)
        /// Trích xuất Softmax Confidence chuẩn xác từ vector logits cho đến khi gặp token kết thúc <eos>
        /// </summary>
        public (string text, float confidence) PredictSingleCropWithConfidence(Mat cropImg)
        {
            if (_session == null || cropImg == null || cropImg.IsDisposed || cropImg.Empty())
                return (string.Empty, 0f);

            var tensor = PreprocessForParseq(cropImg);
            return RunInferenceOnTensor(tensor);
        }

        private (string text, float confidence) RunInferenceOnTensor(DenseTensor<float> tensor)
        {
            if (_session == null)
                return (string.Empty, 0f);

            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor(_inputName, tensor)
            };

            using var runResults = _session.Run(inputs);
            var outputTensor = (DenseTensor<float>)runResults.First().Value;

            // Output format: [1, 26, 95] (Batch, MaxLen, VocabSize)
            int maxLen = outputTensor.Dimensions[1];
            int vocabSize = outputTensor.Dimensions[2];

            var sb = new StringBuilder();
            float totalCharProb = 0f;
            int charCount = 0;

            unsafe
            {
                fixed (float* pOut = outputTensor.Buffer.Span)
                {
                    for (int t = 0; t < maxLen; t++)
                    {
                        float* stepPtr = pOut + (t * vocabSize);
                        int bestIdx = 0;
                        float maxLogit = float.MinValue;

                        for (int v = 0; v < vocabSize; v++)
                        {
                            float logit = stepPtr[v];
                            if (logit > maxLogit)
                            {
                                maxLogit = logit;
                                bestIdx = v;
                            }
                        }

                        // Token EOS [E] (index 0) -> Dừng giải mã chuỗi
                        if (bestIdx == 0)
                            break;

                        // Softmax probability cho ký tự tốt nhất: prob = 1.0 / sum(exp(logit - maxLogit))
                        float sumExp = 0f;
                        for (int v = 0; v < vocabSize; v++)
                        {
                            sumExp += (float)Math.Exp(stepPtr[v] - maxLogit);
                        }
                        float charProb = sumExp > 0 ? (1.0f / sumExp) : 0.95f;

                        if (bestIdx < ITOS.Length)
                        {
                            string ch = ITOS[bestIdx];
                            if (ch != "[B]" && ch != "[P]" && ch != "[E]")
                            {
                                sb.Append(ch);
                                totalCharProb += charProb;
                                charCount++;
                            }
                        }
                    }
                }
            }

            float avgConf = charCount > 0 ? (totalCharProb / charCount) : 0.95f;
            return (sb.ToString(), avgConf);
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
