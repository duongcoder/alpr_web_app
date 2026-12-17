using System;
using System.IO;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using OpenCvSharp;
using AlprWpfApp.Models;

namespace AlprWpfApp.Services.Camera
{
    public static class OpenCvImageHelper
    {
        /// <summary>
        /// Chuyển đổi siêu tốc từ OpenCvSharp Mat sang WPF BitmapSource (Direct Memory Zero-GDI+ Leak) với Freeze() dùng cho đa luồng UI.
        /// </summary>
        public static BitmapSource? MatToBitmapSource(Mat? mat)
        {
            if (mat == null || mat.IsDisposed || mat.Empty())
                return null;

            try
            {
                PixelFormat format;
                if (mat.Channels() == 1)
                    format = PixelFormats.Gray8;
                else if (mat.Channels() == 3)
                    format = PixelFormats.Bgr24;
                else if (mat.Channels() == 4)
                    format = PixelFormats.Bgra32;
                else
                    return null;

                var bs = BitmapSource.Create(
                    mat.Cols,
                    mat.Rows,
                    96,
                    96,
                    format,
                    null,
                    mat.Data,
                    (int)mat.Step() * mat.Rows,
                    (int)mat.Step()
                );

                if (bs.CanFreeze && !bs.IsFrozen)
                {
                    bs.Freeze();
                }
                return bs;
            }
            catch
            {
                // Fallback qua bộ đệm PNG/BMP nếu cần
                try
                {
                    Cv2.ImEncode(".bmp", mat, out byte[] buf);
                    using var ms = new MemoryStream(buf);
                    var bi = new BitmapImage();
                    bi.BeginInit();
                    bi.CacheOption = BitmapCacheOption.OnLoad;
                    bi.StreamSource = ms;
                    bi.EndInit();
                    bi.Freeze();
                    return bi;
                }
                catch
                {
                    return null;
                }
            }
        }

        /// <summary>
        /// Tạo một bản vẽ overlay bounding box trên frame Mat
        /// </summary>
        public static Mat DrawBoundingBox(Mat source, OpenCvSharp.Rect box, string label, Scalar boxColor, Scalar textColor)
        {
            var displayMat = source.Clone();
            
            // Vẽ hình chữ nhật viền dày 2px
            Cv2.Rectangle(displayMat, box, boxColor, 2, LineTypes.AntiAlias);

            // Vẽ background cho nhãn chữ
            var baseLine = 0;
            var textSize = Cv2.GetTextSize(label, HersheyFonts.HersheySimplex, 0.6, 2, out baseLine);
            var labelY = Math.Max(box.Y, textSize.Height + 5);
            var labelRect = new OpenCvSharp.Rect(box.X, labelY - textSize.Height - 5, textSize.Width + 10, textSize.Height + 8);
            
            // Đảm bảo không vượt quá biên ảnh
            labelRect.X = Math.Max(0, Math.Min(labelRect.X, source.Cols - labelRect.Width));
            labelRect.Y = Math.Max(0, Math.Min(labelRect.Y, source.Rows - labelRect.Height));

            Cv2.Rectangle(displayMat, labelRect, boxColor, -1); // Filled
            Cv2.PutText(displayMat, label, new OpenCvSharp.Point(labelRect.X + 5, labelRect.Y + textSize.Height + 2),
                HersheyFonts.HersheySimplex, 0.6, textColor, 2, LineTypes.AntiAlias);

            return displayMat;
        }

        /// <summary>
        /// Vẽ trực quan hóa 3 lớp trên khung hình:
        /// (1) Khung nét đứt xanh lơ mỏng quanh thân xe kèm nhãn (Truck 94% / Motorcycle 91%),
        /// (2) Khung nét đứt vàng quanh vùng ROI động nửa dưới xe (Vehicle Sub-ROI),
        /// (3) Khung nét liền xanh lá quanh biển số tìm được (+ khung Outer Guard ScaleRoi nếu bật showRoi).
        /// </summary>
        public static Mat DrawRoiAndPlateOverlay(
            Mat source,
            Rect2f scaleRoi,
            OpenCvSharp.Rect? winningBox,
            string? plateLabel,
            bool showRoi = true,
            OpenCvSharp.Rect? activeSubRoi = null,
            VehicleDetectionBox? detectedVehicle = null)
        {
            if (source == null || source.IsDisposed || source.Empty())
                return source?.Clone() ?? new Mat();

            var displayMat = source.Clone();

            // 0. Vẽ Outer Guard ROI bàn cân (Scale ROI)
            if (showRoi)
            {
                int roiX = (int)Math.Round(scaleRoi.X * displayMat.Cols);
                int roiY = (int)Math.Round(scaleRoi.Y * displayMat.Rows);
                int roiW = (int)Math.Round(scaleRoi.Width * displayMat.Cols);
                int roiH = (int)Math.Round(scaleRoi.Height * displayMat.Rows);

                roiX = Math.Max(0, Math.Min(roiX, displayMat.Cols - 1));
                roiY = Math.Max(0, Math.Min(roiY, displayMat.Rows - 1));
                roiW = Math.Max(1, Math.Min(roiW, displayMat.Cols - roiX));
                roiH = Math.Max(1, Math.Min(roiH, displayMat.Rows - roiY));

                var roiRect = new OpenCvSharp.Rect(roiX, roiY, roiW, roiH);
                Cv2.Rectangle(displayMat, roiRect, new Scalar(255, 191, 0), 2, LineTypes.AntiAlias);

                string roiTag = "ROI";
                var roiTagSize = Cv2.GetTextSize(roiTag, HersheyFonts.HersheySimplex, 0.45, 1, out _);
                var roiTagRect = new OpenCvSharp.Rect(roiX, Math.Max(0, roiY - roiTagSize.Height - 6), roiTagSize.Width + 8, roiTagSize.Height + 6);

                Cv2.Rectangle(displayMat, roiTagRect, new Scalar(255, 191, 0), -1);
                Cv2.PutText(displayMat, roiTag, new OpenCvSharp.Point(roiTagRect.X + 4, roiTagRect.Y + roiTagSize.Height + 1),
                    HersheyFonts.HersheySimplex, 0.45, new Scalar(15, 23, 42), 1, LineTypes.AntiAlias);
            }

            // 1. Lớp 1: Khung nét đứt màu xanh lơ mỏng quanh thân xe kèm nhãn (ví dụ: Truck 94%)
            if (detectedVehicle != null && detectedVehicle.BoundingBox.Width > 0 && detectedVehicle.BoundingBox.Height > 0)
            {
                var vb = detectedVehicle.BoundingBox;
                int vx = Math.Max(0, Math.Min(vb.X, displayMat.Cols - 1));
                int vy = Math.Max(0, Math.Min(vb.Y, displayMat.Rows - 1));
                int vw = Math.Max(1, Math.Min(vb.Width, displayMat.Cols - vx));
                int vh = Math.Max(1, Math.Min(vb.Height, displayMat.Rows - vy));
                var cleanVehicleBox = new OpenCvSharp.Rect(vx, vy, vw, vh);

                var vehicleColor = new Scalar(255, 255, 0); // Xanh lơ (Cyan trong BGR)
                DrawDashedRectangle(displayMat, cleanVehicleBox, vehicleColor, thickness: 1, dashLength: 10, gapLength: 5);

                string vehName = string.IsNullOrWhiteSpace(detectedVehicle.Label) ? "Vehicle" : detectedVehicle.Label;
                string vehTag = $"{vehName} {(int)Math.Round(detectedVehicle.Confidence * 100)}%";
                var vehTagSize = Cv2.GetTextSize(vehTag, HersheyFonts.HersheySimplex, 0.45, 1, out _);
                int tagY = Math.Max(0, vy - vehTagSize.Height - 6);
                var vehTagRect = new OpenCvSharp.Rect(vx, tagY, Math.Min(displayMat.Cols - vx, vehTagSize.Width + 8), vehTagSize.Height + 6);
                Cv2.Rectangle(displayMat, vehTagRect, vehicleColor, -1);
                Cv2.PutText(displayMat, vehTag, new OpenCvSharp.Point(vehTagRect.X + 4, vehTagRect.Y + vehTagSize.Height + 1),
                    HersheyFonts.HersheySimplex, 0.45, new Scalar(15, 23, 42), 1, LineTypes.AntiAlias);
            }

            // 2. Lớp 2: Khung nét đứt màu vàng quanh vùng ROI động nửa dưới xe (Vehicle Sub-ROI)
            if (activeSubRoi.HasValue && activeSubRoi.Value.Width > 0 && activeSubRoi.Value.Height > 0)
            {
                var sr = activeSubRoi.Value;
                int sx = Math.Max(0, Math.Min(sr.X, displayMat.Cols - 1));
                int sy = Math.Max(0, Math.Min(sr.Y, displayMat.Rows - 1));
                int sw = Math.Max(1, Math.Min(sr.Width, displayMat.Cols - sx));
                int sh = Math.Max(1, Math.Min(sr.Height, displayMat.Rows - sy));
                var cleanSubRoi = new OpenCvSharp.Rect(sx, sy, sw, sh);

                var subRoiColor = new Scalar(0, 235, 255); // Vàng tươi (BGR)
                DrawDashedRectangle(displayMat, cleanSubRoi, subRoiColor, thickness: 2, dashLength: 8, gapLength: 5);

                string subTag = "Vehicle Sub-ROI";
                var subTagSize = Cv2.GetTextSize(subTag, HersheyFonts.HersheySimplex, 0.40, 1, out _);
                int tagY = Math.Max(0, sy - subTagSize.Height - 5);
                var subTagRect = new OpenCvSharp.Rect(sx, tagY, Math.Min(displayMat.Cols - sx, subTagSize.Width + 8), subTagSize.Height + 5);
                Cv2.Rectangle(displayMat, subTagRect, subRoiColor, -1);
                Cv2.PutText(displayMat, subTag, new OpenCvSharp.Point(subTagRect.X + 4, subTagRect.Y + subTagSize.Height + 1),
                    HersheyFonts.HersheySimplex, 0.40, new Scalar(15, 23, 42), 1, LineTypes.AntiAlias);
            }

            // 3. Lớp 3: Khung nét liền màu xanh lá quanh biển số tìm được
            if (winningBox.HasValue && winningBox.Value.Width > 0 && winningBox.Value.Height > 0)
            {
                var wb = winningBox.Value;
                int bx = Math.Max(0, Math.Min(wb.X, displayMat.Cols - 1));
                int by = Math.Max(0, Math.Min(wb.Y, displayMat.Rows - 1));
                int bw = Math.Max(1, Math.Min(wb.Width, displayMat.Cols - bx));
                int bh = Math.Max(1, Math.Min(wb.Height, displayMat.Rows - by));
                var cleanBox = new OpenCvSharp.Rect(bx, by, bw, bh);

                Cv2.Rectangle(displayMat, cleanBox, new Scalar(0, 255, 0), 2, LineTypes.AntiAlias);
            }

            return displayMat;
        }

        private static void DrawDashedRectangle(Mat img, OpenCvSharp.Rect rect, Scalar color, int thickness = 1, int dashLength = 8, int gapLength = 5)
        {
            int x1 = rect.X;
            int y1 = rect.Y;
            int x2 = rect.X + rect.Width - 1;
            int y2 = rect.Y + rect.Height - 1;

            DrawDashedLine(img, new OpenCvSharp.Point(x1, y1), new OpenCvSharp.Point(x2, y1), color, thickness, dashLength, gapLength);
            DrawDashedLine(img, new OpenCvSharp.Point(x2, y1), new OpenCvSharp.Point(x2, y2), color, thickness, dashLength, gapLength);
            DrawDashedLine(img, new OpenCvSharp.Point(x2, y2), new OpenCvSharp.Point(x1, y2), color, thickness, dashLength, gapLength);
            DrawDashedLine(img, new OpenCvSharp.Point(x1, y2), new OpenCvSharp.Point(x1, y1), color, thickness, dashLength, gapLength);
        }

        private static void DrawDashedLine(Mat img, OpenCvSharp.Point p1, OpenCvSharp.Point p2, Scalar color, int thickness, int dashLength, int gapLength)
        {
            double dx = p2.X - p1.X;
            double dy = p2.Y - p1.Y;
            double totalLength = Math.Sqrt(dx * dx + dy * dy);
            if (totalLength <= 0.5)
                return;

            double ux = dx / totalLength;
            double uy = dy / totalLength;
            int step = Math.Max(2, dashLength + gapLength);

            for (double dist = 0; dist < totalLength; dist += step)
            {
                double endDist = Math.Min(dist + dashLength, totalLength);
                var startPt = new OpenCvSharp.Point((int)Math.Round(p1.X + ux * dist), (int)Math.Round(p1.Y + uy * dist));
                var endPt = new OpenCvSharp.Point((int)Math.Round(p1.X + ux * endDist), (int)Math.Round(p1.Y + uy * endDist));
                Cv2.Line(img, startPt, endPt, color, thickness, LineTypes.AntiAlias);
            }
        }

        /// <summary>
        /// Cắt ảnh an toàn có padding
        /// </summary>
        public static Mat? CropMatSafe(Mat src, OpenCvSharp.Rect box, int padding = 5)
        {
            if (src == null || src.IsDisposed || src.Empty())
                return null;

            int x1 = Math.Max(0, box.X - padding);
            int y1 = Math.Max(0, box.Y - padding);
            int x2 = Math.Min(src.Cols, box.X + box.Width + padding);
            int y2 = Math.Min(src.Rows, box.Y + box.Height + padding);

            if (x2 <= x1 || y2 <= y1)
                return null;

            var cropRect = new OpenCvSharp.Rect(x1, y1, x2 - x1, y2 - y1);
            return new Mat(src, cropRect).Clone();
        }
    }
}
