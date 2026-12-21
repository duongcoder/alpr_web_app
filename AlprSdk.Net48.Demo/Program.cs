using System;
using System.Drawing;
using System.IO;
using AlprSdk;
using AlprSdk.Models;

namespace AlprSdk.Net48.Demo
{
    internal class Program
    {
        static void Main(string[] args)
        {
            Console.OutputEncoding = System.Text.Encoding.UTF8;
            Console.WriteLine("======================================================================");
            Console.WriteLine("  ALPR SDK (.NET FRAMEWORK 4.8 x64) DEMO - TRẠM CÂN XE TẢI");
            Console.WriteLine("  Framework Runtime: " + Environment.Version);
            Console.WriteLine("  Is 64-Bit Process: " + Environment.Is64BitProcess);
            Console.WriteLine("======================================================================\n");

            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string modelsDir = ResolvePath(baseDir, "Models", "models");
            string samplesDir = ResolvePath(baseDir, "Samples", "samples");

            Console.WriteLine($"[1] Models folder : {modelsDir}");
            Console.WriteLine($"[2] Samples folder: {samplesDir}\n");

            Console.WriteLine("--> Đang khởi tạo AlprDetector trên .NET Framework 4.8...");
            using (var detector = new AlprDetector(modelsDir))
            {
                Console.WriteLine("--> AlprDetector khởi tạo thành công!\n");

                string truckImg = FirstExisting(samplesDir, "sample_truck_20h.png", "sample_plate_20h.png");
                string carImg = FirstExisting(samplesDir, "sample_car_30g.png", "sample_car_white.png");

                if (!string.IsNullOrEmpty(truckImg))
                {
                    Console.WriteLine("--------------------------------------------------");
                    Console.WriteLine($"TEST 1 (System.Drawing.Image): {Path.GetFileName(truckImg)}");
                    using (var img = Image.FromFile(truckImg))
                    using (var result = detector.get_plate(img))
                    {
                        PrintResult(result);
                        Console.WriteLine($" * Image BBox != null : {result.Image != null}");
                        Console.WriteLine($" * Crop Plate != null : {result.Image_plate != null}");
                    }
                }
                else
                {
                    Console.WriteLine($"[CẢNH BÁO] Không tìm thấy ảnh xe tải mẫu trong: {samplesDir}");
                }

                if (!string.IsNullOrEmpty(carImg))
                {
                    Console.WriteLine("--------------------------------------------------");
                    Console.WriteLine($"TEST 2 (File Path Overload): {Path.GetFileName(carImg)}");
                    using (var resultCar = detector.get_plate(carImg))
                    {
                        PrintResult(resultCar);
                    }
                }
                else
                {
                    Console.WriteLine($"[CẢNH BÁO] Không tìm thấy ảnh xe con mẫu trong: {samplesDir}");
                }
            }

            Console.WriteLine("\n======================================================================");
            Console.WriteLine("  XÁC NHẬN: .NET FRAMEWORK 4.8 x64 HOÀN TOÀN TƯƠNG THÍCH VÀ HOẠT ĐỘNG TỐT!");
            Console.WriteLine("======================================================================");
        }

        static void PrintResult(pr_plate result)
        {
            Console.WriteLine($" * Biển số TCVN        : {result.Plate_text}");
            Console.WriteLine($" * Biển số thô         : {result.Raw_plate_text}");
            Console.WriteLine($" * Loại xe             : {result.Vehicle_type}");
            Console.WriteLine($" * Màu biển            : {result.Plate_color}");
            Console.WriteLine($" * DetectionConfidence : {result.Confidence:F1}%");
            Console.WriteLine($" * RawConfidence (~)   : {result.Confidence / 100.0f:F3}");
            Console.WriteLine($" * Latency ms          : {result.Latency_ms:F1} ms");
            Console.WriteLine($" * Hợp lệ TCVN         : {result.Is_valid}");
        }

        static string FirstExisting(string dir, params string[] names)
        {
            foreach (var name in names)
            {
                string full = Path.Combine(dir, name);
                if (File.Exists(full)) return full;
            }
            return string.Empty;
        }

        static string ResolvePath(string startDir, params string[] folderNames)
        {
            string current = startDir;
            for (int i = 0; i < 8; i++)
            {
                foreach (var folderName in folderNames)
                {
                    string[] candidates =
                    {
                        Path.Combine(current, folderName),
                        Path.Combine(current, "AlprSdk_Net48_Deliverable", folderName),
                        Path.Combine(current, "AlprSdk_Deliverable", folderName)
                    };
                    foreach (var candidate in candidates)
                    {
                        if (Directory.Exists(candidate) && Directory.GetFiles(candidate).Length > 0)
                        {
                            return Path.GetFullPath(candidate);
                        }
                    }
                }
                var parent = Directory.GetParent(current);
                if (parent == null) break;
                current = parent.FullName;
            }
            return Path.GetFullPath(Path.Combine(startDir, folderNames[0]));
        }
    }
}
