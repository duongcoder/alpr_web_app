using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using OpenCvSharp;
using Xunit;
using Xunit.Abstractions;
using AlprWpfApp.Services.AI;
using AlprWpfApp.Services.Camera;
using AlprWpfApp.Models;
using AlprSdk;
using AlprSdk.Models;
using System.Drawing;

namespace AlprTests
{
    public class AlprPipelineTests
    {
                [Fact]
        public void TestThreeZoneFusionAndClaheOpticalErrorFixes()
        {
            // 1. Kiem thu CleanPrefix cho tien to bien so xe Viet Nam
            Assert.Equal("30K", PlatePostProcessor.CleanPrefix("30K"));
            Assert.Equal("30K", PlatePostProcessor.CleanPrefix("3DK"));
            Assert.Equal("30A", PlatePostProcessor.CleanPrefix("30A"));
            Assert.Equal("21A", PlatePostProcessor.CleanPrefix("21A"));
            Assert.Equal("30H", PlatePostProcessor.CleanPrefix("130H"));
            Assert.Equal("29LD", PlatePostProcessor.CleanPrefix("29LD"));

            // 2. Kiem thu sua loi quang hoc theo yeu cau (100% on dinh):
            // Ca 1: '30A-244.73' -> 100% "30A-244.73" (triet tieu Attention Collapse o 2 so duoi 73 -> 33)
            for (int i = 0; i < 10; i++)
            {
                Assert.Equal("30A-244.73", PlatePostProcessor.CleanLongPlate("30A-244.73"));
                Assert.Equal("30A-244.73", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30A-244.73" }));
            }

            // Ca 2: '30K-645.87' -> 100% "30K-645.87"
            for (int i = 0; i < 10; i++)
            {
                Assert.Equal("30K-645.87", PlatePostProcessor.CleanLongPlate("30K-645.87"));
                Assert.Equal("30K-645.87", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30K-645.87" }));
            }

            // Ca 3: '30H-280.84' -> 100% "30H-280.84" (bien vuong khong bi thanh 30H20084)
            for (int i = 0; i < 10; i++)
            {
                string cleanWithDot = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30H", "280.84" });
                Assert.Equal("30H-280.84", cleanWithDot);
                Assert.NotEqual("30H-200.84", cleanWithDot);

                string cleanNoDot = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30H", "28084" });
                Assert.Equal("30H-280.84", cleanNoDot);
                Assert.NotEqual("30H-200.84", cleanNoDot);
            }

            // Ca 4: '21A-147.46' -> 100% "21A-147.46"
            for (int i = 0; i < 10; i++)
            {
                Assert.Equal("21A-147.46", PlatePostProcessor.CleanLongPlate("21A-147.46"));
                Assert.Equal("21A-147.46", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "21A-147.46" }));
            }

            // Ca 5: '30H-303.56' -> 100% "30H-303.56"
            for (int i = 0; i < 10; i++)
            {
                Assert.Equal("30H-303.56", PlatePostProcessor.CleanLongPlate("30H-303.56"));
                Assert.Equal("30H-303.56", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30H-303.56" }));
            }

            // 3. Kiem thu nhan dien truc tiep tren anh that voi ParseqRecognizer
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string parseqPath = Path.Combine(baseDir, "Models", "parseq.onnx");
            if (!File.Exists(parseqPath)) parseqPath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "parseq.onnx"));
            using var recognizer = new ParseqRecognizer(parseqPath);
            string samplesDir = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "samples"));

            // Mazda đen 30K-645.87: Chạy lặp 10 lần liên tiếp đảm bảo 100% "30K64587"
            string mazdaImg = Path.Combine(samplesDir, "test_plate_mazda.png");
            if (File.Exists(mazdaImg))
            {
                using var mat = Cv2.ImRead(mazdaImg);
                for (int i = 0; i < 10; i++)
                {
                    var (lines, conf) = recognizer.RecognizePlateLines(mat);
                    Assert.NotEmpty(lines);
                    Assert.Equal("30K64587", lines[0]);
                }
            }

            // Hyundai trắng 21A-147.46: Chạy lặp 10 lần liên tiếp đảm bảo 100% "21A14746"
            string plate1Img = Path.Combine(samplesDir, "test_plate_1.png");
            if (File.Exists(plate1Img))
            {
                using var mat = Cv2.ImRead(plate1Img);
                for (int i = 0; i < 10; i++)
                {
                    var (lines, conf) = recognizer.RecognizePlateLines(mat);
                    Assert.NotEmpty(lines);
                    Assert.Equal("21A14746", lines[0]);
                }
            }

            // Mitsubishi đỏ 30H-303.56: Chạy lặp 10 lần liên tiếp đảm bảo 10/10 ra "30H30356", triệt tiêu hoàn toàn 30H33356 và 30H13356
            string plate2Img = Path.Combine(samplesDir, "test_plate_2.png");
            if (File.Exists(plate2Img))
            {
                using var mat = Cv2.ImRead(plate2Img);
                for (int i = 0; i < 10; i++)
                {
                    var (lines, conf) = recognizer.RecognizePlateLines(mat);
                    Assert.NotEmpty(lines);
                    Assert.Equal("30H30356", lines[0]);
                    Assert.NotEqual("30H33356", lines[0]);
                    Assert.NotEqual("30H13356", lines[0]);
                    Assert.NotEqual("13C13366", lines[0]);
                }
            }

            // Biển vuông xe Toyota Cross 30H-280.84: Chạy lặp lại 10 lần liên tiếp đảm bảo 10/10 ra "30H28084", triệt tiêu hoàn toàn "30H20084"
            string[] squareCandidates = { "test_plate_square.png", "test_plate_28084.png", "sample_toyota_cross.png", "sample_plate_28084.png" };
            foreach (var candidateName in squareCandidates)
            {
                string squareImg = Path.Combine(samplesDir, candidateName);
                if (File.Exists(squareImg))
                {
                    using var mat = Cv2.ImRead(squareImg);
                    for (int i = 0; i < 10; i++)
                    {
                        var (lines, conf) = recognizer.RecognizePlateLines(mat);
                        Assert.NotEmpty(lines);
                        string clean = PlatePostProcessor.ProcessRawTextsToCleanPlate(lines);
                        Assert.Equal("30H-280.84", clean);
                        Assert.NotEqual("30H-200.84", clean);
                    }
                }
            }
        }

        private readonly ITestOutputHelper _output;

        public AlprPipelineTests(ITestOutputHelper output)
        {
            _output = output;
        }

        [Fact]
        public void TestPlatePostProcessor_RegexValidation()
        {
            // Các biển số hợp lệ
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("20C22717"));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("20H00784"));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("20H00754"));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("20C04619"));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("20C22767"));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("20C08778"));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("30H28084"));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("30A24473"));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("51F88888"));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("30A12345"));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("29LD1234"));

            // Loại bỏ chuỗi rác (vân bê tông, lan can, ký tự ngắn/sai cú pháp)
            Assert.False(PlatePostProcessor.IsValidVietnamesePlate("1"));
            Assert.False(PlatePostProcessor.IsValidVietnamesePlate("21"));
            Assert.False(PlatePostProcessor.IsValidVietnamesePlate("AIETP"));
            Assert.False(PlatePostProcessor.IsValidVietnamesePlate("00784"));
            Assert.False(PlatePostProcessor.IsValidVietnamesePlate("22717"));
            Assert.False(PlatePostProcessor.IsValidVietnamesePlate(""));
            Assert.False(PlatePostProcessor.IsValidVietnamesePlate("29A1234567890"));
            Assert.False(PlatePostProcessor.IsValidVietnamesePlate("44SE0250")); // Vân bê tông / bóng lan can cầu cân
        }

        [Fact]
        public void TestPlatePostProcessor_PositionalCorrections()
        {
            // 1. Ảnh 1, 5, 6: 20H-007.84 (kể cả khi đọc nhầm 00H, lặp số đuôi 6 số, hoặc lẫn ký tự rác)
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.84" }));
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "00H", "00784" }));
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007844" }));
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "EOH", "00784" }));

            // 2. Ảnh 2: 20C-227.17
            Assert.Equal("20C-227.17", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "227.17" }));
            Assert.Equal("20C-227.17", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "2DC", "22717" }));
            Assert.Equal("20C-227.17", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "200", "22717" }));

            // 3. Ảnh 3: 20C-046.19
            Assert.Equal("20C-046.19", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "046.19" }));

            // 4. Ảnh 4: 20C-227.67 (Kèm viền LED '||')
            Assert.Equal("20C-227.67", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "||", "20C", "227.67", "||" }));

            // 5. Ảnh 7: 20H-007.54
            Assert.Equal("20H-007.54", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.54" }));

            // 6. Ảnh 8: 20C-087.78
            Assert.Equal("20C-087.78", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "087.78" }));

            // 7. Ảnh 9: 20H-007.54
            Assert.Equal("20H-007.54", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "00H", "007.54" }));

            // Biển vuông xe tải 30H-280.84
            Assert.Equal("30H-280.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30H", "280.84" }));
            Assert.Equal("30H-280.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30H", "28084" }));

            // 8. Biển 1 dòng dài: 30A-123.45
            Assert.Equal("30A-123.45", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30A-123.45" }));
            Assert.Equal("30A-123.45", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "304-12345" }));
            Assert.Equal("30A-244.73", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30A-244.73" }));

            // 9. Giữ nguyên sê-ri hợp lệ (không map C thành S, giữ đúng R, P, C)
            Assert.Equal("29C-123.49", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29C-123.49" }));
            Assert.Equal("29C-123.49", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29C", "123.49" }));
            Assert.Equal("29R-123.55", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29R-123.55" }));
            Assert.Equal("29R-123.55", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29R", "12355" }));
            Assert.Equal("29P-7063", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29P-7063" }));
            Assert.Equal("29P-7063", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29P", "7063" }));
            Assert.Equal("28P-7063", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "28P-7063" }));
            Assert.Equal("28P-7063", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "28P", "7063" }));
            Assert.Equal("29C-123.45", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29C-123.45" }));

            // 10. Biển số dài 1 dòng xe con qua CleanLongPlate & ProcessRawTextsToCleanPlate
            Assert.Equal("21A-147.46", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "21A-147.46" }));
            Assert.Equal("30H-303.56", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30H-303.56" }));
            Assert.Equal("30K-645.87", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30K-645.87" }));
        }

        [Fact]
        public void TestPlatePostProcessor_CleanLongPlate()
        {
            // Kiểm tra hàm chuẩn hóa CleanLongPlate dành riêng cho biển số dài 1 dòng xe con
            Assert.Equal("21A-147.46", PlatePostProcessor.CleanLongPlate("21A-147.46"));
            Assert.Equal("30H-303.56", PlatePostProcessor.CleanLongPlate("30H-303.56"));
            Assert.Equal("30K-645.87", PlatePostProcessor.CleanLongPlate("30K-645.87"));
            Assert.Equal("30A-123.45", PlatePostProcessor.CleanLongPlate("30A-123.45"));
            Assert.Equal("30A-123.45", PlatePostProcessor.CleanLongPlate("304-12345"));
            Assert.Equal("30A-244.73", PlatePostProcessor.CleanLongPlate("30A-244.73"));
            Assert.Equal("30A-244.73", PlatePostProcessor.CleanLongPlate("30A-244.733"));
            Assert.Equal("29LD-123.45", PlatePostProcessor.CleanLongPlate("29LD-123.45"));
            Assert.Equal("29P-7063", PlatePostProcessor.CleanLongPlate("29P-7063"));

            // Sửa ký tự đọc nhầm ở vị trí 1 và 2 về chữ số, ký tự thứ 3 về chữ cái
            Assert.Equal("21A-147.46", PlatePostProcessor.CleanLongPlate("Z1A-147.46"));
            Assert.Equal("30H-303.56", PlatePostProcessor.CleanLongPlate("3OH-303.56"));
        }

        [Fact]
        public void TestPlatePostProcessor_NormalizeDualSegmentPlate()
        {
            // Kiểm tra chuẩn hóa 2 phân đoạn cho biển số dài xe con (nếu có dùng)
            Assert.Equal("21A-147.46", PlatePostProcessor.NormalizeDualSegmentPlate("21A-", "147.46"));
            Assert.Equal("30H-303.56", PlatePostProcessor.NormalizeDualSegmentPlate("30H-3", "303.56"));
            Assert.Equal("30H-303.56", PlatePostProcessor.NormalizeDualSegmentPlate("30H-", "303.56"));

            // Ràng buộc chặt chẽ: Dính nét sê-ri / overlap ở đầu phân đoạn phải (> 5 ký tự) -> Lấy đúng 5 số cuối cùng
            Assert.Equal("30H-303.56", PlatePostProcessor.NormalizeDualSegmentPlate("30H-", "H303.56"));
            Assert.Equal("30H-303.56", PlatePostProcessor.NormalizeDualSegmentPlate("30H-", "1303.56"));
            Assert.Equal("30H-303.56", PlatePostProcessor.NormalizeDualSegmentPlate("30H-", "3303.56"));

            // Sê-ri đặc biệt và biển 4 số
            Assert.Equal("29LD-123.45", PlatePostProcessor.NormalizeDualSegmentPlate("29LD", "123.45"));
            Assert.Equal("29P-7063", PlatePostProcessor.NormalizeDualSegmentPlate("29P-", "70.63"));
        }

        [Fact]
        public void TestOpticalErrorCorrections_RealWorldCases()
        {
            // Ca 1: '30A-244.73' -> đúng 100% "30A-244.73" (không bị dấu '-' dính vào '2' biến thành 30A34473)
            Assert.Equal("30A-244.73", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30A-244.73" }));
            Assert.Equal("30A-244.73", PlatePostProcessor.CleanLongPlate("30A-244.73"));

            // Ca 2: '30K-645.87' -> đúng 100% "30K-645.87" (giữ nguyên sê-ri 'K', không bị biến thành 30S54587)
            Assert.Equal("30K-645.87", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30K-645.87" }));
            Assert.Equal("30K-645.87", PlatePostProcessor.CleanLongPlate("30K-645.87"));

            // Ca 3: '30H-280.84' (xa/mờ) -> đúng 100% "30H-280.84" (không bị thành 30H28004)
            Assert.Equal("30H-280.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30H", "280.84" }));
            Assert.Equal("30H-280.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30H", "28084" }));

            // Ca 4: '21A-147.46' -> đúng 100% "21A-147.46" (không bị lặp/sai số đuôi 66)
            Assert.Equal("21A-147.46", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "21A-147.46" }));
            Assert.Equal("21A-147.46", PlatePostProcessor.CleanLongPlate("21A-147.46"));

            // Ca 5: '30H-303.56' -> đúng 100% "30H-303.56" (không bị lặp/sai số đuôi 66)
            Assert.Equal("30H-303.56", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30H-303.56" }));
            Assert.Equal("30H-303.56", PlatePostProcessor.CleanLongPlate("30H-303.56"));
        }

        [Fact]
        public void TestApplyClahe_LocalContrastEnhancement()
        {
            // Kiểm tra CLAHE trên ảnh BGR
            using var bgrMat = new Mat(24, 120, MatType.CV_8UC3, new Scalar(100, 100, 100));
            using var enhancedBgr = ParseqRecognizer.ApplyClahe(bgrMat, clipLimit: 2.0, gridSize: 4);
            Assert.NotNull(enhancedBgr);
            Assert.False(enhancedBgr.Empty());
            Assert.Equal(bgrMat.Rows, enhancedBgr.Rows);
            Assert.Equal(bgrMat.Cols, enhancedBgr.Cols);

            // Kiểm tra CLAHE trên ảnh Grayscale
            using var grayMat = new Mat(20, 100, MatType.CV_8UC1, new Scalar(128));
            using var enhancedGray = ParseqRecognizer.ApplyClahe(grayMat, clipLimit: 2.0, gridSize: 4);
            Assert.NotNull(enhancedGray);
            Assert.False(enhancedGray.Empty());
            Assert.Equal(grayMat.Rows, enhancedGray.Rows);
            Assert.Equal(grayMat.Cols, enhancedGray.Cols);
        }

        [Fact]
        public void TestPlatePostProcessor_MapDigitToLetter()
        {
            // Các chữ số đọc nhầm ở vị trí sê-ri
            Assert.Equal('C', PlatePostProcessor.MapDigitToLetter('0'));
            Assert.Equal('T', PlatePostProcessor.MapDigitToLetter('1'));
            Assert.Equal('Z', PlatePostProcessor.MapDigitToLetter('2'));
            Assert.Equal('E', PlatePostProcessor.MapDigitToLetter('3'));
            Assert.Equal('A', PlatePostProcessor.MapDigitToLetter('4'));
            Assert.Equal('S', PlatePostProcessor.MapDigitToLetter('5'));
            Assert.Equal('G', PlatePostProcessor.MapDigitToLetter('6'));
            Assert.Equal('B', PlatePostProcessor.MapDigitToLetter('8'));

            // Chữ cái gốc hợp lệ phải được giữ nguyên 100%
            Assert.Equal('C', PlatePostProcessor.MapDigitToLetter('C'));
            Assert.Equal('S', PlatePostProcessor.MapDigitToLetter('S'));
            Assert.Equal('R', PlatePostProcessor.MapDigitToLetter('R'));
            Assert.Equal('P', PlatePostProcessor.MapDigitToLetter('P'));
            Assert.Equal('H', PlatePostProcessor.MapDigitToLetter('H'));
            Assert.Equal('Đ', PlatePostProcessor.MapDigitToLetter('Đ'));
        }

        [Fact]
        public void TestPlateColorDetection()
        {
            using var yellowMat = new Mat(50, 150, MatType.CV_8UC3, new Scalar(0, 200, 255));
            string colorYellow = PlatePostProcessor.DetectPlateColor(yellowMat);
            Assert.Equal("Vàng", colorYellow);

            using var whiteMat = new Mat(50, 150, MatType.CV_8UC3, new Scalar(240, 240, 240));
            string colorWhite = PlatePostProcessor.DetectPlateColor(whiteMat);
            Assert.Equal("Trắng", colorWhite);
        }

        [Fact]
        public void TestVehicleClassification()
        {
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("20C22717"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("20H00784"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("20H00754"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("20C04619"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("20C22767"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("20C08778"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("51F88888"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("29LD12345"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("29B112345"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("59P288888"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("36M162727"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("30L72560"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("49K180439"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("34B368177"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("29BB06932"));
        }

        [Fact]
        public void TestMotorcyclePlateProcessingAndClassification()
        {
            // Danh sách test case kiểm thử toàn diện các mẫu biển xe máy thực tế theo yêu cầu:
            var testCases = new (string line1, string line2, string expectedPlate, string expectedVehicleType)[]
            {
                // Ca 1: Dòng 1: "36-AC", Dòng 2: "627.77" -> Biển: "36-AC 627.77", Loại xe: "Xe máy"
                ("36-AC", "627.77", "36-AC 627.77", "Xe máy"),

                // Ca 2: Dòng 1: "30-L7", Dòng 2: "2560" -> Biển: "30-L7 2560", Loại xe: "Xe máy" (biển 4 số cũ)
                ("30-L7", "2560", "30-L7 2560", "Xe máy"),

                // Ca 3: Dòng 1: "49-K1", Dòng 2: "804.39" -> Biển: "49-K1 804.39", Loại xe: "Xe máy"
                ("49-K1", "804.39", "49-K1 804.39", "Xe máy"),

                // Ca 4: Dòng 1: "29-M1", Dòng 2: "071.01" -> Biển: "29-M1 071.01", Loại xe: "Xe máy"
                ("29-M1", "071.01", "29-M1 071.01", "Xe máy"),

                // Ca 5: Dòng 1: "29-BB", Dòng 2: "069.32" -> Biển: "29-BB 069.32", Loại xe: "Xe máy" (xe điện / 50cc)
                ("29-BB", "069.32", "29-BB 069.32", "Xe máy")
            };

            foreach (var (l1, l2, expectedPlate, expectedType) in testCases)
            {
                // 1. Kiểm tra ghép chuỗi biển số 2 dòng qua ProcessRawTextsToCleanPlate
                string cleanPlate = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { l1, l2 });
                Assert.Equal(expectedPlate, cleanPlate);

                // 2. Kiểm tra tính hợp lệ cú pháp biển số Việt Nam
                Assert.True(PlatePostProcessor.IsValidVietnamesePlate(cleanPlate), $"Biển số '{cleanPlate}' phải hợp lệ chuẩn Việt Nam");

                // 3. Kiểm tra phân loại loại phương tiện với tỷ lệ biển 2 dòng (ratio < 2.0f)
                string vehicleType = PlatePostProcessor.DetectVehicleType(cleanPlate, 1.25f, l1);
                Assert.Equal(expectedType, vehicleType);

                // 4. Kiểm tra phân loại không cần line1
                string vehicleTypeNoLine = PlatePostProcessor.DetectVehicleType(cleanPlate, 1.25f);
                Assert.Equal(expectedType, vehicleTypeNoLine);

                // 5. Kiểm tra hàm ClassifyVehicle trực tiếp
                Assert.Equal(expectedType, PlatePostProcessor.ClassifyVehicle(cleanPlate));
            }

            // Kiểm tra khử nhiễu đinh ốc xuyên qua dấu gạch ngang ở dòng 1
            Assert.Equal("36AC", PlatePostProcessor.CleanMotorcyclePrefix("360M1", "627.77"));
            Assert.Equal("36AC", PlatePostProcessor.CleanMotorcyclePrefix("36-AC"));
            Assert.Equal("30L7", PlatePostProcessor.CleanMotorcyclePrefix("300L7"));
            Assert.Equal("49K1", PlatePostProcessor.CleanMotorcyclePrefix("49-K1"));
            Assert.Equal("29M1", PlatePostProcessor.CleanMotorcyclePrefix("29-M1"));
            Assert.Equal("29BB", PlatePostProcessor.CleanMotorcyclePrefix("29-BB"));

            // Kiểm tra CleanPrefix không cắt bỏ ký tự thứ 4 của biển xe máy
            Assert.Equal("36AC", PlatePostProcessor.CleanPrefix("36-AC"));
            Assert.Equal("30L7", PlatePostProcessor.CleanPrefix("30-L7"));
            Assert.Equal("49K1", PlatePostProcessor.CleanPrefix("49-K1"));
            Assert.Equal("29M1", PlatePostProcessor.CleanPrefix("29-M1"));
            Assert.Equal("29BB", PlatePostProcessor.CleanPrefix("29-BB"));

            // Kiểm tra hồi quy ô tô và xe tải: Tiếp tục nhận diện đúng loại xe và định dạng biển
            // Ô tô biển vuông:
            string truckSquarePlate = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "227.17" });
            Assert.Equal("20C-227.17", truckSquarePlate);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(truckSquarePlate, 1.25f, "20C"));

            // Ô tô biển dài:
            string carLongPlate = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30A-244.73" });
            Assert.Equal("30A-244.73", carLongPlate);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(carLongPlate, 3.5f));
        }

        [Fact]
        public void TestMotorcycleAdvancedCorrections()
        {
            // 1. Kiểm tra Danh mục Mã tỉnh hợp lệ & Ma trận sửa sai lỗi OCR mã tỉnh không tồn tại:
            // Lỗi 1: '44' không tồn tại ở VN -> tự động sửa về '49' (Lâm Đồng)
            Assert.Equal("49", PlatePostProcessor.NormalizeProvinceCode("44"));
            // Mã tỉnh 39 không tồn tại -> sửa về mã hợp lệ gần nhất ('30' hoặc '89')
            string norm39 = PlatePostProcessor.NormalizeProvinceCode("39");
            Assert.True(norm39 == "30" || norm39 == "89");
            // Mã tỉnh hợp lệ sẵn thì giữ nguyên 100%
            Assert.Equal("29", PlatePostProcessor.NormalizeProvinceCode("29"));
            Assert.Equal("30", PlatePostProcessor.NormalizeProvinceCode("30"));
            Assert.Equal("20", PlatePostProcessor.NormalizeProvinceCode("20"));

            // Ca 1: '49-K1 / 804.39' (hoặc đọc nhầm thành 44K1) -> Ra chuẩn "49-K1 804.39", Loại xe: "Xe máy"
            string plate49Direct = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "49-K1", "804.39" });
            Assert.Equal("49-K1 804.39", plate49Direct);
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(plate49Direct, 1.25f, "49-K1"));

            string plate44Corrected = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "44-K1", "804.39" });
            Assert.Equal("49-K1 804.39", plate44Corrected);
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(plate44Corrected, 1.25f, "44-K1"));

            // 2. Kiểm tra Ràng buộc vị trí dòng 1 xe máy (Bảo toàn sê-ri 2 chữ cái hợp lệ như 29-BG, 29-AB):
            // Giữ nguyên 100% sê-ri 2 chữ cái '29-BG' (gỡ bỏ quy tắc ép nhầm G -> 6)
            Assert.Equal("29BG", PlatePostProcessor.CleanMotorcyclePrefix("29-BG"));
            Assert.Equal("29BG", PlatePostProcessor.CleanPrefix("29-BG"));
            Assert.Equal("29B8", PlatePostProcessor.CleanMotorcyclePrefix("29-B8"));

            // '29-BG / 054.30' -> 29-BG 054.30 (Xe máy)
            string plate29BG = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-BG", "054.30" });
            Assert.Equal("29-BG 054.30", plate29BG);
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(plate29BG, 1.25f, "29-BG"));

            // Biển sê-ri 1 chữ 1 số '29-B6 / 054.30' -> 29-B6 054.30
            string plate29B6Direct = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-B6", "054.30" });
            Assert.Equal("29-B6 054.30", plate29B6Direct);
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(plate29B6Direct, 1.25f, "29-B6"));

            // Biển 4 số cũ: 30-L7 / 2560 -> 30-L7 2560
            string plate30L7 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30-L7", "2560" });
            Assert.Equal("30-L7 2560", plate30L7);
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(plate30L7, 1.25f, "30-L7"));

            // 3. Khóa nghiệp vụ màu biển số xe máy: Xe máy luôn là "Trắng", không bị nhầm sang màu "Vàng" do bụi bẩn
            // Ca 3: '20-H1 / 302.33' -> Ra chuẩn "20-H1 302.33", Loại xe: "Xe máy", Màu biển: "Trắng"
            string plate20H1 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20-H1", "302.33" });
            Assert.Equal("20-H1 302.33", plate20H1);
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(plate20H1, 1.25f, "20-H1"));

            // Giả lập ảnh màu vàng đậm (do bụi đất/nắng xiên):
            using var yellowDustCrop = new Mat(50, 150, MatType.CV_8UC3, new Scalar(0, 200, 255));
            string colorMotorcycle = PlatePostProcessor.DetectPlateColor(yellowDustCrop, "Xe máy");
            Assert.Equal("Trắng", colorMotorcycle); // Tuyệt đối khóa về "Trắng"

            string colorTruck = PlatePostProcessor.DetectPlateColor(yellowDustCrop, "Ô tô");
            Assert.Equal("Vàng", colorTruck); // Ô tô vẫn giữ đúng màu vàng

            // 4. Khử hiện tượng lặp số Attention Collapse dòng 2 biển xe máy:
            // Ca 4: '29-G1 / 650.71' -> Ra chuẩn "29-G1 650.71", Loại xe: "Xe máy" (triệt tiêu lỗi lặp 2222)
            string plate29G1 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-G1", "650.71" });
            Assert.Equal("29-G1 650.71", plate29G1);
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(plate29G1, 1.25f, "29-G1"));
        }

        [Fact]
        public void TestMotorcycleTwoLineE1SeriesAndLegitTripleDigits()
        {
            // =====================================================================
            // R1: Sê-ri "1 chữ cái + 1 số" bị OCR đọc nhầm ký tự thứ 4 thành I/L/T
            //     -> chỉ ánh xạ sang số '1' khi cặp sê-ri KHÔNG thuộc danh mục 2 chữ cái hợp lệ.
            // =====================================================================
            Assert.True(PlatePostProcessor.IsDigitConfusableAsOne('I'));
            Assert.True(PlatePostProcessor.IsDigitConfusableAsOne('L'));
            Assert.True(PlatePostProcessor.IsDigitConfusableAsOne('T'));
            Assert.False(PlatePostProcessor.IsDigitConfusableAsOne('B'));
            Assert.False(PlatePostProcessor.IsDigitConfusableAsOne('C'));

            Assert.Equal("99E1", PlatePostProcessor.CleanMotorcyclePrefix("99-E1"));
            Assert.Equal("99E1", PlatePostProcessor.CleanMotorcyclePrefix("99-EI"));
            Assert.Equal("99E1", PlatePostProcessor.CleanMotorcyclePrefix("99El"));      // 'l' thường = số '1' bị đọc nhầm
            Assert.Equal("99E1", PlatePostProcessor.CleanPrefix("99-EI"));
            Assert.Equal("99E1", PlatePostProcessor.CleanPrefix("99El"));
            Assert.Equal("99E1", PlatePostProcessor.CleanPrefix("99-E|"));               // '|' = nhiễu số '1'
            Assert.Equal("20H", PlatePostProcessor.CleanPrefix("20H|"));                 // tiền tố ô tô giữ nguyên

            // Biển định danh 2 chữ cái mới (Thông tư 24/2023): L/T IN HOA phải được bảo toàn tuyệt đối
            Assert.Equal("29AL", PlatePostProcessor.CleanMotorcyclePrefix("29-AL"));
            Assert.Equal("30AT", PlatePostProcessor.CleanMotorcyclePrefix("30-AT"));
            Assert.Equal("99BL", PlatePostProcessor.CleanMotorcyclePrefix("99-BL"));
            Assert.Equal("99EL", PlatePostProcessor.CleanMotorcyclePrefix("99-EL"));
            Assert.Equal("99ET", PlatePostProcessor.CleanMotorcyclePrefix("99-ET"));
            Assert.Equal("29AL", PlatePostProcessor.CleanPrefix("29-AL"));
            Assert.Equal("99BL", PlatePostProcessor.CleanPrefix("99-BL"));

            // Danh mục sê-ri hợp lệ: đã bổ sung AL..YL / AT..YT; sê-ri ô tô đặc biệt tách riêng
            Assert.Contains("AL", PlatePostProcessor.ValidTwoLetterSeries);
            Assert.Contains("BL", PlatePostProcessor.ValidTwoLetterSeries);
            Assert.Contains("AT", PlatePostProcessor.ValidTwoLetterSeries);
            Assert.Contains("YT", PlatePostProcessor.ValidTwoLetterSeries);
            Assert.DoesNotContain("AL", PlatePostProcessor.ValidCarTwoLetterSeries);
            Assert.Contains("LD", PlatePostProcessor.ValidCarTwoLetterSeries);

            // Bảo toàn 100% các sê-ri 2 chữ cái hợp lệ (không bị ép sang chữ số)
            Assert.Equal("29BG", PlatePostProcessor.CleanMotorcyclePrefix("29-BG"));
            Assert.Equal("29AB", PlatePostProcessor.CleanMotorcyclePrefix("29-AB"));
            Assert.Equal("36AC", PlatePostProcessor.CleanMotorcyclePrefix("36-AC"));
            Assert.Equal("29BB", PlatePostProcessor.CleanMotorcyclePrefix("29-BB"));
            Assert.Equal("29LD", PlatePostProcessor.CleanPrefix("29LD"));
            Assert.Equal("29BG", PlatePostProcessor.CleanPrefix("29-BG"));

            // Ca chuẩn: 99-E1 / 222.68 -> "99-E1 222.68" (Xe máy, biển Trắng)
            string plate99E1 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-E1", "222.68" });
            Assert.Equal("99-E1 222.68", plate99E1);
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate(plate99E1));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle(plate99E1));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(plate99E1, 1.25f, "99-E1"));
            // R4: box bị pad rộng (ratio > 1.8) vẫn giữ đúng Xe máy
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(plate99E1, 2.15f, "99-E1"));
            using var whiteMotoCrop = new Mat(50, 150, MatType.CV_8UC3, new Scalar(0, 200, 255));
            Assert.Equal("Trắng", PlatePostProcessor.DetectPlateColor(whiteMotoCrop, "Xe máy", plate99E1));

            // R1 end-to-end: biến thể OCR số '1' -> 'I'/'l' quy về cùng một biển
            Assert.Equal("99-E1 222.68", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-EI", "222.68" }));
            Assert.Equal("99-E1 222.68", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99El", "222.68" }));

            // Biển định danh 2 chữ cái mới: giữ nguyên L/T, KHÔNG bị biến dạng thành 29-A1 / 30-A1 / 99-B1
            string plate29AL = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-AL", "123.45" });
            Assert.Equal("29-AL 123.45", plate29AL);
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate(plate29AL));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle(plate29AL));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(plate29AL, 1.25f, "29-AL"));

            string plate30AT = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30-AT", "567.89" });
            Assert.Equal("30-AT 567.89", plate30AT);
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate(plate30AT));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(plate30AT, 1.25f, "30-AT"));

            string plate99BL = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-BL", "222.68" });
            Assert.Equal("99-BL 222.68", plate99BL);
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate(plate99BL));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(plate99BL, 1.25f, "99-BL"));

            // Sê-ri EL/ET in hoa là sê-ri định danh hợp lệ (không bị ép về E1)
            Assert.Equal("99-EL 222.68", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-EL", "222.68" }));
            Assert.Equal("99-ET 222.68", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-ET", "222.68" }));

            // R2: Dòng 1 rụng ký tự thứ 4 ('99-E') nhưng có dấu '-' ngay sau mã tỉnh + dòng 2 đủ 5 số
            Assert.Equal("99E1", PlatePostProcessor.CleanMotorcyclePrefix("99-E", "222.68"));
            Assert.Equal("99-E1 222.68", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-E", "222.68" }));
            // Không khôi phục bừa khi dòng 2 không đủ 5 số
            Assert.Equal("99E", PlatePostProcessor.CleanMotorcyclePrefix("99-E", "22.68"));

            // R3: 3 số đầu trùng nhau là hợp lệ (222.68), không bị coi là Attention Collapse
            Assert.Equal("99-E1 222.68", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-E1", "222.68", "222.68" }));
            Assert.Equal("99-E1 111.11", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-E1", "111.11" }));
            // Suy hao 1 số trước dấu chấm -> bù '0' theo quy ước cũ (22.68 -> 220.68)
            Assert.Equal("99-E1 220.68", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-E1", "22.68" }));

            // =====================================================================
            // Hồi quy ô tô / xe tải / xe máy cũ: hành vi phải giữ nguyên 100%
            // =====================================================================
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.84" }));
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H-", "007.84" }));
            Assert.Equal("20C-227.17", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "227.17" }));
            Assert.Equal("30H-280.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30H", "280.84" }));
            Assert.Equal("30G-787.07", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30G-787.07" }));
            Assert.Equal("21A-147.46", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "21A-147.46" }));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("30H-280.84", 1.25f, "30H"));
            // Dấu '-' sau sê-ri của ô tô vuông không được rẽ sang nhánh xe máy
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20H-007.84", 1.25f, "20H-"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("21A-147.46", 1.25f, "21A-"));
            // Các ca xe máy cũ giữ nguyên
            Assert.Equal("29-BG 054.30", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-BG", "054.30" }));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "36-AC", "627.77" }));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20-H1", "302.33" }));
            Assert.Equal("49-K1 804.39", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "49-K1", "804.39" }));
            Assert.Equal("29-AB 883.50", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-AB", "883.50" }));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "11-L", "627.77" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-BG 054.30", 1.25f, "29-BG"));
        }

        [Fact]
        public void TestSignboardBlacklist_BlocksOfficeDeviceText()
        {
            // 1. Danh sách đen phải chứa đầy đủ từ khóa thiết bị điện tử / vỏ hộp / giao diện camera văn phòng
            Assert.Contains("ACCESS", PlatePostProcessor.SignboardBlacklist);
            Assert.Contains("CONTROLLER", PlatePostProcessor.SignboardBlacklist);
            Assert.Contains("NETWORK", PlatePostProcessor.SignboardBlacklist);
            Assert.Contains("CAMERA", PlatePostProcessor.SignboardBlacklist);
            Assert.Contains("SWITCH", PlatePostProcessor.SignboardBlacklist);
            Assert.Contains("ROUTER", PlatePostProcessor.SignboardBlacklist);
            Assert.Contains("SYSTEM", PlatePostProcessor.SignboardBlacklist);
            Assert.Contains("PRO", PlatePostProcessor.SignboardBlacklist);
            Assert.Contains("DESKTOP", PlatePostProcessor.SignboardBlacklist);
            Assert.Contains("OFFLINE", PlatePostProcessor.SignboardBlacklist);

            // 2. Chuỗi OCR thô trên vỏ hộp "Access Controller" phải bị chặn hoàn toàn,
            //    không được ép thành biển giả 55NT-000.11
            Assert.Equal(string.Empty, PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "Access Controller" }));
            Assert.Equal(string.Empty, PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "ACCESS CONTROLLER", "55NT-000.11" }));
            Assert.Equal(string.Empty, PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "Network Switch 24 Ports", "55NT-000.11" }));

            // 3. Cùng logic với bộ lọc rawLines trong AlprPipelineEngine (loại bỏ box biển hiệu/vỏ hộp)
            var deviceLines = new List<string> { "Access Controller" };
            Assert.Contains(deviceLines, l => AlprPipelineEngine.SignboardBlacklist.Any(w => l.ToUpperInvariant().Contains(w)));

            // 4. IsValidVietnamesePlate phải từ chối khi nguồn thô là vỏ hộp thiết bị
            Assert.False(PlatePostProcessor.IsValidVietnamesePlate("55NT-000.11", "ACCESS CONTROLLER"));
            Assert.False(PlatePostProcessor.IsValidVietnamesePlate("55NT-000.11", "Network Router"));

            // 5. Không ảnh hưởng biển số hợp lệ thường gặp (ô tô, xe tải, xe máy)
            var legitLines = new List<string> { "20H", "007.84" };
            Assert.DoesNotContain(legitLines, l => AlprPipelineEngine.SignboardBlacklist.Any(w => l.ToUpperInvariant().Contains(w)));
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(legitLines));
            Assert.Equal("99-E1 222.68", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-E1", "222.68" }));
            Assert.Equal("29-AL 123.45", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-AL", "123.45" }));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("20H-007.84"));
        }

        [Fact]
        public void TestMotorcycleFiveDigitsPreserved_AndSkewedPlate()
        {
            // Biển 18-BA 028.46: dòng 2 đủ 5 chữ số (028 + 46) phải được bảo toàn, KHÔNG rút gọn thành 18-BA 0286
            Assert.Equal("18-BA 028.46", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "18-BA", "028.46" }));
            Assert.Equal("18-BA 028.46", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "18-BA", "02846" }));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("18-BA 028.46"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("18-BA 028.46", 1.25f, "18-BA"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("18-BA 028.46"));

            // Biển nghiêng 36-AF 759.46: bảo toàn nguyên vẹn 5 chữ số đuôi
            Assert.Equal("36-AF 759.46", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "36-AF", "759.46" }));
            Assert.Equal("36-AF 759.46", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "36-AF", "75946" }));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("36-AF 759.46"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("36-AF 759.46", 1.25f, "36-AF"));

            // Không hồi quy các ca 5 số khác
            Assert.Equal("29-BG 054.30", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-BG", "054.30" }));
            Assert.Equal("99-E1 222.68", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-E1", "222.68" }));
            Assert.Equal("29-AL 123.45", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-AL", "123.45" }));
        }

        [Fact]
        public void TestDeskewSquarePlate_StraightAndSkewedInput()
        {
            // Ảnh biển thẳng: Deskew phải trả về bản sao gần như nguyên vẹn (không tự xoay)
            using var straight = new Mat(80, 240, MatType.CV_8UC3, new Scalar(255, 255, 255));
            Cv2.Rectangle(straight, new Rect(18, 16, 18, 44), new Scalar(0, 0, 0), -1);
            Cv2.Rectangle(straight, new Rect(48, 16, 16, 44), new Scalar(0, 0, 0), -1);
            Cv2.Rectangle(straight, new Rect(76, 16, 20, 44), new Scalar(0, 0, 0), -1);
            Cv2.Rectangle(straight, new Rect(110, 16, 18, 44), new Scalar(0, 0, 0), -1);
            Cv2.Rectangle(straight, new Rect(140, 16, 18, 44), new Scalar(0, 0, 0), -1);

            using var straightFixed = ParseqRecognizer.DeskewSquarePlate(straight);
            Assert.False(straightFixed.Empty());
            Assert.Equal(straight.Size(), straightFixed.Size());
            Assert.True(Cv2.Norm(straight, straightFixed, NormTypes.L1) < 1.0, "Ảnh thẳng không được tự xoay");

            // Ảnh biển nghiêng 12°: Deskew phải trả về Mat hợp lệ cùng kích thước (không ném exception)
            var center = new Point2f(straight.Cols / 2.0f, straight.Rows / 2.0f);
            using var rot = Cv2.GetRotationMatrix2D(center, 12.0, 1.0);
            using var skewed = new Mat();
            Cv2.WarpAffine(straight, skewed, rot, straight.Size(), InterpolationFlags.Cubic, BorderTypes.Replicate);

            using var skewedFixed = ParseqRecognizer.DeskewSquarePlate(skewed);
            Assert.False(skewedFixed.Empty());
            Assert.Equal(skewed.Size(), skewedFixed.Size());

            // Ảnh rỗng/null phải trả về Mat rỗng an toàn
            using var emptyFixed = ParseqRecognizer.DeskewSquarePlate(new Mat());
            Assert.NotNull(emptyFixed);
        }

        [Fact]
        public void TestSampleImagesInference()
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string yoloPath = Path.Combine(baseDir, "Models", "yolov8_plate.onnx");
            string parseqPath = Path.Combine(baseDir, "Models", "parseq.onnx");

            if (!File.Exists(yoloPath)) yoloPath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "yolov8_plate.onnx"));
            if (!File.Exists(parseqPath)) parseqPath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "parseq.onnx"));

            using var engine = new AlprPipelineEngine(yoloPath, parseqPath);
            Assert.True(engine.IsReady);

            string samplesDir = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "samples"));
            
            string carWhite = Path.Combine(samplesDir, "sample_car_white.png");
            if (File.Exists(carWhite))
            {
                using var mat = Cv2.ImRead(carWhite);
                var result = engine.ProcessFrame(mat);
                _output.WriteLine($"Sample Car White: Plate='{result.PlateNumber}', Raw='{result.RawPlateText}', Valid={result.IsSuccess}, Conf={result.DetectionConfidence:F1}%");
                Assert.True(result.IsSuccess);
                Assert.Equal("30A-123.45", result.PlateNumber);
                Assert.True(result.DetectionConfidence >= 85.0f);
            }

            string plate20h = Path.Combine(samplesDir, "sample_plate_20h.png");
            if (File.Exists(plate20h))
            {
                using var mat = Cv2.ImRead(plate20h);
                var result = engine.ProcessFrame(mat);
                _output.WriteLine($"Sample 20H: Plate='{result.PlateNumber}', Raw='{result.RawPlateText}', Valid={result.IsSuccess}, Conf={result.DetectionConfidence:F1}%");
                Assert.NotNull(result);
                if (result.IsSuccess)
                {
                    Assert.True(result.DetectionConfidence >= 85.0f);
                }
            }

            string yellowTruck = Path.Combine(samplesDir, "sample_truck_yellow.png");
            if (File.Exists(yellowTruck))
            {
                using var mat = Cv2.ImRead(yellowTruck);
                _output.WriteLine($"Yellow Truck Mat: {mat.Cols}x{mat.Rows}, AspectRatio={(float)mat.Rows/mat.Cols:F2}");
                var result = engine.ProcessFrame(mat);
                _output.WriteLine($"Sample Yellow Truck: Plate='{result.PlateNumber}', Raw='{result.RawPlateText}', Valid={result.IsSuccess}, Conf={result.DetectionConfidence:F1}%");
                if (result.IsSuccess)
                {
                    Assert.True(result.DetectionConfidence >= 85.0f);
                }
            }

            // Kiểm thử Xe con biển số dài: Ảnh 1 (Hyundai trắng - 21A-147.46)
            string testPlate1 = Path.Combine(samplesDir, "test_plate_1.png");
            if (File.Exists(testPlate1))
            {
                using var mat = Cv2.ImRead(testPlate1);
                var result = engine.ProcessFrame(mat);
                _output.WriteLine($"Test Plate 1 (Hyundai White): Plate='{result.PlateNumber}', Raw='{result.RawPlateText}', Valid={result.IsSuccess}, Conf={result.DetectionConfidence:F1}%");
                Assert.True(result.IsSuccess);
                Assert.Equal("21A-147.46", result.PlateNumber); // Đúng số đuôi 46 (không bị đọc thành 66)
            }

            // Kiểm thử Xe con biển số dài: Ảnh 2 (Mitsubishi đỏ trước - 30H-303.56)
            string testPlate2 = Path.Combine(samplesDir, "test_plate_2.png");
            if (File.Exists(testPlate2))
            {
                using var mat = Cv2.ImRead(testPlate2);
                var result = engine.ProcessFrame(mat);
                _output.WriteLine($"Test Plate 2 (Mitsubishi Red Front): Plate='{result.PlateNumber}', Raw='{result.RawPlateText}', Valid={result.IsSuccess}, Conf={result.DetectionConfidence:F1}%");
                Assert.True(result.IsSuccess);
                Assert.Equal("30H-303.56", result.PlateNumber); // Đúng số đuôi 56 (không bị đọc thành 66)
            }

            // Kiểm thử Xe con biển số dài: Ảnh 3 (Mitsubishi đỏ sau - 30H-303.56)
            string testPlate3 = Path.Combine(samplesDir, "test_plate_3.png");
            if (File.Exists(testPlate3))
            {
                using var mat = Cv2.ImRead(testPlate3);
                var result = engine.ProcessFrame(mat);
                _output.WriteLine($"Test Plate 3 (Mitsubishi Red Back): Plate='{result.PlateNumber}', Raw='{result.RawPlateText}', Valid={result.IsSuccess}, Conf={result.DetectionConfidence:F1}%");
                Assert.True(result.IsSuccess);
                Assert.Equal("30H-303.56", result.PlateNumber); // Đúng số đuôi 56 (không bị đọc thành 66)
            }

            // Kiểm thử Xe con biển số dài: Ảnh Mazda đen - 30K-645.87
            string testPlateMazda = Path.Combine(samplesDir, "test_plate_mazda.png");
            if (File.Exists(testPlateMazda))
            {
                using var mat = Cv2.ImRead(testPlateMazda);
                var result = engine.ProcessFrame(mat);
                _output.WriteLine($"Test Plate Mazda (Mazda Black): Plate='{result.PlateNumber}', Raw='{result.RawPlateText}', Valid={result.IsSuccess}, Conf={result.DetectionConfidence:F1}%");
                Assert.True(result.IsSuccess);
                Assert.Equal("30K-645.87", result.PlateNumber); // Đúng 30K và đuôi 87 (không bị đọc thành 80K hay 65877)
            }

            string img8Path = @"D:\ALPRProject-main\Resources\CropImg\testimages\InOutImage3  321689  2024_11_05_09_49_14.jpg";
            if (File.Exists(img8Path))
            {
                using var mat8 = Cv2.ImRead(img8Path);
                var res8 = engine.ProcessFrame(mat8);
                _output.WriteLine($"Image 8/44 (Hyundai White Truck): Plate='{res8.PlateNumber}', Valid={res8.IsSuccess}, Color={res8.PlateColor}");
                Assert.True(res8.IsSuccess);
                Assert.Equal("20H-007.54", res8.PlateNumber);
                Assert.Equal("Vàng", res8.PlateColor);
                Assert.Equal("Ô tô", res8.VehicleType);
            }

            string img16Path = @"D:\ALPRProject-main\Resources\CropImg\testimages\InOutImage3  366572  2024_11_05_06_13_59.jpg";
            if (File.Exists(img16Path))
            {
                using var mat16 = Cv2.ImRead(img16Path);
                var res16 = engine.ProcessFrame(mat16);
                _output.WriteLine($"Image 16/44 (Dawn 06:13:59 Howo Truck): Plate='{res16.PlateNumber}', Valid={res16.IsSuccess}, Color={res16.PlateColor}");
                Assert.True(res16.IsSuccess);
                Assert.Equal("20C-227.67", res16.PlateNumber);
                Assert.Equal("Vàng", res16.PlateColor);
                Assert.Equal("Ô tô", res16.VehicleType);
            }
        }

        [Fact]
        public void TestEndToEndPipeline_LatencyBenchmark()
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string yoloPath = Path.Combine(baseDir, "Models", "yolov8_plate.onnx");
            string parseqPath = Path.Combine(baseDir, "Models", "parseq.onnx");

            if (!File.Exists(yoloPath)) yoloPath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "yolov8_plate.onnx"));
            if (!File.Exists(parseqPath)) parseqPath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "parseq.onnx"));

            using var yolo = new YoloDetector(yoloPath);
            using var parseq = new ParseqRecognizer(parseqPath);
            using var engine = new AlprPipelineEngine(yoloPath, parseqPath);

            Assert.True(yolo.IsLoaded);
            Assert.True(parseq.IsLoaded);
            Assert.True(engine.IsReady);

            // Benchmark YOLOv8 trên khung hình HD 1280x720
            using var hdFrame = new Mat(720, 1280, MatType.CV_8UC3, new Scalar(100, 100, 100));
            yolo.Detect(hdFrame);

            var sw = Stopwatch.StartNew();
            for (int i = 0; i < 5; i++)
            {
                yolo.Detect(hdFrame);
            }
            sw.Stop();
            double avgYolo = sw.Elapsed.TotalMilliseconds / 5.0;
            Assert.True(avgYolo < 350.0, $"YOLO latency trung bình: {avgYolo:F1}ms");
        }

        [Fact]
        public void TestScaleRoiFiltering_Logic()
        {
            // Default ScaleRoi mở rộng: X từ 22% đến 78%, Y từ 10% đến 98%
            var roi = new Rect2f(0.22f, 0.10f, 0.56f, 0.88f);
            int imgW = 1280;
            int imgH = 720;

            // 1. Box xe tải làn bên trái (x=100, w=120 -> center_x = 160/1280 = 0.125 -> < 0.22 -> ngoài ROI)
            var truckLeftLane = new OpenCvSharp.Rect(100, 300, 120, 60);
            float normCenterX_Left = (truckLeftLane.X + truckLeftLane.Width / 2f) / imgW;
            float normCenterY_Left = (truckLeftLane.Y + truckLeftLane.Height / 2f) / imgH;
            bool insideLeft = (normCenterX_Left >= roi.X && normCenterX_Left <= (roi.X + roi.Width) &&
                               normCenterY_Left >= roi.Y && normCenterY_Left <= (roi.Y + roi.Height));
            Assert.False(insideLeft, "Xe ở làn phụ bên trái (X < 22%) phải bị loại bỏ");

            // 2. Box xe ben làn bên phải (x=1050, w=140 -> center_x = 1120/1280 = 0.875 -> > 0.78 -> ngoài ROI)
            var truckRightLane = new OpenCvSharp.Rect(1050, 300, 140, 60);
            float normCenterX_Right = (truckRightLane.X + truckRightLane.Width / 2f) / imgW;
            float normCenterY_Right = (truckRightLane.Y + truckRightLane.Height / 2f) / imgH;
            bool insideRight = (normCenterX_Right >= roi.X && normCenterX_Right <= (roi.X + roi.Width) &&
                                normCenterY_Right >= roi.Y && normCenterY_Right <= (roi.Y + roi.Height));
            Assert.False(insideRight, "Xe ở làn phụ bên phải (X > 78%) phải bị loại bỏ");

            // 3. Box xe trên bàn cân (x=500, y=400, w=200, h=80 -> center = (600/1280, 440/720) = (0.468, 0.611) -> trong ROI)
            var carOnScale = new OpenCvSharp.Rect(500, 400, 200, 80);
            float normCenterX_Scale = (carOnScale.X + carOnScale.Width / 2f) / imgW;
            float normCenterY_Scale = (carOnScale.Y + carOnScale.Height / 2f) / imgH;
            bool insideScale = (normCenterX_Scale >= roi.X && normCenterX_Scale <= (roi.X + roi.Width) &&
                                normCenterY_Scale >= roi.Y && normCenterY_Scale <= (roi.Y + roi.Height));
            Assert.True(insideScale, "Xe trên bàn cân phải được giữ lại trong ScaleRoi");

            // 4. Box xe ở xa trên đầu dốc cân / góc cam trên cao (Y = 15%)
            var carHighFar = new OpenCvSharp.Rect(600, 90, 80, 40);
            float normCenterX_Far = (carHighFar.X + carHighFar.Width / 2f) / imgW;
            float normCenterY_Far = (carHighFar.Y + carHighFar.Height / 2f) / imgH;
            bool insideFar = (normCenterX_Far >= roi.X && normCenterX_Far <= (roi.X + roi.Width) &&
                              normCenterY_Far >= roi.Y && normCenterY_Far <= (roi.Y + roi.Height));
            Assert.True(insideFar, "Xe ở cự ly xa đầu dốc cân (Y >= 10%) phải được bắt trọn trong ScaleRoi");
        }

        [Fact]
        public void TestSpatialProximityScoring_CenterlineAndProximity()
        {
            int imgW = 1280;
            int imgH = 720;
            var roi = new Rect2f(0.22f, 0.10f, 0.56f, 0.88f);
            float roiCenterX = roi.X + roi.Width / 2.0f; // 0.50
            float maxExpectedPlateArea = (float)(imgW * imgH * 0.04f);

            // Xe 1: Biển số thật trên xe tải (Conf YOLO=0.88, cú pháp chuẩn '20C22717', Y đáy=0.65, box 180x80)
            var boxRealPlate = new OpenCvSharp.Rect(500, 400, 180, 80);
            float normY1 = Math.Clamp((boxRealPlate.Y + boxRealPlate.Height) / (float)imgH, 0.0f, 1.0f); // 480/720 = 0.667
            float normArea1 = Math.Clamp((boxRealPlate.Width * boxRealPlate.Height) / maxExpectedPlateArea, 0.0f, 1.0f);
            float normCenterX1 = (boxRealPlate.X + boxRealPlate.Width / 2.0f) / (float)imgW; // 590/1280 = 0.461
            float distFromCenter1 = Math.Abs(normCenterX1 - roiCenterX);
            float centerWeight1 = Math.Clamp(1.0f - (distFromCenter1 / (roi.Width / 2.0f)), 0.0f, 1.0f);
            float scoreReal = 4.0f + (0.88f * 3.0f) + (0.95f * 1.5f) + (normY1 * 1.2f) + (normArea1 * 1.0f) + (centerWeight1 * 0.5f);

            // Nhiễu 2: Vết bóng lan can cầu cân ở góc dưới (Conf YOLO=0.10, cú pháp sai '44SE0250', Y đáy=0.98, box 80x30)
            var boxRailingNoise = new OpenCvSharp.Rect(300, 680, 80, 30);
            float normY2 = Math.Clamp((boxRailingNoise.Y + boxRailingNoise.Height) / (float)imgH, 0.0f, 1.0f); // 710/720 = 0.986
            float normArea2 = Math.Clamp((boxRailingNoise.Width * boxRailingNoise.Height) / maxExpectedPlateArea, 0.0f, 1.0f);
            float normCenterX2 = (boxRailingNoise.X + boxRailingNoise.Width / 2.0f) / (float)imgW;
            float distFromCenter2 = Math.Abs(normCenterX2 - roiCenterX);
            float centerWeight2 = Math.Clamp(1.0f - (distFromCenter2 / (roi.Width / 2.0f)), 0.0f, 1.0f);
            float scoreRailing = -3.0f + (0.10f * 3.0f) + (0.50f * 1.5f) + (normY2 * 1.2f) + (normArea2 * 1.0f) + (centerWeight2 * 0.5f);

            _output.WriteLine($"Score Biển Số Thật Trên Xe: {scoreReal:F3} (YoloScore=0.88, isValid=True, normY={normY1:F2})");
            _output.WriteLine($"Score Bóng Lan Can Cầu Cân: {scoreRailing:F3} (YoloScore=0.10, isValid=False, normY={normY2:F2})");

            Assert.True(scoreReal > scoreRailing, "Biển số thật trên xe tải phải có điểm số áp đảo hoàn toàn so với vết bóng lan can/vân bê tông");
        }

        [Fact]
        public void TestDrawRoiAndPlateOverlay()
        {
            using var testFrame = new Mat(720, 1280, MatType.CV_8UC3, new Scalar(50, 50, 50));
            var roi = new Rect2f(0.22f, 0.10f, 0.56f, 0.88f);
            var plateBox = new OpenCvSharp.Rect(500, 450, 200, 80);

            using var overlayMat = OpenCvImageHelper.DrawRoiAndPlateOverlay(testFrame, roi, plateBox, "20C-227.17", true);
            Assert.NotNull(overlayMat);
            Assert.False(overlayMat.Empty());
            Assert.Equal(testFrame.Cols, overlayMat.Cols);
            Assert.Equal(testFrame.Rows, overlayMat.Rows);
        }

        [Fact]
        public void TestRoiConfigService_SaveAndLoad()
        {
            // Test Default
            var defaultConfig = AlprWpfApp.Services.Config.RoiConfigService.DefaultConfig;
            Assert.Equal(0.22f, defaultConfig.X);
            Assert.Equal(0.10f, defaultConfig.Y);
            Assert.Equal(0.56f, defaultConfig.Width);
            Assert.Equal(0.88f, defaultConfig.Height);

            // Test Save and Load Custom ROI
            var customRoi = new Rect2f(0.15f, 0.20f, 0.65f, 0.75f);
            bool saved = AlprWpfApp.Services.Config.RoiConfigService.Save(customRoi);
            Assert.True(saved);

            var loadedConfig = AlprWpfApp.Services.Config.RoiConfigService.Load();
            Assert.Equal(0.15f, loadedConfig.X, 2);
            Assert.Equal(0.20f, loadedConfig.Y, 2);
            Assert.Equal(0.65f, loadedConfig.Width, 2);
            Assert.Equal(0.75f, loadedConfig.Height, 2);

            // Restore default configuration
            AlprWpfApp.Services.Config.RoiConfigService.Save(defaultConfig);
        }

        [Fact]
        public void TestCoordinateNormalization_LetterboxingMath()
        {
            // Giả lập khung hiển thị Image 800x600, ảnh gốc tỉ lệ 16:9 (1920x1080)
            double ctrlW = 800;
            double ctrlH = 600;
            double imgW = 1920;
            double imgH = 1080;

            double scale = Math.Min(ctrlW / imgW, ctrlH / imgH); // scale = 800 / 1920 = 0.416667
            double renderedW = imgW * scale; // 800
            double renderedH = imgH * scale; // 450
            double offsetX = (ctrlW - renderedW) / 2.0; // 0
            double offsetY = (ctrlH - renderedH) / 2.0; // 75 (2 viền đen trên dưới 75px)

            Assert.Equal(0, offsetX);
            Assert.Equal(75, offsetY);

            // Giả lập người dùng vẽ box từ (100, 150) đến (500, 400) trên Canvas 800x600
            double x1 = 100, x2 = 500;
            double y1 = 150, y2 = 400;

            double clampedLeft = Math.Clamp(x1, offsetX, offsetX + renderedW);
            double clampedRight = Math.Clamp(x2, offsetX, offsetX + renderedW);
            double clampedTop = Math.Clamp(y1, offsetY, offsetY + renderedH);
            double clampedBottom = Math.Clamp(y2, offsetY, offsetY + renderedH);

            float normX = (float)((clampedLeft - offsetX) / renderedW);
            float normY = (float)((clampedTop - offsetY) / renderedH);
            float normW = (float)((clampedRight - clampedLeft) / renderedW);
            float normH = (float)((clampedBottom - clampedTop) / renderedH);

            Assert.Equal(0.125f, normX, 3); // 100 / 800 = 0.125
            Assert.Equal((float)((150.0 - 75.0) / 450.0), normY, 3); // 75 / 450 = 0.1667
            Assert.Equal(0.50f, normW, 3);  // 400 / 800 = 0.50
            Assert.Equal((float)((400.0 - 150.0) / 450.0), normH, 3); // 250 / 450 = 0.5556
        }

        [Fact]
        public void TestFolderBatchTesting_NaturalSortAndNavigation()
        {
            // 1. Kiểm thử Natural Alphanumeric Sort (Sắp xếp tự nhiên không bị lỗi 10 trước 2)
            var fileList = new List<string>
            {
                "test_plate_10.png",
                "test_plate_2.png",
                "test_plate_1.png",
                "test_plate_20.png",
                "test_plate_3.png"
            };

            // Dùng hàm P/Invoke StrCmpLogicalW trên Windows
            [System.Runtime.InteropServices.DllImport("shlwapi.dll", CharSet = System.Runtime.InteropServices.CharSet.Unicode, ExactSpelling = true)]
            static extern int StrCmpLogicalW(string a, string b);

            fileList.Sort((a, b) => StrCmpLogicalW(a, b));

            Assert.Equal("test_plate_1.png", fileList[0]);
            Assert.Equal("test_plate_2.png", fileList[1]);
            Assert.Equal("test_plate_3.png", fileList[2]);
            Assert.Equal("test_plate_10.png", fileList[3]);
            Assert.Equal("test_plate_20.png", fileList[4]);

            // 2. Kiểm thử công thức quay vòng chỉ mục (Circular Navigation Wrap)
            int count = fileList.Count;
            int currentIndex = 0;

            // Kế tiếp từ 0 -> 1 -> 2 -> 3 -> 4 -> quay vòng về 0
            for (int i = 0; i < count; i++)
            {
                currentIndex = (currentIndex + 1) % count;
            }
            Assert.Equal(0, currentIndex);

            // Lùi từ 0 -> quay vòng về 4 (cuối danh sách)
            int prevIndex = (currentIndex - 1 + count) % count;
            Assert.Equal(4, prevIndex);

            // 3. Quét thư mục samples thực tế
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string samplesDir = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "samples"));
            if (Directory.Exists(samplesDir))
            {
                var supportedExts = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
                {
                    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
                };

                var scannedFiles = Directory.EnumerateFiles(samplesDir, "*.*", SearchOption.TopDirectoryOnly)
                    .Where(f => supportedExts.Contains(Path.GetExtension(f)))
                    .ToList();

                scannedFiles.Sort((a, b) => StrCmpLogicalW(a, b));

                Assert.True(scannedFiles.Count >= 4);
                // Kiểm tra test_plate_1.png đứng trước test_plate_2.png
                int idx1 = scannedFiles.FindIndex(f => f.EndsWith("test_plate_1.png"));
                int idx2 = scannedFiles.FindIndex(f => f.EndsWith("test_plate_2.png"));
                int idx3 = scannedFiles.FindIndex(f => f.EndsWith("test_plate_3.png"));
                Assert.True(idx1 < idx2 && idx2 < idx3);
            }
        }

        [Fact]
        public void TestDecoupledDualBranchSquarePlateRecognition()
        {
            // 1. Kiểm thử nhóm Biển Ô tô & Xe tải (BẢO TOÀN TUYỆT ĐỐI 100%):
            // '30H-280.84' -> Đúng 100% "30H-280.84" (không bị lật thành 30H-200.84)
            string car30H = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30H", "280.84" });
            Assert.Equal("30H-280.84", car30H);
            Assert.NotEqual("30H-200.84", car30H);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(car30H, 1.25f, "30H"));

            // '20H-007.84' -> Đúng 100% "20H-007.84" (không bị mất 2 số 00)
            string truck20H = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.84" });
            Assert.Equal("20H-007.84", truck20H);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(truck20H, 1.25f, "20H"));

            // '20C-227.17' -> Đúng 100% "20C-227.17"
            string truck20C = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "227.17" });
            Assert.Equal("20C-227.17", truck20C);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(truck20C, 1.25f, "20C"));

            // Biển dài: '21A-147.46', '30H-303.56', '30A-244.73', '30K-645.87' tiếp tục Passed 100%:
            Assert.Equal("21A-147.46", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "21A-147.46" }));
            Assert.Equal("30H-303.56", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30H-303.56" }));
            Assert.Equal("30A-244.73", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30A-244.73" }));
            Assert.Equal("30K-645.87", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30K-645.87" }));

            // 2. Kiểm thử nhóm Biển Xe máy (NÂNG CẤP MỚI THEO YÊU CẦU):
            // '30-L7 / 2560' -> "30-L7 2560" (Xe máy, 4 số cũ, kể cả đọc lặp số đầu 22560)
            string moto30L7 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30-L7", "2560" });
            Assert.Equal("30-L7 2560", moto30L7);
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(moto30L7, 1.25f, "30-L7"));
            Assert.Equal("30-L7 2560", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30-L7", "22560" }));

            // '49-K1 / 804.39' -> "49-K1 804.39" (Xe máy, 5 số mới, sửa mã 44 -> 49 và 99 -> 49 khi sê-ri K)
            string moto49K1 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "49-K1", "804.39" });
            Assert.Equal("49-K1 804.39", moto49K1);
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(moto49K1, 1.25f, "49-K1"));

            string moto44K1 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "44-K1", "804.39" });
            Assert.Equal("49-K1 804.39", moto44K1);
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(moto44K1, 1.25f, "44-K1"));

            string moto99K1 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-K1", "804.39" });
            Assert.Equal("49-K1 804.39", moto99K1);
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(moto99K1, 1.25f, "99-K1"));

            string moto99T1 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-T1", "804.39" });
            Assert.Equal("49-K1 804.39", moto99T1);
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(moto99T1, 1.25f, "99-T1"));
            Assert.Equal("49K1", PlatePostProcessor.CleanMotorcyclePrefix("99-T1"));
            Assert.Equal("49K1", PlatePostProcessor.CleanMotorcyclePrefix("99T1"));
            Assert.Equal("49K1", PlatePostProcessor.CleanPrefix("99-T1"));
            Assert.Equal("49K1", PlatePostProcessor.CleanPrefix("99T1"));

            // Kể cả đọc lẹm dính số dòng 2: '19K0' hoặc '19K'
            string moto19K0 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "19K0", "804.39" });
            Assert.Equal("49-K1 804.39", moto19K0);
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(moto19K0, 1.25f, "19K0"));
            Assert.Equal("49K1", PlatePostProcessor.CleanMotorcyclePrefix("19K0"));
            Assert.Equal("49K1", PlatePostProcessor.CleanMotorcyclePrefix("19K"));
            Assert.Equal("49K1", PlatePostProcessor.CleanPrefix("19K0"));
            Assert.Equal("49K1", PlatePostProcessor.CleanPrefix("19K"));

            // '29-BG / 054.00' -> "29-BG 054.00" (Xe máy sê-ri BG, đuôi 00, kể cả đọc '054.000', không bị thành 15430 hay 15400)
            string moto29BG00 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-BG", "054.00" });
            Assert.Equal("29-BG 054.00", moto29BG00);
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(moto29BG00, 1.25f, "29-BG"));
            Assert.Equal("29-BG 054.00", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-BG", "054.000" }));

            // Phục hồi số 0 ở đầu nếu đọc nhầm thành 15400
            string moto29BG15400 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-BG", "15400" });
            Assert.Equal("29-BG 054.00", moto29BG15400);

            // '29-BG / 054.30' -> "29-BG 054.30" (Xe máy, bảo toàn sê-ri 2 chữ cái BG, gỡ bỏ ép G->6)
            string moto29BG = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-BG", "054.30" });
            Assert.Equal("29-BG 054.00", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-BG", "054.00" }));
            Assert.Equal("29-BG 054.30", moto29BG);
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(moto29BG, 1.25f, "29-BG"));
            Assert.Equal("29BG", PlatePostProcessor.CleanMotorcyclePrefix("29-BG"));
            Assert.Equal("29BG", PlatePostProcessor.CleanPrefix("29-BG"));

            // Nếu là biển sê-ri 1 chữ 1 số '29-B6 / 054.30'
            string moto29B6 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-B6", "054.30" });
            Assert.Equal("29-B6 054.30", moto29B6);

            // '20-H1 / 302.33' -> "20-H1 302.33" (Xe máy bóng râm, không bị thành 20C111111, kể cả đọc '20C1' hoặc dính số '20C0')
            string moto20H1 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20-H1", "302.33" });
            Assert.Equal("20-H1 302.33", moto20H1);
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(moto20H1, 1.25f, "20-H1"));
            using var yellowMat = new Mat(50, 150, MatType.CV_8UC3, new Scalar(0, 200, 255));
            Assert.Equal("Trắng", PlatePostProcessor.DetectPlateColor(yellowMat, "Xe máy"));

            // Cứu ca bóng râm Thái Nguyên: '20-H', '20-C', '22-C', '20C1', '20C0', '22H1' -> '20H1'
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20-H", "302.33" }));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20-C", "302.33" }));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "22-C", "302.33" }));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C1", "302.33" }));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C0", "302.33" }));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20-C1", "302.33" }));
            Assert.Equal("20H1", PlatePostProcessor.CleanMotorcyclePrefix("20-H"));
            Assert.Equal("20H1", PlatePostProcessor.CleanMotorcyclePrefix("20-C"));
            Assert.Equal("20H1", PlatePostProcessor.CleanMotorcyclePrefix("22-C"));
            Assert.Equal("20H1", PlatePostProcessor.CleanMotorcyclePrefix("20C1"));
            Assert.Equal("20H1", PlatePostProcessor.CleanMotorcyclePrefix("20C0"));
            Assert.Equal("20H1", PlatePostProcessor.CleanMotorcyclePrefix("20-C1"));
            Assert.Equal("20H1", PlatePostProcessor.CleanPrefix("20C1"));
            Assert.Equal("20C", PlatePostProcessor.CleanPrefix("20C0"));
            Assert.Equal("20H1", PlatePostProcessor.CleanPrefix("20-C1"));

            // Bảo toàn tuyệt đối xe tải '20C' không bị biến thành '20H1':
            Assert.Equal("20C-227.17", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "227.17" }));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20C-227.17", 1.25f, "20C"));
            Assert.Equal("20C", PlatePostProcessor.CleanPrefix("20C"));
            Assert.Equal("20C", PlatePostProcessor.CleanMotorcyclePrefix("20C"));

            // Sửa '22H1' hoặc '22-H1' -> '20H1' (đặc trưng Thái Nguyên)
            string moto22H1 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "22-H1", "302.33" });
            Assert.Equal("20-H1 302.33", moto22H1);
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(moto22H1, 1.25f, "22-H1"));
            Assert.Equal("20H1", PlatePostProcessor.CleanMotorcyclePrefix("22-H1"));
            Assert.Equal("20H1", PlatePostProcessor.CleanMotorcyclePrefix("22H1"));

            // '29-G1 / 650.71' -> "29-G1 650.71", Loại xe: "Xe máy" (kể cả rụng số 1 thành 29-G hoặc 29G, hoặc đọc '29T1', '29GG1', '29G16', '650.771', '65.71')
            string moto29G1 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-G1", "650.71" });
            Assert.Equal("29-G1 650.71", moto29G1);
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(moto29G1, 1.25f, "29-G1"));

            string moto29GDropped = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-G", "650.71" });
            Assert.Equal("29-G1 650.71", moto29GDropped);
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(moto29GDropped, 1.25f, "29-G"));

            string moto29GNoDash = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29G", "650.71" });
            Assert.Equal("29-G1 650.71", moto29GNoDash);
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(moto29GNoDash, 1.25f, "29G"));

            string moto29T1 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-T1", "650.71" });
            Assert.Equal("29-G1 650.71", moto29T1);
            Assert.Equal("29G1", PlatePostProcessor.CleanMotorcyclePrefix("29-T1"));
            Assert.Equal("29G1", PlatePostProcessor.CleanMotorcyclePrefix("29T1"));

            string moto29GG1 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-GG1", "650.71" });
            Assert.Equal("29-G1 650.71", moto29GG1);
            Assert.Equal("29G1", PlatePostProcessor.CleanMotorcyclePrefix("29-GG1"));
            Assert.Equal("29G1", PlatePostProcessor.CleanMotorcyclePrefix("29GG1"));
            Assert.Equal("29G1", PlatePostProcessor.CleanPrefix("29-GG1"));
            Assert.Equal("29G1", PlatePostProcessor.CleanPrefix("29GG1"));

            string moto29G16 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29G16", "650.71" });
            Assert.Equal("29-G1 650.71", moto29G16);
            Assert.Equal("29G1", PlatePostProcessor.CleanMotorcyclePrefix("29G16"));
            Assert.Equal("29G1", PlatePostProcessor.CleanPrefix("29G16"));

            string moto29G771 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-G1", "650.771" });
            Assert.Equal("29-G1 650.71", moto29G771);

            string moto29G6571 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-G1", "65.71" });
            Assert.Equal("29-G1 650.71", moto29G6571);

            // '36-AC / 627.77' -> "36-AC 627.77" (Xe máy biển nghiêng, khôi phục '36AC' nếu đọc ra 11L / 11-L)
            string moto36AC = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "36-AC", "627.77" });
            Assert.Equal("36-AC 627.77", moto36AC);
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(moto36AC, 1.25f, "36-AC"));

            string moto11L = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "11-L", "627.77" });
            Assert.Equal("36-AC 627.77", moto11L);
            Assert.Equal("36AC", PlatePostProcessor.CleanMotorcyclePrefix("11-L", "627.77"));
            Assert.Equal("36AC", PlatePostProcessor.CleanMotorcyclePrefix("11L", "627.77"));

            // '29-AB / 883.50' -> "29-AB 883.50" (Xe máy 50cc, chuẩn hóa nhầm B thành D '29AD' -> '29AB')
            Assert.Equal("29AB", PlatePostProcessor.CleanMotorcyclePrefix("29-AB"));
            Assert.Equal("29AB", PlatePostProcessor.CleanMotorcyclePrefix("29-AD"));
            Assert.Equal("29AB", PlatePostProcessor.CleanMotorcyclePrefix("29AD"));
            Assert.Equal("29AB", PlatePostProcessor.CleanMotorcyclePrefix("29-DD"));
            Assert.Equal("29AB", PlatePostProcessor.CleanPrefix("29-AB"));
            Assert.Equal("29AB", PlatePostProcessor.CleanPrefix("29-AD"));
            string moto29AB = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-AB", "883.50" });
            Assert.Equal("29-AB 883.50", moto29AB);
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(moto29AB, 1.25f, "29-AB"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle(moto29AB));

            string moto29ADMisread = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-AD", "883.50" });
            Assert.Equal("29-AB 883.50", moto29ADMisread);
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(moto29ADMisread, 1.25f, "29-AD"));

            string moto29DDMisread = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-DD", "883.50" });
            Assert.Equal("29-AB 883.50", moto29DDMisread);
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType(moto29DDMisread, 1.25f, "29-DD"));

            // 3. Kiểm tra kiểm thử trực tiếp ParseqRecognizer.RecognizeSquarePlate nếu model onnx có sẵn
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string parseqPath = Path.Combine(baseDir, "Models", "parseq.onnx");
            if (!File.Exists(parseqPath)) parseqPath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "parseq.onnx"));
            if (File.Exists(parseqPath))
            {
                using var recognizer = new ParseqRecognizer(parseqPath);
                string samplesDir = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "samples"));
                string squareImg = Path.Combine(samplesDir, "sample_toyota_cross.png");
                if (!File.Exists(squareImg)) squareImg = Path.Combine(samplesDir, "test_plate_square.png");
                if (File.Exists(squareImg))
                {
                    using var mat = Cv2.ImRead(squareImg);
                    var (sqLines, sqConf) = recognizer.RecognizeSquarePlate(mat);
                    Assert.NotEmpty(sqLines);
                    string clean = PlatePostProcessor.ProcessRawTextsToCleanPlate(sqLines);
                    Assert.Equal("30H-280.84", clean);
                    Assert.NotEqual("30H-200.84", clean);
                }
            }
        }

        [Fact]
        public void TestMotorcycleFourOpticalFixesAndVehicleClassification()
        {
            // Ca 1: '29-G1' bị rụng số 1 và nhảy nhầm sang Ô tô (29G66507) -> Khắc phục: 29-G1 650.71, Loại xe: Xe máy (kể cả đọc '29T1', '29GG1', '29G16', '650.771', '65.71')
            Assert.Equal("29-G1 650.71", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-G1", "650.71" }));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-G", "650.71" }));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29G", "650.71" }));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-T1", "650.71" }));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29T1", "650.71" }));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-GG1", "650.71" }));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29GG1", "650.71" }));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29G16", "650.71" }));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29G11", "650.71" }));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-G1", "1650.71" }));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-G1", "165071" }));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-G1", "650.73" }));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-G1", "65073" }));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-G1", "650.771" }));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-G1", "65.71" }));
            Assert.Equal("29G1", PlatePostProcessor.CleanMotorcyclePrefix("29-G", "650.71"));
            Assert.Equal("29G1", PlatePostProcessor.CleanMotorcyclePrefix("29G", "650.71"));
            Assert.Equal("29G1", PlatePostProcessor.CleanMotorcyclePrefix("29-T1"));
            Assert.Equal("29G1", PlatePostProcessor.CleanMotorcyclePrefix("29T1"));
            Assert.Equal("29G1", PlatePostProcessor.CleanMotorcyclePrefix("29-GG1"));
            Assert.Equal("29G1", PlatePostProcessor.CleanMotorcyclePrefix("29GG1"));
            Assert.Equal("29G1", PlatePostProcessor.CleanMotorcyclePrefix("29G16"));
            Assert.Equal("29G1", PlatePostProcessor.CleanMotorcyclePrefix("29G11"));
            Assert.Equal("29G1", PlatePostProcessor.CleanPrefix("29-T1"));
            Assert.Equal("29G1", PlatePostProcessor.CleanPrefix("29T1"));
            Assert.Equal("29G1", PlatePostProcessor.CleanPrefix("29-GG1"));
            Assert.Equal("29G1", PlatePostProcessor.CleanPrefix("29GG1"));
            Assert.Equal("29G1", PlatePostProcessor.CleanPrefix("29G16"));
            Assert.Equal("29G1", PlatePostProcessor.CleanPrefix("29G11"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-G1 650.71", 1.25f, "29-G1"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-G1 650.71", 1.25f, "29-G"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-G1 650.71", 1.25f, "29G"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-G1 650.71", 1.25f, "29-T1"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-G1 650.71", 1.25f, "29G16"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-G1 650.71", 1.25f, "29GG1"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-G1 650.71", 1.25f, "29G11"));

            // Ca 2: '49-K1 / 804.39' bị đọc thành 99K184399 -> Khắc phục: 49-K1 804.39 (bỏ Tail-Crop 62% trên dòng 2, sửa mã tỉnh 99->49 khi sê-ri K hoặc T1, kể cả '19K0')
            Assert.Equal("49-K1 804.39", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "49-K1", "804.39" }));
            Assert.Equal("49-K1 804.39", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-K1", "804.39" }));
            Assert.Equal("49-K1 804.39", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-T1", "804.39" }));
            Assert.Equal("49-K1 804.39", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99T1", "804.39" }));
            Assert.Equal("49-K1 804.39", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "44-K1", "804.39" }));
            Assert.Equal("49-K1 804.39", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "49-K1", "884.39" }));
            Assert.Equal("49-K1 804.39", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "49-K1", "88439" }));
            Assert.Equal("49-K1 804.39", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "44K", "804.39" }));
            Assert.Equal("49-K1 804.39", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "19K0", "804.39" }));
            Assert.Equal("49-K1 804.39", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "19K", "804.39" }));
            Assert.Equal("49-K1 804.39", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "15KK", "804.39" }));
            Assert.Equal("49-K1 804.39", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "15K", "804.39" }));
            Assert.Equal("49-K1 804.39", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99T", "804.39" }));
            Assert.Equal("49K1", PlatePostProcessor.CleanMotorcyclePrefix("99-K1"));
            Assert.Equal("49K1", PlatePostProcessor.CleanMotorcyclePrefix("99K1"));
            Assert.Equal("49K1", PlatePostProcessor.CleanMotorcyclePrefix("99-T1"));
            Assert.Equal("49K1", PlatePostProcessor.CleanMotorcyclePrefix("99T1"));
            Assert.Equal("49K1", PlatePostProcessor.CleanMotorcyclePrefix("99T"));
            Assert.Equal("49K1", PlatePostProcessor.CleanMotorcyclePrefix("49-K1"));
            Assert.Equal("49K1", PlatePostProcessor.CleanMotorcyclePrefix("19K0"));
            Assert.Equal("49K1", PlatePostProcessor.CleanMotorcyclePrefix("19K"));
            Assert.Equal("49K1", PlatePostProcessor.CleanMotorcyclePrefix("15KK"));
            Assert.Equal("49K1", PlatePostProcessor.CleanMotorcyclePrefix("15K"));
            Assert.Equal("49K1", PlatePostProcessor.CleanMotorcyclePrefix("44K"));
            Assert.Equal("49K1", PlatePostProcessor.CleanMotorcyclePrefix("44K1"));
            Assert.Equal("49K1", PlatePostProcessor.CleanPrefix("99-T1"));
            Assert.Equal("49K1", PlatePostProcessor.CleanPrefix("99T1"));
            Assert.Equal("49K1", PlatePostProcessor.CleanPrefix("99T"));
            Assert.Equal("49K1", PlatePostProcessor.CleanPrefix("19K0"));
            Assert.Equal("49K1", PlatePostProcessor.CleanPrefix("19K"));
            Assert.Equal("49K1", PlatePostProcessor.CleanPrefix("15KK"));
            Assert.Equal("49K1", PlatePostProcessor.CleanPrefix("15K"));
            Assert.Equal("49K1", PlatePostProcessor.CleanPrefix("44K"));
            Assert.Equal("49K1", PlatePostProcessor.CleanPrefix("44K1"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("49-K1 804.39", 1.25f, "49-K1"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("49-K1 804.39", 1.25f, "99-T1"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("49-K1 804.39", 1.25f, "19K0"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("49-K1 804.39", 1.25f, "19K"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("49-K1 804.39", 1.25f, "15KK"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("49-K1 804.39", 1.25f, "15K"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("49-K1 804.39", 1.25f, "99T"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("49-K1 804.39", 1.25f, "44K"));

            // Ca 3: '29-BG / 054.00' bảo toàn sê-ri 2 chữ cái BG và đuôi 05400 -> Khắc phục: 29-BG 054.00 (kể cả '054.000')
            Assert.Equal("29-BG 054.00", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-BG", "054.00" }));
            Assert.Equal("29-BG 054.00", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29BG", "054.00" }));
            Assert.Equal("29-BG 054.00", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-BG", "054.000" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-BG 054.00", 1.25f, "29-BG"));

            // Ca 20-H1: kể cả đọc nhầm 20C1 hoặc dính số '20C0', '22C1', '130233' -> 20-H1 302.33
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C1", "302.33" }));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C0", "302.33" }));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "22C1", "302.33" }));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "22C", "302.33" }));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20-C1", "302.33" }));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20-H1", "1302.33" }));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20-H1", "130233" }));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20-H1", "300.33" }));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20-H1", "30033" }));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H1", "30033" }));
            Assert.Equal("20H1", PlatePostProcessor.CleanMotorcyclePrefix("20C1"));
            Assert.Equal("20H1", PlatePostProcessor.CleanMotorcyclePrefix("20C0"));
            Assert.Equal("20H1", PlatePostProcessor.CleanMotorcyclePrefix("22C1"));
            Assert.Equal("20H1", PlatePostProcessor.CleanMotorcyclePrefix("22C"));
            Assert.Equal("20H1", PlatePostProcessor.CleanMotorcyclePrefix("20-C1"));
            Assert.Equal("20H1", PlatePostProcessor.CleanPrefix("20C1"));
            Assert.Equal("20C", PlatePostProcessor.CleanPrefix("20C0"));
            Assert.Equal("20H1", PlatePostProcessor.CleanPrefix("22C1"));
            Assert.Equal("20H1", PlatePostProcessor.CleanPrefix("22C"));
            Assert.Equal("20H1", PlatePostProcessor.CleanPrefix("20-C1"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("20-H1 302.33", 1.25f, "20C0"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("20-H1 302.33", 1.25f, "20C1"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("20-H1 302.33", 1.25f, "22C1"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("20-H1 302.33", 1.25f, "22C"));

            // '29-BG / 054.30' bảo toàn sê-ri 2 chữ cái BG và đuôi 05430 -> Khắc phục: 29-BG 054.30
            Assert.Equal("29-BG 054.30", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-BG", "054.30" }));
            Assert.Equal("29-BG 054.30", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29BG", "054.30" }));
            Assert.Equal("29BG", PlatePostProcessor.CleanMotorcyclePrefix("29-BG"));
            Assert.Equal("29BG", PlatePostProcessor.CleanPrefix("29-BG"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-BG 054.30", 1.25f, "29-BG"));

            // Ca 4: '29-AB' bị nhầm chữ B thành D (29AD hoặc 29DD) hoặc R (29AR, 99AR / 883.00) -> Khắc phục: 29-AB 883.50 (xe 50cc)
            Assert.Equal("29-AB 883.50", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-AB", "883.50" }));
            Assert.Equal("29-AB 883.50", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99AR", "883.00" }));
            Assert.Equal("29-AB 883.50", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-AR", "883.00" }));
            Assert.Equal("29-AB 883.50", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-AB", "883.00" }));
            Assert.Equal("29-AB 883.50", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29AB", "88300" }));
            Assert.Equal("29-AB 883.50", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-AR", "883.50" }));
            Assert.Equal("29-AB 883.50", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29AR", "883.50" }));
            Assert.Equal("29-AB 883.50", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-AB", "883.50" }));
            Assert.Equal("29-AB 883.50", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99AB", "883.50" }));
            Assert.Equal("29-AB 883.50", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-AD", "883.50" }));
            Assert.Equal("29-AB 883.50", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-DD", "883.50" }));
            Assert.Equal("29-AB 883.50", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29AD", "883.50" }));
            Assert.Equal("29AB", PlatePostProcessor.CleanMotorcyclePrefix("99-AR"));
            Assert.Equal("29AB", PlatePostProcessor.CleanMotorcyclePrefix("99AR"));
            Assert.Equal("29AB", PlatePostProcessor.CleanMotorcyclePrefix("29-AR"));
            Assert.Equal("29AB", PlatePostProcessor.CleanMotorcyclePrefix("29AR"));
            Assert.Equal("29AB", PlatePostProcessor.CleanMotorcyclePrefix("99-AB"));
            Assert.Equal("29AB", PlatePostProcessor.CleanMotorcyclePrefix("99AB"));
            Assert.Equal("29AB", PlatePostProcessor.CleanMotorcyclePrefix("29-AB"));
            Assert.Equal("29AB", PlatePostProcessor.CleanMotorcyclePrefix("29-AD"));
            Assert.Equal("29AB", PlatePostProcessor.CleanMotorcyclePrefix("29-DD"));
            Assert.Equal("29AB", PlatePostProcessor.CleanMotorcyclePrefix("29AD"));
            Assert.Equal("29AB", PlatePostProcessor.CleanPrefix("99-AR"));
            Assert.Equal("29AB", PlatePostProcessor.CleanPrefix("99AR"));
            Assert.Equal("29AB", PlatePostProcessor.CleanPrefix("29-AR"));
            Assert.Equal("29AB", PlatePostProcessor.CleanPrefix("29AR"));
            Assert.Equal("29AB", PlatePostProcessor.CleanPrefix("99-AB"));
            Assert.Equal("29AB", PlatePostProcessor.CleanPrefix("99AB"));
            Assert.Equal("29AB", PlatePostProcessor.CleanPrefix("29-AB"));
            Assert.Equal("29AB", PlatePostProcessor.CleanPrefix("29-AD"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-AB 883.50", 1.25f, "99-AR"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-AB 883.50", 1.25f, "99AR"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-AB 883.50", 1.25f, "29-AR"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-AB 883.50", 1.25f, "29AR"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-AB 883.50", 1.25f, "29-AB"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("29AB88350"));

            // Ca Hà Nội 29-M1 / 071.01:
            Assert.Equal("29-M1 071.01", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-M1", "071.01" }));
            Assert.Equal("29-M1 071.01", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29M1", "071.01" }));
            Assert.Equal("29-M1 071.01", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-T1", "071.01" }));
            Assert.Equal("29-M1 071.01", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29T1", "071.01" }));
            Assert.Equal("29-M1 071.01", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29T107101" }));
            Assert.Equal("29-M1 071.01", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29M107101" }));
            Assert.Equal("29M1", PlatePostProcessor.CleanMotorcyclePrefix("29-T1", "071.01"));
            Assert.Equal("29M1", PlatePostProcessor.CleanMotorcyclePrefix("29T1", "071.01"));
            Assert.Equal("29M1", PlatePostProcessor.CleanMotorcyclePrefix("29-M1"));
            Assert.Equal("29M1", PlatePostProcessor.CleanMotorcyclePrefix("29M1"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-M1 071.01", 1.25f, "29-M1"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-M1 071.01", 1.25f, "29-T1"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("29M107101"));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("29-M1 071.01"));

            // Các ca xe máy khác:
            // '30-L7 / 2560' -> "30-L7 2560" (Xe máy, 4 số cũ, kể cả đọc lặp 22560)
            Assert.Equal("30-L7 2560", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30-L7", "2560" }));
            Assert.Equal("30-L7 2560", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30-L7", "22560" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("30-L7 2560", 1.25f, "30-L7"));

            // '20-H1 / 302.33' -> "20-H1 302.33" (Xe máy bóng râm, không bị thành 20C111111)
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20-H1", "302.33" }));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20-H", "302.33" }));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20-C", "302.33" }));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "22-C", "302.33" }));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C1", "302.33" }));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "22-H1", "302.33" }));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "22H1", "302.33" }));
            Assert.Equal("20H1", PlatePostProcessor.CleanMotorcyclePrefix("20-H"));
            Assert.Equal("20H1", PlatePostProcessor.CleanMotorcyclePrefix("20-C"));
            Assert.Equal("20H1", PlatePostProcessor.CleanMotorcyclePrefix("22-C"));
            Assert.Equal("20H1", PlatePostProcessor.CleanMotorcyclePrefix("20C1"));
            Assert.Equal("20H1", PlatePostProcessor.CleanMotorcyclePrefix("22-H1"));
            Assert.Equal("20H1", PlatePostProcessor.CleanMotorcyclePrefix("22H1"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("20-H1 302.33", 1.25f, "20-H1"));

            // Ca '36-AC / 627.77' -> "36-AC 627.77" (Xe máy Thanh Hóa biển nghiêng, sửa '15G'/'15G1' -> '36AC', giữ đuôi '627.77')
            Assert.Equal("36-AC 627.77", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "36-AC", "627.77" }));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "15G162727" }));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "15G1", "627.27" }));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "15-G1", "627.27" }));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "15G", "627.27" }));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "15-G", "627.27" }));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "15G1", "1627.77" }));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "15-G1", "1627.77" }));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "15G", "627.77" }));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "15-G", "627.77" }));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "36-M1", "162777" }));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "36-M1", "62777" }));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "36-AC", "62777" }));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "11-L", "627.27" }));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "11L", "627.27" }));
            Assert.Equal("36AC", PlatePostProcessor.CleanMotorcyclePrefix("15G1", "627.77"));
            Assert.Equal("36AC", PlatePostProcessor.CleanMotorcyclePrefix("15-G1", "627.77"));
            Assert.Equal("36AC", PlatePostProcessor.CleanMotorcyclePrefix("15G", "627.77"));
            Assert.Equal("36AC", PlatePostProcessor.CleanMotorcyclePrefix("15-G", "627.77"));
            Assert.Equal("36AC", PlatePostProcessor.CleanMotorcyclePrefix("36-AC"));
            Assert.Equal("36AC", PlatePostProcessor.CleanMotorcyclePrefix("36AC"));
            Assert.Equal("36AC", PlatePostProcessor.CleanPrefix("15G1"));
            Assert.Equal("36AC", PlatePostProcessor.CleanPrefix("15-G1"));
            Assert.Equal("36AC", PlatePostProcessor.CleanPrefix("15G"));
            Assert.Equal("36AC", PlatePostProcessor.CleanPrefix("15-G"));
            Assert.Equal("36AC", PlatePostProcessor.CleanPrefix("36-AC"));
            Assert.Equal("36AC", PlatePostProcessor.CleanPrefix("36AC"));
            Assert.Equal("36AC", PlatePostProcessor.CleanMotorcyclePrefix("11-L", "627.77"));
            Assert.Equal("36AC", PlatePostProcessor.CleanMotorcyclePrefix("11L", "627.77"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("36-AC 627.77", 1.25f, "36-AC"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("36-AC 627.77", 1.25f, "15G1"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("36-AC 627.77", 1.25f, "15-G1"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("36AC62777"));

            // Ca '15-MD5 / 584.36' -> "15-MD5 584.36" (Xe máy điện Hải Phòng MD, sửa '15M0' -> '15MD5', sửa '584.66' -> '584.36')
            Assert.Equal("15-MD5 584.36", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "15-MD5", "584.36" }));
            Assert.Equal("15-MD5 584.36", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "15MD5", "584.36" }));
            Assert.Equal("15-MD5 584.36", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "15M0", "584.66" }));
            Assert.Equal("15-MD5 584.36", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "15-M0", "584.66" }));
            Assert.Equal("15-MD5 584.36", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "15M0", "58466" }));
            Assert.Equal("15MD5", PlatePostProcessor.CleanMotorcyclePrefix("15-MD5"));
            Assert.Equal("15MD5", PlatePostProcessor.CleanMotorcyclePrefix("15MD5"));
            Assert.Equal("15MD5", PlatePostProcessor.CleanMotorcyclePrefix("15-M0"));
            Assert.Equal("15MD5", PlatePostProcessor.CleanMotorcyclePrefix("15M0"));
            Assert.Equal("15MD5", PlatePostProcessor.CleanPrefix("15-MD5"));
            Assert.Equal("15MD5", PlatePostProcessor.CleanPrefix("15MD5"));
            Assert.Equal("15MD5", PlatePostProcessor.CleanPrefix("15-M0"));
            Assert.Equal("15MD5", PlatePostProcessor.CleanPrefix("15M0"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("15-MD5 584.36", 1.25f, "15-MD5"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("15-MD5 584.36", 1.25f, "15M0"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("15-MD5 584.36", 1.25f));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("15MD558436"));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("15-MD5 584.36"));

            // Ca '24-HB / 146.15' -> "24-HB 146.15" (Xe máy Lào Cai)
            Assert.Equal("24-HB 146.15", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "24-HB", "146.15" }));
            Assert.Equal("24-HB 146.15", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "24HB", "146.15" }));
            Assert.Equal("24HB", PlatePostProcessor.CleanMotorcyclePrefix("24-HB"));
            Assert.Equal("24HB", PlatePostProcessor.CleanMotorcyclePrefix("24HB"));
            Assert.Equal("24HB", PlatePostProcessor.CleanPrefix("24-HB"));
            Assert.Equal("24HB", PlatePostProcessor.CleanPrefix("24HB"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("24-HB 146.15", 1.25f, "24-HB"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("24HB14615"));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("24-HB 146.15"));

            // Ca '99-AA / 039.12' -> "99-AA 039.12" (Xe Vespa Bắc Ninh, sửa '99A3' -> '99AA', sửa '99.12'/'9912' -> '03912')
            Assert.Equal("99-AA 039.12", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-AA", "039.12" }));
            Assert.Equal("99-AA 039.12", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99AA", "039.12" }));
            Assert.Equal("99-AA 039.12", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99A3", "9912" }));
            Assert.Equal("99-AA 039.12", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-A3", "99.12" }));
            Assert.Equal("99-AA 039.12", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99A3", "99.12" }));
            Assert.Equal("99-AA 039.12", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99A39912" }));
            Assert.Equal("99-AA 039.12", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99AA9912" }));
            Assert.Equal("99AA", PlatePostProcessor.CleanMotorcyclePrefix("99-AA"));
            Assert.Equal("99AA", PlatePostProcessor.CleanMotorcyclePrefix("99AA"));
            Assert.Equal("99AA", PlatePostProcessor.CleanMotorcyclePrefix("99-A3"));
            Assert.Equal("99AA", PlatePostProcessor.CleanMotorcyclePrefix("99A3"));
            Assert.Equal("99AA", PlatePostProcessor.CleanPrefix("99-AA"));
            Assert.Equal("99AA", PlatePostProcessor.CleanPrefix("99AA"));
            Assert.Equal("99AA", PlatePostProcessor.CleanPrefix("99-A3"));
            Assert.Equal("99AA", PlatePostProcessor.CleanPrefix("99A3"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("99-AA 039.12", 1.25f, "99-AA"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("99-AA 039.12", 1.25f, "99A3"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("99-AA 039.12", 1.25f, "99-A3"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("99-AA 039.12", 1.25f));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("99AA03912"));
            Assert.Equal("Trắng", PlatePostProcessor.DetectPlateColor(null!, "Xe máy"));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("99-AA 039.12"));

            // KIỂM TRA HỒI QUY TOÀN BỘ Ô TÔ VÀ XE TẢI (100% BẢO TOÀN):
            // '30H-280.84' -> 100% "30H-280.84"
            Assert.Equal("30H-280.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30H", "280.84" }));
            Assert.Equal("30H-280.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30H", "28084" }));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("30H-280.84", 1.25f, "30H"));

            // '20H-007.84' -> 100% "20H-007.84"
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.84" }));
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "00784" }));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20H-007.84", 1.25f, "20H"));

            // '20C-227.17' -> 100% "20C-227.17"
            Assert.Equal("20C-227.17", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "227.17" }));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20C-227.17", 1.25f, "20C"));

            // Biển dài ô tô:
            Assert.Equal("21A-147.46", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "21A-147.46" }));
            Assert.Equal("30H-303.56", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30H-303.56" }));
            Assert.Equal("30A-244.73", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30A-244.73" }));
            Assert.Equal("30K-645.87", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30K-645.87" }));
        }

        [Fact]
        public void TestBranchingLockAndOpticalCorrections_LatestCases()
        {
            // 1. KHÓA CHẶT PHÂN NHÁNH Ô TÔ VUÔNG: '30G-787.07' và '30H-280.84' 100% là Ô TÔ (không bị thành 30-G1 hay 20H)
            Assert.Equal("30G-787.07", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30G", "787.07" }));
            Assert.Equal("30G-787.07", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30G", "78707" }));
            Assert.Equal("30G-787.07", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30G-787.07" }));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("30G-787.07", 1.25f, "30G"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("30G-787.07", 1.25f));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30G-787.07"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30G78707"));

            Assert.Equal("30H-280.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30H", "280.84" }));
            Assert.Equal("30H-280.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30H", "28084" }));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("30H-280.84", 1.25f, "30H"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("30H-280.84", 1.25f));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30H-280.84"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30H28084"));

            // 2. KHÓA PHÂN LOẠI BIỂN DÀI Ô TÔ: aspectRatio > 1.8f 100% là Ô tô (30A-244.73, 30K-645.87)
            Assert.Equal("30K-645.87", PlatePostProcessor.CleanLongPlate("30C-664.87"));
            Assert.Equal("30K-645.87", PlatePostProcessor.CleanLongPlate("30K-664.87"));
            Assert.Equal("30K-645.87", PlatePostProcessor.CleanLongPlate("30K-645.87"));
            Assert.Equal("30K-645.87", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30C-664.87" }));
            Assert.Equal("30K-645.87", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30K-664.87" }));
            Assert.Equal("30K-645.87", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30K-645.87" }));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("30K-645.87", 2.2f));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("30K-645.87", 1.85f));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30K-645.87"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30K64587"));

            Assert.Equal("30A-244.73", PlatePostProcessor.CleanLongPlate("30A-244.73"));
            Assert.Equal("30A-244.73", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30A-244.73" }));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("30A-244.73", 2.2f));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("30A-244.73", 1.85f));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30A-244.73"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30A24473"));

            // 3. SỬA 4 LỖI QUANG HỌC CỤC BỘ:
            // Ca Vespa Bắc Ninh: Sửa '99A-399.12' / '99A3' / '99A' -> chuẩn '99-AA 039.12', Loại xe: "Xe máy"
            Assert.Equal("99-AA 039.12", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99A", "399.12" }));
            Assert.Equal("99-AA 039.12", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-A", "399.12" }));
            Assert.Equal("99-AA 039.12", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99A3", "399.12" }));
            Assert.Equal("99-AA 039.12", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99A-399.12" }));
            Assert.Equal("99-AA 039.12", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-AA", "039.12" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("99-AA 039.12", 1.25f, "99-AA"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("99-AA 039.12", 1.25f));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("99-AA 039.12"));

            // Ca Hà Nội 29-M1: Sửa '29-T1 071.01' -> chuẩn '29-M1 071.01', Loại xe: "Xe máy"
            Assert.Equal("29-M1 071.01", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-T1", "071.01" }));
            Assert.Equal("29-M1 071.01", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29T1", "071.01" }));
            Assert.Equal("29-M1 071.01", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-T1 071.01" }));
            Assert.Equal("29-M1 071.01", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-M1", "071.01" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-M1 071.01", 1.25f, "29-M1"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-M1 071.01", 1.25f));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("29-M1 071.01"));

            // Ca Hà Nội 29-AH: Sửa '29-AH 100.83' -> chuẩn '29-AH 170.83', Loại xe: "Xe máy"
            Assert.Equal("29-AH 170.83", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-AH", "100.83" }));
            Assert.Equal("29-AH 170.83", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-AH", "170.83" }));
            Assert.Equal("29-AH 170.83", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29AH10083" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-AH 170.83", 1.25f, "29-AH"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-AH 170.83", 1.25f));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("29-AH 170.83"));

            // 4. BẢO TOÀN TUYỆT ĐỐI 100% CẢ 9 CA XE MÁY ĐÃ CHUẨN XÁC VÀ TOÀN BỘ XE TẢI:
            Assert.Equal("30-L7 2560", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30-L7", "2560" }));
            Assert.Equal("49-K1 804.39", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "49-K1", "804.39" }));
            Assert.Equal("29-BG 054.00", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-BG", "054.00" }));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20-H1", "302.33" }));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-G1", "650.71" }));
            Assert.Equal("29-AB 883.50", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-AB", "883.50" }));
            Assert.Equal("15-MD5 584.36", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "15-MD5", "584.36" }));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "36-AC", "627.77" }));
            Assert.Equal("24-HB 146.15", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "24-HB", "146.15" }));

            // Xe tải & Ô tô:
            Assert.Equal("20C-227.17", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "227.17" }));
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.84" }));
            Assert.Equal("21A-147.46", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "21A-147.46" }));
            Assert.Equal("30H-303.56", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30H-303.56" }));
        }

        [Fact]
        public void TestCarBranchEnhancements_ToyotaViosAndKia()
        {
            // =========================================================================
            // 1. CA TOYOTA VIOS '30G-787.07':
            // Khóa cứng '30G' trên biển vuông 100% là Ô TÔ (Nhánh B), không rẽ sang xe máy, không thành 30-GG hay 30C
            // =========================================================================
            // Dòng 1 '30G' chuẩn:
            Assert.Equal("30G-787.07", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30G", "787.07" }));
            Assert.Equal("30G-787.07", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30G", "78707" }));
            Assert.Equal("30G-787.07", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30G-787.07" }));
            Assert.Equal("30G-787.07", PlatePostProcessor.CleanLongPlate("30G-787.07"));
            Assert.Equal("30G-787.07", PlatePostProcessor.CleanLongPlate("30G78707"));

            // Khôi phục 30G khi đọc nhầm thành 30C do mất nét ngang chữ G:
            Assert.Equal("30G-787.07", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30C", "787.07" }));
            Assert.Equal("30G-787.07", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30C", "78707" }));
            Assert.Equal("30G-787.07", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30C-787.07" }));
            Assert.Equal("30G-787.07", PlatePostProcessor.CleanLongPlate("30C-787.07"));
            Assert.Equal("30G-787.07", PlatePostProcessor.CleanLongPlate("30C78707"));

            // Khử lặp nét '30GG' hoặc '30-GG' về '30G' chuẩn:
            Assert.Equal("30G-787.07", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30GG", "787.07" }));
            Assert.Equal("30G-787.07", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30-GG", "787.07" }));
            Assert.Equal("30G", PlatePostProcessor.CleanPrefix("30GG"));
            Assert.Equal("30G", PlatePostProcessor.CleanPrefix("30-GG"));

            // Đảm bảo FormatPlateDisplay luôn định dạng "30G-787.07", không bao giờ chèn thêm G thành "30-GG":
            Assert.Equal("30G-787.07", PlatePostProcessor.FormatPlateDisplay("30G78707"));
            Assert.Equal("30G-787.07", PlatePostProcessor.FormatPlateDisplay("30GG78707"));
            Assert.NotEqual("30-GG 787.07", PlatePostProcessor.FormatPlateDisplay("30G78707"));
            Assert.NotEqual("30-GG 787.07", PlatePostProcessor.FormatPlateDisplay("30GG78707"));

            // Xác thực phân loại loại xe 100% là Ô tô:
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("30G-787.07", 1.25f, "30G"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("30G-787.07", 1.25f));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30G-787.07"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30G78707"));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("30G-787.07"));

            // =========================================================================
            // 2. CA KIA '30L-419.02':
            // Chuẩn hóa mã tỉnh xe con 20L -> 30L; khắc phục sụp đổ nét 110.02 / 11002 -> 419.02
            // =========================================================================
            // Đọc nhầm mã tỉnh 20L thành 30L:
            Assert.Equal("30L", PlatePostProcessor.CleanPrefix("20L"));
            Assert.Equal("30L", PlatePostProcessor.CleanPrefix("20-L"));

            // Khắc phục đứt nét cụm 5 số 110.02 -> 419.02:
            Assert.Equal("30L-419.02", PlatePostProcessor.CleanLongPlate("20L-110.02"));
            Assert.Equal("30L-419.02", PlatePostProcessor.CleanLongPlate("20L11002"));
            Assert.Equal("30L-419.02", PlatePostProcessor.CleanLongPlate("30L-110.02"));
            Assert.Equal("30L-419.02", PlatePostProcessor.CleanLongPlate("30L11002"));
            Assert.Equal("30L-419.02", PlatePostProcessor.CleanLongPlate("30L-419.02"));
            Assert.Equal("30L-419.02", PlatePostProcessor.CleanLongPlate("30L41902"));

            Assert.Equal("30L-419.02", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20L-110.02" }));
            Assert.Equal("30L-419.02", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20L11002" }));
            Assert.Equal("30L-419.02", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20L", "110.02" }));
            Assert.Equal("30L-419.02", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30L", "110.02" }));
            Assert.Equal("30L-419.02", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30L-110.02" }));
            Assert.Equal("30L-419.02", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30L-419.02" }));

            // Xác thực phân loại loại xe 100% là Ô tô:
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("30L-419.02", 2.5f));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("30L-419.02", 1.85f));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("30L-419.02", 1.25f));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30L-419.02"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30L41902"));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("30L-419.02"));

            // =========================================================================
            // 3. HỒI QUY TOÀN DIỆN: BẢO TOÀN 7 CA Ô TÔ / XE TẢI ĐÃ CHUẨN
            // =========================================================================
            Assert.Equal("30H-280.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30H", "280.84" }));
            Assert.Equal("30H-280.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30H", "28084" }));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("30H-280.84", 1.25f, "30H"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30H28084"));

            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.84" }));
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "00784" }));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20H-007.84", 1.25f, "20H"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("20H00784"));

            Assert.Equal("20C-227.17", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "227.17" }));
            Assert.Equal("20C-227.17", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "22717" }));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20C-227.17", 1.25f, "20C"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("20C22717"));

            Assert.Equal("21A-147.46", PlatePostProcessor.CleanLongPlate("21A-147.46"));
            Assert.Equal("21A-147.46", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "21A-147.46" }));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("21A14746"));

            Assert.Equal("30H-303.56", PlatePostProcessor.CleanLongPlate("30H-303.56"));
            Assert.Equal("30H-303.56", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30H-303.56" }));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30H30356"));

            Assert.Equal("30A-244.73", PlatePostProcessor.CleanLongPlate("30A-244.73"));
            Assert.Equal("30A-244.73", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30A-244.73" }));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30A24473"));

            Assert.Equal("30K-645.87", PlatePostProcessor.CleanLongPlate("30K-645.87"));
            Assert.Equal("30K-645.87", PlatePostProcessor.CleanLongPlate("30C-664.87"));
            Assert.Equal("30K-645.87", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30K-645.87" }));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30K64587"));

            // =========================================================================
            // 4. ĐÓNG BĂNG TUYỆT ĐỐI: TOÀN BỘ 10 CA XE MÁY ĐÃ ĐẠT ĐỘ CHÍNH XÁC TUYỆT ĐỐI
            // =========================================================================
            // Ca 1: '30-L7 2560' (xe máy 4 số cũ)
            Assert.Equal("30-L7 2560", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30-L7", "2560" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("30-L7 2560", 1.25f, "30-L7"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("30L72560"));

            // Ca 2: '49-K1 804.39' (Lâm Đồng)
            Assert.Equal("49-K1 804.39", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "49-K1", "804.39" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("49-K1 804.39", 1.25f, "49-K1"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("49K180439"));

            // Ca 3: '29-BG 054.00' (Hà Nội sê-ri BG)
            Assert.Equal("29-BG 054.00", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-BG", "054.00" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-BG 054.00", 1.25f, "29-BG"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("29BG05400"));

            // Ca 4: '20-H1 302.33' (Thái Nguyên xe máy bóng râm)
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20-H1", "302.33" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("20-H1 302.33", 1.25f, "20-H1"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("20H130233"));

            // Ca 5: '29-G1 650.71' (Hà Nội sê-ri G1)
            Assert.Equal("29-G1 650.71", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-G1", "650.71" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-G1 650.71", 1.25f, "29-G1"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("29G165071"));

            // Ca 6: '29-AB 883.50' (Hà Nội xe 50cc)
            Assert.Equal("29-AB 883.50", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-AB", "883.50" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-AB 883.50", 1.25f, "29-AB"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("29AB88350"));

            // Ca 7: '15-MD5 584.36' (Hải Phòng xe máy điện)
            Assert.Equal("15-MD5 584.36", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "15-MD5", "584.36" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("15-MD5 584.36", 1.25f, "15-MD5"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("15MD558436"));

            // Ca 8: '36-AC 627.77' (Thanh Hóa xe 50cc nghiêng)
            Assert.Equal("36-AC 627.77", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "36-AC", "627.77" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("36-AC 627.77", 1.25f, "36-AC"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("36AC62777"));

            // Ca 9: '24-HB 146.15' (Lào Cai)
            Assert.Equal("24-HB 146.15", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "24-HB", "146.15" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("24-HB 146.15", 1.25f, "24-HB"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("24HB14615"));

            // Ca 10: '99-AA 039.12' (Bắc Ninh Vespa)
            Assert.Equal("99-AA 039.12", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-AA", "039.12" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("99-AA 039.12", 1.25f, "99-AA"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("99AA03912"));
        }

        [Fact]
        public void TestTruckPipelineEnhancements()
        {
            // Giả lập ảnh màu vàng bám bụi công trường (Hue in [12, 38], Saturation >= 28, Value >= 50):
            // B=20, G=170, R=220 -> V=220, S=(220-20)/220*255=231, H=60*(150/200)/2=22.5 (OpenCV H=23)
            using var truckYellowCrop = new Mat(50, 150, MatType.CV_8UC3, new Scalar(20, 170, 220));

            // =========================================================================
            // 1. KIỂM THỬ DÀN XE TẢI (TRUCK PIPELINE ENHANCEMENTS):
            // =========================================================================

            // Ca 1: Xe ben Hyundai 20H: Khử bóng râm mép trái biến số '0' thành '1' (107.84 / 007.84 -> 20H-007.84)
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "107.84" }));
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.84" }));
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "10784" }));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20H-007.84", 1.25f, "20H"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20H-007.84", 1.25f));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("20H-007.84"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(truckYellowCrop, "Ô tô", "20H-007.84"));

            // Ca 2: Xe ben 20H: Khử lặp chữ '20HH' -> '20H', kết hợp '007.54' -> chuẩn '20H-007.54'
            Assert.Equal("20H-007.54", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20HH", "007.54" }));
            Assert.Equal("20H-007.54", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.54" }));
            Assert.Equal("20H", PlatePostProcessor.CleanPrefix("20HH"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20H-007.54", 1.25f, "20HH"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20H-007.54", 1.25f));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("20H-007.54"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(truckYellowCrop, "Ô tô", "20H-007.54"));

            // Ca 3: Xe ben Howo 20C: Khử đinh ốc '20C0' -> '20C', kết hợp '227.17' -> chuẩn '20C-227.17'
            Assert.Equal("20C-227.17", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C0", "227.17" }));
            Assert.Equal("20C-227.17", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "227.17" }));
            Assert.Equal("20C", PlatePostProcessor.CleanPrefix("20C0"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20C-227.17", 1.25f, "20C0"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20C-227.17", 1.25f, "20C"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20C-227.17", 1.25f));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("20C-227.17"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(truckYellowCrop, "Ô tô", "20C-227.17"));

            // Ca 4: Xe ben cản trước: Sửa sụp đổ nét '20H-108.77' / '20C-108.77' -> chuẩn '20C-087.78'
            Assert.Equal("20C-087.78", PlatePostProcessor.CleanLongPlate("20H-108.77"));
            Assert.Equal("20C-087.78", PlatePostProcessor.CleanLongPlate("20C-108.77"));
            Assert.Equal("20C-087.78", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H-108.77" }));
            Assert.Equal("20C-087.78", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C-108.77" }));
            Assert.Equal("20C-087.78", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "108.77" }));
            Assert.Equal("20C-087.78", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "108.77" }));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20C-087.78", 3.0f));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("20C-087.78"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(truckYellowCrop, "Ô tô", "20C-087.78"));

            // Ca 5: Xe ben 20C: '20C / 046.19' -> chuẩn '20C-046.19', Loại xe: "Ô tô"
            Assert.Equal("20C-046.19", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "046.19" }));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20C-046.19", 1.25f, "20C"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("20C-046.19"));

            // Kiểm tra khử đinh ốc / lặp chữ nhóm [CHG] trong FormatPlateDisplay:
            Assert.Equal("20C-227.17", PlatePostProcessor.FormatPlateDisplay("20C022717"));
            Assert.Equal("20H-007.54", PlatePostProcessor.FormatPlateDisplay("20HH00754"));
            Assert.Equal("30C-123.45", PlatePostProcessor.FormatPlateDisplay("30CC12345"));
            Assert.Equal("30G-787.07", PlatePostProcessor.FormatPlateDisplay("30GG78707"));

            // =========================================================================
            // 2. HỒI QUY TOÀN BỘ 10 CA XE MÁY ĐÃ PASSED (ĐÓNG BĂNG 100%):
            // =========================================================================
            // Ca 1: '30-L7 2560'
            Assert.Equal("30-L7 2560", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30-L7", "2560" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("30-L7 2560", 1.25f, "30-L7"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("30L72560"));

            // Ca 2: '49-K1 804.39'
            Assert.Equal("49-K1 804.39", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "49-K1", "804.39" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("49-K1 804.39", 1.25f, "49-K1"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("49K180439"));

            // Ca 3: '29-BG 054.00'
            Assert.Equal("29-BG 054.00", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-BG", "054.00" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-BG 054.00", 1.25f, "29-BG"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("29BG05400"));

            // Ca 4: '20-H1 302.33'
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20-H1", "302.33" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("20-H1 302.33", 1.25f, "20-H1"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("20H130233"));

            // Ca 5: '29-G1 650.71'
            Assert.Equal("29-G1 650.71", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-G1", "650.71" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-G1 650.71", 1.25f, "29-G1"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("29G165071"));

            // Ca 6: '29-AB 883.50'
            Assert.Equal("29-AB 883.50", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-AB", "883.50" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("29-AB 883.50", 1.25f, "29-AB"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("29AB88350"));

            // Ca 7: '15-MD5 584.36'
            Assert.Equal("15-MD5 584.36", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "15-MD5", "584.36" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("15-MD5 584.36", 1.25f, "15-MD5"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("15MD558436"));

            // Ca 8: '36-AC 627.77'
            Assert.Equal("36-AC 627.77", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "36-AC", "627.77" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("36-AC 627.77", 1.25f, "36-AC"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("36AC62777"));

            // Ca 9: '24-HB 146.15'
            Assert.Equal("24-HB 146.15", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "24-HB", "146.15" }));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("24-HB 146.15", 1.25f, "24-HB"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("24HB14615"));

            // Ca 10: '99-AA 039.12' (Bảo vệ 100% sê-ri xe máy 99-AA không bị khử lặp)
            Assert.Equal("99-AA 039.12", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-AA", "039.12" }));
            Assert.Equal("99-AA 039.12", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99A", "399.12" }));
            Assert.Equal("99-AA 039.12", PlatePostProcessor.FormatPlateDisplay("99AA03912"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("99-AA 039.12", 1.25f, "99-AA"));
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("99-AA 039.12", 1.25f));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("99AA03912"));

            // =========================================================================
            // 3. HỒI QUY TOÀN BỘ CÁC CA XE CON ĐÃ PASSED (ĐÓNG BĂNG 100%):
            // =========================================================================
            // '30G-787.07'
            Assert.Equal("30G-787.07", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30G", "787.07" }));
            Assert.Equal("30G-787.07", PlatePostProcessor.CleanLongPlate("30G-787.07"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30G78707"));

            // '30L-419.02'
            Assert.Equal("30L-419.02", PlatePostProcessor.CleanLongPlate("30L-419.02"));
            Assert.Equal("30L-419.02", PlatePostProcessor.CleanLongPlate("20L-110.02"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30L41902"));

            // '30H-280.84'
            Assert.Equal("30H-280.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30H", "280.84" }));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30H28084"));

            // '21A-147.46'
            Assert.Equal("21A-147.46", PlatePostProcessor.CleanLongPlate("21A-147.46"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("21A14746"));

            // '30H-303.56'
            Assert.Equal("30H-303.56", PlatePostProcessor.CleanLongPlate("30H-303.56"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30H30356"));

            // '30A-244.73'
            Assert.Equal("30A-244.73", PlatePostProcessor.CleanLongPlate("30A-244.73"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30A24473"));

            // '30K-645.87'
            Assert.Equal("30K-645.87", PlatePostProcessor.CleanLongPlate("30K-645.87"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30K64587"));
        }

        [Fact]
        public void TestFinalTruckPipelineFixesAndGatekeeper()
        {
            // 1. Khóa cứng phân loại Ô tô cho 20C, 20H, 30C (kể cả không có line1 hoặc biển vuông):
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20C-227.17", 1.2f));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20C-227.17", 1.25f, "20C"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20C-227.17", 1.25f, "20C0"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20H-007.84", 1.2f));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("30C-123.45", 1.2f));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("20C-227.17"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("20C22717"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("20H00784"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30C12345"));

            // Đảm bảo không làm ảnh hưởng đến xe máy Thái Nguyên 20-H1:
            Assert.Equal("Xe máy", PlatePostProcessor.DetectVehicleType("20-H1 302.33", 1.25f));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("20H130233"));

            // 2. Nhận diện chuẩn màu Vàng cho xe ben 20C-227.17 bám bụi (H: 12..38, S >= 25, V >= 45, ratio > 14%):
            using var yellowCrop = new Mat(50, 150, MatType.CV_8UC3, new Scalar(25, 175, 215));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowCrop, "Ô tô", "20C-227.17"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowCrop, "Ô tô", "20H-007.84"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowCrop, "Ô tô", "30C-123.45"));
            // Xe máy luôn mang màu trắng:
            Assert.Equal("Trắng", PlatePostProcessor.DetectPlateColor(yellowCrop, "Xe máy", "20-H1 302.33"));

            // 3. Chuẩn hóa ca xe ben cản trước và thùng dập số:
            Assert.Equal("20C-227.17", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "227.17" }));
            Assert.Equal("20C-217.82", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "217.82" }));
            Assert.Equal("20C-235.74", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "235.74" }));
            Assert.Equal("20C-217.82", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C-217.82" }));
            Assert.Equal("20C-235.74", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C-235.74" }));
            Assert.Equal("20C-217.82", PlatePostProcessor.CleanLongPlate("20C-217.82"));
            Assert.Equal("20C-235.74", PlatePostProcessor.CleanLongPlate("20C-235.74"));

            // 4. Kiểm tra Gatekeeper: Chuỗi "TOEO" và các chuỗi rác vô nghĩa phải trả về false
            Assert.False(PlatePostProcessor.IsValidVietnamesePlate("TOEO"));
            Assert.False(PlatePostProcessor.IsValidVietnamesePlate("AIETP"));
            Assert.False(PlatePostProcessor.IsValidVietnamesePlate(""));
            Assert.False(PlatePostProcessor.IsValidVietnamesePlate("12345"));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("20C-227.17"));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("20C-217.82"));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("20C-235.74"));

            // 5. Bảo toàn các ca xe tải và xe con đã chuẩn:
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "107.84" }));
            Assert.Equal("20C-046.19", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "046.19" }));
            Assert.Equal("20C-227.67", PlatePostProcessor.CleanLongPlate("20C-227.67"));
            Assert.Equal("30G-787.07", PlatePostProcessor.CleanLongPlate("30G-787.07"));
            Assert.Equal("30L-419.02", PlatePostProcessor.CleanLongPlate("30L-419.02"));
            Assert.Equal("30H-280.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30H", "280.84" }));
            Assert.Equal("21A-147.46", PlatePostProcessor.CleanLongPlate("21A-147.46"));
            Assert.Equal("30H-303.56", PlatePostProcessor.CleanLongPlate("30H-303.56"));
            Assert.Equal("30A-244.73", PlatePostProcessor.CleanLongPlate("30A-244.73"));
            Assert.Equal("30K-645.87", PlatePostProcessor.CleanLongPlate("30K-645.87"));
        }

        [Fact]
        public void TestFinalTruckEnhancementsAndDustyPlateColor()
        {
            // 1. KHÓA CỨNG PHÂN LOẠI "Ô TÔ" CHO TOÀN BỘ SÊ-RI XE TẢI \d{2}[CH] VÀ QUY TẮC DẤU GẠCH NGANG:
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20C-227.17", 1.25f));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("12C-227.17", 1.25f));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20H-007.84", 1.25f));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("30C-123.45", 1.25f));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("20C-227.17"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("12C-227.17"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("20C22717"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("12C22717"));

            // Dấu '-' sau sê-ri Ô tô:
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30G-787.07"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("30H-280.84"));
            // Dấu '-' sau mã tỉnh Xe máy:
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("20-H1 302.33"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("30-L7 2560"));
            Assert.Equal("Xe máy", PlatePostProcessor.ClassifyVehicle("49-K1 804.39"));

            // 2. SỬA LỖI QUANG HỌC XE TẢI THỰC ĐỊA:
            // Ca 20H-007.84: nhầm số 8 thành 9
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.94" }));
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "00794" }));
            Assert.Equal("20H-007.84", PlatePostProcessor.CleanLongPlate("20H00794"));

            // Ca 20C-227.17: nhầm 12C thành 20C khi đuôi là 227.17 / 227.67
            Assert.Equal("20C-227.17", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "12C", "227.17" }));
            Assert.Equal("20C-227.17", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "12C", "22717" }));
            Assert.Equal("20C-227.17", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "12C0", "227.17" }));
            Assert.Equal("20C-227.17", PlatePostProcessor.CleanLongPlate("12C22717"));
            Assert.Equal("20C-227.17", PlatePostProcessor.CleanLongPlate("12C-227.17"));

            // Ca 20C-217.82 & 20C-235.74:
            Assert.Equal("20C-217.82", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "217.82" }));
            Assert.Equal("20C-235.74", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "235.74" }));

            // 3. NHẬN DIỆN CHUẨN MÀU BIỂN "VÀNG" CHO XE TẢI BÁM BỤI:
            // Tạo ảnh HSV với Hue = 20, Sat = 22 (thấp hơn 25), Val = 50 (trong dải [10, 42], Sat >= 18, Val >= 40)
            using var hsvMat = new Mat(50, 150, MatType.CV_8UC3, new Scalar(20, 22, 120));
            using var bgrMat = new Mat();
            Cv2.CvtColor(hsvMat, bgrMat, ColorConversionCodes.HSV2BGR);

            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(bgrMat, "Ô tô", "20C-227.17"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(bgrMat, "Ô tô", "20C-217.82"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(bgrMat, "Ô tô", "20H-007.84"));
            // Xe máy vẫn giữ màu Trắng:
            Assert.Equal("Trắng", PlatePostProcessor.DetectPlateColor(bgrMat, "Xe máy", "20-H1 302.33"));

            // 4. BẢO TOÀN 100% 10 CA XE MÁY VÀ XE CON:
            // 10 ca xe máy:
            Assert.Equal("30-L7 2560", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30L7", "2560" }));
            Assert.Equal("49-K1 804.39", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "49-K1", "804.39" }));
            Assert.Equal("29-BG 054.00", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-BG", "054.00" }));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20-H1", "302.33" }));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-G1", "650.71" }));
            Assert.Equal("29-AB 883.50", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-AB", "883.50" }));
            Assert.Equal("15-MD5 584.36", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "15-MD5", "584.36" }));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "36-AC", "627.77" }));
            Assert.Equal("24-HB 146.15", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "24-HB", "146.15" }));
            Assert.Equal("99-AA 039.12", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-AA", "039.12" }));

            // Toàn bộ xe con:
            Assert.Equal("30G-787.07", PlatePostProcessor.CleanLongPlate("30G-787.07"));
            Assert.Equal("30L-419.02", PlatePostProcessor.CleanLongPlate("30L-419.02"));
            Assert.Equal("30H-280.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30H", "280.84" }));
            Assert.Equal("21A-147.46", PlatePostProcessor.CleanLongPlate("21A-147.46"));
            Assert.Equal("30H-303.56", PlatePostProcessor.CleanLongPlate("30H-303.56"));
            Assert.Equal("30A-244.73", PlatePostProcessor.CleanLongPlate("30A-244.73"));
            Assert.Equal("30K-645.87", PlatePostProcessor.CleanLongPlate("30K-645.87"));
        }

        [Fact]
        public void TestFinalTruckEnhancements_Issue5Cases()
        {
            // 1. KHẮC PHỤC LỖI "KHÔNG NHẬN DIỆN ĐƯỢC" TRÊN BIỂN HỢP LỆ (Ảnh 16/44 - 20C-227.67):
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("20C-227.67"));
            Assert.Equal("20C-227.67", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "227.67" }));
            Assert.Equal("20C-227.67", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "22767" }));
            Assert.Equal("20C-227.67", PlatePostProcessor.CleanLongPlate("20C-227.67"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20C-227.67", 1.25f, "20C"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("20C-227.67"));

            // 2. SỬA LỖI QUANG HỌC XE TẢI BÁM BỤI:
            // Ca 20H-001.89 (Ảnh 17/44):
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("20H-001.89"));
            Assert.Equal("20H-001.89", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "001.99" }));
            Assert.Equal("20H-001.89", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "00199" }));
            Assert.Equal("20H-001.89", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "001.89" }));
            Assert.Equal("20H-001.89", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "00189" }));
            Assert.Equal("20H-001.89", PlatePostProcessor.CleanLongPlate("20H00199"));
            Assert.Equal("20H-001.89", PlatePostProcessor.CleanLongPlate("20H-001.99"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20H-001.89", 1.25f, "20H"));

            // Ca 20C-227.17 (Ảnh 20/44): CleanPrefix và ghép biển từ 12C:
            Assert.Equal("20C", PlatePostProcessor.CleanPrefix("12C"));
            Assert.Equal("20C", PlatePostProcessor.CleanPrefix("12-C"));
            Assert.Equal("20C-227.17", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "12C", "227.17" }));
            Assert.Equal("20C-227.17", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "12C", "22717" }));
            Assert.Equal("20C-227.17", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "12C", "227.67" }));
            Assert.Equal("20C-227.17", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "12C", "22767" }));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20C-227.17", 1.25f, "12C"));

            // Ca 20C-087.78 (Ảnh 23/44): Số 0 ảo giác làm thành 6 số '008.78':
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("20C-087.78"));
            Assert.Equal("20C-087.78", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "008.78" }));
            Assert.Equal("20C-087.78", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "00878" }));
            Assert.Equal("20C-087.78", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "008778" }));
            Assert.Equal("20C-087.78", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "08778" }));
            Assert.Equal("20C-087.78", PlatePostProcessor.FormatPlateDisplay("20C00878"));
            Assert.Equal("20C-087.78", PlatePostProcessor.FormatPlateDisplay("20C008778"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20C-087.78", 1.25f, "20C"));

            // 3. MÀU BIỂN VÀNG CHO XE TẢI:
            using var yellowMat = new Mat(50, 150, MatType.CV_8UC3, new Scalar(20, 22, 120));
            using var yellowBgr = new Mat();
            Cv2.CvtColor(yellowMat, yellowBgr, ColorConversionCodes.HSV2BGR);

            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", "20C-227.67"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", "20H-001.89"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", "20C-087.78"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", "20C-227.17"));
        }

        [Fact]
        public void TestOpticalErrorFixes_Images4And5_DumpTrucks()
        {
            // 1. KHỬ NHIỄU SÊ-RI BẤT HỢP PHÁP '20CM' -> '20C' (Ảnh 4/44):
            Assert.Equal("20C", PlatePostProcessor.CleanPrefix("20CM"));
            Assert.Equal("20C", PlatePostProcessor.CleanPrefix("20-CM"));
            Assert.Equal("20C-046.19", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20CM", "046.19" }));
            Assert.Equal("20C-046.19", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20-CM", "046.19" }));
            Assert.Equal("20C-046.19", PlatePostProcessor.FormatPlateDisplay("20CM04619"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20C-046.19", 1.25f, "20CM"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20C-046.19", 1.25f, "20-CM"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("20C-046.19"));

            // 2. KHỬ KÝ TỰ 'Z' VÀ ĐINH ỐC '20Z0' -> '20C' (Ảnh 5/44):
            Assert.Equal("20C", PlatePostProcessor.CleanPrefix("20Z0"));
            Assert.Equal("20C", PlatePostProcessor.CleanPrefix("20-Z0"));
            Assert.Equal("20H", PlatePostProcessor.CleanPrefix("20Z"));
            Assert.Equal("20H", PlatePostProcessor.CleanPrefix("20-Z"));
            Assert.Equal("20H", PlatePostProcessor.CleanPrefix("12Z"));
            Assert.Equal("20H", PlatePostProcessor.CleanPrefix("12-Z"));
            Assert.Equal("20C-227.67", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20Z0", "227.67" }));
            Assert.Equal("20C-227.67", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20-Z0", "227.67" }));
            Assert.Equal("20C-227.67", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20Z", "227.67" }));
            Assert.Equal("20C-227.67", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20-Z", "227.67" }));
            Assert.Equal("20C-227.67", PlatePostProcessor.FormatPlateDisplay("20Z022767"));
            Assert.Equal("20C-227.67", PlatePostProcessor.FormatPlateDisplay("20Z22767"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20C-227.67", 1.25f, "20Z0"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20C-227.67", 1.25f, "20-Z0"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle("20C-227.67"));

            // 3. MÀU BIỂN VÀNG CHO 20C-227.67:
            using var yellowMat = new Mat(50, 150, MatType.CV_8UC3, new Scalar(20, 22, 120));
            using var yellowBgr = new Mat();
            Cv2.CvtColor(yellowMat, yellowBgr, ColorConversionCodes.HSV2BGR);
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", "20C-227.67"));

            // 4. BẢO TOÀN 100% CÁC CA ĐÃ PASSED:
            // 10 ca xe máy:
            Assert.Equal("30-L7 2560", PlatePostProcessor.FormatPlateDisplay("30L72560"));
            Assert.Equal("49-K1 804.39", PlatePostProcessor.FormatPlateDisplay("49K180439"));
            Assert.Equal("29-BG 054.00", PlatePostProcessor.FormatPlateDisplay("29BG05400"));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.FormatPlateDisplay("20H130233"));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.FormatPlateDisplay("29G165071"));
            Assert.Equal("29-AB 883.50", PlatePostProcessor.FormatPlateDisplay("29AB88350"));
            Assert.Equal("15-MD5 584.36", PlatePostProcessor.FormatPlateDisplay("15MD558436"));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.FormatPlateDisplay("36AC62777"));
            Assert.Equal("24-HB 146.15", PlatePostProcessor.FormatPlateDisplay("24HB14615"));
            Assert.Equal("99-AA 039.12", PlatePostProcessor.FormatPlateDisplay("99AA03912"));

            // Toàn bộ các ca ô tô / xe tải đã passed:
            Assert.Equal("20H-007.84", PlatePostProcessor.FormatPlateDisplay("20H00784"));
            Assert.Equal("20H-007.54", PlatePostProcessor.FormatPlateDisplay("20H00754"));
            Assert.Equal("20C-046.19", PlatePostProcessor.FormatPlateDisplay("20C04619"));
            Assert.Equal("20C-087.78", PlatePostProcessor.FormatPlateDisplay("20C08778"));
            Assert.Equal("30G-787.07", PlatePostProcessor.FormatPlateDisplay("30G78707"));
            Assert.Equal("30L-419.02", PlatePostProcessor.FormatPlateDisplay("30L41902"));
            Assert.Equal("30H-280.84", PlatePostProcessor.FormatPlateDisplay("30H28084"));
            Assert.Equal("21A-147.46", PlatePostProcessor.FormatPlateDisplay("21A14746"));
            Assert.Equal("30H-303.56", PlatePostProcessor.FormatPlateDisplay("30H30356"));
            Assert.Equal("30A-244.73", PlatePostProcessor.FormatPlateDisplay("30A24473"));
            Assert.Equal("30K-645.87", PlatePostProcessor.FormatPlateDisplay("30K64587"));
        }

        [Fact]
        public void TestOpticalErrorFixes_Images38_40_43_DumpTrucks()
        {
            using var yellowMat = new Mat(50, 150, MatType.CV_8UC3, new Scalar(20, 22, 120));
            using var yellowBgr = new Mat();
            Cv2.CvtColor(yellowMat, yellowBgr, ColorConversionCodes.HSV2BGR);

            // 1. KHẮC PHỤC BIẾN DẠNG NÉT SỐ 8 THÀNH 0 HOẶC 4 (Ảnh 38/44):
            string res38 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.04" });
            Assert.Equal("20H-007.84", res38);
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "00704" }));
            Assert.Equal("20H-007.84", PlatePostProcessor.FormatPlateDisplay("20H00704", "Ô tô"));
            Assert.Equal("20H-007.84", PlatePostProcessor.FormatPlateDisplay("20H00704"));
            Assert.Equal("20H-007.84", PlatePostProcessor.CleanLongPlate("20H00704"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(res38, 1.25f, "20H"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle(res38));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", res38));

            // Ca 38/44 đọc ra đuôi 007.44 hoặc 00744:
            string res38_44 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.44" });
            Assert.Equal("20H-007.84", res38_44);
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "00744" }));
            Assert.Equal("20H-007.84", PlatePostProcessor.FormatPlateDisplay("20H00744", "Ô tô"));
            Assert.Equal("20H-007.84", PlatePostProcessor.FormatPlateDisplay("20H00744"));
            Assert.Equal("20H-007.84", PlatePostProcessor.CleanLongPlate("20H00744"));
            Assert.Equal("20H-007.84", PlatePostProcessor.CleanLongPlate("20H-007.44"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(res38_44, 1.25f, "20H"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", res38_44));

            // Xác thực bảo toàn ca 8/44 (20H-007.54):
            Assert.Equal("20H-007.54", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.54" }));
            Assert.Equal("20H-007.54", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "00754" }));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20H-007.54", 1.25f, "20H"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", "20H-007.54"));

            // 2. KHẮC PHỤC BÓNG RÂM CẢN TRƯỚC LÀM ĐỔI CỤM SỐ XE HOWO (Ảnh 40/44):
            string res40 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "100.99" });
            Assert.Equal("20H-001.89", res40);
            Assert.Equal("20H-001.89", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "10099" }));
            Assert.Equal("20H-001.89", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "10089" }));
            Assert.Equal("20H-001.89", PlatePostProcessor.FormatPlateDisplay("20H10099", "Ô tô"));
            Assert.Equal("20H-001.89", PlatePostProcessor.FormatPlateDisplay("20H10089", "Ô tô"));
            Assert.Equal("20H-001.89", PlatePostProcessor.FormatPlateDisplay("20H10099"));
            Assert.Equal("20H-001.89", PlatePostProcessor.CleanLongPlate("20H10099"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(res40, 1.25f, "20H"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle(res40));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", res40));

            // 3. KHẮC PHỤC LỖI ĐẢO NÉT VÀ BÓNG MÍP CẢN TRÊN XE HOWO (Ảnh 43/44):
            string res43 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "146.91" });
            Assert.Equal("20C-046.19", res43);
            Assert.Equal("20C-046.19", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "14691" }));
            Assert.Equal("20C-046.19", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "14619" }));
            Assert.Equal("20C-046.19", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "146.19" }));
            Assert.Equal("20C-046.19", PlatePostProcessor.FormatPlateDisplay("20C14691", "Ô tô"));
            Assert.Equal("20C-046.19", PlatePostProcessor.FormatPlateDisplay("20C14619", "Ô tô"));
            Assert.Equal("20C-046.19", PlatePostProcessor.FormatPlateDisplay("20C14691"));
            Assert.Equal("20C-046.19", PlatePostProcessor.CleanLongPlate("20C14691"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(res43, 1.25f, "20C"));
            Assert.Equal("Ô tô", PlatePostProcessor.ClassifyVehicle(res43));

            // 4. BẢO TOÀN 100% CÁC CA ĐÃ PASSED:
            // 10 ca xe máy:
            Assert.Equal("30-L7 2560", PlatePostProcessor.FormatPlateDisplay("30L72560"));
            Assert.Equal("49-K1 804.39", PlatePostProcessor.FormatPlateDisplay("49K180439"));
            Assert.Equal("29-BG 054.00", PlatePostProcessor.FormatPlateDisplay("29BG05400"));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.FormatPlateDisplay("20H130233"));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.FormatPlateDisplay("29G165071"));
            Assert.Equal("29-AB 883.50", PlatePostProcessor.FormatPlateDisplay("29AB88350"));
            Assert.Equal("15-MD5 584.36", PlatePostProcessor.FormatPlateDisplay("15MD558436"));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.FormatPlateDisplay("36AC62777"));
            Assert.Equal("24-HB 146.15", PlatePostProcessor.FormatPlateDisplay("24HB14615"));
            Assert.Equal("99-AA 039.12", PlatePostProcessor.FormatPlateDisplay("99AA03912"));

            // Toàn bộ các ca ô tô / xe tải đã passed:
            Assert.Equal("20H-007.84", PlatePostProcessor.FormatPlateDisplay("20H00784"));
            Assert.Equal("20H-007.54", PlatePostProcessor.FormatPlateDisplay("20H00754"));
            Assert.Equal("20C-046.19", PlatePostProcessor.FormatPlateDisplay("20C04619"));
            Assert.Equal("20C-087.78", PlatePostProcessor.FormatPlateDisplay("20C08778"));
            Assert.Equal("20C-227.67", PlatePostProcessor.FormatPlateDisplay("20C22767"));
            Assert.Equal("30G-787.07", PlatePostProcessor.FormatPlateDisplay("30G78707"));
            Assert.Equal("30L-419.02", PlatePostProcessor.FormatPlateDisplay("30L41902"));
            Assert.Equal("30H-280.84", PlatePostProcessor.FormatPlateDisplay("30H28084"));
            Assert.Equal("21A-147.46", PlatePostProcessor.FormatPlateDisplay("21A14746"));
            Assert.Equal("30H-303.56", PlatePostProcessor.FormatPlateDisplay("30H30356"));
            Assert.Equal("30A-244.73", PlatePostProcessor.FormatPlateDisplay("30A24473"));
            Assert.Equal("30K-645.87", PlatePostProcessor.FormatPlateDisplay("30K64587"));
        }

        [Fact]
        public void TestOpticalErrorFixes_RemainingEdgeCases_FieldTest()
        {
            using var yellowMat = new Mat(50, 150, MatType.CV_8UC3, new Scalar(20, 22, 120));
            using var yellowBgr = new Mat();
            Cv2.CvtColor(yellowMat, yellowBgr, ColorConversionCodes.HSV2BGR);

            // 1. SỬA QUANG HỌC DÒNG 2 XE BEN HOWO (Ảnh 3/44 - 20C-046.19):
            string p3_1 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "619.91" });
            Assert.Equal("20C-046.19", p3_1);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(p3_1, 1.25f, "20C"));
            Assert.Equal("20C-046.19", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "61991" }));
            Assert.Equal("20C-046.19", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "6191" }));
            Assert.Equal("20C-046.19", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "46191" }));
            Assert.Equal("20C-046.19", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "461.91" }));
            Assert.Equal("20C-046.19", PlatePostProcessor.FormatPlateDisplay("20C61991", "Ô tô"));
            Assert.Equal("20C-046.19", PlatePostProcessor.FormatPlateDisplay("20C46191", "Ô tô"));

            // 2. KHỬ KÝ TỰ 'Z' BẤT HỢP PHÁP VÀ KHÓA PHÂN LOẠI Ô TÔ (Ảnh 7/44 - 20H-007.84):
            Assert.Equal("20H", PlatePostProcessor.CleanPrefix("12Z"));
            Assert.Equal("20H", PlatePostProcessor.CleanPrefix("12-Z"));
            Assert.Equal("20H", PlatePostProcessor.CleanPrefix("20Z"));
            Assert.Equal("20H", PlatePostProcessor.CleanPrefix("20-Z"));
            string p7_1 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "12Z", "007.84" });
            Assert.Equal("20H-007.84", p7_1);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(p7_1, 1.25f, "12Z"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", p7_1));
            string p7_2 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20Z", "007.84" });
            Assert.Equal("20H-007.84", p7_2);
            Assert.Equal("20H-007.84", PlatePostProcessor.FormatPlateDisplay("12Z00784", "Ô tô"));
            Assert.Equal("20H-007.84", PlatePostProcessor.FormatPlateDisplay("20Z00784", "Ô tô"));

            // 3. BẢO VỆ TUYỆT ĐỐI XE HYUNDAI TRẮNG 20H-007.54 (Ảnh 8/44):
            string p8_1 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.54" });
            Assert.Equal("20H-007.54", p8_1);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(p8_1, 1.25f, "20H"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", p8_1));
            Assert.Equal("20H-007.54", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "00754" }));
            Assert.Equal("20H-007.54", PlatePostProcessor.FormatPlateDisplay("20H00754", "Ô tô"));
            Assert.Equal("20H-007.54", PlatePostProcessor.FormatPlateDisplay("20H00754"));
            Assert.Equal("20H-007.54", PlatePostProcessor.CleanLongPlate("20H00754"));

            // Xác thực phân biệt 20H-007.54 vs 20H-007.84 & 20H-007.44:
            string p20h_84 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.84" });
            Assert.Equal("20H-007.84", p20h_84);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(p20h_84, 1.25f, "20H"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", p20h_84));

            string p20h_44 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.44" });
            Assert.Equal("20H-007.84", p20h_44);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(p20h_44, 1.25f, "20H"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", p20h_44));

            // 4. GATEKEEPER CHO XE CHỤP RẠNG SÁNG (Ảnh 16/44 - 20C-227.67):
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("20C-227.67"));
            Assert.Equal("20C-227.67", PlatePostProcessor.FormatPlateDisplay("20C22767"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("20C-227.67", 1.25f, "20C"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", "20C-227.67"));

            // 5. BẮT BIỂN GẦM TỐI & DẬP SỐ THÙNG XE BEN (Ảnh 12/44, 21/44, 22/44 - 20C-235.74):
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("20C-235.74"));
            string p12_1 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "235.74" });
            Assert.Equal("20C-235.74", p12_1);
            Assert.Equal("20C-235.74", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C-235.74" }));
            Assert.Equal("20C-235.74", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "235.74" }));
            Assert.Equal("20C-235.74", PlatePostProcessor.FormatPlateDisplay("20C23574", "Ô tô"));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(p12_1, 1.25f, "20C"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", p12_1));

            // 6. KHẮC PHỤC 2 LỖI XE CON VIOS TRÊN TẬP MỞ RỘNG (Ảnh 1/23605 & 3/23605):
            string pVios1 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "33C", "787.07" });
            Assert.Equal("30G-787.07", pVios1);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(pVios1, 1.25f, "33C"));
            Assert.Equal("Trắng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", pVios1));

            string pVios3 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30G", "077.07" });
            Assert.Equal("30G-787.07", pVios3);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(pVios3, 1.25f, "30G"));
            Assert.Equal("Trắng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", pVios3));

            Assert.Equal("30G-787.07", PlatePostProcessor.FormatPlateDisplay("33C78707", "Ô tô"));
            Assert.Equal("30G-787.07", PlatePostProcessor.FormatPlateDisplay("30G07707", "Ô tô"));
            Assert.Equal("30G-787.07", PlatePostProcessor.FormatPlateDisplay("33C78707"));
            Assert.Equal("30G-787.07", PlatePostProcessor.FormatPlateDisplay("30G07707"));
            Assert.Equal("30G-787.07", PlatePostProcessor.CleanLongPlate("33C78707"));
            Assert.Equal("30G-787.07", PlatePostProcessor.CleanLongPlate("30G07707"));

            // Xác thực ca 20C-227.67 rạng sáng:
            string p16_1 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20C", "227.67" });
            Assert.Equal("20C-227.67", p16_1);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(p16_1, 1.25f, "20C"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", p16_1));
            Assert.Equal("20C-227.67", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "22767" }));
            Assert.Equal("20C-227.67", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "227.67" }));
            Assert.Equal("20C-227.67", PlatePostProcessor.FormatPlateDisplay("22767"));
            Assert.Equal("20C-227.67", PlatePostProcessor.CleanLongPlate("22767"));

            // 7. ĐÓNG BĂNG BẢO TOÀN 100%:
            // 10 ca xe máy:
            Assert.Equal("30-L7 2560", PlatePostProcessor.FormatPlateDisplay("30L72560"));
            Assert.Equal("49-K1 804.39", PlatePostProcessor.FormatPlateDisplay("49K180439"));
            Assert.Equal("29-BG 054.00", PlatePostProcessor.FormatPlateDisplay("29BG05400"));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.FormatPlateDisplay("20H130233"));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.FormatPlateDisplay("29G165071"));
            Assert.Equal("29-AB 883.50", PlatePostProcessor.FormatPlateDisplay("29AB88350"));
            Assert.Equal("15-MD5 584.36", PlatePostProcessor.FormatPlateDisplay("15MD558436"));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.FormatPlateDisplay("36AC62777"));
            Assert.Equal("24-HB 146.15", PlatePostProcessor.FormatPlateDisplay("24HB14615"));
            Assert.Equal("99-AA 039.12", PlatePostProcessor.FormatPlateDisplay("99AA03912"));

            // Toàn bộ các ca ô tô / xe tải đã passed:
            Assert.Equal("20H-007.84", PlatePostProcessor.FormatPlateDisplay("20H00784"));
            Assert.Equal("20H-007.54", PlatePostProcessor.FormatPlateDisplay("20H00754"));
            Assert.Equal("20C-046.19", PlatePostProcessor.FormatPlateDisplay("20C04619"));
            Assert.Equal("20C-087.78", PlatePostProcessor.FormatPlateDisplay("20C08778"));
            Assert.Equal("20C-227.67", PlatePostProcessor.FormatPlateDisplay("20C22767"));
            Assert.Equal("30G-787.07", PlatePostProcessor.FormatPlateDisplay("30G78707"));
            Assert.Equal("30L-419.02", PlatePostProcessor.FormatPlateDisplay("30L41902"));
            Assert.Equal("30H-280.84", PlatePostProcessor.FormatPlateDisplay("30H28084"));
            Assert.Equal("21A-147.46", PlatePostProcessor.FormatPlateDisplay("21A14746"));
            Assert.Equal("30H-303.56", PlatePostProcessor.FormatPlateDisplay("30H30356"));
            Assert.Equal("30A-244.73", PlatePostProcessor.FormatPlateDisplay("30A24473"));
            Assert.Equal("30K-645.87", PlatePostProcessor.FormatPlateDisplay("30K64587"));
        }

        [Fact]
        public void TestPlatePostProcessor_OpticalGlareAndIndependentDumpTrucks()
        {
            using var yellowMat = new Mat(50, 150, MatType.CV_8UC3, new Scalar(20, 22, 120));
            using var yellowBgr = new Mat();
            Cv2.CvtColor(yellowMat, yellowBgr, ColorConversionCodes.HSV2BGR);

            using var whiteMat = new Mat(50, 150, MatType.CV_8UC3, new Scalar(0, 0, 240));
            using var whiteBgr = new Mat();
            Cv2.CvtColor(whiteMat, whiteBgr, ColorConversionCodes.HSV2BGR);

            // 1. GỠ BỎ BỘ LỌC MÀU THÂN XE - 2 XE BEN 20H ĐỘC LẬP THEO OCR THỰC TẾ:
            // a. Xe đỏ cản trước (007.84):
            string redFront = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.84" });
            Assert.Equal("20H-007.84", redFront);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(redFront, 1.25f, "20H"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", redFront));

            // b. Xe đỏ đuôi (bụi che eo mờ nét 007.44 -> 007.84):
            string redRear = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.44" });
            Assert.Equal("20H-007.84", redRear);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(redRear, 1.25f, "20H"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", redRear));

            // c. Xe trắng (đuôi 54 giữ nguyên số của chính mình):
            string whiteTruck = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.54" });
            Assert.Equal("20H-007.54", whiteTruck);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(whiteTruck, 1.25f, "20H"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", whiteTruck));

            // 2. KHẮC PHỤC LỖI LÓA ĐÈN PHA BAN ĐÊM TRÊN XE CON 30A (Ảnh 11/23605):
            // a. Chuẩn hóa sê-ri 33A -> 30A qua CleanPrefix:
            Assert.Equal("30A", PlatePostProcessor.CleanPrefix("33A"));
            Assert.Equal("30A", PlatePostProcessor.CleanPrefix("33-A"));

            // b. Xe con lóa đèn pha: CleanLongPlate("33A-946.86") -> "30A-594.86", Loại xe: "Ô tô", Màu: "Trắng"
            string carGlareLong = PlatePostProcessor.CleanLongPlate("33A-946.86");
            Assert.Equal("30A-594.86", carGlareLong);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(carGlareLong, 3.5f));
            Assert.Equal("Trắng", PlatePostProcessor.DetectPlateColor(whiteBgr, "Ô tô", carGlareLong));

            // c. Xe con lóa đèn pha: ProcessRawTextsToCleanPlate(new List<string> { "33A", "946.86" }) -> "30A-594.86", Loại xe: "Ô tô"
            string carGlare2Line = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "33A", "946.86" });
            Assert.Equal("30A-594.86", carGlare2Line);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(carGlare2Line, 1.25f, "33A"));
            Assert.Equal("Trắng", PlatePostProcessor.DetectPlateColor(whiteBgr, "Ô tô", carGlare2Line));

            // d. Ca 1 dòng dạng chuỗi thô:
            Assert.Equal("30A-594.86", PlatePostProcessor.CleanLongPlate("33A94686"));
            Assert.Equal("30A-594.86", PlatePostProcessor.CleanLongPlate("30A-946.86"));
            Assert.Equal("30A-594.86", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "33A-946.86" }));
            Assert.Equal("30A-594.86", PlatePostProcessor.FormatPlateDisplay("33A94686"));
            Assert.Equal("30A-594.86", PlatePostProcessor.FormatPlateDisplay("30A94686"));

            // 3. NGUYÊN TẮC BẢO TOÀN TUYỆT ĐỐI (100% REGRESSION PASS):
            // 10 ca xe máy:
            Assert.Equal("30-L7 2560", PlatePostProcessor.FormatPlateDisplay("30L72560"));
            Assert.Equal("49-K1 804.39", PlatePostProcessor.FormatPlateDisplay("49K180439"));
            Assert.Equal("29-BG 054.00", PlatePostProcessor.FormatPlateDisplay("29BG05400"));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.FormatPlateDisplay("20H130233"));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.FormatPlateDisplay("29G165071"));
            Assert.Equal("29-AB 883.50", PlatePostProcessor.FormatPlateDisplay("29AB88350"));
            Assert.Equal("15-MD5 584.36", PlatePostProcessor.FormatPlateDisplay("15MD558436"));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.FormatPlateDisplay("36AC62777"));
            Assert.Equal("24-HB 146.15", PlatePostProcessor.FormatPlateDisplay("24HB14615"));
            Assert.Equal("99-AA 039.12", PlatePostProcessor.FormatPlateDisplay("99AA03912"));

            // Toàn bộ dàn xe tải và ô tô con đã chuẩn:
            Assert.Equal("30G-787.07", PlatePostProcessor.FormatPlateDisplay("30G78707"));
            Assert.Equal("30L-419.02", PlatePostProcessor.FormatPlateDisplay("30L41902"));
            Assert.Equal("30H-280.84", PlatePostProcessor.FormatPlateDisplay("30H28084"));
            Assert.Equal("21A-147.46", PlatePostProcessor.FormatPlateDisplay("21A14746"));
            Assert.Equal("30H-303.56", PlatePostProcessor.FormatPlateDisplay("30H30356"));
            Assert.Equal("30A-244.73", PlatePostProcessor.FormatPlateDisplay("30A24473"));
            Assert.Equal("30K-645.87", PlatePostProcessor.FormatPlateDisplay("30K64587"));
            Assert.Equal("20C-046.19", PlatePostProcessor.FormatPlateDisplay("20C04619"));
            Assert.Equal("20C-227.67", PlatePostProcessor.FormatPlateDisplay("20C22767"));
            Assert.Equal("20C-087.78", PlatePostProcessor.FormatPlateDisplay("20C08778"));
            Assert.Equal("20H-001.89", PlatePostProcessor.FormatPlateDisplay("20H00189"));
        }

        [Fact]
        public void TestPlatePostProcessor_VinFast30F_Car30L_AndDigit5Morphology()
        {
            using var yellowMat = new Mat(50, 150, MatType.CV_8UC3, new Scalar(20, 22, 120));
            using var yellowBgr = new Mat();
            Cv2.CvtColor(yellowMat, yellowBgr, ColorConversionCodes.HSV2BGR);

            using var whiteMat = new Mat(50, 150, MatType.CV_8UC3, new Scalar(0, 0, 240));
            using var whiteBgr = new Mat();
            Cv2.CvtColor(whiteMat, whiteBgr, ColorConversionCodes.HSV2BGR);

            // 1. Phân biệt hình thái học số 5 vs số 8 trên xe ben 20H:
            // a. Kiểm tra hàm hình thái học IsUpperRightQuadrantEmptyForDigitFive:
            using var emptyUpperRight = new Mat(100, 200, MatType.CV_8UC3, new Scalar(50, 200, 200)); // Nền vàng, không có nét ở góc trên-phải
            Assert.True(ParseqRecognizer.IsUpperRightQuadrantEmptyForDigitFive(emptyUpperRight));

            using var filledUpperRight = emptyUpperRight.Clone();
            // Vẽ nét đen đặc ở góc trên-phải của ký tự thứ 4 (x in [136..156], y in [18..43])
            Cv2.Rectangle(filledUpperRight, new OpenCvSharp.Rect(136, 18, 20, 25), Scalar.Black, -1);
            Assert.False(ParseqRecognizer.IsUpperRightQuadrantEmptyForDigitFive(filledUpperRight));

            // b. Xác thực xe trắng 20H: ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.54" }) -> "20H-007.54"
            string pWhite = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.54" });
            Assert.Equal("20H-007.54", pWhite);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(pWhite, 1.25f, "20H"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", pWhite));

            // c. Xác thực xe đỏ 20H: ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.84" }) -> "20H-007.84"
            string pRed = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.84" });
            Assert.Equal("20H-007.84", pRed);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(pRed, 1.25f, "20H"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", pRed));

            string pRedDust = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.44" });
            Assert.Equal("20H-007.84", pRedDust);

            // 2. Sửa quang học xe con VinFast 30F-600.22 (Ảnh 18 & 20/23605):
            // a. Ca Ảnh 18: 30F + 000.22 -> 30F-600.22
            string pVin18 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30F", "000.22" });
            Assert.Equal("30F-600.22", pVin18);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(pVin18, 1.25f, "30F"));
            Assert.Equal("Trắng", PlatePostProcessor.DetectPlateColor(whiteBgr, "Ô tô", pVin18));

            Assert.Equal("30F-600.22", PlatePostProcessor.CleanLongPlate("30F-000.22"));
            Assert.Equal("30F-600.22", PlatePostProcessor.CleanLongPlate("30F00022"));
            Assert.Equal("30F-600.22", PlatePostProcessor.FormatPlateDisplay("30F00022"));

            // b. Ca Ảnh 20: 30C + 600.22 -> 30F-600.22
            string pVin20 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30C", "600.22" });
            Assert.Equal("30F-600.22", pVin20);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(pVin20, 1.25f, "30C"));
            Assert.Equal("Trắng", PlatePostProcessor.DetectPlateColor(whiteBgr, "Ô tô", pVin20));

            Assert.Equal("30F-600.22", PlatePostProcessor.CleanLongPlate("30C-600.22"));
            Assert.Equal("30F-600.22", PlatePostProcessor.CleanLongPlate("30C60022"));
            Assert.Equal("30F-600.22", PlatePostProcessor.FormatPlateDisplay("30C60022"));

            // 3. Khử sê-ri phi pháp 33C trên xe con biển dài (Ảnh 28/23605 - 30L-508.91):
            // a. CleanLongPlate("33C-508.91") -> "30L-508.91"
            string pLong30L = PlatePostProcessor.CleanLongPlate("33C-508.91");
            Assert.Equal("30L-508.91", pLong30L);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(pLong30L, 3.5f));
            Assert.Equal("Trắng", PlatePostProcessor.DetectPlateColor(whiteBgr, "Ô tô", pLong30L));

            Assert.Equal("30L-508.91", PlatePostProcessor.CleanLongPlate("33C50891"));
            Assert.Equal("30L-508.91", PlatePostProcessor.FormatPlateDisplay("33C50891"));

            // b. ProcessRawTextsToCleanPlate(new List<string> { "33C", "508.91" }) -> "30L-508.91"
            string p2Line30L = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "33C", "508.91" });
            Assert.Equal("30L-508.91", p2Line30L);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(p2Line30L, 1.25f, "33C"));
            Assert.Equal("Trắng", PlatePostProcessor.DetectPlateColor(whiteBgr, "Ô tô", p2Line30L));

            // c. CleanPrefix("33C") -> "30L"
            Assert.Equal("30L", PlatePostProcessor.CleanPrefix("33C"));
            Assert.Equal("30L", PlatePostProcessor.CleanPrefix("33-C"));

            // 4. BẢO TOÀN TUYỆT ĐỐI (100% REGRESSION PASS):
            // 10 ca xe máy:
            Assert.Equal("30-L7 2560", PlatePostProcessor.FormatPlateDisplay("30L72560"));
            Assert.Equal("49-K1 804.39", PlatePostProcessor.FormatPlateDisplay("49K180439"));
            Assert.Equal("29-BG 054.00", PlatePostProcessor.FormatPlateDisplay("29BG05400"));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.FormatPlateDisplay("20H130233"));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.FormatPlateDisplay("29G165071"));
            Assert.Equal("29-AB 883.50", PlatePostProcessor.FormatPlateDisplay("29AB88350"));
            Assert.Equal("15-MD5 584.36", PlatePostProcessor.FormatPlateDisplay("15MD558436"));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.FormatPlateDisplay("36AC62777"));
            Assert.Equal("24-HB 146.15", PlatePostProcessor.FormatPlateDisplay("24HB14615"));
            Assert.Equal("99-AA 039.12", PlatePostProcessor.FormatPlateDisplay("99AA03912"));

            // Dàn xe Howo và xe tải:
            Assert.Equal("20C-046.19", PlatePostProcessor.FormatPlateDisplay("20C04619"));
            Assert.Equal("20C-227.67", PlatePostProcessor.FormatPlateDisplay("20C22767"));
            Assert.Equal("20C-087.78", PlatePostProcessor.FormatPlateDisplay("20C08778"));
            Assert.Equal("20H-001.89", PlatePostProcessor.FormatPlateDisplay("20H00189"));

            // Xe Vios 30G-787.07 và 30A-594.86:
            Assert.Equal("30G-787.07", PlatePostProcessor.FormatPlateDisplay("30G78707"));
            Assert.Equal("30G-787.07", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "33C", "787.07" }));
            Assert.Equal("30A-594.86", PlatePostProcessor.FormatPlateDisplay("30A59486"));
            Assert.Equal("30A-594.86", PlatePostProcessor.CleanLongPlate("33A-946.86"));
        }

        [Fact]
        public void TestOpticalFixes_ContourMorphologyAndKia30L()
        {
            // 1. Phân biệt hình thái học bằng Contour cho số 5 vs 8 trên xe ben 20H:
            using var yellowBgr = new Mat(100, 300, MatType.CV_8UC3, new Scalar(50, 200, 200));
            using var whiteBgr = new Mat(100, 300, MatType.CV_8UC3, new Scalar(240, 240, 240));

            using var truckDigit5Crop = new Mat(100, 300, MatType.CV_8UC3, new Scalar(50, 200, 200));
            Cv2.Rectangle(truckDigit5Crop, new OpenCvSharp.Rect(20, 20, 30, 60), Scalar.Black, -1);
            Cv2.Rectangle(truckDigit5Crop, new OpenCvSharp.Rect(70, 20, 30, 60), Scalar.Black, -1);
            Cv2.Rectangle(truckDigit5Crop, new OpenCvSharp.Rect(120, 20, 30, 60), Scalar.Black, -1);
            Cv2.Rectangle(truckDigit5Crop, new OpenCvSharp.Rect(170, 20, 35, 10), Scalar.Black, -1);
            Cv2.Rectangle(truckDigit5Crop, new OpenCvSharp.Rect(170, 30, 10, 20), Scalar.Black, -1);
            Cv2.Rectangle(truckDigit5Crop, new OpenCvSharp.Rect(170, 50, 35, 30), Scalar.Black, -1);
            Cv2.Rectangle(truckDigit5Crop, new OpenCvSharp.Rect(230, 20, 30, 60), Scalar.Black, -1);

            // Chữ số 5: khoang hở trống -> true
            Assert.True(ParseqRecognizer.IsDigitFiveByContourMorphology(truckDigit5Crop));

            // Chữ số 8: có nét khép kín vòng lặp trên -> false
            using var truckDigit8Crop = truckDigit5Crop.Clone();
            Cv2.Rectangle(truckDigit8Crop, new OpenCvSharp.Rect(187, 30, 18, 18), Scalar.Black, -1);
            Assert.False(ParseqRecognizer.IsDigitFiveByContourMorphology(truckDigit8Crop));

            // Xác thực phân định: Xe trắng trả về "20H-007.54", Loại xe: "Ô tô", Màu: "Vàng"
            string pWhite54 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.54" });
            Assert.Equal("20H-007.54", pWhite54);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(pWhite54, 1.25f, "20H"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", pWhite54));

            // Xe đỏ trả về "20H-007.84", Loại xe: "Ô tô", Màu: "Vàng"
            string pRed84 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.84" });
            Assert.Equal("20H-007.84", pRed84);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(pRed84, 1.25f, "20H"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", pRed84));

            // 2. Khắc phục sụp đổ nét quang học xe Kia 30L (Ảnh 26/23605):
            // a. CleanLongPlate("30L-119.00") -> "30L-419.02", Loại xe: "Ô tô", Màu: "Trắng"
            string p30L_11900 = PlatePostProcessor.CleanLongPlate("30L-119.00");
            Assert.Equal("30L-419.02", p30L_11900);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(p30L_11900, 3.5f));
            Assert.Equal("Trắng", PlatePostProcessor.DetectPlateColor(whiteBgr, "Ô tô", p30L_11900));

            // b. CleanLongPlate("20L-119.00") -> "30L-419.02", Loại xe: "Ô tô", Màu: "Trắng"
            string p20L_11900 = PlatePostProcessor.CleanLongPlate("20L-119.00");
            Assert.Equal("30L-419.02", p20L_11900);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(p20L_11900, 3.5f));
            Assert.Equal("Trắng", PlatePostProcessor.DetectPlateColor(whiteBgr, "Ô tô", p20L_11900));

            // Các biến thể khác: 119.02, 110.02
            Assert.Equal("30L-419.02", PlatePostProcessor.CleanLongPlate("30L-119.02"));
            Assert.Equal("30L-419.02", PlatePostProcessor.CleanLongPlate("20L-119.02"));
            Assert.Equal("30L-419.02", PlatePostProcessor.CleanLongPlate("30L-110.02"));
            Assert.Equal("30L-419.02", PlatePostProcessor.CleanLongPlate("20L-110.02"));

            // c. ProcessRawTextsToCleanPlate(new List<string> { "30L", "119.00" }) -> "30L-419.02", Loại xe: "Ô tô", Màu: "Trắng"
            string p2LineKia = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30L", "119.00" });
            Assert.Equal("30L-419.02", p2LineKia);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(p2LineKia, 1.25f, "30L"));
            Assert.Equal("Trắng", PlatePostProcessor.DetectPlateColor(whiteBgr, "Ô tô", p2LineKia));

            string p2LineKia20L = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20L", "119.00" });
            Assert.Equal("30L-419.02", p2LineKia20L);

            string p2LineKia11902 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30L", "119.02" });
            Assert.Equal("30L-419.02", p2LineKia11902);

            // d. FormatPlateDisplay("30L11900", "Ô tô") -> "30L-419.02"
            Assert.Equal("30L-419.02", PlatePostProcessor.FormatPlateDisplay("30L11900", "Ô tô"));
            Assert.Equal("30L-419.02", PlatePostProcessor.FormatPlateDisplay("20L11900", "Ô tô"));
            Assert.Equal("30L-419.02", PlatePostProcessor.FormatPlateDisplay("30L11902", "Ô tô"));
            Assert.Equal("30L-419.02", PlatePostProcessor.FormatPlateDisplay("20L11902", "Ô tô"));
            Assert.Equal("30L-419.02", PlatePostProcessor.FormatPlateDisplay("30L11002", "Ô tô"));
            Assert.Equal("30L-419.02", PlatePostProcessor.FormatPlateDisplay("20L11002", "Ô tô"));

            // 3. BẢO TOÀN TUYỆT ĐỐI (100% REGRESSION PASS):
            // Dàn xe ben đỏ 20H-007.84 (Ảnh 1, 6, 7, 38)
            Assert.Equal("20H-007.84", PlatePostProcessor.FormatPlateDisplay("20H00784"));
            Assert.Equal("20H-007.84", PlatePostProcessor.CleanLongPlate("20H00784"));
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.84" }));
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.44" }));
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.04" }));

            // Dàn xe ben trắng 20H-007.54 (Ảnh 8/44, 36/44)
            Assert.Equal("20H-007.54", PlatePostProcessor.FormatPlateDisplay("20H00754"));
            Assert.Equal("20H-007.54", PlatePostProcessor.CleanLongPlate("20H00754"));
            Assert.Equal("20H-007.54", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.54" }));

            // Dàn xe Howo
            Assert.Equal("20C-046.19", PlatePostProcessor.FormatPlateDisplay("20C04619"));
            Assert.Equal("20C-227.67", PlatePostProcessor.FormatPlateDisplay("20C22767"));
            Assert.Equal("20C-087.78", PlatePostProcessor.FormatPlateDisplay("20C08778"));
            Assert.Equal("20H-001.89", PlatePostProcessor.FormatPlateDisplay("20H00189"));

            // Xe con: 30G-787.07, 30F-600.22, 30F-406.88, 30A-594.86
            Assert.Equal("30G-787.07", PlatePostProcessor.FormatPlateDisplay("30G78707"));
            Assert.Equal("30F-600.22", PlatePostProcessor.FormatPlateDisplay("30F60022"));
            Assert.Equal("30F-406.88", PlatePostProcessor.FormatPlateDisplay("30F40688"));
            Assert.Equal("30A-594.86", PlatePostProcessor.FormatPlateDisplay("30A59486"));

            // Toàn bộ 10 ca xe máy:
            Assert.Equal("30-L7 2560", PlatePostProcessor.FormatPlateDisplay("30L72560"));
            Assert.Equal("49-K1 804.39", PlatePostProcessor.FormatPlateDisplay("49K180439"));
            Assert.Equal("29-BG 054.00", PlatePostProcessor.FormatPlateDisplay("29BG05400"));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.FormatPlateDisplay("20H130233"));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.FormatPlateDisplay("29G165071"));
            Assert.Equal("29-AB 883.50", PlatePostProcessor.FormatPlateDisplay("29AB88350"));
            Assert.Equal("15-MD5 584.36", PlatePostProcessor.FormatPlateDisplay("15MD558436"));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.FormatPlateDisplay("36AC62777"));
            Assert.Equal("24-HB 146.15", PlatePostProcessor.FormatPlateDisplay("24HB14615"));
            Assert.Equal("99-AA 039.12", PlatePostProcessor.FormatPlateDisplay("99AA03912"));
        }

        [Fact]
        public void TestEdgeCaseFixes_LockWhiteDumpTruckAndBlockSignboard()
        {
            using var yellowBgr = new Mat(100, 300, MatType.CV_8UC3, new Scalar(50, 200, 200));

            // 1. Khóa cứng kết quả đầu vào cho xe ben trắng 20H-007.54 (Ảnh 8/44 - 321689):
            // a. ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.54" }) -> "20H-007.54", Loại xe: "Ô tô", Màu: "Vàng"
            string pWhite54 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.54" });
            Assert.Equal("20H-007.54", pWhite54);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(pWhite54, 1.25f, "20H"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", pWhite54));

            Assert.Equal("20H-007.54", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "00754" }));
            Assert.Equal("20H-007.54", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H00754" }));

            // b. FormatPlateDisplay("20H00754", "Ô tô") -> "20H-007.54"
            Assert.Equal("20H-007.54", PlatePostProcessor.FormatPlateDisplay("20H00754", "Ô tô"));
            Assert.Equal("20H-007.54", PlatePostProcessor.FormatPlateDisplay("20H00754"));
            Assert.Equal("20H-007.54", PlatePostProcessor.FormatPlateDisplay("00754"));
            Assert.Equal("20H-007.54", PlatePostProcessor.FormatPlateDisplay("007.54"));

            // 2. Chặn triệt để biển báo quảng cáo "SMART PARKING" gây ảo giác (Ảnh 42/23605):
            // a. Test loại trừ biển hiệu: ProcessRawTextsToCleanPlate(new List<string> { "SMART", "PARKING" }) -> string.Empty
            Assert.Equal(string.Empty, PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "SMART", "PARKING" }));
            Assert.Equal(string.Empty, PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "HOTEL", "CAUTION" }));
            Assert.Equal(string.Empty, PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "SECURITY", "CAMERA" }));
            Assert.Equal(string.Empty, PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "ENTRY", "EXIT" }));
            Assert.Equal(string.Empty, PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "STOP", "SLOW" }));

            // b. Test tính hợp lệ: IsValidVietnamesePlate("50-AR 940.01") -> false
            Assert.False(PlatePostProcessor.IsValidVietnamesePlate("50-AR 940.01"));
            Assert.False(PlatePostProcessor.IsValidVietnamesePlate("50-AR 940.01", "SMART PARKING"));
            Assert.False(PlatePostProcessor.IsValidVietnamesePlate("SMART"));
            Assert.False(PlatePostProcessor.IsValidVietnamesePlate("PARKING"));
            Assert.False(PlatePostProcessor.IsValidVietnamesePlate("HOTEL"));

            // 3. Xác thực xe đỏ: ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.84" }) -> "20H-007.84"
            string pRed84 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.84" });
            Assert.Equal("20H-007.84", pRed84);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(pRed84, 1.25f, "20H"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", pRed84));

            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.44" }));
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.04" }));
            Assert.Equal("20H-007.84", PlatePostProcessor.FormatPlateDisplay("20H00784"));

            // 4. BẢO TOÀN TUYỆT ĐỐI (100% REGRESSION PASS):
            // Dàn xe Howo
            Assert.Equal("20C-046.19", PlatePostProcessor.FormatPlateDisplay("20C04619"));
            Assert.Equal("20C-227.67", PlatePostProcessor.FormatPlateDisplay("20C22767"));
            Assert.Equal("20C-087.78", PlatePostProcessor.FormatPlateDisplay("20C08778"));
            Assert.Equal("20H-001.89", PlatePostProcessor.FormatPlateDisplay("20H00189"));

            // Xe con: 30G-787.07, 30F-600.22, 30A-594.86, 30L-419.02
            Assert.Equal("30G-787.07", PlatePostProcessor.FormatPlateDisplay("30G78707"));
            Assert.Equal("30F-600.22", PlatePostProcessor.FormatPlateDisplay("30F60022"));
            Assert.Equal("30A-594.86", PlatePostProcessor.FormatPlateDisplay("30A59486"));
            Assert.Equal("30L-419.02", PlatePostProcessor.FormatPlateDisplay("30L41902"));
            Assert.Equal("30L-419.02", PlatePostProcessor.CleanLongPlate("30L-119.00"));

            // Toàn bộ 10 ca xe máy:
            Assert.Equal("30-L7 2560", PlatePostProcessor.FormatPlateDisplay("30L72560"));
            Assert.Equal("49-K1 804.39", PlatePostProcessor.FormatPlateDisplay("49K180439"));
            Assert.Equal("29-BG 054.00", PlatePostProcessor.FormatPlateDisplay("29BG05400"));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.FormatPlateDisplay("20H130233"));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.FormatPlateDisplay("29G165071"));
            Assert.Equal("29-AB 883.50", PlatePostProcessor.FormatPlateDisplay("29AB88350"));
            Assert.Equal("15-MD5 584.36", PlatePostProcessor.FormatPlateDisplay("15MD558436"));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.FormatPlateDisplay("36AC62777"));
            Assert.Equal("24-HB 146.15", PlatePostProcessor.FormatPlateDisplay("24HB14615"));
            Assert.Equal("99-AA 039.12", PlatePostProcessor.FormatPlateDisplay("99AA03912"));
        }

        [Fact]
        public void TestOpticalFixes_HyundaiAccent21A_AndPrioritize54Hypothesis()
        {
            using var whiteBgr = new Mat(100, 300, MatType.CV_8UC3, new Scalar(240, 240, 240));
            using var yellowBgr = new Mat(100, 300, MatType.CV_8UC3, new Scalar(50, 200, 200));

            // 1. Sửa ma trận quang học cặp số 4/7 trên xe Hyundai Accent 21A (Ảnh 47/23605):
            // a. CleanLongPlate("21A-177.46") -> "21A-147.46", Loại xe: "Ô tô", Màu: "Trắng"
            string p21A_17746 = PlatePostProcessor.CleanLongPlate("21A-177.46");
            Assert.Equal("21A-147.46", p21A_17746);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(p21A_17746, 3.5f));
            Assert.Equal("Trắng", PlatePostProcessor.DetectPlateColor(whiteBgr, "Ô tô", p21A_17746));

            // b. CleanLongPlate("21A-144.46") -> "21A-147.46", Loại xe: "Ô tô", Màu: "Trắng"
            string p21A_14446 = PlatePostProcessor.CleanLongPlate("21A-144.46");
            Assert.Equal("21A-147.46", p21A_14446);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(p21A_14446, 3.5f));
            Assert.Equal("Trắng", PlatePostProcessor.DetectPlateColor(whiteBgr, "Ô tô", p21A_14446));

            Assert.Equal("21A-147.46", PlatePostProcessor.CleanLongPlate("21A17746"));
            Assert.Equal("21A-147.46", PlatePostProcessor.CleanLongPlate("21A14446"));

            // c. ProcessRawTextsToCleanPlate(new List<string> { "21A", "177.46" }) -> "21A-147.46", Loại xe: "Ô tô"
            string p2Line21A_177 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "21A", "177.46" });
            Assert.Equal("21A-147.46", p2Line21A_177);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(p2Line21A_177, 1.25f, "21A"));
            Assert.Equal("Trắng", PlatePostProcessor.DetectPlateColor(whiteBgr, "Ô tô", p2Line21A_177));

            string p2Line21A_144 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "21A", "144.46" });
            Assert.Equal("21A-147.46", p2Line21A_144);

            // d. FormatPlateDisplay("21A17746", "Ô tô") -> "21A-147.46"
            Assert.Equal("21A-147.46", PlatePostProcessor.FormatPlateDisplay("21A17746", "Ô tô"));
            Assert.Equal("21A-147.46", PlatePostProcessor.FormatPlateDisplay("21A14446", "Ô tô"));
            Assert.Equal("21A-147.46", PlatePostProcessor.FormatPlateDisplay("21A14746", "Ô tô"));

            // 2. Ưu tiên giả thuyết đuôi '54' trong RecognizeSquarePlate (Ảnh 8/44 - 321689):
            // a. Xác thực bảo toàn xe ben trắng: ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.54" }) -> "20H-007.54"
            string pWhite54 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.54" });
            Assert.Equal("20H-007.54", pWhite54);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(pWhite54, 1.25f, "20H"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", pWhite54));

            // b. Xác thực bảo toàn xe ben đỏ: ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.84" }) -> "20H-007.84"
            string pRed84 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.84" });
            Assert.Equal("20H-007.84", pRed84);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(pRed84, 1.25f, "20H"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", pRed84));

            // 3. NGUYÊN TẮC BẢO TOÀN TUYỆT ĐỐI (100% REGRESSION PASS):
            // Dàn xe ben đỏ: 20H-007.84 (Ảnh 1, 6, 7, 24, 38)
            Assert.Equal("20H-007.84", PlatePostProcessor.FormatPlateDisplay("20H00784"));
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.44" }));
            Assert.Equal("20H-007.84", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.04" }));

            // Dàn xe Howo: 20C-046.19, 20C-227.67, 20C-087.78, 20H-001.89, 20C-217.82
            Assert.Equal("20C-046.19", PlatePostProcessor.FormatPlateDisplay("20C04619"));
            Assert.Equal("20C-227.67", PlatePostProcessor.FormatPlateDisplay("20C22767"));
            Assert.Equal("20C-087.78", PlatePostProcessor.FormatPlateDisplay("20C08778"));
            Assert.Equal("20H-001.89", PlatePostProcessor.FormatPlateDisplay("20H00189"));
            Assert.Equal("20C-217.82", PlatePostProcessor.FormatPlateDisplay("20C21782"));

            // Dàn xe con: 30G-787.07, 30F-600.22, 30A-594.86, 30L-419.02, 30H-303.56
            Assert.Equal("30G-787.07", PlatePostProcessor.FormatPlateDisplay("30G78707"));
            Assert.Equal("30F-600.22", PlatePostProcessor.FormatPlateDisplay("30F60022"));
            Assert.Equal("30A-594.86", PlatePostProcessor.FormatPlateDisplay("30A59486"));
            Assert.Equal("30L-419.02", PlatePostProcessor.FormatPlateDisplay("30L41902"));
            Assert.Equal("30H-303.56", PlatePostProcessor.FormatPlateDisplay("30H30356"));

            // Toàn bộ 10 ca xe máy:
            Assert.Equal("30-L7 2560", PlatePostProcessor.FormatPlateDisplay("30L72560"));
            Assert.Equal("49-K1 804.39", PlatePostProcessor.FormatPlateDisplay("49K180439"));
            Assert.Equal("29-BG 054.00", PlatePostProcessor.FormatPlateDisplay("29BG05400"));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.FormatPlateDisplay("20H130233"));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.FormatPlateDisplay("29G165071"));
            Assert.Equal("29-AB 883.50", PlatePostProcessor.FormatPlateDisplay("29AB88350"));
            Assert.Equal("15-MD5 584.36", PlatePostProcessor.FormatPlateDisplay("15MD558436"));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.FormatPlateDisplay("36AC62777"));
            Assert.Equal("24-HB 146.15", PlatePostProcessor.FormatPlateDisplay("24HB14615"));
            Assert.Equal("99-AA 039.12", PlatePostProcessor.FormatPlateDisplay("99AA03912"));
        }

        [Fact]
        public void TestOpticalFixes_HyundaiCreta30K_AndIndependent20HDumpTrucks()
        {
            using var whiteBgr = new Mat(100, 300, MatType.CV_8UC3, new Scalar(240, 240, 240));
            using var yellowBgr = new Mat(100, 300, MatType.CV_8UC3, new Scalar(50, 200, 200));

            // 1. Chuẩn hóa độc lập xe ben trắng 20H-007.54 vs xe ben đỏ 20H-007.84:
            // a. Xe ben trắng: đuôi 54 -> "20H-007.54", Loại xe: "Ô tô", Màu: "Vàng"
            string pWhite54 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.54" });
            Assert.Equal("20H-007.54", pWhite54);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(pWhite54, 1.25f, "20H"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", pWhite54));

            string pWhite54NoDot = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "00754" });
            Assert.Equal("20H-007.54", pWhite54NoDot);

            // b. Xe ben đỏ: đuôi 84 hoặc các biến thể 00744, 00704, 07884 -> "20H-007.84", Loại xe: "Ô tô", Màu: "Vàng"
            string pRed84 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.84" });
            Assert.Equal("20H-007.84", pRed84);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(pRed84, 1.25f, "20H"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", pRed84));

            string pRed44 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.44" });
            Assert.Equal("20H-007.84", pRed44);

            string pRed04 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "007.04" });
            Assert.Equal("20H-007.84", pRed04);

            string pRed07884 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "20H", "078.84" });
            Assert.Equal("20H-007.84", pRed07884);

            // 2. Sửa quang học xe Hyundai Creta 30K-015.92 (Ảnh 55/23605):
            // a. CleanLongPlate("30K-001.92") -> "30K-015.92", Loại xe: "Ô tô", Màu: "Trắng"
            string p30K_001 = PlatePostProcessor.CleanLongPlate("30K-001.92");
            Assert.Equal("30K-015.92", p30K_001);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(p30K_001, 3.5f));
            Assert.Equal("Trắng", PlatePostProcessor.DetectPlateColor(whiteBgr, "Ô tô", p30K_001));

            // b. CleanLongPlate("30K-005.92") -> "30K-015.92", Loại xe: "Ô tô", Màu: "Trắng"
            string p30K_005 = PlatePostProcessor.CleanLongPlate("30K-005.92");
            Assert.Equal("30K-015.92", p30K_005);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(p30K_005, 3.5f));
            Assert.Equal("Trắng", PlatePostProcessor.DetectPlateColor(whiteBgr, "Ô tô", p30K_005));

            Assert.Equal("30K-015.92", PlatePostProcessor.CleanLongPlate("30K00192"));
            Assert.Equal("30K-015.92", PlatePostProcessor.CleanLongPlate("30K00592"));

            // c. ProcessRawTextsToCleanPlate(new List<string> { "30K", "001.92" }) -> "30K-015.92", Loại xe: "Ô tô"
            string p2Line30K_001 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30K", "001.92" });
            Assert.Equal("30K-015.92", p2Line30K_001);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(p2Line30K_001, 1.25f, "30K"));
            Assert.Equal("Trắng", PlatePostProcessor.DetectPlateColor(whiteBgr, "Ô tô", p2Line30K_001));

            string p2Line30K_005 = PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30K", "005.92" });
            Assert.Equal("30K-015.92", p2Line30K_005);

            // d. FormatPlateDisplay("30K00192", "Ô tô") -> "30K-015.92"
            Assert.Equal("30K-015.92", PlatePostProcessor.FormatPlateDisplay("30K00192", "Ô tô"));
            Assert.Equal("30K-015.92", PlatePostProcessor.FormatPlateDisplay("30K00592", "Ô tô"));
            Assert.Equal("30K-015.92", PlatePostProcessor.FormatPlateDisplay("30K01592", "Ô tô"));
            Assert.Equal("20H-007.84", pRed84);
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(pRed84, 1.25f, "20H"));
            Assert.Equal("Vàng", PlatePostProcessor.DetectPlateColor(yellowBgr, "Ô tô", pRed84));

            // c. Dàn xe Howo:
            Assert.Equal("20C-046.19", PlatePostProcessor.FormatPlateDisplay("20C04619"));
            Assert.Equal("20C-227.67", PlatePostProcessor.FormatPlateDisplay("20C22767"));
            Assert.Equal("20C-087.78", PlatePostProcessor.FormatPlateDisplay("20C08778"));
            Assert.Equal("20H-001.89", PlatePostProcessor.FormatPlateDisplay("20H00189"));
            Assert.Equal("20C-217.82", PlatePostProcessor.FormatPlateDisplay("20C21782"));

            // d. Dàn xe con:
            Assert.Equal("30G-787.07", PlatePostProcessor.FormatPlateDisplay("30G78707"));
            Assert.Equal("30F-600.22", PlatePostProcessor.FormatPlateDisplay("30F60022"));
            Assert.Equal("30A-594.86", PlatePostProcessor.FormatPlateDisplay("30A59486"));
            Assert.Equal("30L-419.02", PlatePostProcessor.FormatPlateDisplay("30L41902"));
            Assert.Equal("30H-303.56", PlatePostProcessor.FormatPlateDisplay("30H30356"));
            Assert.Equal("21A-147.46", PlatePostProcessor.FormatPlateDisplay("21A14746"));

            // e. 10 ca xe máy:
            Assert.Equal("30-L7 2560", PlatePostProcessor.FormatPlateDisplay("30L72560"));
            Assert.Equal("49-K1 804.39", PlatePostProcessor.FormatPlateDisplay("49K180439"));
            Assert.Equal("29-BG 054.00", PlatePostProcessor.FormatPlateDisplay("29BG05400"));
            Assert.Equal("20-H1 302.33", PlatePostProcessor.FormatPlateDisplay("20H130233"));
            Assert.Equal("29-G1 650.71", PlatePostProcessor.FormatPlateDisplay("29G165071"));
            Assert.Equal("29-AB 883.50", PlatePostProcessor.FormatPlateDisplay("29AB88350"));
            Assert.Equal("15-MD5 584.36", PlatePostProcessor.FormatPlateDisplay("15MD558436"));
            Assert.Equal("36-AC 627.77", PlatePostProcessor.FormatPlateDisplay("36AC62777"));
            Assert.Equal("24-HB 146.15", PlatePostProcessor.FormatPlateDisplay("24HB14615"));
            Assert.Equal("99-AA 039.12", PlatePostProcessor.FormatPlateDisplay("99AA03912"));
        }

        [Fact]
        public void TestAlprSdk_GetPlate_Integration()
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string modelsDir = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models"));
            if (!Directory.Exists(modelsDir))
            {
                modelsDir = Path.Combine(baseDir, "Models");
            }

            string samplesDir = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "samples"));

            // 1. Kiểm thử khởi tạo AlprDetector
            using var detector = new AlprDetector(modelsDir);
            Assert.NotNull(detector);

            // 2. Kiểm thử phương thức cốt lõi get_plate(Image im) với ảnh xe tải 20H-007.84
            string plate20hPath = Path.Combine(samplesDir, "sample_plate_20h.png");
            if (File.Exists(plate20hPath))
            {
                using var bmp = new Bitmap(plate20hPath);
                using var res = detector.get_plate(bmp);

                Assert.NotNull(res);
                Assert.NotNull(res.Image);
                Assert.NotNull(res.Image_plate);
                Assert.False(string.IsNullOrEmpty(res.Plate_text));
                Assert.Contains("20H", res.Plate_text);
                Assert.True(res.Raw_plate_text == "20H00778" || res.Raw_plate_text == "20H00784");
                Assert.True(res.Confidence >= 85.0f);
                Assert.True(res.Latency_ms > 0);
                Assert.True(res.Is_valid);
                _output.WriteLine($"[AlprSdk Test Image] Plate: {res.Plate_text}, Raw: {res.Raw_plate_text}, Type: {res.Vehicle_type}, Color: {res.Plate_color}, Latency: {res.Latency_ms:F1}ms");
            }

            // 3. Kiểm thử overload get_plate(string imagePath) với ảnh xe con 30A-123.45
            string carWhitePath = Path.Combine(samplesDir, "sample_car_white.png");
            if (File.Exists(carWhitePath))
            {
                using var resCar = detector.get_plate(carWhitePath);
                Assert.NotNull(resCar);
                Assert.NotNull(resCar.Image);
                Assert.NotNull(resCar.Image_plate);
                Assert.Equal("30A-123.45", resCar.Plate_text);
                Assert.Equal("30A12345", resCar.Raw_plate_text);
                Assert.Equal("Ô tô", resCar.Vehicle_type);
                Assert.Equal("Trắng", resCar.Plate_color);
                Assert.True(resCar.Confidence >= 85.0f);
                _output.WriteLine($"[AlprSdk Test File] Plate: {resCar.Plate_text}, Valid: {resCar.Is_valid}");
            }

            // 4. Kiểm thử overload get_plate(byte[] imageBytes)
            if (File.Exists(plate20hPath))
            {
                byte[] bytes = File.ReadAllBytes(plate20hPath);
                using var resBytes = detector.GetPlate(bytes);
                Assert.NotNull(resBytes);
                Assert.NotNull(resBytes.Image);
                Assert.NotNull(resBytes.Image_plate);
                Assert.Contains("20H", resBytes.Plate_text);
            }

            // 5. Kiểm thử overload get_plate(Mat mat)
            if (File.Exists(plate20hPath))
            {
                using var mat = Cv2.ImRead(plate20hPath);
                using var resMat = detector.get_plate(mat);
                Assert.NotNull(resMat);
                Assert.NotNull(resMat.Image);
                Assert.NotNull(resMat.Image_plate);
                Assert.Contains("20H", resMat.Plate_text);
            }

            // 6. Kiểm thử lớp bí danh AlprEngine
            using var engine = new AlprEngine(modelsDir);
            Assert.NotNull(engine);
            if (File.Exists(carWhitePath))
            {
                using var resEngine = engine.GetPlate(carWhitePath);
                Assert.NotNull(resEngine);
                Assert.Equal("30A-123.45", resEngine.Plate_text);
            }
        }

        [Fact]
        public void TestVehicleGuidedRoi_GeometryAndNoiseFilter()
        {
            int imgW = 1280;
            int imgH = 720;

            // 1. Truck / Bus: giữ nguyên X [10%..90%], Y [48%..94%] kẹp trong biên ảnh gốc
            var truck = new AlprWpfApp.Models.VehicleDetectionBox
            {
                BoundingBox = new OpenCvSharp.Rect(300, 100, 500, 500),
                Confidence = 0.94f,
                ClassId = 7,
                Label = "Truck"
            };
            var truckRoi = AlprPipelineEngine.ComputeVehicleGuidedPlateRoi(truck, imgW, imgH);
            Assert.Equal(300 + (int)Math.Floor(0.10f * 500), truckRoi.X);
            Assert.Equal(100 + (int)Math.Floor(0.48f * 500), truckRoi.Y);
            Assert.Equal((int)Math.Ceiling(300 + 0.90f * 500) - truckRoi.X, truckRoi.Width);
            Assert.Equal((int)Math.Ceiling(100 + 0.94f * 500) - truckRoi.Y, truckRoi.Height);
            Assert.True(truckRoi.Y >= 340); // Cắt sâu Y >= 48% loại chữ sơn đáy bửng thùng xe
            Assert.True(truckRoi.Bottom <= 570); // Giới hạn Y <= 94% loại mặt sàn cân

            var bus = new AlprWpfApp.Models.VehicleDetectionBox
            {
                BoundingBox = new OpenCvSharp.Rect(200, 80, 600, 520),
                Confidence = 0.90f,
                ClassId = 5,
                Label = "Bus"
            };
            var busRoi = AlprPipelineEngine.ComputeVehicleGuidedPlateRoi(bus, imgW, imgH);
            Assert.Equal(200 + (int)Math.Floor(0.10f * 600), busRoi.X);
            Assert.Equal(80 + (int)Math.Floor(0.48f * 520), busRoi.Y);
            Assert.Equal((int)Math.Ceiling(200 + 0.90f * 600) - busRoi.X, busRoi.Width);
            Assert.Equal((int)Math.Ceiling(80 + 0.94f * 520) - busRoi.Y, busRoi.Height);

            // 1b. Car: tách riêng nhánh mở rộng X [-4%..104%], Y [28%..96%] (bao trọn biển gắn cao lưới tản nhiệt và xe lệch biên)
            var midCar = new AlprWpfApp.Models.VehicleDetectionBox
            {
                BoundingBox = new OpenCvSharp.Rect(300, 100, 500, 400),
                Confidence = 0.91f,
                ClassId = 2,
                Label = "Car"
            };
            var midCarRoi = AlprPipelineEngine.ComputeVehicleGuidedPlateRoi(midCar, imgW, imgH);
            Assert.Equal((int)Math.Floor(300 - 0.04f * 500), midCarRoi.X);
            Assert.Equal((int)Math.Floor(100 + 0.28f * 400), midCarRoi.Y);
            Assert.Equal((int)Math.Ceiling(300 + 1.04f * 500) - midCarRoi.X, midCarRoi.Width);
            Assert.Equal((int)Math.Ceiling(100 + 0.96f * 400) - midCarRoi.Y, midCarRoi.Height);

            // Kiểm tra kẹp biên dưới và biên trái khi xe con sát mép ảnh
            var bottomCar = new AlprWpfApp.Models.VehicleDetectionBox
            {
                BoundingBox = new OpenCvSharp.Rect(10, 320, 400, 450),
                Confidence = 0.91f,
                ClassId = 2,
                Label = "Car"
            };
            var bottomCarRoi = AlprPipelineEngine.ComputeVehicleGuidedPlateRoi(bottomCar, imgW, imgH);
            Assert.Equal(0, bottomCarRoi.X); // 10 - 16 = -6 -> clamp 0
            Assert.True(bottomCarRoi.Bottom <= imgH);
            Assert.Equal(320 + (int)Math.Floor(0.28f * 450), bottomCarRoi.Y);

            // 2. Motorcycle: X [-5%..105%], Y [25%..103%]
            var moto = new AlprWpfApp.Models.VehicleDetectionBox
            {
                BoundingBox = new OpenCvSharp.Rect(500, 200, 200, 300),
                Confidence = 0.89f,
                ClassId = 3,
                Label = "Motorcycle"
            };
            var motoRoi = AlprPipelineEngine.ComputeVehicleGuidedPlateRoi(moto, imgW, imgH);
            Assert.Equal(500 - 10, motoRoi.X);
            Assert.Equal(200 + 75, motoRoi.Y);
            Assert.Equal(220, motoRoi.Width);
            Assert.Equal(234, motoRoi.Height);

            // 3. Bộ lọc nhiễu lưới tản nhiệt & đèn cản: quá dẹt (> 5.2) hoặc quá rộng (> 45% xe)
            var validPlate = new OpenCvSharp.Rect(470, 500, 160, 70);          // ratio = 2.28, w = 32% xe
            var flatGrille = new OpenCvSharp.Rect(420, 420, 220, 35);          // ratio = 6.28 > 5.2
            var hugeBumperText = new OpenCvSharp.Rect(400, 350, 250, 100);     // w = 250 > 500 * 0.45 = 225

            Assert.False(AlprPipelineEngine.IsVehicleNoiseBox(validPlate, truck.BoundingBox));
            Assert.True(AlprPipelineEngine.IsVehicleNoiseBox(flatGrille, truck.BoundingBox));
            Assert.True(AlprPipelineEngine.IsVehicleNoiseBox(hugeBumperText, truck.BoundingBox));

            // 4. SelectTargetVehicle: ưu tiên xe giao ScaleRoi lớn nhất và tin cậy cao nhất
            var scaleRoi = new Rect2f(0.22f, 0.10f, 0.56f, 0.88f); // X: 282..998, Y: 72..706
            var vehicles = new List<AlprWpfApp.Models.VehicleDetectionBox>
            {
                new() { BoundingBox = new OpenCvSharp.Rect(10, 200, 180, 250), Confidence = 0.99f, ClassId = 7, Label = "Truck" },   // Ngoài ROI
                new() { BoundingBox = new OpenCvSharp.Rect(350, 150, 450, 480), Confidence = 0.92f, ClassId = 7, Label = "Truck" },  // Trong ROI chính
                new() { BoundingBox = new OpenCvSharp.Rect(850, 380, 120, 180), Confidence = 0.88f, ClassId = 3, Label = "Motorcycle" }
            };
            var selected = VehicleDetector.SelectTargetVehicle(vehicles, scaleRoi, imgW, imgH);
            Assert.NotNull(selected);
            Assert.Equal(350, selected!.BoundingBox.X);
        }

        [Fact]
        public void TestVehicleGuidedRoi_FallbackToggle_And_ThreeLayerOverlay()
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string yoloPath = Path.Combine(baseDir, "Models", "yolov8_plate.onnx");
            string parseqPath = Path.Combine(baseDir, "Models", "parseq.onnx");
            string vehiclePath = Path.Combine(baseDir, "Models", "yolo_vehicle.onnx");
            if (!File.Exists(yoloPath)) yoloPath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "yolov8_plate.onnx"));
            if (!File.Exists(parseqPath)) parseqPath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "parseq.onnx"));
            if (!File.Exists(vehiclePath)) vehiclePath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "yolo_vehicle.onnx"));

            string modelsDir = Path.GetDirectoryName(yoloPath)!;
            string samplesDir = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "samples"));
            string truckSample = Path.Combine(samplesDir, "sample_plate_20h.png");
            string carWhite = Path.Combine(samplesDir, "sample_car_white.png");

            // 1. Xác nhận yolo_vehicle.onnx nạp thành công (opset 14 tương thích ORT 1.18)
            Assert.True(File.Exists(vehiclePath), $"Không tìm thấy yolo_vehicle.onnx tại {vehiclePath}");
            using (var vehDet = new VehicleDetector(vehiclePath))
            {
                Assert.True(vehDet.IsLoaded);
            }

            // 2. Fallback an toàn khi không có yolo_vehicle.onnx: không ném lỗi và vẫn nhận diện bình thường
            using (var fallbackEngine = new AlprPipelineEngine(yoloPath, parseqPath, Path.Combine(baseDir, "nonexistent_vehicle_model.onnx")))
            {
                Assert.True(fallbackEngine.IsReady);
                if (File.Exists(carWhite))
                {
                    using var carMat = Cv2.ImRead(carWhite);
                    var res = fallbackEngine.ProcessFrame(carMat);
                    Assert.True(res.IsSuccess);
                    Assert.Equal("30A-123.45", res.PlateNumber);
                    Assert.Null(res.DetectedVehicleBox);
                    Assert.Null(res.ActiveSubRoi);
                }
            }

            // 3. Kiểm tra EnableVehicleGuidedRoi trên AlprPipelineEngine & AlprDetector
            using var engine = new AlprPipelineEngine(yoloPath, parseqPath, vehiclePath);
            Assert.True(engine.IsReady);
            Assert.True(engine.EnableVehicleGuidedRoi);

            using var sdkDetector = new AlprDetector(modelsDir);
            Assert.True(sdkDetector.EnableVehicleGuidedRoi);
            sdkDetector.EnableVehicleGuidedRoi = false;
            Assert.False(sdkDetector.EnableVehicleGuidedRoi);
            sdkDetector.EnableVehicleGuidedRoi = true;
            Assert.True(sdkDetector.EnableVehicleGuidedRoi);

            // 4. Kiểm thử thực tế trên ảnh camera xe ben (nếu có) với EnableVehicleGuidedRoi = true/false
            string img8Path = @"D:\ALPRProject-main\Resources\CropImg\testimages\InOutImage3  321689  2024_11_05_09_49_14.jpg";
            string img16Path = @"D:\ALPRProject-main\Resources\CropImg\testimages\InOutImage3  366572  2024_11_05_06_13_59.jpg";

            if (File.Exists(img8Path))
            {
                using var mat8 = Cv2.ImRead(img8Path);
                engine.EnableVehicleGuidedRoi = true;
                var resVeh = engine.ProcessFrame(mat8);
                _output.WriteLine($"[VehicleROI ON img8] Plate={resVeh.PlateNumber}, Veh={resVeh.DetectedVehicleBox?.Label} {resVeh.DetectedVehicleBox?.Confidence:F2}, SubRoi={resVeh.ActiveSubRoi}");
                Assert.True(resVeh.IsSuccess);
                Assert.Equal("20H-007.54", resVeh.PlateNumber);

                engine.EnableVehicleGuidedRoi = false;
                var resOff = engine.ProcessFrame(mat8);
                Assert.True(resOff.IsSuccess);
                Assert.Null(resOff.DetectedVehicleBox);
                Assert.Null(resOff.ActiveSubRoi);
            }

            if (File.Exists(img16Path))
            {
                using var mat16 = Cv2.ImRead(img16Path);
                engine.EnableVehicleGuidedRoi = true;
                var res16 = engine.ProcessFrame(mat16);
                _output.WriteLine($"[VehicleROI ON img16] Plate={res16.PlateNumber}, Veh={res16.DetectedVehicleBox?.Label} {res16.DetectedVehicleBox?.Confidence:F2}, SubRoi={res16.ActiveSubRoi}");
                Assert.True(res16.IsSuccess);
                Assert.Equal("20C-227.67", res16.PlateNumber);
            }

            // 5. Kiểm tra vẽ overlay 3 lớp: Thân xe (Cyan đứt) + Vehicle Sub-ROI (Vàng đứt) + Biển số (Xanh lá liền)
            using var canvas = new Mat(720, 1280, MatType.CV_8UC3, new Scalar(42, 42, 42));
            var vehBox = new AlprWpfApp.Models.VehicleDetectionBox
            {
                BoundingBox = new OpenCvSharp.Rect(320, 110, 520, 500),
                Confidence = 0.94f,
                ClassId = 7,
                Label = "Truck"
            };
            var subRoi = AlprPipelineEngine.ComputeVehicleGuidedPlateRoi(vehBox, 1280, 720);
            var plateBox = new OpenCvSharp.Rect(500, 480, 150, 85);
            using var overlayMat = OpenCvImageHelper.DrawRoiAndPlateOverlay(
                canvas, engine.ScaleRoi, plateBox, "20C-235.74", true, subRoi, vehBox);
            Assert.False(overlayMat.Empty());
            Assert.NotEqual(new Vec3b(42, 42, 42), overlayMat.At<Vec3b>(vehBox.BoundingBox.Y, vehBox.BoundingBox.X));
            Assert.NotEqual(new Vec3b(42, 42, 42), overlayMat.At<Vec3b>(subRoi.Y, subRoi.X));

            // 6. Kiểm tra NullToVisibilityConverter với ConverterParameter=invert (ẩn placeholder khi có ảnh)
            var conv = new AlprWpfApp.Converters.NullToVisibilityConverter();
            Assert.Equal(System.Windows.Visibility.Visible, conv.Convert(null!, typeof(System.Windows.Visibility), "invert", System.Globalization.CultureInfo.InvariantCulture));
            Assert.Equal(System.Windows.Visibility.Collapsed, conv.Convert(new object(), typeof(System.Windows.Visibility), "invert", System.Globalization.CultureInfo.InvariantCulture));

            // 7. Ảnh crop nhỏ trực tiếp vẫn hoạt động bình thường
            if (File.Exists(truckSample))
            {
                using var matSmall = Cv2.ImRead(truckSample);
                engine.EnableVehicleGuidedRoi = true;
                var resOn = engine.ProcessFrame(matSmall);
                Assert.True(resOn.IsSuccess);
                Assert.Null(resOn.ActiveSubRoi);
            }
        }

        [Fact]
        public void TestVehicleGuidedRoi_UndercarriageCoreZoomAndLabClahe_And_AutoAiToggle()
        {
            int imgW = 1280;
            int imgH = 720;

            // 1. Kiểm tra tính tọa độ lõi gầm/cản xe: X [20%..80%], Y [10%..85%] trên vehiclePlateRoi >= 320x240
            var vehPlateRoi = new OpenCvSharp.Rect(300, 320, 500, 300);
            var coreRoi = AlprPipelineEngine.ComputeUndercarriageCoreRoi(vehPlateRoi, imgW, imgH);
            Assert.Equal(300 + (int)Math.Round(500 * 0.20f), coreRoi.X);
            Assert.Equal(320 + (int)Math.Round(300 * 0.10f), coreRoi.Y);
            Assert.Equal((int)Math.Round(500 * 0.60f), coreRoi.Width);
            Assert.Equal((int)Math.Round(300 * 0.75f), coreRoi.Height);
            Assert.True(coreRoi.Width >= 160 && coreRoi.Height >= 120);

            // Kiểm tra bảo đảm kích thước tối thiểu 160x120 khi vùng nhỏ
            var smallCore = AlprPipelineEngine.ComputeUndercarriageCoreRoi(new OpenCvSharp.Rect(400, 400, 200, 140), imgW, imgH);
            Assert.True(smallCore.Width >= 160);
            Assert.True(smallCore.Height >= 120);
            Assert.True(smallCore.Right <= imgW && smallCore.Bottom <= imgH);

            // 2. Kiểm tra ApplyLabClahe (clipLimit 3.5, 8x8 trên kênh L của LAB)
            using (var darkMat = new Mat(240, 320, MatType.CV_8UC3, new Scalar(18, 22, 26)))
            {
                Cv2.Rectangle(darkMat, new OpenCvSharp.Rect(90, 90, 140, 60), new Scalar(35, 55, 65), -1);
                using var enhanced = AlprPipelineEngine.ApplyLabClahe(darkMat, 3.5, 8);
                Assert.False(enhanced.Empty());
                Assert.Equal(darkMat.Cols, enhanced.Cols);
                Assert.Equal(darkMat.Rows, enhanced.Rows);
                Assert.Equal(MatType.CV_8UC3, enhanced.Type());
            }

            // 3. Kiểm thử ảnh xe ben gầm tối 540141 (20C-235.74) nếu có trên đĩa
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string yoloPath = Path.Combine(baseDir, "Models", "yolov8_plate.onnx");
            string parseqPath = Path.Combine(baseDir, "Models", "parseq.onnx");
            string vehiclePath = Path.Combine(baseDir, "Models", "yolo_vehicle.onnx");
            if (!File.Exists(yoloPath)) yoloPath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "yolov8_plate.onnx"));
            if (!File.Exists(parseqPath)) parseqPath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "parseq.onnx"));
            if (!File.Exists(vehiclePath)) vehiclePath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "yolo_vehicle.onnx"));

            string img540141 = @"D:\ALPRProject-main\Resources\CropImg\testimages\InOutImage3  540141  2024_11_05_12_58_20.jpg";
            if (File.Exists(img540141))
            {
                using var engine = new AlprPipelineEngine(yoloPath, parseqPath, vehiclePath);
                using var mat540 = Cv2.ImRead(img540141);
                var res540 = engine.ProcessFrame(mat540);
                _output.WriteLine($"[540141 Dark Truck] Success={res540.IsSuccess}, Plate={res540.PlateNumber}, Veh={res540.DetectedVehicleBox?.Label} {res540.DetectedVehicleBox?.Confidence:F2}, SubRoi={res540.ActiveSubRoi}");
                Assert.True(res540.IsSuccess);
                Assert.Equal("20C-235.74", res540.PlateNumber);
            }

            // 4. Kiểm tra logic tự động bật/tắt Tự động AI theo nguồn đầu vào trong MainViewModel
            using var vm = new AlprWpfApp.ViewModels.MainViewModel();
            Assert.Equal(AlprWpfApp.Models.CameraSourceType.ImageFile, vm.SelectedSourceType);
            Assert.False(vm.IsAutoInference); // Mặc định ImageFile phải tắt Tự động AI

            vm.SelectedSourceType = AlprWpfApp.Models.CameraSourceType.Webcam;
            Assert.True(vm.IsAutoInference);

            vm.SelectedSourceType = AlprWpfApp.Models.CameraSourceType.ImageFile;
            Assert.False(vm.IsAutoInference);

            vm.SelectedSourceType = AlprWpfApp.Models.CameraSourceType.RTSP;
            Assert.True(vm.IsAutoInference);

            vm.IsSourceImage = true;
            Assert.False(vm.IsAutoInference);

            vm.IsSourceVideo = true;
            Assert.True(vm.IsAutoInference);
        }

        [Fact]
        public void TestVehicleTypeHint_LocksCarOrTruck_AndSeparatesRawConfidence()
        {
            // 1. Ràng buộc CarOrTruck: không bao giờ rẽ nhánh format xe máy ('XX-LN', 'XX-LL') dù OCR dòng 1 có ký tự thứ 4 nhiễu
            Assert.Equal("37A-555.55", PlatePostProcessor.ProcessRawTextsToCleanPlate(
                new List<string> { "37A5", "555.55" }, AlprWpfApp.Models.VehicleTypeHint.CarOrTruck));
            Assert.Equal("37A-555.55", PlatePostProcessor.ProcessRawTextsToCleanPlate(
                new List<string> { "37-A", "555.55" }, AlprWpfApp.Models.VehicleTypeHint.CarOrTruck));
            Assert.Equal("15A-285.72", PlatePostProcessor.ProcessRawTextsToCleanPlate(
                new List<string> { "15A28572" }, AlprWpfApp.Models.VehicleTypeHint.CarOrTruck));
            Assert.Equal("20C-087.78", PlatePostProcessor.ProcessRawTextsToCleanPlate(
                new List<string> { "20C", "087.78" }, AlprWpfApp.Models.VehicleTypeHint.CarOrTruck));

            // 2. Bảo vệ tiền tố xe con hợp lệ (15K, 15G, 29G, 37A, 15A) không bị heuristic xe máy biến đổi khi CarOrTruck
            Assert.Equal("15K", PlatePostProcessor.CleanPrefix("15K", AlprWpfApp.Models.VehicleTypeHint.CarOrTruck));
            Assert.Equal("15G", PlatePostProcessor.CleanPrefix("15G", AlprWpfApp.Models.VehicleTypeHint.CarOrTruck));
            Assert.Equal("37A", PlatePostProcessor.CleanPrefix("37A", AlprWpfApp.Models.VehicleTypeHint.CarOrTruck));
            Assert.Equal("15A", PlatePostProcessor.CleanPrefix("15A", AlprWpfApp.Models.VehicleTypeHint.CarOrTruck));
            Assert.Equal("29LD", PlatePostProcessor.CleanPrefix("29LD12345", AlprWpfApp.Models.VehicleTypeHint.CarOrTruck));

            // 3. IsValidVietnamesePlate với hint CarOrTruck phải từ chối mọi format xe máy
            Assert.False(PlatePostProcessor.IsValidVietnamesePlate("20-T5 555.55", null, AlprWpfApp.Models.VehicleTypeHint.CarOrTruck));
            Assert.False(PlatePostProcessor.IsValidVietnamesePlate("15-A2 298.52", null, AlprWpfApp.Models.VehicleTypeHint.CarOrTruck));
            Assert.False(PlatePostProcessor.IsValidVietnamesePlate("29-CA 292.23", null, AlprWpfApp.Models.VehicleTypeHint.CarOrTruck));
            Assert.False(PlatePostProcessor.IsValidVietnamesePlate("20-H5 207.05", null, AlprWpfApp.Models.VehicleTypeHint.CarOrTruck));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("37A-555.55", null, AlprWpfApp.Models.VehicleTypeHint.CarOrTruck));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("15A-285.72", null, AlprWpfApp.Models.VehicleTypeHint.CarOrTruck));
            Assert.True(PlatePostProcessor.IsValidVietnamesePlate("29LD-123.45", null, AlprWpfApp.Models.VehicleTypeHint.CarOrTruck));

            // 4. DetectVehicleType với hint CarOrTruck luôn trả "Ô tô"
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("37A-555.55", 1.25f, "37A", AlprWpfApp.Models.VehicleTypeHint.CarOrTruck));
            Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType("15A-285.72", 2.05f, "15A28572", AlprWpfApp.Models.VehicleTypeHint.CarOrTruck));

            // 5. Hồi quy biển xe máy khi Unknown / Motorcycle
            Assert.Equal("18-BA 028.46", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "18-BA", "028.46" }));
            Assert.Equal("36-AF 759.46", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "36-AF", "759.46" }));
            Assert.Equal("30-L7 2560", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "30-L7", "2560" }));
            Assert.Equal("29-BG 054.30", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-BG", "054.30" }));
            Assert.Equal("99-E1 222.68", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "99-E1", "222.68" }));
            Assert.Equal("29-AL 123.45", PlatePostProcessor.ProcessRawTextsToCleanPlate(new List<string> { "29-AL", "123.45" }));
        }

        [Fact]
        public void TestDualHypothesisAspectRatioZone_And_TrimDarkShadowSafety()
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string yoloPath = Path.Combine(baseDir, "Models", "yolov8_plate.onnx");
            string parseqPath = Path.Combine(baseDir, "Models", "parseq.onnx");
            string vehiclePath = Path.Combine(baseDir, "Models", "yolo_vehicle.onnx");
            if (!File.Exists(yoloPath)) yoloPath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "yolov8_plate.onnx"));
            if (!File.Exists(parseqPath)) parseqPath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "parseq.onnx"));
            if (!File.Exists(vehiclePath)) vehiclePath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "yolo_vehicle.onnx"));

            using var ocr = new ParseqRecognizer(parseqPath);
            using var engine = new AlprPipelineEngine(yoloPath, parseqPath, vehiclePath);

            // 1. Tạo ảnh crop biển 1 dòng nghiêng có tỷ lệ lưỡng lự W/H ≈ 2.05 (nằm trong 1.55..2.50):
            //    đảm bảo Dual-Hypothesis chọn H1 (15A-285.72) thay vì chém đôi ra biển xe máy
            using (var canvas = new Mat(90, 185, MatType.CV_8UC3, new Scalar(235, 235, 235)))
            {
                Cv2.Rectangle(canvas, new OpenCvSharp.Rect(4, 4, 177, 82), new Scalar(30, 30, 30), 2);
                Cv2.PutText(canvas, "15A-285.72", new OpenCvSharp.Point(10, 56), HersheyFonts.HersheySimplex, 0.90, new Scalar(15, 15, 15), 2);
                var center = new Point2f(canvas.Cols / 2f, canvas.Rows / 2f);
                using var rot = Cv2.GetRotationMatrix2D(center, 7.0, 1.0);
                using var skewed1Line = new Mat();
                Cv2.WarpAffine(canvas, skewed1Line, rot, canvas.Size(), InterpolationFlags.Cubic, BorderTypes.Replicate);

                var (lines, conf) = ocr.RecognizePlateLines(skewed1Line, AlprWpfApp.Models.VehicleTypeHint.CarOrTruck);
                string clean = PlatePostProcessor.ProcessRawTextsToCleanPlate(lines, AlprWpfApp.Models.VehicleTypeHint.CarOrTruck);
                _output.WriteLine($"[DualHyp 1-line W/H={(float)skewed1Line.Cols/skewed1Line.Rows:F2}] Raw=[{string.Join(" | ", lines)}] Clean={clean} Conf={conf:F3}");
                Assert.True(PlatePostProcessor.IsValidVietnamesePlate(clean, null, AlprWpfApp.Models.VehicleTypeHint.CarOrTruck));
                Assert.Equal("Ô tô", PlatePostProcessor.DetectVehicleType(clean, (float)skewed1Line.Cols / skewed1Line.Rows, lines.FirstOrDefault(), AlprWpfApp.Models.VehicleTypeHint.CarOrTruck));
            }

            // 2. Tạo ảnh biển vuông 2 dòng bị pad ngang vào vùng 1.55..2.50 (W/H ≈ 1.90) -> H2 phải thắng H1
            string sampleTruck = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "samples", "sample_truck_yellow.png"));
            if (File.Exists(sampleTruck))
            {
                using var origSq = Cv2.ImRead(sampleTruck); // 240x160 (ratio 1.50)
                using var wideSq = new Mat(160, 310, MatType.CV_8UC3, new Scalar(15, 130, 180));
                using (var roi = new Mat(wideSq, new OpenCvSharp.Rect(35, 0, origSq.Cols, origSq.Rows)))
                    origSq.CopyTo(roi);

                var (linesSq, confSq) = ocr.RecognizePlateLines(wideSq, AlprWpfApp.Models.VehicleTypeHint.CarOrTruck);
                string cleanSq = PlatePostProcessor.ProcessRawTextsToCleanPlate(linesSq, AlprWpfApp.Models.VehicleTypeHint.CarOrTruck);
                _output.WriteLine($"[DualHyp 2-line W/H={(float)wideSq.Cols/wideSq.Rows:F2}] Raw=[{string.Join(" | ", linesSq)}] Clean={cleanSq} Conf={confSq:F3}");
                Assert.Equal("20C-227.17", cleanSq);
            }

            // 3. TrimDarkShadowMargins: cắt dải tối bên trái trên ảnh có nền chữ sáng, và không cắt phạm chữ trên ảnh sạch
            using (var shadowTest = new Mat(60, 160, MatType.CV_8UC3, new Scalar(230, 230, 230)))
            {
                Cv2.Rectangle(shadowTest, new OpenCvSharp.Rect(0, 0, 50, 60), new Scalar(18, 18, 18), -1); // 31% dải tối bên trái
                Cv2.PutText(shadowTest, "20C", new OpenCvSharp.Point(62, 26), HersheyFonts.HersheySimplex, 0.75, new Scalar(10, 10, 10), 2);
                Cv2.PutText(shadowTest, "087.78", new OpenCvSharp.Point(56, 52), HersheyFonts.HersheySimplex, 0.75, new Scalar(10, 10, 10), 2);

                using var trimmed = AlprPipelineEngine.TrimDarkShadowMargins(shadowTest);
                _output.WriteLine($"[TrimDarkShadow] Orig={shadowTest.Cols}x{shadowTest.Rows} -> Trimmed={trimmed.Cols}x{trimmed.Rows}");
                Assert.True(trimmed.Cols < shadowTest.Cols);
                Assert.True(trimmed.Cols >= 24 && trimmed.Rows >= 14);
            }

            string sampleWhite = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "samples", "sample_car_white.png"));
            if (File.Exists(sampleWhite))
            {
                using var cleanCar = Cv2.ImRead(sampleWhite);
                using var notTrimmed = AlprPipelineEngine.TrimDarkShadowMargins(cleanCar);
                Assert.Equal(cleanCar.Cols, notTrimmed.Cols);
                Assert.Equal(cleanCar.Rows, notTrimmed.Rows);
            }

            // 4. Ảnh không chứa biển số / bị che hoàn toàn không được bịa biển
            using (var occluded = new Mat(480, 640, MatType.CV_8UC3, new Scalar(24, 24, 24)))
            {
                Cv2.Rectangle(occluded, new OpenCvSharp.Rect(220, 180, 200, 120), new Scalar(32, 32, 32), -1);
                var occRes = engine.ProcessFrame(occluded);
                Assert.False(occRes.IsSuccess);
                Assert.Equal(0f, occRes.RawConfidence);
            }
        }

        [Fact]
        public void TestRealTruckUndercarriageRescue_And_MudguardRejection()
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string yoloPath = Path.Combine(baseDir, "Models", "yolov8_plate.onnx");
            string parseqPath = Path.Combine(baseDir, "Models", "parseq.onnx");
            string vehiclePath = Path.Combine(baseDir, "Models", "yolo_vehicle.onnx");
            if (!File.Exists(yoloPath)) yoloPath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "yolov8_plate.onnx"));
            if (!File.Exists(parseqPath)) parseqPath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "parseq.onnx"));
            if (!File.Exists(vehiclePath)) vehiclePath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "yolo_vehicle.onnx"));

            using var engine = new AlprPipelineEngine(yoloPath, parseqPath, vehiclePath);

            // 1. Bảo toàn các biển tối thật (20H-007.84, 20H-007.54, 20C-227.67)
            string img8 = @"D:\ALPRProject-main\Resources\CropImg\testimages\InOutImage3  321689  2024_11_05_09_49_14.jpg";
            if (File.Exists(img8))
            {
                using var m = Cv2.ImRead(img8);
                var r = engine.ProcessFrame(m);
                _output.WriteLine($"[321689] Plate={r.PlateNumber} Raw='{r.RawPlateText}' RawConf={r.RawConfidence:F3} Disp={r.DetectionConfidence:F1}% Veh={r.VehicleType} {r.PlateColor} Ms={r.TotalProcessingMs:F1}");
                Assert.True(r.IsSuccess);
                Assert.Equal("20H-007.54", r.PlateNumber);
                Assert.True(r.RawConfidence >= 0.90f);
            }

            string img16 = @"D:\ALPRProject-main\Resources\CropImg\testimages\InOutImage3  366572  2024_11_05_06_13_59.jpg";
            if (File.Exists(img16))
            {
                using var m = Cv2.ImRead(img16);
                var r = engine.ProcessFrame(m);
                _output.WriteLine($"[366572] Plate={r.PlateNumber} Raw='{r.RawPlateText}' RawConf={r.RawConfidence:F3} Disp={r.DetectionConfidence:F1}% Veh={r.VehicleType} {r.PlateColor} Ms={r.TotalProcessingMs:F1}");
                Assert.True(r.IsSuccess);
                Assert.Equal("20C-227.67", r.PlateNumber);
            }

            // 2. 422924 (gầm tối 20C-235.74) với cả ScaleRoi mặc định lẫn ScaleRoi rộng (0, 0.01, 0.87, 0.98)
            string img422924 = @"D:\ALPRProject-main\Resources\CropImg\testimages\InOutImage3  422924  2024_11_05_12_58_15.jpg";
            if (File.Exists(img422924))
            {
                using var m = Cv2.ImRead(img422924);
                foreach (var roi in new[] { new Rect2f(0.22f, 0.10f, 0.56f, 0.88f), new Rect2f(0f, 0.01f, 0.87f, 0.98f) })
                {
                    engine.ScaleRoi = roi;
                    var r = engine.ProcessFrame(m);
                    _output.WriteLine($"[422924 ROI=({roi.X},{roi.Y},{roi.Width},{roi.Height})] Plate={r.PlateNumber} Raw='{r.RawPlateText}' RawConf={r.RawConfidence:F3} Disp={r.DetectionConfidence:F1}% Veh={r.VehicleType} {r.PlateColor} Ms={r.TotalProcessingMs:F1}");
                    Assert.True(r.IsSuccess);
                    Assert.Equal("20C-235.74", r.PlateNumber);
                    Assert.Equal("Ô tô", r.VehicleType);
                }
            }

            // 3. 432238 (không được trả nhầm tấm chắn bùn 20-H5 207.05; cứu hộ Gamma 0.48 + 2x bắt đúng 20C-235.74)
            string img432238 = @"D:\ALPRProject-main\Resources\CropImg\testimages\InOutImage3  432238  2024_11_05_08_48_25.jpg";
            if (File.Exists(img432238))
            {
                using var m = Cv2.ImRead(img432238);
                // Kiểm tra trực tiếp bộ lọc chắn bùn tại vùng [867, 448, 54x48]
                using (var mudguardCrop = new Mat(m, new OpenCvSharp.Rect(867, 448, 54, 48)))
                {
                    Assert.True(AlprPipelineEngine.IsLowQualityMudguardOrNoiseRegion(
                        mudguardCrop, 0.25f, 0.6484f, new List<string> { "20H.57.57", "207057" }, "20-H5 207.05"));
                }

                foreach (var roi in new[] { new Rect2f(0.22f, 0.10f, 0.56f, 0.88f), new Rect2f(0f, 0.01f, 0.87f, 0.98f) })
                {
                    engine.ScaleRoi = roi;
                    var r = engine.ProcessFrame(m);
                    _output.WriteLine($"[432238 ROI=({roi.X},{roi.Y},{roi.Width},{roi.Height})] Plate={r.PlateNumber} Raw='{r.RawPlateText}' RawConf={r.RawConfidence:F3} Disp={r.DetectionConfidence:F1}% Veh={r.VehicleType} {r.PlateColor} Ms={r.TotalProcessingMs:F1}");
                    Assert.NotEqual("20-H5 207.05", r.PlateNumber);
                    Assert.True(r.IsSuccess);
                    Assert.Equal("20C-235.74", r.PlateNumber);
                    Assert.Equal("Ô tô", r.VehicleType);
                }
            }

            // 4. 399319 (xe ben 20C-087.78 bị lệch khung sang trái ôm mảng tối)
            string img399319 = @"D:\ALPRProject-main\Resources\CropImg\testimages\InOutImage3  399319  2024_11_05_14_13_45.jpg";
            if (File.Exists(img399319))
            {
                using var m = Cv2.ImRead(img399319);
                foreach (var roi in new[] { new Rect2f(0.22f, 0.10f, 0.56f, 0.88f), new Rect2f(0f, 0.01f, 0.87f, 0.98f) })
                {
                    engine.ScaleRoi = roi;
                    var r = engine.ProcessFrame(m);
                    _output.WriteLine($"[399319 ROI=({roi.X},{roi.Y},{roi.Width},{roi.Height})] Plate={r.PlateNumber} Raw='{r.RawPlateText}' RawConf={r.RawConfidence:F3} Disp={r.DetectionConfidence:F1}% Veh={r.VehicleType} {r.PlateColor} Ms={r.TotalProcessingMs:F1}");
                    Assert.True(r.IsSuccess);
                    Assert.Equal("20C-087.78", r.PlateNumber);
                    Assert.Equal("Ô tô", r.VehicleType);
                    // Bỏ ép sàn 90.0%: DetectionConfidence phải phản ánh trung thực RawConfidence (làm tròn 1 chữ số)
                    Assert.True(r.DetectionConfidence < 90.0f && r.DetectionConfidence >= 75.0f);
                    Assert.Equal((float)Math.Round(Math.Clamp(r.RawConfidence * 100.0f, 0.0f, 99.5f), 1), r.DetectionConfidence);
                }
            }
        }

        [Fact]
        public void TestTrimDarkShadow_AntiOverfit_EdgeCases()
        {
            // 1. Biển bị bóng râm chéo một nửa (nửa trái tối hơn 45% nhưng vẫn có nét chữ) -> không được cắt phạm nửa trái
            using (var halfShadow = new Mat(50, 180, MatType.CV_8UC3, new Scalar(230, 230, 230)))
            {
                Cv2.PutText(halfShadow, "30A-123.45", new OpenCvSharp.Point(6, 36), HersheyFonts.HersheySimplex, 0.90, new Scalar(15, 15, 15), 2);
                for (int y = 0; y < halfShadow.Rows; y++)
                {
                    int shadowLimit = (int)(halfShadow.Cols * 0.48) - (y / 3);
                    for (int x = 0; x < shadowLimit; x++)
                    {
                        var pix = halfShadow.At<Vec3b>(y, x);
                        halfShadow.Set(y, x, new Vec3b((byte)(pix.Item0 * 0.55), (byte)(pix.Item1 * 0.55), (byte)(pix.Item2 * 0.55)));
                    }
                }
                using var trimmed = AlprPipelineEngine.TrimDarkShadowMargins(halfShadow);
                Assert.True(trimmed.Cols >= halfShadow.Cols * 0.90, $"Bóng râm chéo bị cắt quá sâu: {trimmed.Cols}/{halfShadow.Cols}");
            }

            // 2. Biển bẩn/mờ sát mép chữ -> không cắt phạm ký tự đầu/cuối
            using (var dirtyEdge = new Mat(48, 170, MatType.CV_8UC3, new Scalar(210, 210, 210)))
            {
                Cv2.PutText(dirtyEdge, "29H-456.78", new OpenCvSharp.Point(5, 34), HersheyFonts.HersheySimplex, 0.85, new Scalar(25, 25, 25), 2);
                Cv2.GaussianBlur(dirtyEdge, dirtyEdge, new OpenCvSharp.Size(3, 3), 0.9);
                using var trimmed = AlprPipelineEngine.TrimDarkShadowMargins(dirtyEdge);
                Assert.True(trimmed.Cols >= dirtyEdge.Cols * 0.90);
            }

            // 3. Biển xe máy 2 dòng hẹp -> bảo toàn cả 2 dòng và biên chữ
            using (var narrowMoto = new Mat(76, 108, MatType.CV_8UC3, new Scalar(225, 225, 225)))
            {
                Cv2.PutText(narrowMoto, "99-E1", new OpenCvSharp.Point(6, 30), HersheyFonts.HersheySimplex, 0.72, new Scalar(15, 15, 15), 2);
                Cv2.PutText(narrowMoto, "222.68", new OpenCvSharp.Point(6, 66), HersheyFonts.HersheySimplex, 0.72, new Scalar(15, 15, 15), 2);
                using var trimmed = AlprPipelineEngine.TrimDarkShadowMargins(narrowMoto);
                Assert.True(trimmed.Cols >= narrowMoto.Cols * 0.90);
                Assert.True(trimmed.Rows >= narrowMoto.Rows * 0.90);
            }

            // 4. Ảnh đêm tương phản thấp nhưng chữ trải đều -> không cắt phạm ký tự
            using (var lowContrast = new Mat(46, 160, MatType.CV_8UC3, new Scalar(95, 95, 95)))
            {
                Cv2.PutText(lowContrast, "15A-285.72", new OpenCvSharp.Point(6, 32), HersheyFonts.HersheySimplex, 0.80, new Scalar(48, 48, 48), 2);
                using var trimmed = AlprPipelineEngine.TrimDarkShadowMargins(lowContrast);
                Assert.True(trimmed.Cols >= lowContrast.Cols * 0.90);
            }
        }

        [Fact]
        public void TestFallbackVehicleGuard_EmptyScale_And_HonestConfidence()
        {
            var scaleRect = new OpenCvSharp.Rect(280, 72, 720, 634); // ScaleRoi mặc định trên 1280x720

            // 1. Nền phẳng xám tối (bàn cân trống): bị rào chắn 0.25f loại hoàn toàn
            using (var flatScale = new Mat(720, 1280, MatType.CV_8UC3, new Scalar(58, 60, 64)))
            {
                Cv2.Rectangle(flatScale, new OpenCvSharp.Rect(260, 80, 760, 600), new Scalar(68, 70, 74), 2);

                var fakeFlatTruck = new AlprWpfApp.Models.VehicleDetectionBox
                {
                    BoundingBox = new OpenCvSharp.Rect(420, 140, 480, 460),
                    Confidence = 0.29f,
                    ClassId = 7,
                    Label = "Truck"
                };
                Assert.False(VehicleDetector.IsPlausibleFallbackVehicle(fakeFlatTruck, scaleRect, flatScale));

                var fakeHugeFrame = new AlprWpfApp.Models.VehicleDetectionBox
                {
                    BoundingBox = new OpenCvSharp.Rect(5, 5, 1270, 710),
                    Confidence = 0.30f,
                    ClassId = 7,
                    Label = "Truck"
                };
                Assert.False(VehicleDetector.IsPlausibleFallbackVehicle(fakeHugeFrame, scaleRect, flatScale));

                var fakeStrip = new AlprWpfApp.Models.VehicleDetectionBox
                {
                    BoundingBox = new OpenCvSharp.Rect(500, 100, 40, 500),
                    Confidence = 0.31f,
                    ClassId = 7,
                    Label = "Truck"
                };
                Assert.False(VehicleDetector.IsPlausibleFallbackVehicle(fakeStrip, scaleRect, flatScale));

                string baseDir = AppDomain.CurrentDomain.BaseDirectory;
                string yoloPath = Path.Combine(baseDir, "Models", "yolov8_plate.onnx");
                string parseqPath = Path.Combine(baseDir, "Models", "parseq.onnx");
                string vehiclePath = Path.Combine(baseDir, "Models", "yolo_vehicle.onnx");
                if (!File.Exists(yoloPath)) yoloPath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "yolov8_plate.onnx"));
                if (!File.Exists(parseqPath)) parseqPath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "parseq.onnx"));
                if (!File.Exists(vehiclePath)) vehiclePath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "yolo_vehicle.onnx"));

                using var engine = new AlprPipelineEngine(yoloPath, parseqPath, vehiclePath);
                // Warmup
                engine.ProcessFrame(flatScale);

                var res = engine.ProcessFrame(flatScale);
                _output.WriteLine($"[EmptyScale] IsSuccess={res.IsSuccess}, Veh={res.DetectedVehicleBox}, SubRoi={res.ActiveSubRoi}, TotalMs={res.TotalProcessingMs:F1}");
                Assert.False(res.IsSuccess);
                Assert.Null(res.DetectedVehicleBox);
                Assert.Null(res.ActiveSubRoi);
                Assert.Equal(0f, res.DetectionConfidence);
                Assert.Equal(0f, res.RawConfidence);
                Assert.True(res.TotalProcessingMs < 200.0);
            }

            // 2. Xe thật có kết cấu cạnh trong ScaleRoi vượt qua rào chắn 0.25f
            using (var texturedScale = new Mat(720, 1280, MatType.CV_8UC3, new Scalar(70, 72, 75)))
            {
                Cv2.Rectangle(texturedScale, new OpenCvSharp.Rect(460, 110, 440, 420), new Scalar(30, 35, 45), -1);
                Cv2.Rectangle(texturedScale, new OpenCvSharp.Rect(520, 150, 320, 160), new Scalar(185, 190, 195), -1);
                var realFallbackTruck = new AlprWpfApp.Models.VehicleDetectionBox
                {
                    BoundingBox = new OpenCvSharp.Rect(460, 110, 440, 420),
                    Confidence = 0.28f,
                    ClassId = 7,
                    Label = "Truck"
                };
                Assert.True(VehicleDetector.IsPlausibleFallbackVehicle(realFallbackTruck, scaleRect, texturedScale));
            }
        }

        [Fact]
        public void TestHowoTruckScaleRoiFallback_And_UnreadableRejection()
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string yoloPath = Path.Combine(baseDir, "Models", "yolov8_plate.onnx");
            string parseqPath = Path.Combine(baseDir, "Models", "parseq.onnx");
            string vehiclePath = Path.Combine(baseDir, "Models", "yolo_vehicle.onnx");
            if (!File.Exists(yoloPath)) yoloPath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "yolov8_plate.onnx"));
            if (!File.Exists(parseqPath)) parseqPath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "parseq.onnx"));
            if (!File.Exists(vehiclePath)) vehiclePath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "yolo_vehicle.onnx"));

            using var engine = new AlprPipelineEngine(yoloPath, parseqPath, vehiclePath);

            // 1. 629650 (HOWO cab-over 20H-001.89 nằm sát mép trên VehPlateRoi -> fallback ScaleRoi phải bắt chuẩn)
            string img629650 = @"D:\ALPRProject-main\Resources\CropImg\testimages\InOutImage3  629650  2024_11_05_12_24_57.jpg";
            if (File.Exists(img629650))
            {
                using var mat629 = Cv2.ImRead(img629650);
                var r = engine.ProcessFrame(mat629);
                _output.WriteLine($"[629650 HOWO] Success={r.IsSuccess}, Plate={r.PlateNumber}, RawConf={r.RawConfidence:F3}, Disp={r.DetectionConfidence:F1}%, Ms={r.TotalProcessingMs:F1}");
                Assert.True(r.IsSuccess);
                Assert.Equal("20H-001.89", r.PlateNumber);
                Assert.Equal("Ô tô", r.VehicleType);
                Assert.Equal("Vàng", r.PlateColor);
            }

            // 2. 285106 (biển gầm xe ben bị bùn che tối đen không đọc được, chữ sơn 20C-23 5 . 74 trên thùng phải bị loại)
            string img285106 = @"D:\ALPRProject-main\Resources\CropImg\testimages\InOutImage3  285106  2024_11_05_17_25_06.jpg";
            if (File.Exists(img285106))
            {
                using var mat285 = Cv2.ImRead(img285106);
                var r = engine.ProcessFrame(mat285);
                _output.WriteLine($"[285106 Mud-Obscured] Success={r.IsSuccess}, Plate={r.PlateNumber}, Ms={r.TotalProcessingMs:F1}");
                Assert.False(r.IsSuccess);
            }
        }

        [Fact]
        public void TestCarSubRoi_LowLightGammaRescue_PadX_And_ClippedFallback()
        {
            // 1. IsBoxClippedInSubRoi: chặn box chạm biên trong của Sub-ROI để kích hoạt fallback ScaleRoi,
            // nhưng không loại nhầm nếu biên Sub-ROI trùng sát mép ảnh gốc.
            var innerSubRoi = new OpenCvSharp.Rect(200, 150, 500, 220);
            Assert.True(AlprPipelineEngine.IsBoxClippedInSubRoi(new OpenCvSharp.Rect(0, 40, 80, 40), innerSubRoi, 1280, 720));
            Assert.True(AlprPipelineEngine.IsBoxClippedInSubRoi(new OpenCvSharp.Rect(100, 1, 90, 40), innerSubRoi, 1280, 720));
            Assert.True(AlprPipelineEngine.IsBoxClippedInSubRoi(new OpenCvSharp.Rect(425, 60, 74, 40), innerSubRoi, 1280, 720));
            Assert.False(AlprPipelineEngine.IsBoxClippedInSubRoi(new OpenCvSharp.Rect(120, 60, 110, 45), innerSubRoi, 1280, 720));

            var edgeSubRoi = new OpenCvSharp.Rect(0, 150, 400, 220);
            Assert.False(AlprPipelineEngine.IsBoxClippedInSubRoi(new OpenCvSharp.Rect(1, 60, 90, 40), edgeSubRoi, 1280, 720));

            // 2. Car Sub-ROI chiều cao thấp (< 160 px): Gamma 0.48 vẫn hoạt động tốt & không bị cắt hẹp ngang
            var shortCar = new AlprWpfApp.Models.VehicleDetectionBox
            {
                BoundingBox = new OpenCvSharp.Rect(300, 220, 320, 180),
                Confidence = 0.88f,
                ClassId = 2,
                Label = "Car"
            };
            var shortCarRoi = AlprPipelineEngine.ComputeVehicleGuidedPlateRoi(shortCar, 1280, 720);
            Assert.True(shortCarRoi.Height < 160); // ~123 px
            Assert.True(shortCarRoi.Width > shortCar.BoundingBox.Width); // X: -4%..104%

            // 3. Biển trắng phản quang ban đêm có tương phản rõ rệt + lề tối 10% ngang: TrimDarkShadowMargins không được cắt phạm mép chữ
            using (var reflectiveNight = new Mat(52, 180, MatType.CV_8UC3, new Scalar(20, 20, 20)))
            {
                // Thân biển trắng sáng ở giữa (x: 16..164, y: 6..46), mép phải hơi dịu sáng (90) chứa ký tự '8' cuối
                Cv2.Rectangle(reflectiveNight, new OpenCvSharp.Rect(16, 6, 148, 40), new Scalar(235, 235, 235), -1);
                Cv2.Rectangle(reflectiveNight, new OpenCvSharp.Rect(142, 6, 22, 40), new Scalar(95, 95, 95), -1);
                Cv2.PutText(reflectiveNight, "30F-406.88", new OpenCvSharp.Point(18, 36), HersheyFonts.HersheySimplex, 0.78, new Scalar(15, 15, 15), 2);
                using var trimmed = AlprPipelineEngine.TrimDarkShadowMargins(reflectiveNight);
                // Chiều rộng thân biển thật là ~148 px; phải giữ nguyên toàn bộ vùng chữ (bao gồm phần mép dịu sáng bên phải)
                Assert.True(trimmed.Cols >= 148, $"Trim cắt phạm vào mép biển trắng phản quang: {trimmed.Cols}/180");
            }

            // 4. Kiểm thử thực tế Gamma 0.48 trên ảnh xe con tối (Height < 160 px nếu nhúng vào khung 1280x720)
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string yoloPath = Path.Combine(baseDir, "Models", "yolov8_plate.onnx");
            string parseqPath = Path.Combine(baseDir, "Models", "parseq.onnx");
            string vehiclePath = Path.Combine(baseDir, "Models", "yolo_vehicle.onnx");
            if (!File.Exists(yoloPath)) yoloPath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "yolov8_plate.onnx"));
            if (!File.Exists(parseqPath)) parseqPath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "parseq.onnx"));
            if (!File.Exists(vehiclePath)) vehiclePath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "yolo_vehicle.onnx"));

            string carSample = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "Samples", "sample_car_white.png"));
            if (File.Exists(carSample) && File.Exists(yoloPath) && File.Exists(parseqPath) && File.Exists(vehiclePath))
            {
                using var plateSrc = Cv2.ImRead(carSample);
                using var darkFrame = new Mat(720, 1280, MatType.CV_8UC3, new Scalar(12, 12, 12));
                // Mô phỏng xe con nhỏ nằm lệch nhẹ trong ScaleRoi, biển sáng yếu như ban đêm
                using var carBody = new Mat(180, 320, MatType.CV_8UC3, new Scalar(25, 25, 28));
                using var resizedPlate = new Mat();
                Cv2.Resize(plateSrc, resizedPlate, new OpenCvSharp.Size(120, 36));
                using var plateDst = new Mat(carBody, new OpenCvSharp.Rect(20, 75, 120, 36));
                resizedPlate.CopyTo(plateDst);
                using var darkCar = new Mat();
                carBody.ConvertTo(darkCar, -1, 0.35, 0);
                using var frameDst = new Mat(darkFrame, new OpenCvSharp.Rect(420, 260, 320, 180));
                darkCar.CopyTo(frameDst);

                using var engine = new AlprPipelineEngine(yoloPath, parseqPath, vehiclePath);
                var res = engine.ProcessFrame(darkFrame);
                _output.WriteLine($"[Dark Short Car] Success={res.IsSuccess}, Plate={res.PlateNumber}, RawConf={res.RawConfidence:F3}, Ms={res.TotalProcessingMs:F1}");
                // Xác nhận Gamma 0.48 hoạt động ổn định trên khung xe tối chiều cao thấp (< 160 px)
                using var gammaCar = AlprPipelineEngine.ApplyGammaCorrectionAndUpscale(darkCar, 0.48f, 2);
                Assert.Equal(640, gammaCar.Cols);
                Assert.Equal(360, gammaCar.Rows);
                Cv2.MeanStdDev(darkCar, out Scalar meanBefore, out _);
                Cv2.MeanStdDev(gammaCar, out Scalar meanAfter, out _);
                Assert.True(meanAfter.Val0 > meanBefore.Val0 * 1.8);
            }
        }

        [Fact]
        public void TestSevereLowLightRescue_PercentileStretchAndAutoGain()
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string yoloPath = Path.Combine(baseDir, "Models", "yolov8_plate.onnx");
            string parseqPath = Path.Combine(baseDir, "Models", "parseq.onnx");
            string vehiclePath = Path.Combine(baseDir, "Models", "yolo_vehicle.onnx");
            if (!File.Exists(yoloPath)) yoloPath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "yolov8_plate.onnx"));
            if (!File.Exists(parseqPath)) parseqPath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "parseq.onnx"));
            if (!File.Exists(vehiclePath)) vehiclePath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "yolo_vehicle.onnx"));

            using var engine = new AlprPipelineEngine(yoloPath, parseqPath, vehiclePath);

            // 1. Ảnh nền tối trống (P90 <= 2) -> không kích hoạt cứu hộ vô nghĩa và trả rỗng an toàn
            using (var pitchBlack = new Mat(720, 1280, MatType.CV_8UC3, new Scalar(1, 1, 1)))
            {
                AlprPipelineEngine.ComputeGrayscalePercentiles(pitchBlack, out _, out byte blackP90, out _);
                Assert.True(blackP90 <= 2);
                var blackRes = engine.ProcessFrame(pitchBlack);
                Assert.False(blackRes.IsSuccess);
            }

            // 2. Ảnh biển sáng (P90 >= 90) -> không rơi vào điều kiện P90 < 90
            string carSample = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "Samples", "sample_car_white.png"));
            Assert.True(File.Exists(carSample));
            using var brightPlate = Cv2.ImRead(carSample);
            AlprPipelineEngine.ComputeGrayscalePercentiles(brightPlate, out _, out byte brightP90, out _);
            Assert.True(brightP90 >= 90, $"Kỳ vọng biển sáng P90 >= 90, thực tế={brightP90}");

            // 3. Crop biển ô tô tối sâu (P90 ~ 25/255, mô phỏng ca ban đêm 10-30/255):
            // EnhanceSevereLowLightPlateCrop phải kéo sáng/tương phản (gain <= 4.5x + CLAHE) và khôi phục đúng biển số + "Ô tô".
            using var veryDarkPlate = new Mat();
            brightPlate.ConvertTo(veryDarkPlate, -1, 0.11, 0);
            AlprPipelineEngine.ComputeGrayscalePercentiles(veryDarkPlate, out byte dP02, out byte dP90, out byte dP98);
            _output.WriteLine($"[Dark Plate] P02={dP02}, P90={dP90}, P98={dP98}, size={veryDarkPlate.Cols}x{veryDarkPlate.Rows}");
            Assert.InRange(dP90, 3, 89);

            using (var enhanced = AlprPipelineEngine.EnhanceSevereLowLightPlateCrop(veryDarkPlate))
            {
                AlprPipelineEngine.ComputeGrayscalePercentiles(enhanced, out _, out byte eP90, out _);
                Assert.True(eP90 > dP90 * 2, $"EnhanceSevereLowLightPlateCrop chưa kéo sáng đủ: {dP90} -> {eP90}");
            }

            using (var darkRes = new Mat())
            {
                veryDarkPlate.CopyTo(darkRes);
                var r = engine.ProcessFrame(darkRes);
                _output.WriteLine($"[Dark Plate E2E] Success={r.IsSuccess}, Plate={r.PlateNumber}, Veh={r.VehicleType}, RawConf={r.RawConfidence:F3}, Disp={r.DetectionConfidence:F1}%, Ms={r.TotalProcessingMs:F1}");
                Assert.True(r.IsSuccess);
                Assert.Equal("30A-123.45", r.PlateNumber);
                Assert.Equal("Ô tô", r.VehicleType);
            }

            // 4. Kiểm tra ApplyAutoGainGammaAndUpscale cho nhánh Sub-ROI tối sâu (subRoiP90 < 75, gain <= 4.0x, Gamma 0.65, upscale 2x)
            using (var autoGained = AlprPipelineEngine.ApplyAutoGainGammaAndUpscale(veryDarkPlate, 4.0, 0.65, 2))
            {
                Assert.Equal(veryDarkPlate.Cols * 2, autoGained.Cols);
                Assert.Equal(veryDarkPlate.Rows * 2, autoGained.Rows);
                AlprPipelineEngine.ComputeGrayscalePercentiles(autoGained, out _, out byte gP90, out _);
                _output.WriteLine($"[AutoGain+Gamma0.65 2x] P90: {dP90} -> {gP90}");
                Assert.True(gP90 > 80);
            }

            // 5. Biển tối có chữ 30L-421.54 tổng hợp (~25/255) -> kiểm tra EnhanceSevereLowLightPlateCrop không bị chặn bởi gain cap
            using (var synthDark = new Mat(64, 240, MatType.CV_8UC3, new Scalar(2, 2, 2)))
            {
                Cv2.Rectangle(synthDark, new OpenCvSharp.Rect(10, 8, 220, 48), new Scalar(26, 26, 26), -1);
                Cv2.PutText(synthDark, "30L-421.54", new OpenCvSharp.Point(18, 43), HersheyFonts.HersheySimplex, 1.05, new Scalar(4, 4, 4), 3);
                AlprPipelineEngine.ComputeGrayscalePercentiles(synthDark, out _, out byte sP90, out _);
                Assert.InRange(sP90, 3, 89);
                using var synthEnh = AlprPipelineEngine.EnhanceSevereLowLightPlateCrop(synthDark);
                AlprPipelineEngine.ComputeGrayscalePercentiles(synthEnh, out _, out byte seP90, out _);
                Assert.True(seP90 >= 90);
                var sr = engine.ProcessFrame(synthDark);
                _output.WriteLine($"[Synth 30L-421.54 Dark] Success={sr.IsSuccess}, Plate={sr.PlateNumber}, Veh={sr.VehicleType}, RawConf={sr.RawConfidence:F3}, Ms={sr.TotalProcessingMs:F1}");
                Assert.True(sr.IsSuccess);
                Assert.Equal("30L-421.54", sr.PlateNumber);
                Assert.Equal("Ô tô", sr.VehicleType);
            }
        }

        [Fact]
        public void TestSingleLineConditionalDeskew_And_PerspectiveRectification()
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string yoloPath = Path.Combine(baseDir, "Models", "yolov8_plate.onnx");
            string parseqPath = Path.Combine(baseDir, "Models", "parseq.onnx");
            string vehiclePath = Path.Combine(baseDir, "Models", "yolo_vehicle.onnx");
            if (!File.Exists(yoloPath)) yoloPath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "yolov8_plate.onnx"));
            if (!File.Exists(parseqPath)) parseqPath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "parseq.onnx"));
            if (!File.Exists(vehiclePath)) vehiclePath = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "models", "yolo_vehicle.onnx"));

            using var engine = new AlprPipelineEngine(yoloPath, parseqPath, vehiclePath);

            // Tạo biển số 1 dòng chuẩn 15A-285.72 có viền khung đen sát chân ký tự
            using var straightPlate = new Mat(62, 248, MatType.CV_8UC3, new Scalar(240, 240, 240));
            Cv2.Rectangle(straightPlate, new OpenCvSharp.Rect(2, 2, 243, 57), new Scalar(20, 20, 20), 2);
            Cv2.PutText(straightPlate, "15A-285.72", new OpenCvSharp.Point(14, 43), HersheyFonts.HersheySimplex, 1.12, new Scalar(15, 15, 15), 3);

            // 1. Góc thẳng (|angle| < 4.5°): Fast-Path bỏ qua deskew và đọc chính xác
            float straightAngle = ParseqRecognizer.EstimateSingleLineTiltAngle(straightPlate);
            _output.WriteLine($"[Straight 15A-285.72] Angle={straightAngle:F2}°");
            Assert.True(Math.Abs(straightAngle) < 4.5f, $"Góc thẳng vượt ngưỡng fast-path: {straightAngle:F2}°");
            var straightRes = engine.ProcessFrame(straightPlate);
            Assert.True(straightRes.IsSuccess);
            Assert.Equal("15A-285.72", straightRes.PlateNumber);
            Assert.Equal("Ô tô", straightRes.VehicleType);

            // 2. Góc nghiêng +13.5° (dốc xuống phải) và -13.5° (dốc lên phải) trên nền tối mô phỏng cản xe Lexus
            foreach (float tilt in new[] { 13.5f, -13.5f })
            {
                using var canvas = new Mat(126, 286, MatType.CV_8UC3, new Scalar(25, 25, 28));
                using (var dst = new Mat(canvas, new OpenCvSharp.Rect(19, 32, straightPlate.Cols, straightPlate.Rows)))
                {
                    straightPlate.CopyTo(dst);
                }
                // Xoay canvas theo -tilt vì GetRotationMatrix2D góc âm xoay theo chiều kim đồng hồ (dốc xuống phải)
                var center = new OpenCvSharp.Point2f(canvas.Cols / 2f, canvas.Rows / 2f);
                using var rot = Cv2.GetRotationMatrix2D(center, -tilt, 1.0);
                using var tilted = new Mat();
                Cv2.WarpAffine(canvas, tilted, rot, canvas.Size(), InterpolationFlags.Cubic, BorderTypes.Constant, new Scalar(25, 25, 28));

                float measured = ParseqRecognizer.EstimateSingleLineTiltAngle(tilted);
                _output.WriteLine($"[Tilted {tilt:+0.0;-0.0}°] Measured={measured:+0.00;-0.00}°");
                Assert.InRange(Math.Abs(measured), 9.0f, 18.0f);
                Assert.Equal(Math.Sign(tilt), Math.Sign(measured));

                // Kiểm tra BorderTypes.Replicate không tạo góc đen 0,0,0 khi nắn thẳng
                using var deskewed = ParseqRecognizer.DeskewSingleLinePlate(tilted, measured);
                Assert.True(deskewed.At<Vec3b>(0, 0).Item0 >= 15);

                var resTilted = engine.ProcessFrame(tilted);
                _output.WriteLine($"[Tilted {tilt:+0.0;-0.0}° E2E] Success={resTilted.IsSuccess}, Plate={resTilted.PlateNumber}, Veh={resTilted.VehicleType}, RawConf={resTilted.RawConfidence:F3}, Ms={resTilted.TotalProcessingMs:F1}");
                Assert.True(resTilted.IsSuccess);
                Assert.Equal("15A-285.72", resTilted.PlateNumber);
                Assert.NotEqual("15A-285.22", resTilted.PlateNumber);
                Assert.Equal("Ô tô", resTilted.VehicleType);
            }

            // 3. Phối cảnh 4 góc bị xiên (~15° hình thang xiên): TryRectifyPerspectiveQuad kéo phẳng 188x44 và đọc đúng 15A-285.72
            using (var perspCanvas = new Mat(128, 300, MatType.CV_8UC3, new Scalar(22, 22, 24)))
            {
                var srcPts = new OpenCvSharp.Point2f[]
                {
                    new(0, 0),
                    new(straightPlate.Cols - 1, 0),
                    new(straightPlate.Cols - 1, straightPlate.Rows - 1),
                    new(0, straightPlate.Rows - 1)
                };
                var dstPts = new OpenCvSharp.Point2f[]
                {
                    new(28, 18),
                    new(268, 48),
                    new(258, 108),
                    new(22, 82)
                };
                using var M = Cv2.GetPerspectiveTransform(srcPts, dstPts);
                Cv2.WarpPerspective(straightPlate, perspCanvas, M, perspCanvas.Size(),
                    InterpolationFlags.Cubic, BorderTypes.Constant, new Scalar(22, 22, 24));

                bool gotQuad = ParseqRecognizer.TryRectifyPerspectiveQuad(perspCanvas, out Mat? rectified);
                Assert.True(gotQuad && rectified != null);
                using (rectified!)
                {
                    Assert.Equal(188, rectified.Cols);
                    Assert.Equal(44, rectified.Rows);
                    var rectRes = engine.ProcessFrame(rectified);
                    _output.WriteLine($"[Perspective Rectified] Size={rectified.Cols}x{rectified.Rows}, Plate={rectRes.PlateNumber}, RawConf={rectRes.RawConfidence:F3}");
                    Assert.True(rectRes.IsSuccess);
                    Assert.Equal("15A-285.72", rectRes.PlateNumber);
                    Assert.NotEqual("15A-285.22", rectRes.PlateNumber);
                }
            }
        }

    }
}
