using System;
using System.Collections.ObjectModel;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Media.Imaging;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Microsoft.Win32;
using OpenCvSharp;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using AlprWpfApp.Models;
using AlprWpfApp.Services.AI;
using AlprWpfApp.Services.Camera;
using AlprWpfApp.Services.Config;

namespace AlprWpfApp.ViewModels
{
    public partial class MainViewModel : ObservableObject, IDisposable
    {
        private readonly AlprPipelineEngine _alprEngine;
        private readonly AlprWorker _alprWorker;
        private readonly CameraStreamService _cameraService;

        private int _frameCount;
        private readonly Stopwatch _fpsTimer = Stopwatch.StartNew();
        private Mat? _latestRawFrame;
        private readonly object _frameLock = new();
        private OpenCvSharp.Rect? _latestWinningBox;
        private OpenCvSharp.Rect? _latestActiveSubRoi;
        private VehicleDetectionBox? _latestDetectedVehicle;
        private DateTime _latestOverlayTimestamp = DateTime.MinValue;
        private readonly SemaphoreSlim _inferenceLock = new(1, 1);

        [ObservableProperty]
        private BitmapSource? _liveVideoFrame;

        [ObservableProperty]
        private bool _isStreaming;

        [ObservableProperty]
        private bool _isAutoInference = false;

        [ObservableProperty]
        private bool _isProcessingFrame;

        [ObservableProperty]
        private string _cameraStatus = "Chưa kết nối";

        [ObservableProperty]
        private int _fps;

        [ObservableProperty]
        private CameraSourceType _selectedSourceType = CameraSourceType.ImageFile;

        [ObservableProperty]
        private int _webcamIndex = 0;

        [ObservableProperty]
        private string _rtspUrl = "rtsp://admin:password@192.168.1.100:554/stream1";

        [ObservableProperty]
        private string _videoFilePath = string.Empty;

        [ObservableProperty]
        private string _imageFilePath = string.Empty;

        // Folder Batch Testing Properties
        [ObservableProperty]
        private List<string> _testFolderFiles = new();

        [ObservableProperty]
        private int _currentTestFolderIndex = -1;

        [ObservableProperty]
        private string _testFolderProgress = string.Empty;

        [ObservableProperty]
        private bool _hasTestFolderImages = false;

        // UI Recognition Properties
        [ObservableProperty]
        private string _lastPlateNumber = "---";

        [ObservableProperty]
        private string _lastPlateColor = "Trắng";

        [ObservableProperty]
        private string _lastVehicleType = "---";

        [ObservableProperty]
        private string _lastConfidence = "0%";

        [ObservableProperty]
        private string _lastInferenceTime = "0 ms";

        [ObservableProperty]
        private string _lastEngine = "YOLOv8 + PARSeq ONNX";

        [ObservableProperty]
        private BitmapSource? _lastCropThumbnail;

        [ObservableProperty]
        private bool _isPlateValid;

        [ObservableProperty]
        private bool _showRoiOverlay = true;

        [ObservableProperty]
        private bool _enableVehicleGuidedRoi = true;

        [ObservableProperty]
        private bool _isDrawingRoiMode = false;

        // Cấu hình Vùng nhận diện bàn cân (Scale ROI Tinh Chỉnh)
        [ObservableProperty]
        private int _roiX = 22;

        [ObservableProperty]
        private int _roiY = 10;

        [ObservableProperty]
        private int _roiWidth = 56;

        [ObservableProperty]
        private int _roiHeight = 88;

        [ObservableProperty]
        private bool _isRoiPanelExpanded = false;

        [ObservableProperty]
        private double _yoloLatencyMs;

        [ObservableProperty]
        private double _parseqLatencyMs;

        [ObservableProperty]
        private double _totalLatencyMs;

        // RadioButton two-way bindings
        public bool IsSourceWebcam
        {
            get => SelectedSourceType == CameraSourceType.Webcam;
            set { if (value) SelectedSourceType = CameraSourceType.Webcam; }
        }

        public bool IsSourceRtsp
        {
            get => SelectedSourceType == CameraSourceType.RTSP;
            set { if (value) SelectedSourceType = CameraSourceType.RTSP; }
        }

        public bool IsSourceVideo
        {
            get => SelectedSourceType == CameraSourceType.VideoFile;
            set { if (value) SelectedSourceType = CameraSourceType.VideoFile; }
        }

        public bool IsSourceImage
        {
            get => SelectedSourceType == CameraSourceType.ImageFile;
            set { if (value) SelectedSourceType = CameraSourceType.ImageFile; }
        }

        partial void OnSelectedSourceTypeChanged(CameraSourceType value)
        {
            OnPropertyChanged(nameof(IsSourceWebcam));
            OnPropertyChanged(nameof(IsSourceRtsp));
            OnPropertyChanged(nameof(IsSourceVideo));
            OnPropertyChanged(nameof(IsSourceImage));

            if (value == CameraSourceType.ImageFile)
            {
                IsAutoInference = false;
            }
            else if (value is CameraSourceType.Webcam or CameraSourceType.RTSP or CameraSourceType.VideoFile)
            {
                IsAutoInference = true;
            }
        }

        public ObservableCollection<PlateHistoryItemViewModel> History { get; } = new();

        public MainViewModel()
        {
            // Nạp cấu hình ROI từ file json trước
            var roiConfig = RoiConfigService.Load();
            _roiX = (int)Math.Round(roiConfig.X * 100);
            _roiY = (int)Math.Round(roiConfig.Y * 100);
            _roiWidth = (int)Math.Round(roiConfig.Width * 100);
            _roiHeight = (int)Math.Round(roiConfig.Height * 100);

            // Tìm kiếm đường dẫn mô hình
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string yoloPath = Path.Combine(baseDir, "Models", "yolov8_plate.onnx");
            string parseqPath = Path.Combine(baseDir, "Models", "parseq.onnx");

            // Khởi tạo các services
            _alprEngine = new AlprPipelineEngine(yoloPath, parseqPath)
            {
                ScaleRoi = new Rect2f(roiConfig.X, roiConfig.Y, roiConfig.Width, roiConfig.Height),
                EnableVehicleGuidedRoi = _enableVehicleGuidedRoi
            };
            _alprWorker = new AlprWorker(_alprEngine)
            {
                IsAutoInference = _isAutoInference
            };
            _cameraService = new CameraStreamService();

            // Đăng ký các sự kiện
            _cameraService.FrameCaptured += OnCameraFrameCaptured;
            _cameraService.StatusChanged += status => Application.Current.Dispatcher.Invoke(() => CameraStatus = status);
            _cameraService.ErrorOccurred += err => Application.Current.Dispatcher.Invoke(() =>
            {
                CameraStatus = "Lỗi";
                MessageBox.Show(err, "Thông báo Camera", MessageBoxButton.OK, MessageBoxImage.Warning);
            });

            _alprWorker.PlateRecognized += OnPlateRecognized;
        }

        partial void OnIsAutoInferenceChanged(bool value)
        {
            _alprWorker.IsAutoInference = value;
        }

        private void OnCameraFrameCaptured(Mat frame)
        {
            lock (_frameLock)
            {
                _latestRawFrame?.Dispose();
                _latestRawFrame = frame.Clone();
            }

            // Gửi sang AI Worker
            _alprWorker.EnqueueFrame(frame, false);

            // Tính FPS
            _frameCount++;
            if (_fpsTimer.ElapsedMilliseconds >= 1000)
            {
                int currentFps = (int)(_frameCount * 1000.0 / _fpsTimer.ElapsedMilliseconds);
                _frameCount = 0;
                _fpsTimer.Restart();
                Application.Current.Dispatcher.InvokeAsync(() => Fps = currentFps);
            }

            // Render hình ảnh lên UI (vẽ kèm ROI, thân xe, Vehicle Sub-ROI và Bounding Box nếu đang bật overlay)
            BitmapSource? bmp;
            if (ShowRoiOverlay)
            {
                OpenCvSharp.Rect? box = null;
                OpenCvSharp.Rect? subRoi = null;
                VehicleDetectionBox? vehicleBox = null;
                lock (_frameLock)
                {
                    if ((DateTime.Now - _latestOverlayTimestamp).TotalSeconds <= 2.0)
                    {
                        box = _latestWinningBox;
                        subRoi = _latestActiveSubRoi;
                        vehicleBox = _latestDetectedVehicle;
                    }
                }
                using var overlayMat = OpenCvImageHelper.DrawRoiAndPlateOverlay(frame, _alprEngine.ScaleRoi, box, null, ShowRoiOverlay, subRoi, vehicleBox);
                bmp = OpenCvImageHelper.MatToBitmapSource(overlayMat);
            }
            else
            {
                bmp = OpenCvImageHelper.MatToBitmapSource(frame);
            }
            if (bmp != null)
            {
                Application.Current.Dispatcher.InvokeAsync(() => LiveVideoFrame = bmp);
            }
        }

        private void OnPlateRecognized(PlateRecognitionResult result)
        {
            Application.Current.Dispatcher.InvokeAsync(() =>
            {
                UpdateUiWithResult(result);
            });
        }

        /// <summary>
        /// Cập nhật toàn bộ các trường kết quả trên UI và thêm vào bảng lịch sử
        /// </summary>
        public void UpdateUiWithResult(PlateRecognitionResult result)
        {
            lock (_frameLock)
            {
                _latestWinningBox = result.IsSuccess ? result.BoundingBox : null;
                _latestActiveSubRoi = result.ActiveSubRoi;
                _latestDetectedVehicle = result.DetectedVehicleBox;
                _latestOverlayTimestamp = DateTime.Now;
            }

            LastPlateNumber = result.PlateNumber;
            LastPlateColor = result.IsSuccess ? result.PlateColor : "---";
            LastVehicleType = result.IsSuccess ? result.VehicleType : "---";
            LastConfidence = result.IsSuccess ? $"{result.DetectionConfidence:F1}%" : "0%";
            LastInferenceTime = $"{result.TotalProcessingMs:F1} ms";
            LastEngine = result.EngineUsed;
            IsPlateValid = result.IsSuccess;

            YoloLatencyMs = Math.Round(result.YoloInferenceMs, 1);
            ParseqLatencyMs = Math.Round(result.ParseqInferenceMs, 1);
            TotalLatencyMs = Math.Round(result.TotalProcessingMs, 1);

            if (result.PlateCropImage != null)
            {
                LastCropThumbnail = result.PlateCropImage;
            }
            else if (!result.IsSuccess)
            {
                LastCropThumbnail = null;
            }

            // Chỉ thêm vào bảng lịch sử khi nhận diện được biển số xe hợp lệ
            if (result.IsSuccess)
            {
                var latest = History.FirstOrDefault();
                if (latest == null || latest.PlateNumber != result.PlateNumber || (DateTime.Now - latest.Timestamp).TotalSeconds > 2.0)
                {
                    var historyItem = PlateHistoryItemViewModel.FromResult(result);
                    History.Insert(0, historyItem);

                    if (History.Count > 200)
                    {
                        History.RemoveAt(History.Count - 1);
                    }
                }
            }
        }

        partial void OnRoiXChanged(int value) => UpdateScaleRoiFromSettings();
        partial void OnRoiYChanged(int value) => UpdateScaleRoiFromSettings();
        partial void OnRoiWidthChanged(int value) => UpdateScaleRoiFromSettings();
        partial void OnRoiHeightChanged(int value) => UpdateScaleRoiFromSettings();

        private void UpdateScaleRoiFromSettings()
        {
            float rx = Math.Clamp(RoiX / 100.0f, 0.0f, 1.0f);
            float ry = Math.Clamp(RoiY / 100.0f, 0.0f, 1.0f);
            float rw = Math.Clamp(RoiWidth / 100.0f, 0.01f, 1.0f - rx);
            float rh = Math.Clamp(RoiHeight / 100.0f, 0.01f, 1.0f - ry);

            _alprEngine.ScaleRoi = new Rect2f(rx, ry, rw, rh);
            lock (_frameLock)
            {
                _latestWinningBox = null;
                _latestActiveSubRoi = null;
                _latestDetectedVehicle = null;
            }
            RefreshCurrentOverlay();
        }

        /// <summary>
        /// Cập nhật vùng ROI từ thao tác kéo thả chuột trực tiếp trên giao diện WPF
        /// </summary>
        public void UpdateRoiFromDrawing(float normX, float normY, float normW, float normH)
        {
            float rx = Math.Clamp(normX, 0.0f, 0.95f);
            float ry = Math.Clamp(normY, 0.0f, 0.95f);
            float rw = Math.Clamp(normW, 0.02f, 1.0f - rx);
            float rh = Math.Clamp(normH, 0.02f, 1.0f - ry);

            RoiX = (int)Math.Round(rx * 100);
            RoiY = (int)Math.Round(ry * 100);
            RoiWidth = (int)Math.Round(rw * 100);
            RoiHeight = (int)Math.Round(rh * 100);

            _alprEngine.ScaleRoi = new Rect2f(rx, ry, rw, rh);
            RoiConfigService.Save(_alprEngine.ScaleRoi);

            IsDrawingRoiMode = false;
            ShowRoiOverlay = true;

            lock (_frameLock)
            {
                _latestWinningBox = null;
                _latestActiveSubRoi = null;
                _latestDetectedVehicle = null;
            }
            RefreshCurrentOverlay();
        }

        [RelayCommand]
        public void ToggleDrawRoiMode()
        {
            IsDrawingRoiMode = !IsDrawingRoiMode;
            if (IsDrawingRoiMode)
            {
                ShowRoiOverlay = true;
            }
        }

        [RelayCommand]
        public void SaveRoi()
        {
            float rx = Math.Clamp(RoiX / 100.0f, 0.0f, 1.0f);
            float ry = Math.Clamp(RoiY / 100.0f, 0.0f, 1.0f);
            float rw = Math.Clamp(RoiWidth / 100.0f, 0.01f, 1.0f - rx);
            float rh = Math.Clamp(RoiHeight / 100.0f, 0.01f, 1.0f - ry);
            _alprEngine.ScaleRoi = new Rect2f(rx, ry, rw, rh);

            bool success = RoiConfigService.Save(_alprEngine.ScaleRoi);
            if (success)
            {
                MessageBox.Show($"Đã lưu vùng bàn cân ROI thành công:\nX={RoiX}%, Y={RoiY}%, Rộng={RoiWidth}%, Cao={RoiHeight}%\nvào file roi_config.json", "Cấu Hình ROI", MessageBoxButton.OK, MessageBoxImage.Information);
            }
            else
            {
                MessageBox.Show("Không thể lưu file cấu hình roi_config.json!", "Lỗi", MessageBoxButton.OK, MessageBoxImage.Error);
            }
        }

        [RelayCommand]
        public void ResetRoiToDefault()
        {
            var def = RoiConfigService.DefaultConfig;
            RoiX = (int)Math.Round(def.X * 100);
            RoiY = (int)Math.Round(def.Y * 100);
            RoiWidth = (int)Math.Round(def.Width * 100);
            RoiHeight = (int)Math.Round(def.Height * 100);

            _alprEngine.ScaleRoi = new Rect2f(def.X, def.Y, def.Width, def.Height);
            RoiConfigService.Save(_alprEngine.ScaleRoi);
            RefreshCurrentOverlay();
        }

        [RelayCommand]
        public void ToggleRoiPanel()
        {
            IsRoiPanelExpanded = !IsRoiPanelExpanded;
        }

        partial void OnShowRoiOverlayChanged(bool value)
        {
            RefreshCurrentOverlay();
        }

        partial void OnEnableVehicleGuidedRoiChanged(bool value)
        {
            _alprEngine.EnableVehicleGuidedRoi = value;

            if (!IsStreaming)
            {
                Mat? rawCopy = null;
                lock (_frameLock)
                {
                    if (_latestRawFrame != null && !_latestRawFrame.IsDisposed && !_latestRawFrame.Empty())
                    {
                        rawCopy = _latestRawFrame.Clone();
                    }
                }

                if (rawCopy != null)
                {
                    using (rawCopy)
                    {
                        ProcessSingleFrame(rawCopy);
                    }
                }
            }
        }

        public void RefreshCurrentOverlay()
        {
            lock (_frameLock)
            {
                if (_latestRawFrame != null && !_latestRawFrame.IsDisposed && !_latestRawFrame.Empty() && !IsStreaming)
                {
                    using var overlayMat = OpenCvImageHelper.DrawRoiAndPlateOverlay(_latestRawFrame, _alprEngine.ScaleRoi, _latestWinningBox, null, ShowRoiOverlay, _latestActiveSubRoi, _latestDetectedVehicle);
                    LiveVideoFrame = OpenCvImageHelper.MatToBitmapSource(overlayMat);
                }
            }
        }

        /// <summary>
        /// Xử lý trực tiếp 1 khung hình Mat đồng bộ và cập nhật UI ngay lập tức (có khóa chống chồng chéo)
        /// </summary>
        public void ProcessSingleFrame(Mat mat)
        {
            if (mat == null || mat.IsDisposed || mat.Empty())
                return;

            if (!_inferenceLock.Wait(0))
                return;

            IsProcessingFrame = true;
            try
            {
                ProcessFrameCore(mat, updateRawFrame: true);
            }
            finally
            {
                IsProcessingFrame = false;
                _inferenceLock.Release();
            }
        }

        private void ProcessFrameCore(Mat mat, bool updateRawFrame)
        {
            if (updateRawFrame)
            {
                lock (_frameLock)
                {
                    _latestRawFrame?.Dispose();
                    _latestRawFrame = mat.Clone();
                }
            }

            var res = _alprEngine.ProcessFrame(mat);

            using var overlayMat = OpenCvImageHelper.DrawRoiAndPlateOverlay(mat, _alprEngine.ScaleRoi, res.BoundingBox, res.IsSuccess ? res.PlateNumber : null, ShowRoiOverlay, res.ActiveSubRoi, res.DetectedVehicleBox);
            LiveVideoFrame = OpenCvImageHelper.MatToBitmapSource(overlayMat);

            UpdateUiWithResult(res);
        }

        [RelayCommand]
        public void StartCamera()
        {
            var config = new CameraSourceConfig
            {
                SourceType = SelectedSourceType,
                WebcamIndex = WebcamIndex,
                RtspUrl = RtspUrl,
                VideoFilePath = VideoFilePath,
                ImageFilePath = ImageFilePath
            };

            _cameraService.Start(config);
            IsStreaming = true;
        }

        [RelayCommand]
        public void StopCamera()
        {
            _cameraService.Stop();
            IsStreaming = false;
            Fps = 0;
        }

        [RelayCommand]
        public void Snap()
        {
            if (!_inferenceLock.Wait(0))
                return;

            IsProcessingFrame = true;
            try
            {
                Mat? frameToProcess = null;
                lock (_frameLock)
                {
                    if (_latestRawFrame != null && !_latestRawFrame.IsDisposed && !_latestRawFrame.Empty())
                    {
                        frameToProcess = _latestRawFrame.Clone();
                    }
                }

                if (frameToProcess != null)
                {
                    using (frameToProcess)
                    {
                        var res = _alprEngine.ProcessFrame(frameToProcess);
                        if (!IsStreaming)
                        {
                            using var overlayMat = OpenCvImageHelper.DrawRoiAndPlateOverlay(frameToProcess, _alprEngine.ScaleRoi, res.BoundingBox, res.IsSuccess ? res.PlateNumber : null, ShowRoiOverlay, res.ActiveSubRoi, res.DetectedVehicleBox);
                            LiveVideoFrame = OpenCvImageHelper.MatToBitmapSource(overlayMat);
                        }
                        UpdateUiWithResult(res);
                    }
                }
                else if (!string.IsNullOrEmpty(ImageFilePath) && File.Exists(ImageFilePath))
                {
                    using var mat = Cv2.ImRead(ImageFilePath, ImreadModes.Color);
                    if (!mat.Empty())
                    {
                        ProcessFrameCore(mat, updateRawFrame: true);
                    }
                }
                else
                {
                    MessageBox.Show("Chưa có khung hình camera hoặc ảnh để nhận diện!\nVui lòng nhấn 'Chọn Ảnh Test' hoặc bắt đầu luồng Camera.", "Thông báo", MessageBoxButton.OK, MessageBoxImage.Information);
                }
            }
            finally
            {
                IsProcessingFrame = false;
                _inferenceLock.Release();
            }
        }

        [RelayCommand]
        public void CaptureSnap()
        {
            Snap();
        }

        [RelayCommand]
        public void SelectTestImage()
        {
            var dlg = new OpenFileDialog
            {
                Filter = "Image Files (*.jpg;*.jpeg;*.png;*.bmp;*.webp)|*.jpg;*.jpeg;*.png;*.bmp;*.webp|All Files (*.*)|*.*",
                Title = "Chọn file Ảnh biển số xe"
            };

            // Mặc định mở thư mục samples nếu có
            string samplesDir = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "..", "..", "samples");
            if (Directory.Exists(samplesDir))
            {
                dlg.InitialDirectory = Path.GetFullPath(samplesDir);
            }

            if (dlg.ShowDialog() == true)
            {
                if (IsStreaming)
                {
                    StopCamera();
                }

                ImageFilePath = dlg.FileName;
                IsAutoInference = false;
                SelectedSourceType = CameraSourceType.ImageFile;

                using var mat = Cv2.ImRead(ImageFilePath, ImreadModes.Color);
                if (!mat.Empty())
                {
                    ProcessSingleFrame(mat);
                }
                else
                {
                    MessageBox.Show($"Không thể đọc file ảnh: {ImageFilePath}", "Lỗi", MessageBoxButton.OK, MessageBoxImage.Error);
                }
            }
        }

        #region Folder Batch Testing (Chọn Thư Mục Test & Duyệt Ảnh)

        [DllImport("shlwapi.dll", CharSet = CharSet.Unicode, ExactSpelling = true)]
        private static extern int StrCmpLogicalW(string psz1, string psz2);

        private static int NaturalSortComparer(string a, string b)
        {
            try
            {
                if (OperatingSystem.IsWindows())
                {
                    return StrCmpLogicalW(a, b);
                }
            }
            catch { }
            return string.Compare(a, b, StringComparison.OrdinalIgnoreCase);
        }

        private void LoadAndRecognizeTestImage(int index)
        {
            if (TestFolderFiles.Count == 0 || index < 0 || index >= TestFolderFiles.Count)
                return;

            if (!_inferenceLock.Wait(0))
                return;

            IsProcessingFrame = true;
            try
            {
                if (IsStreaming)
                {
                    StopCamera();
                }

                CurrentTestFolderIndex = index;
                string filePath = TestFolderFiles[index];
                ImageFilePath = filePath;
                IsAutoInference = false;
                SelectedSourceType = CameraSourceType.ImageFile;
                TestFolderProgress = $"{index + 1}/{TestFolderFiles.Count}: {Path.GetFileName(filePath)}";

                if (File.Exists(filePath))
                {
                    using var mat = Cv2.ImRead(filePath, ImreadModes.Color);
                    if (!mat.Empty())
                    {
                        ProcessFrameCore(mat, updateRawFrame: true);
                    }
                }
            }
            finally
            {
                IsProcessingFrame = false;
                _inferenceLock.Release();
            }
        }

        [RelayCommand]
        public void SelectTestFolder()
        {
            var dlg = new OpenFolderDialog
            {
                Title = "Chọn thư mục chứa tập tin ảnh test biển số xe",
                Multiselect = false
            };

            // Mặc định mở thư mục samples nếu có
            string samplesDir = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "..", "..", "samples");
            if (Directory.Exists(samplesDir))
            {
                dlg.InitialDirectory = Path.GetFullPath(samplesDir);
            }

            if (dlg.ShowDialog() == true && !string.IsNullOrWhiteSpace(dlg.FolderName) && Directory.Exists(dlg.FolderName))
            {
                var supportedExts = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
                {
                    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
                };

                var files = Directory.EnumerateFiles(dlg.FolderName, "*.*", SearchOption.TopDirectoryOnly)
                    .Where(f => supportedExts.Contains(Path.GetExtension(f)))
                    .ToList();

                files.Sort(NaturalSortComparer);

                if (files.Count > 0)
                {
                    IsAutoInference = false;
                    SelectedSourceType = CameraSourceType.ImageFile;
                    TestFolderFiles = files;
                    HasTestFolderImages = true;
                    LoadAndRecognizeTestImage(0);
                    CameraStatus = $"Đã tải {files.Count} ảnh test";
                }
                else
                {
                    TestFolderFiles = new();
                    CurrentTestFolderIndex = -1;
                    TestFolderProgress = string.Empty;
                    HasTestFolderImages = false;
                    CameraStatus = "Thư mục không có ảnh hợp lệ (.jpg, .png, .bmp, .webp)";
                    MessageBox.Show("Thư mục đã chọn không chứa bất kỳ tập tin ảnh hợp lệ nào (.jpg, .jpeg, .png, .bmp, .webp).", "Thông báo", MessageBoxButton.OK, MessageBoxImage.Information);
                }
            }
        }

        [RelayCommand]
        public void NextTestImage()
        {
            if (TestFolderFiles.Count == 0)
                return;

            int nextIndex = (CurrentTestFolderIndex + 1) % TestFolderFiles.Count;
            LoadAndRecognizeTestImage(nextIndex);
        }

        [RelayCommand]
        public void PreviousTestImage()
        {
            if (TestFolderFiles.Count == 0)
                return;

            int prevIndex = (CurrentTestFolderIndex - 1 + TestFolderFiles.Count) % TestFolderFiles.Count;
            LoadAndRecognizeTestImage(prevIndex);
        }

        #endregion

        [RelayCommand]
        public void SelectImage()
        {
            SelectTestImage();
        }

        [RelayCommand]
        public void BrowseImageFile()
        {
            SelectTestImage();
        }

        [RelayCommand]
        public void BrowseVideoFile()
        {
            var dlg = new OpenFileDialog
            {
                Filter = "Video Files (*.mp4;*.avi;*.mkv;*.mov)|*.mp4;*.avi;*.mkv;*.mov|All Files (*.*)|*.*",
                Title = "Chọn file Video biển số xe"
            };

            if (dlg.ShowDialog() == true)
            {
                VideoFilePath = dlg.FileName;
                SelectedSourceType = CameraSourceType.VideoFile;
            }
        }

        [RelayCommand]
        public void ClearHistory()
        {
            History.Clear();
        }

        [RelayCommand]
        public void ExportCsv()
        {
            if (History.Count == 0)
            {
                MessageBox.Show("Chưa có dữ liệu lịch sử để xuất file!", "Thông báo", MessageBoxButton.OK, MessageBoxImage.Information);
                return;
            }

            var dlg = new SaveFileDialog
            {
                Filter = "CSV Files (*.csv)|*.csv",
                FileName = $"ALPR_History_{DateTime.Now:yyyyMMdd_HHmmss}.csv",
                Title = "Lưu lịch sử nhận diện ALPR"
            };

            if (dlg.ShowDialog() == true)
            {
                try
                {
                    var sb = new StringBuilder();
                    sb.AppendLine("Thời gian,Biển số,Loại phương tiện,Màu biển,Thời gian xử lý (ms),Độ tin cậy (%),Mô hình");

                    foreach (var item in History)
                    {
                        sb.AppendLine($"\"{item.FormattedTime}\",\"{item.PlateNumber}\",\"{item.VehicleType}\",\"{item.PlateColor}\",{item.ProcessingMs},{item.Confidence},\"{item.EngineUsed}\"");
                    }

                    File.WriteAllText(dlg.FileName, sb.ToString(), Encoding.UTF8);
                    MessageBox.Show($"Đã xuất thành công {History.Count} bản ghi ra file:\n{dlg.FileName}", "Thành công", MessageBoxButton.OK, MessageBoxImage.Information);
                }
                catch (Exception ex)
                {
                    MessageBox.Show($"Lỗi khi xuất file: {ex.Message}", "Lỗi", MessageBoxButton.OK, MessageBoxImage.Error);
                }
            }
        }

        public void Dispose()
        {
            _cameraService.Dispose();
            _alprWorker.Dispose();
            _alprEngine.Dispose();
            lock (_frameLock)
            {
                _latestRawFrame?.Dispose();
                _latestRawFrame = null;
            }
            _inferenceLock.Dispose();
            GC.SuppressFinalize(this);
        }
    }
}
