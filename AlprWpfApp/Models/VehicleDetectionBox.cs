using OpenCvSharp;

namespace AlprWpfApp.Models
{
    /// <summary>
    /// Kết quả phát hiện phương tiện giao thông (Car / Motorcycle / Bus / Truck) từ yolo_vehicle.onnx
    /// </summary>
    public class VehicleDetectionBox
    {
        public Rect BoundingBox { get; set; }
        public float Confidence { get; set; }
        public int ClassId { get; set; }
        public string Label { get; set; } = string.Empty;
    }
}
