from ultralytics import YOLO
import os

# ============================================================
# AYARLAR
# ============================================================

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
YAML_PATH  = os.path.join(BASE_DIR, "yolo_dataset", "drone.yaml")
OUTPUT_DIR = os.path.join(BASE_DIR, "yolo_runs")

# ============================================================
# YOLOv8 EĞİTİM
# yolov8n = nano (en küçük, en hızlı) — CPU için ideal
# ============================================================
model = YOLO('yolov8n.pt')  

results = model.train(
    data    = YAML_PATH,
    epochs  = 30,
    imgsz   = 640,
    batch   = 8,          # RAM azsa 4'e düşür
    patience= 10,         # 10 epoch iyileşme olmazsa dur
    project = OUTPUT_DIR,
    name    = 'drone_yolo',
    verbose = True
)

print("\nEğitim tamamlandı!")
print(f"Model kaydedildi: {OUTPUT_DIR}/drone_yolo/weights/best.pt")