from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).parent
DATA = ROOT / "dataset" / "data.yaml"

model = YOLO("yolov8n.pt")
model.train(
    data=str(DATA),
    epochs=20,
    imgsz=320,
    batch=16,
    project=str(ROOT / "runs" / "detect"),
    name="oracle_det",
    exist_ok=True,
    patience=15,
    mosaic=1.0,
    mixup=0.1,
    degrees=180,
    translate=0.1,
    scale=0.6,
    fliplr=0.5,
    flipud=0.5,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
)
