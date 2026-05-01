from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).parent
DATA = ROOT / "dataset_cls"

model = YOLO("yolov8n-cls.pt")
model.train(
    data=str(DATA),
    epochs=30,
    imgsz=224,
    batch=32,
    project=str(ROOT / "runs" / "classify"),
    name="oracle_cls",
    exist_ok=True,
    patience=10,
)
