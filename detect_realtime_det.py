"""
Realtime YOLO detection + tracking for Oracle Bone Characters.
Designed for robot deployment: distance-robust (0-1m), works on cluttered
backgrounds, uses ultralytics built-in tracker for stable per-object IDs.

Per-detection output:
  GREEN box "REAL <class> <conf>"  if conf >= --threshold
  RED   box "NONE <class> <conf>"  otherwise
 py -3.13 detect_realtime_det.py
Controls:
  q  quit
  +  raise REAL threshold
  -  lower REAL threshold
  s  save current frame to ./snapshots/
"""
import argparse
from pathlib import Path
from datetime import datetime

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).parent
DEFAULT_WEIGHTS = ROOT / "runs" / "detect" / "oracle_det" / "weights" / "best.pt"

GREEN = (0, 200, 0)
RED = (0, 0, 200)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    p.add_argument("--source", default="0", help="webcam index or path to video/image")
    p.add_argument("--threshold", type=float, default=0.70,
                   help="conf >= this -> REAL (green); below -> NONE (red)")
    p.add_argument("--detect-conf", type=float, default=0.10,
                   help="min model conf to draw any box (low so NONE detections still show)")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=480)
    p.add_argument("--tracker", default="botsort.yaml",
                   help="ultralytics tracker yaml (botsort.yaml or bytetrack.yaml)")
    p.add_argument("--no-track", action="store_true",
                   help="disable tracking, use plain predict")
    return p.parse_args()


def open_source(src):
    if src.isdigit():
        cap = cv2.VideoCapture(int(src), cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {src}")
    return cap


def draw_box(frame, x1, y1, x2, y2, label, color, track_id=None):
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    tag = label if track_id is None else f"#{track_id} {label}"
    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    ty = max(20, y1 - 8)
    cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 8, ty + 4), color, -1)
    cv2.putText(frame, tag, (x1 + 4, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)


def main():
    args = parse_args()
    weights = Path(args.weights)
    if not weights.exists():
        raise FileNotFoundError(
            f"Weights not found: {weights}. Train the detector first with: py -3.13 train_det.py"
        )

    model = YOLO(str(weights))
    cap = open_source(args.source)
    threshold = args.threshold

    snap_dir = ROOT / "snapshots"
    print(f"Loaded {weights.name}. real_thr={threshold:.2f}, detect_conf={args.detect_conf:.2f}, "
          f"track={'off' if args.no_track else args.tracker}. Keys: q quit, +/- threshold, s snapshot.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if args.no_track:
            results = model.predict(
                frame, conf=args.detect_conf, iou=args.iou,
                imgsz=args.imgsz, verbose=False
            )
        else:
            results = model.track(
                frame, conf=args.detect_conf, iou=args.iou,
                imgsz=args.imgsz, persist=True,
                tracker=args.tracker, verbose=False
            )
        r = results[0]

        n_real = n_none = 0
        if r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            cls_ids = r.boxes.cls.cpu().numpy().astype(int)
            ids = r.boxes.id
            ids = ids.cpu().numpy().astype(int) if ids is not None else [None] * len(xyxy)

            for (x1, y1, x2, y2), conf, cid, tid in zip(xyxy, confs, cls_ids, ids):
                cls_name = r.names[cid]
                if conf >= threshold:
                    label = f"REAL {cls_name} {conf:.2f}"
                    color = GREEN
                    n_real += 1
                else:
                    label = f"NONE {cls_name} {conf:.2f}"
                    color = RED
                    n_none += 1
                draw_box(frame, int(x1), int(y1), int(x2), int(y2), label, color, tid)

        H, W = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (W, 32), (0, 0, 0), -1)
        status = f"REAL {n_real}  NONE {n_none}"
        cv2.putText(frame, status, (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREEN if n_real else (200, 200, 200), 2)
        info = f"thr={threshold:.2f}  detect>={args.detect_conf:.2f}"
        cv2.putText(frame, info, (W - 280, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("Oracle Bone Detector", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key in (ord("+"), ord("=")):
            threshold = min(0.99, threshold + 0.05)
            print(f"threshold -> {threshold:.2f}")
        elif key in (ord("-"), ord("_")):
            threshold = max(0.05, threshold - 0.05)
            print(f"threshold -> {threshold:.2f}")
        elif key == ord("s"):
            snap_dir.mkdir(exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            path = snap_dir / f"snap_{ts}.jpg"
            cv2.imwrite(str(path), frame)
            print(f"saved {path}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
