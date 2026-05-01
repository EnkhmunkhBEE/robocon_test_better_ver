"""
Realtime YOLO classifier for Oracle Bone Characters.
Locates the symbol via contour detection, masks it onto a black background
(matches training distribution), then classifies with TTA across rotations.
Draws a bounding box: green = REAL, red = NONE.

Controls:
  q  quit
  +  raise threshold
  -  lower threshold
  i  invert threshold polarity (dark-on-light <-> light-on-dark)
  t  toggle TTA (rotation test-time augmentation)
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).parent
DEFAULT_WEIGHTS = ROOT / "runs" / "classify" / "oracle_cls" / "weights" / "best.pt"

GREEN = (0, 200, 0)
RED = (0, 0, 200)
GRAY = (180, 180, 180)

TTA_ANGLES = [0, 15, -15, 30, -30, 45, -45, 90, 180, 270]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    p.add_argument("--source", default="0", help="webcam index or path to video/image")
    p.add_argument("--threshold", type=float, default=0.70,
                   help="min top-1 softmax prob to call it REAL")
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--min-area-frac", type=float, default=0.01,
                   help="ignore contours smaller than this fraction of the frame")
    p.add_argument("--max-area-frac", type=float, default=0.85,
                   help="ignore contours larger than this fraction of the frame")
    p.add_argument("--pad", type=int, default=20, help="pixels of padding around detected box")
    p.add_argument("--smooth", type=float, default=0.5,
                   help="EMA smoothing factor for box jitter (0=off, 1=no smoothing)")
    p.add_argument("--no-tta", action="store_true", help="disable rotation TTA")
    return p.parse_args()


def open_source(src):
    if src.isdigit():
        cap = cv2.VideoCapture(int(src), cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {src}")
    return cap


def get_symbol_mask(frame, invert):
    """Return binary mask where the symbol is white (255), background black (0)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, binary = cv2.threshold(gray, 0, 255, flag | cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return binary


def find_symbol_box(mask, frame_shape, min_area, max_area):
    """Return (x, y, w, h) of the largest symbol-like contour, or None."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    H, W = frame_shape[:2]
    candidates = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if w < 10 or h < 10:
            continue
        if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:
            continue
        candidates.append((area, (x, y, w, h)))
    if not candidates:
        return None
    candidates.sort(key=lambda t: t[0], reverse=True)
    return candidates[0][1]


def isolate_symbol_on_black(frame, mask, box, pad, out_size=224):
    """Return symbol pixels on a black background, square-padded to out_size."""
    H, W = frame.shape[:2]
    x, y, w, h = box
    x0 = max(0, x - pad); y0 = max(0, y - pad)
    x1 = min(W, x + w + pad); y1 = min(H, y + h + pad)
    crop = frame[y0:y1, x0:x1]
    crop_mask = mask[y0:y1, x0:x1]
    if crop.size == 0:
        return None, (x0, y0, x1, y1)

    # symbol pixels only, rest black -> matches training (transparent->black)
    isolated = cv2.bitwise_and(crop, crop, mask=crop_mask)

    # square pad with black so resize preserves aspect ratio
    ch, cw = isolated.shape[:2]
    side = max(ch, cw)
    canvas = np.zeros((side, side, 3), dtype=np.uint8)
    oy = (side - ch) // 2
    ox = (side - cw) // 2
    canvas[oy:oy+ch, ox:ox+cw] = isolated
    canvas = cv2.resize(canvas, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return canvas, (x0, y0, x1, y1)


def rotate_image(img, angle):
    if angle == 0:
        return img
    if angle == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderValue=(0, 0, 0))


def classify_with_tta(model, crop, imgsz, use_tta):
    """Return (top1_idx, conf, name) — best confidence across rotations."""
    angles = TTA_ANGLES if use_tta else [0]
    best = (-1, -1.0, "")
    for ang in angles:
        img = rotate_image(crop, ang)
        r = model.predict(img, imgsz=imgsz, verbose=False)[0]
        probs = r.probs
        top1 = int(probs.top1)
        conf = float(probs.top1conf)
        if conf > best[1]:
            best = (top1, conf, r.names[top1])
    return best


def smooth_box(prev, new, alpha):
    if prev is None or alpha <= 0:
        return new
    return tuple(int(alpha * n + (1 - alpha) * p) for p, n in zip(prev, new))


def main():
    args = parse_args()
    weights = Path(args.weights)
    if not weights.exists():
        raise FileNotFoundError(f"Weights not found: {weights}. Train first with train_cls.py.")

    model = YOLO(str(weights))
    cap = open_source(args.source)
    threshold = args.threshold
    invert = True
    use_tta = not args.no_tta

    smoothed = None
    print(f"Loaded {weights.name}. thr={threshold:.2f}, tta={use_tta}. Keys: q quit, +/- threshold, i invert, t tta.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        H, W = frame.shape[:2]
        frame_area = H * W
        min_area = args.min_area_frac * frame_area
        max_area = args.max_area_frac * frame_area

        mask = get_symbol_mask(frame, invert)
        box = find_symbol_box(mask, frame.shape, min_area, max_area)
        smoothed = smooth_box(smoothed, box, args.smooth) if box else None

        label = "NO SYMBOL"
        color = GRAY

        if smoothed is not None:
            crop, (x0, y0, x1, y1) = isolate_symbol_on_black(
                frame, mask, smoothed, args.pad, out_size=args.imgsz
            )
            if crop is not None:
                top1, conf, cls_name = classify_with_tta(model, crop, args.imgsz, use_tta)

                if conf >= threshold:
                    label = f"REAL {cls_name} {conf:.2f}"
                    color = GREEN
                else:
                    label = f"NONE {cls_name} {conf:.2f}"
                    color = RED

                cv2.rectangle(frame, (x0, y0), (x1, y1), color, 3)
                tag_y = max(20, y0 - 10)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(frame, (x0, tag_y - th - 6), (x0 + tw + 8, tag_y + 4), color, -1)
                cv2.putText(frame, label, (x0 + 4, tag_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

        # status bar
        cv2.rectangle(frame, (0, 0), (W, 32), (0, 0, 0), -1)
        cv2.putText(frame, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        info = f"thr={threshold:.2f}  inv={'on' if invert else 'off'}  tta={'on' if use_tta else 'off'}"
        cv2.putText(frame, info, (W - 360, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("Oracle Bone Classifier", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key in (ord("+"), ord("=")):
            threshold = min(0.99, threshold + 0.05)
            print(f"threshold -> {threshold:.2f}")
        elif key in (ord("-"), ord("_")):
            threshold = max(0.05, threshold - 0.05)
            print(f"threshold -> {threshold:.2f}")
        elif key == ord("i"):
            invert = not invert
            smoothed = None
            print(f"invert -> {invert}")
        elif key == ord("t"):
            use_tta = not use_tta
            print(f"tta -> {use_tta}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
