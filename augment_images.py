"""
Robocon Image Augmentation Script
Generates 50-100 multi-angle/perspective augmented images per folder.
Automatically removes background BEFORE augmenting (transparent PNG output).

Usage:
    python augment_images.py --input data/train/real --output data/train/real_augmented --count 80

Requirements:
    pip install Pillow numpy opencv-python rembg onnxruntime
"""

import sys
import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import cv2

# ── background removal ───────────────────────────────────────────────────────
try:
    from rembg import remove as rembg_remove, new_session
    _SESSION = new_session("u2net")   # download model once, reuse for all images
    REMBG_AVAILABLE = True
    print("[info] rembg loaded — background will be removed from source images.")
except ImportError:
    REMBG_AVAILABLE = False
    _SESSION = None
    print("[warn] rembg not installed — backgrounds will NOT be removed.")
    print("       Fix:  pip install rembg onnxruntime\n")
# ─────────────────────────────────────────────────────────────────────────────


# ═══════════════════════════════════════════════════════════════════════════════
#  BACKGROUND REMOVAL
# ═══════════════════════════════════════════════════════════════════════════════

def remove_background(img: Image.Image) -> Image.Image:
    """
    Remove background using rembg (U2Net model).
    Returns an RGBA image with transparent background.
    Falls back to original RGBA if rembg is unavailable.
    """
    if not REMBG_AVAILABLE:
        return img.convert("RGBA")
    result = rembg_remove(img, session=_SESSION)
    return result  # RGBA


# ═══════════════════════════════════════════════════════════════════════════════
#  AUGMENTATION TRANSFORMS  (all preserve RGBA alpha channel)
# ═══════════════════════════════════════════════════════════════════════════════

def rotate(img, angle=None):
    if angle is None:
        angle = random.uniform(-30, 30)
    fill = (0, 0, 0, 0) if img.mode == "RGBA" else (0, 0, 0)
    return img.rotate(angle, expand=True, fillcolor=fill)


def _warp(img, src_pts, dst_pts):
    has_alpha = img.mode == "RGBA"
    arr = np.array(img.convert("RGBA") if has_alpha else img.convert("RGB"))
    w, h = img.size
    M = cv2.getPerspectiveTransform(np.float32(src_pts), np.float32(dst_pts))
    out = cv2.warpPerspective(arr, M, (w, h))
    return Image.fromarray(out, "RGBA" if has_alpha else "RGB")


def simulate_top_view(img):
    w, h = img.size
    s = random.uniform(0.1, 0.25) * h
    return _warp(img, [[0,0],[w,0],[w,h],[0,h]], [[s,0],[w-s,0],[w,h],[0,h]])

def simulate_bottom_view(img):
    w, h = img.size
    s = random.uniform(0.1, 0.25) * h
    return _warp(img, [[0,0],[w,0],[w,h],[0,h]], [[0,0],[w,0],[w-s,h],[s,h]])

def simulate_left_view(img):
    w, h = img.size
    s = random.uniform(0.1, 0.25) * w
    return _warp(img, [[0,0],[w,0],[w,h],[0,h]], [[0,s],[w,0],[w,h],[0,h-s]])

def simulate_right_view(img):
    w, h = img.size
    s = random.uniform(0.1, 0.25) * w
    return _warp(img, [[0,0],[w,0],[w,h],[0,h]], [[0,0],[w,s],[w,h-s],[0,h]])

def simulate_bottom_left_view(img):
    return simulate_left_view(simulate_bottom_view(img))

def simulate_bottom_right_view(img):
    return simulate_right_view(simulate_bottom_view(img))

def simulate_top_left_view(img):
    return simulate_left_view(simulate_top_view(img))

def simulate_top_right_view(img):
    return simulate_right_view(simulate_top_view(img))

def flip_horizontal(img):
    return img.transpose(Image.FLIP_LEFT_RIGHT)

def flip_vertical(img):
    return img.transpose(Image.FLIP_TOP_BOTTOM)

def zoom_in(img, factor=None):
    if factor is None:
        factor = random.uniform(1.1, 1.5)
    w, h = img.size
    nw, nh = int(w * factor), int(h * factor)
    r = img.resize((nw, nh), Image.LANCZOS)
    left, top = (nw - w) // 2, (nh - h) // 2
    return r.crop((left, top, left + w, top + h))

def zoom_out(img, factor=None):
    if factor is None:
        factor = random.uniform(0.6, 0.9)
    w, h = img.size
    sw, sh = int(w * factor), int(h * factor)
    small = img.resize((sw, sh), Image.LANCZOS)
    fill = (0, 0, 0, 0) if img.mode == "RGBA" else (0, 0, 0)
    canvas = Image.new(img.mode, (w, h), fill)
    canvas.paste(small, ((w - sw) // 2, (h - sh) // 2))
    return canvas

def shear(img):
    has_alpha = img.mode == "RGBA"
    arr = np.array(img.convert("RGBA") if has_alpha else img.convert("RGB"))
    w, h = img.size
    M = np.float32([[1, random.uniform(-0.2, 0.2), 0],
                    [random.uniform(-0.2, 0.2), 1, 0]])
    out = cv2.warpAffine(arr, M, (w, h))
    return Image.fromarray(out, "RGBA" if has_alpha else "RGB")

def translate(img):
    has_alpha = img.mode == "RGBA"
    arr = np.array(img.convert("RGBA") if has_alpha else img.convert("RGB"))
    w, h = img.size
    M = np.float32([[1, 0, random.randint(-int(0.15*w), int(0.15*w))],
                    [0, 1, random.randint(-int(0.15*h), int(0.15*h))]])
    out = cv2.warpAffine(arr, M, (w, h))
    return Image.fromarray(out, "RGBA" if has_alpha else "RGB")

def _keep_alpha(fn, img):
    """Apply fn to RGB then restore original alpha."""
    alpha = img.split()[3] if img.mode == "RGBA" else None
    result = fn(img.convert("RGB"))
    if alpha:
        result = result.convert("RGBA")
        result.putalpha(alpha)
    return result

def add_noise(img):
    def _fn(i):
        arr = np.array(i).astype(np.float32)
        noise = np.random.normal(0, random.uniform(5, 20), arr.shape)
        return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))
    return _keep_alpha(_fn, img)

def adjust_brightness(img):
    return _keep_alpha(lambda i: ImageEnhance.Brightness(i).enhance(random.uniform(0.5, 1.8)), img)

def adjust_contrast(img):
    return _keep_alpha(lambda i: ImageEnhance.Contrast(i).enhance(random.uniform(0.6, 1.8)), img)

def blur_img(img):
    return _keep_alpha(lambda i: i.filter(ImageFilter.GaussianBlur(random.uniform(0.5, 2.5))), img)

def grayscale(img):
    return _keep_alpha(lambda i: i.convert("L").convert("RGB"), img)

def color_jitter(img):
    return _keep_alpha(lambda i: ImageEnhance.Color(i).enhance(random.uniform(0.5, 1.5)), img)


# ═══════════════════════════════════════════════════════════════════════════════
#  PRESET TABLE
# ═══════════════════════════════════════════════════════════════════════════════

ANGLE_PRESETS = [
    ("front",          lambda i: i),
    ("top",            simulate_top_view),
    ("bottom",         simulate_bottom_view),
    ("left",           simulate_left_view),
    ("right",          simulate_right_view),
    ("top_left",       simulate_top_left_view),
    ("top_right",      simulate_top_right_view),
    ("bottom_left",    simulate_bottom_left_view),
    ("bottom_right",   simulate_bottom_right_view),
    ("rot_cw15",       lambda i: rotate(i, 15)),
    ("rot_cw30",       lambda i: rotate(i, 30)),
    ("rot_cw45",       lambda i: rotate(i, 45)),
    ("rot_ccw15",      lambda i: rotate(i, -15)),
    ("rot_ccw30",      lambda i: rotate(i, -30)),
    ("rot_ccw45",      lambda i: rotate(i, -45)),
    ("flip_h",         flip_horizontal),
    ("flip_v",         flip_vertical),
    ("zoom_in",        zoom_in),
    ("zoom_out",       zoom_out),
    ("shear",          shear),
    ("translate",      translate),
    ("grayscale",      grayscale),
]

APPEARANCE_AUGMENTS = [add_noise, adjust_brightness, adjust_contrast, blur_img, color_jitter]


# ═══════════════════════════════════════════════════════════════════════════════
#  CORE LOGIC
# ═══════════════════════════════════════════════════════════════════════════════

def augment_image(img_rgba: Image.Image, count: int):
    results = []

    # Phase 1: all named presets first
    for name, fn in ANGLE_PRESETS:
        if len(results) >= count:
            break
        try:
            results.append((name, fn(img_rgba.copy())))
        except Exception as e:
            print(f"  [warn] preset '{name}': {e}")

    # Phase 2: random combos to fill remaining slots
    idx = len(results)
    geo_fns = [fn for _, fn in ANGLE_PRESETS]
    attempts = 0
    while len(results) < count and attempts < count * 10:
        attempts += 1
        aug = img_rgba.copy()
        for fn in random.sample(geo_fns, random.randint(1, 3)):
            try:
                aug = fn(aug)
            except Exception:
                pass
        if random.random() < 0.6:
            try:
                aug = random.choice(APPEARANCE_AUGMENTS)(aug)
            except Exception:
                pass
        results.append((f"combo_{idx:04d}", aug))
        idx += 1

    return results[:count]


def process_folder(img_folder: Path, output_root: Path, count: int):
    images = (list(img_folder.glob("*.png")) +
              list(img_folder.glob("*.jpg")) +
              list(img_folder.glob("*.jpeg")))
    if not images:
        print(f"  [skip] no images in {img_folder}")
        return 0

    src_path = images[0]
    try:
        src = Image.open(src_path).convert("RGB")
    except Exception as e:
        print(f"  [error] {src_path}: {e}")
        return 0

    # Step 1: remove background → RGBA
    print(f"  → {img_folder.name}: removing background ...", end=" ", flush=True)
    img_rgba = remove_background(src)
    print("done")

    # Step 2: save clean no-bg source + all augmentations
    out_dir = output_root / img_folder.name
    out_dir.mkdir(parents=True, exist_ok=True)
    img_rgba.save(out_dir / f"nobg_{src_path.stem}.png")   # transparent source

    variants = augment_image(img_rgba, count)
    for suffix, aug in variants:
        aug.save(out_dir / f"{src_path.stem}_{suffix}.png")

    print(f"     ✓ {len(variants)} augmented images saved → {out_dir}")
    return len(variants)


# ═══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Robocon multi-angle augmentation with background removal"
    )
    parser.add_argument("--input",  "-i", default="data/train/real",
                        help="Folder containing imgN/ sub-folders")
    parser.add_argument("--output", "-o", default="data/train/real_augmented",
                        help="Output root folder")
    parser.add_argument("--count",  "-n", type=int, default=80,
                        help="Augmented images per folder, 50–100 (default 80)")
    parser.add_argument("--seed",         type=int, default=42)
    args = parser.parse_args()

    count = max(50, min(100, args.count))
    random.seed(args.seed)
    np.random.seed(args.seed)

    input_root  = Path(args.input)
    output_root = Path(args.output)

    if not input_root.exists():
        print(f"[error] Input folder not found: {input_root}")
        sys.exit(1)

    img_folders = sorted(
        [p for p in input_root.iterdir() if p.is_dir()],
        key=lambda p: int("".join(filter(str.isdigit, p.name)) or 0)
    )
    if not img_folders:
        print(f"[error] No sub-folders found under {input_root}")
        sys.exit(1)

    print(f"\n{'─'*60}")
    print(f"  Robocon Augmentation  |  {count} imgs × {len(img_folders)} folders")
    print(f"  Background removal   :  {'ON  (rembg u2net)' if REMBG_AVAILABLE else 'OFF — pip install rembg onnxruntime'}")
    print(f"  Input  : {input_root}")
    print(f"  Output : {output_root}")
    print(f"{'─'*60}\n")

    total = 0
    for folder in img_folders:
        total += process_folder(folder, output_root, count)

    print(f"\n{'─'*60}")
    print(f"  Done!  Total images generated: {total}")
    print(f"{'─'*60}\n")


if __name__ == "__main__":
    main()