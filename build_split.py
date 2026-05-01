import random
import shutil
from pathlib import Path

ROOT = Path(__file__).parent
SRC = ROOT / "data" / "train" / "real_augmented"
DST = ROOT / "dataset_cls"
VAL_RATIO = 0.2
SEED = 42

random.seed(SEED)

if DST.exists():
    shutil.rmtree(DST)

classes = sorted([p for p in SRC.iterdir() if p.is_dir()], key=lambda p: p.name)
totals = {"train": 0, "val": 0}

for cls_dir in classes:
    images = sorted([p for p in cls_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}])
    random.shuffle(images)
    n_val = max(1, int(len(images) * VAL_RATIO))
    val_imgs = images[:n_val]
    train_imgs = images[n_val:]

    for split, imgs in (("train", train_imgs), ("val", val_imgs)):
        out_dir = DST / split / cls_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        for img in imgs:
            shutil.copy2(img, out_dir / img.name)
        totals[split] += len(imgs)

    print(f"{cls_dir.name}: {len(train_imgs)} train / {len(val_imgs)} val")

print(f"\nTotal: {totals['train']} train / {totals['val']} val across {len(classes)} classes")
print(f"Output: {DST}")
