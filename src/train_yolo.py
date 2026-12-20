"""
Train the damage detector (run on Google Colab with a T4 GPU).

Expected dataset layout (YOLO format, e.g. exported from Roboflow):
  data/damage_yolo/{train,valid,test}/{images,labels}  +  data/damage_yolo/data.yaml

Run:  python -m src.train_yolo            (env vars: YOLO_BASE, EPOCHS, IMGSZ, BATCH)
"""
import json
import os
import shutil
from ultralytics import YOLO
from .config import DATA_DIR, YOLO_METRICS_PATH, YOLO_WEIGHTS

DATA_YAML = DATA_DIR / "damage_yolo" / "data.yaml"

if __name__ == "__main__":
    base = os.environ.get("YOLO_BASE", "yolov8s.pt")      # yolov8n.pt = faster, yolov8m.pt = more accurate
    model = YOLO(base)
    model.train(
        data=str(DATA_YAML),
        epochs=int(os.environ.get("EPOCHS", 80)),
        imgsz=int(os.environ.get("IMGSZ", 640)),
        batch=int(os.environ.get("BATCH", 16)),
        patience=20,            # stop early when validation stops improving
        cos_lr=True,            # smoother learning-rate decay
        close_mosaic=10,        # last 10 epochs without mosaic augmentation
        degrees=8, hsv_v=0.4, fliplr=0.5,     # angle / lighting / mirror augmentation
        cache=True,             # faster epochs
        project="runs", name="damage", exist_ok=True,
    )

    best = "runs/damage/weights/best.pt"
    trained = YOLO(best)
    m = trained.val(data=str(DATA_YAML), split="test" if (DATA_YAML.parent / "test").exists() else "val")
    per_class = {}
    for i, c in enumerate(m.box.ap_class_index):
        per_class[trained.names[int(c)]] = {
            "precision": float(m.box.p[i]), "recall": float(m.box.r[i]), "ap50": float(m.box.ap50[i])}
    summary = {"base_model": base, "map50": float(m.box.map50), "map50_95": float(m.box.map),
               "precision": float(m.box.mp), "recall": float(m.box.mr), "per_class": per_class}
    print(json.dumps(summary, indent=2))

    YOLO_WEIGHTS.parent.mkdir(exist_ok=True)
    shutil.copy(best, YOLO_WEIGHTS)
    YOLO_METRICS_PATH.write_text(json.dumps(summary, indent=2))
    print("Saved ->", YOLO_WEIGHTS)
