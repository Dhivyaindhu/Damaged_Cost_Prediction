"""
Train the damage detector (best run on Google Colab with a free T4 GPU).

Expected dataset layout (YOLO format, e.g. exported from Roboflow):
  data/damage_yolo/{train,valid,test}/{images,labels}  +  data/damage_yolo/data.yaml

Run:  python -m src.train_yolo
"""
import shutil
from ultralytics import YOLO
from .config import DATA_DIR, YOLO_WEIGHTS

DATA_YAML = DATA_DIR / "damage_yolo" / "data.yaml"

if __name__ == "__main__":
    model = YOLO("yolov8s.pt")             # use yolov8n.pt if your GPU is small
    model.train(
        data=str(DATA_YAML), epochs=60, imgsz=640, batch=16,
        patience=15, project="runs", name="damage", exist_ok=True,
    )
    metrics = model.val()
    print("mAP50:", metrics.box.map50, " mAP50-95:", metrics.box.map)
    YOLO_WEIGHTS.parent.mkdir(exist_ok=True)
    shutil.copy("runs/damage/weights/best.pt", YOLO_WEIGHTS)
    print("Saved ->", YOLO_WEIGHTS)
