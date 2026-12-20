"""Inference helpers used by the Streamlit app (and usable from a notebook)."""
import json
import joblib
import numpy as np
import pandas as pd
from ultralytics import YOLO
from .config import CLASSES, METRICS_PATH, REGRESSOR_PATH, YOLO_WEIGHTS
from .features import FEATURE_COLUMNS, from_detections


def load_models():
    return YOLO(str(YOLO_WEIGHTS)), joblib.load(REGRESSOR_PATH), json.loads(METRICS_PATH.read_text())


def detect(yolo, pil_image, conf=0.25):
    """Returns (annotated RGB array, class ids, boxes, confidences)."""
    res = yolo.predict(np.array(pil_image.convert("RGB")), conf=conf, verbose=False)[0]
    annotated = res.plot()[:, :, ::-1]                     # BGR -> RGB
    cls = res.boxes.cls.cpu().numpy().astype(int).tolist()
    boxes = res.boxes.xyxy.cpu().numpy().tolist()
    confs = res.boxes.conf.cpu().numpy().tolist()
    return annotated, cls, boxes, confs


def estimate_cost(regressor, cls, boxes, img_size, segment, age_years):
    w, h = img_size
    row = from_detections(cls, boxes, w, h, segment, age_years)
    X = pd.DataFrame([row])[FEATURE_COLUMNS]
    return float(regressor.predict(X)[0]), row


def summarize(cls):
    return ", ".join(f"{cls.count(i)} {CLASSES[i]}" for i in sorted(set(cls))) or "none"
