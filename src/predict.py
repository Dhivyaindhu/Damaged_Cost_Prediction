"""Inference helpers used by the Streamlit app (and usable from a notebook)."""
import json
import joblib
import numpy as np
import pandas as pd
from .config import CLASSES, METRICS_PATH, REGRESSOR_PATH, YOLO_WEIGHTS
from .features import FEATURE_COLUMNS, from_detections


def _load_bundle():
    """Load the regressor bundle. If it was saved with a different scikit-learn version
    (or is in the old format), retrain quickly from data/cost_data.csv instead of crashing."""
    try:
        bundle = joblib.load(REGRESSOR_PATH)
        if isinstance(bundle, dict) and "point" in bundle:
            return bundle
    except Exception:
        pass
    from .train_regressor import main as train
    train(tune=False, quiet=True)
    return joblib.load(REGRESSOR_PATH)


def load_models():
    from ultralytics import YOLO          # imported here so the module loads without it
    return YOLO(str(YOLO_WEIGHTS)), _load_bundle(), json.loads(METRICS_PATH.read_text())


def detect(yolo, pil_image, conf=0.25):
    """Returns (annotated RGB array, class ids, boxes, confidences)."""
    res = yolo.predict(np.array(pil_image.convert("RGB")), conf=conf, imgsz=640, verbose=False)[0]
    annotated = res.plot()[:, :, ::-1]                     # BGR -> RGB
    cls = res.boxes.cls.cpu().numpy().astype(int).tolist()
    boxes = res.boxes.xyxy.cpu().numpy().tolist()
    confs = res.boxes.conf.cpu().numpy().tolist()
    return annotated, cls, boxes, confs


def estimate_cost(bundle, cls, boxes, img_size, segment, age_years):
    """Returns (point estimate, low, high, feature row)."""
    w, h = img_size
    row = from_detections(cls, boxes, w, h, segment, age_years)
    X = pd.DataFrame([row])[FEATURE_COLUMNS]
    point = float(bundle["point"].predict(X)[0])
    low = float(bundle["low"].predict(X)[0])
    high = float(bundle["high"].predict(X)[0])
    low, high = min(low, point), max(high, point)           # keep the range around the estimate
    return point, low, high, row


def summarize(cls):
    return ", ".join(f"{cls.count(i)} {CLASSES[i]}" for i in sorted(set(cls))) or "none"
