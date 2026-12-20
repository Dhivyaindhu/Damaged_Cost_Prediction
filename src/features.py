"""Turns YOLO detections into the numeric feature row the regressor expects."""
from .config import CLASSES

FEATURE_COLUMNS = (
    [f"{c}_count" for c in CLASSES]
    + [f"{c}_area" for c in CLASSES]
    + ["total_count", "total_area", "segment", "age_years"]
)


def build_row(counts: dict, areas: dict, segment: str, age_years: float) -> dict:
    row = {}
    for c in CLASSES:
        row[f"{c}_count"] = int(counts.get(c, 0))
        row[f"{c}_area"] = float(areas.get(c, 0.0))
    row["total_count"] = sum(row[f"{c}_count"] for c in CLASSES)
    row["total_area"] = min(sum(row[f"{c}_area"] for c in CLASSES), 1.0)
    row["segment"] = segment
    row["age_years"] = float(age_years)
    return row


def from_detections(cls_ids, boxes_xyxy, img_w, img_h, segment, age_years) -> dict:
    """cls_ids: iterable of class indices; boxes_xyxy: iterable of (x1,y1,x2,y2) pixels."""
    counts = {c: 0 for c in CLASSES}
    areas = {c: 0.0 for c in CLASSES}
    img_area = float(img_w * img_h)
    for cid, (x1, y1, x2, y2) in zip(cls_ids, boxes_xyxy):
        name = CLASSES[int(cid)]
        counts[name] += 1
        areas[name] += max(0.0, x2 - x1) * max(0.0, y2 - y1) / img_area
    return build_row(counts, areas, segment, age_years)
