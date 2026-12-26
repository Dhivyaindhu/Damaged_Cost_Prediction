from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

# MUST match the class order in your YOLO dataset's data.yaml
# (this is the CarDD order; change it if your dataset differs)
CLASSES = ['dent', 'scratch', 'crack', 'shattered_glass', 'broken_lamp', 'flat_tire']

# vehicle segment -> repair price multiplier (used only for the synthetic cost data)
SEGMENTS = {"hatchback": 1.0, "sedan": 1.3, "suv": 1.6, "luxury": 2.8}

YOLO_WEIGHTS = MODEL_DIR / "yolo_damage.pt"
REGRESSOR_PATH = MODEL_DIR / "cost_regressor.joblib"
METRICS_PATH = MODEL_DIR / "cost_metrics.json"
COST_CSV = DATA_DIR / "cost_data.csv"
REAL_CSV = DATA_DIR / "real_quotes.csv"        # optional: your real garage quotes
YOLO_METRICS_PATH = MODEL_DIR / "yolo_metrics.json"
DB_PATH = ROOT / "predictions.db"
