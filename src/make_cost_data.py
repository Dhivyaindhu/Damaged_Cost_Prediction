"""
Builds a SYNTHETIC cost dataset (INR) because no public dataset links damage photos to real repair bills.
Replace/extend with real garage quotes (data/real_quotes.csv) as soon as you can collect them.

Works with ANY class names in config.CLASSES: prices are matched by keyword (dent, scratch, glass...),
with a default for unknown names.

Run:  python -m src.make_cost_data
"""
import numpy as np
import pandas as pd
from .config import CLASSES, SEGMENTS, COST_CSV
from .features import build_row

# keyword -> (base cost per instance, extra cost if the box covered the whole image). Illustrative INR.
PROFILES = {
    "dent": (2500, 40000), "scratch": (1200, 15000), "crack": (4000, 30000),
    "glass": (9000, 25000), "shatter": (9000, 25000), "lamp": (6500, 12000), "light": (6500, 12000),
    "tire": (3000, 8000), "tyre": (3000, 8000), "bumper": (7000, 30000),
    "door": (8000, 35000), "bonnet": (9000, 40000), "hood": (9000, 40000),
}
DEFAULT_PROFILE = (3500, 20000)


def profile(class_name: str):
    n = class_name.lower()
    for key, val in PROFILES.items():
        if key in n:
            return val
    return DEFAULT_PROFILE


def make(n=5000, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        k = int(rng.integers(1, min(3, len(CLASSES)) + 1))      # 1-3 damage types
        chosen = rng.choice(CLASSES, size=k, replace=False)
        counts, areas, parts = {}, {}, 0.0
        for c in chosen:
            base, rate = profile(c)
            cnt = int(rng.integers(1, 4))
            area = float(np.clip(rng.beta(2, 8, size=cnt) * 0.35, 0.002, 0.6).sum())
            counts[c], areas[c] = cnt, area
            parts += cnt * base + area * rate
        segment = rng.choice(list(SEGMENTS))
        age = float(rng.integers(0, 16))
        age_factor = 1 - min(age, 15) * 0.02                      # older car -> cheaper parts
        labour = 800 + 0.10 * parts
        cost = (parts + labour) * SEGMENTS[segment] * age_factor
        cost *= rng.lognormal(0, 0.08)                            # real-world noise
        row = build_row(counts, areas, segment, age)
        row["cost_inr"] = round(cost / 100) * 100
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = make()
    COST_CSV.parent.mkdir(exist_ok=True)
    df.to_csv(COST_CSV, index=False)
    print(f"Saved {len(df)} rows -> {COST_CSV}")
    print(df["cost_inr"].describe())
