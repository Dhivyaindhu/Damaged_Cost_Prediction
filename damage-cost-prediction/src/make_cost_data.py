"""
Builds a SYNTHETIC cost dataset (INR) because no public dataset links damage photos to real repair bills.
Replace/extend data/cost_data.csv with real garage quotes as soon as you can collect them.

Run:  python -m src.make_cost_data
"""
import numpy as np
import pandas as pd
from .config import CLASSES, SEGMENTS, COST_CSV
from .features import build_row

# illustrative INR figures -- calibrate with quotes from local garages
BASE_PER_INSTANCE = {"dent": 2500, "scratch": 1200, "crack": 4000,
                     "glass_shatter": 9000, "lamp_broken": 6500, "tire_flat": 3000}
EXTRA_IF_FULL_FRAME = {"dent": 40000, "scratch": 15000, "crack": 30000,
                       "glass_shatter": 25000, "lamp_broken": 12000, "tire_flat": 8000}


def make(n=5000, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        k = rng.integers(1, 4)                                   # 1-3 damage types
        chosen = rng.choice(CLASSES, size=k, replace=False)
        counts, areas, parts = {}, {}, 0.0
        for c in chosen:
            cnt = int(rng.integers(1, 4))
            area = float(np.clip(rng.beta(2, 8, size=cnt) * 0.35, 0.002, 0.6).sum())
            counts[c], areas[c] = cnt, area
            parts += cnt * BASE_PER_INSTANCE[c] + area * EXTRA_IF_FULL_FRAME[c]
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
