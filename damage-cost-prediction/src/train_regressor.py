"""
Compare regressors with cross-validation, keep the best, report test metrics.
Run:  python -m src.train_regressor
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .config import COST_CSV, METRICS_PATH, MODEL_DIR, REGRESSOR_PATH
from .features import FEATURE_COLUMNS


def make_pipeline(model):
    pre = ColumnTransformer(
        [("seg", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["segment"])],
        remainder="passthrough",
    )
    pipe = Pipeline([("pre", pre), ("model", model)])
    # predict log(cost): repair costs are right-skewed
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def main():
    df = pd.read_csv(COST_CSV)
    X, y = df[FEATURE_COLUMNS], df["cost_inr"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    candidates = {
        "ridge": Pipeline([("scale", StandardScaler()), ("m", Ridge())]),
        "random_forest": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
        "gradient_boosting": GradientBoostingRegressor(random_state=42),
    }
    results = {}
    for name, m in candidates.items():
        est = make_pipeline(m)
        cv = -cross_val_score(est, X_tr, y_tr, cv=5, scoring="neg_mean_absolute_error").mean()
        results[name] = cv
        print(f"{name:18s} CV MAE: {cv:,.0f}")

    best = min(results, key=results.get)
    final = make_pipeline(candidates[best]).fit(X_tr, y_tr)
    pred = final.predict(X_te)
    metrics = {
        "model": best,
        "mae": float(mean_absolute_error(y_te, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_te, pred))),
        "r2": float(r2_score(y_te, pred)),
        "mape_pct": float(np.mean(np.abs((y_te - pred) / y_te)) * 100),
        "cv_mae": results,
    }
    print("\nBest:", best, {k: round(v, 3) for k, v in metrics.items() if isinstance(v, float)})
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(final, REGRESSOR_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
