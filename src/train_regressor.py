"""
Train the cost regressor.
 * compares Ridge / RandomForest / GradientBoosting / HistGradientBoosting (monotonic: more damage never lowers cost)
 * tunes the boosting models with RandomizedSearchCV
 * trains P10 / P90 quantile models -> a real prediction range instead of "+/- MAE"
 * if data/real_quotes.csv exists, 30% of it is held out and reported separately (the honest number)

Run:  python -m src.train_regressor
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (GradientBoostingRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .config import CLASSES, COST_CSV, METRICS_PATH, MODEL_DIR, REAL_CSV, REGRESSOR_PATH, SEGMENTS
from .features import FEATURE_COLUMNS

REAL_REPEAT = 5   # real quotes are rare and valuable: repeat them in the training set


def make_estimator(model):
    pre = ColumnTransformer(
        [("seg", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["segment"])],
        remainder="passthrough",
    )
    pipe = Pipeline([("pre", pre), ("model", model)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def monotonic_constraints():
    """[segment one-hots] + [counts, areas, total_count, total_area] (+1) + [age_years] (0)."""
    n_seg = len(SEGMENTS)
    n_pos = 2 * len(CLASSES) + 2
    return [0] * n_seg + [1] * n_pos + [0]


def evaluate(est, X, y):
    p = est.predict(X)
    return {"mae": float(mean_absolute_error(y, p)),
            "rmse": float(np.sqrt(mean_squared_error(y, p))),
            "r2": float(r2_score(y, p)),
            "mape_pct": float(np.mean(np.abs((y - p) / y)) * 100),
            "n": int(len(y))}


def main(tune=True, quiet=False):
    log = (lambda *a: None) if quiet else print
    df = pd.read_csv(COST_CSV)
    X, y = df[FEATURE_COLUMNS], df["cost_inr"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    real_te = None
    if REAL_CSV.exists():
        real = pd.read_csv(REAL_CSV)
        if len(real) >= 10:
            real_tr, real_te = train_test_split(real, test_size=0.3, random_state=42)
            X_tr = pd.concat([X_tr] + [real_tr[FEATURE_COLUMNS]] * REAL_REPEAT, ignore_index=True)
            y_tr = pd.concat([y_tr] + [real_tr["cost_inr"]] * REAL_REPEAT, ignore_index=True)
            log(f"Using {len(real_tr)} real quotes for training, {len(real_te)} held out.")

    hgb = HistGradientBoostingRegressor(monotonic_cst=monotonic_constraints(), random_state=42)
    gbr = GradientBoostingRegressor(random_state=42)
    fitted, cv_mae = {}, {}

    for name, model in {"ridge": Pipeline([("scale", StandardScaler()), ("m", Ridge())]),
                        "random_forest": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)}.items():
        est = make_estimator(model)
        cv_mae[name] = -cross_val_score(est, X_tr, y_tr, cv=3, scoring="neg_mean_absolute_error").mean()
        fitted[name] = est.fit(X_tr, y_tr)

    search_spaces = {
        "gradient_boosting": (gbr, {"regressor__model__n_estimators": [200, 400, 600],
                                    "regressor__model__max_depth": [2, 3, 4, 5],
                                    "regressor__model__learning_rate": [0.03, 0.05, 0.1],
                                    "regressor__model__subsample": [0.7, 0.85, 1.0]}),
        "hist_gb_monotonic": (hgb, {"regressor__model__learning_rate": [0.03, 0.05, 0.1, 0.2],
                                    "regressor__model__max_iter": [200, 400, 600],
                                    "regressor__model__max_leaf_nodes": [15, 31, 63],
                                    "regressor__model__min_samples_leaf": [10, 20, 40],
                                    "regressor__model__l2_regularization": [0.0, 0.1, 1.0]}),
    }
    for name, (model, space) in search_spaces.items():
        est = make_estimator(model)
        if tune:
            s = RandomizedSearchCV(est, space, n_iter=12, cv=3, scoring="neg_mean_absolute_error",
                                   random_state=42, n_jobs=-1).fit(X_tr, y_tr)
            fitted[name], cv_mae[name] = s.best_estimator_, -s.best_score_
        else:
            cv_mae[name] = -cross_val_score(est, X_tr, y_tr, cv=3, scoring="neg_mean_absolute_error").mean()
            fitted[name] = est.fit(X_tr, y_tr)

    for n, v in cv_mae.items():
        log(f"{n:20s} CV MAE: {v:,.0f}")
    best = min(cv_mae, key=cv_mae.get)
    point = fitted[best]

    q = dict(loss="quantile", n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42)
    low = make_estimator(GradientBoostingRegressor(alpha=0.10, **q)).fit(X_tr, y_tr)
    high = make_estimator(GradientBoostingRegressor(alpha=0.90, **q)).fit(X_tr, y_tr)

    metrics = {"model": best, "cv_mae": {k: float(v) for k, v in cv_mae.items()},
               "synthetic_test": evaluate(point, X_te, y_te)}
    inside = (y_te >= low.predict(X_te)) & (y_te <= high.predict(X_te))
    metrics["synthetic_test"]["range_coverage_pct"] = float(inside.mean() * 100)
    metrics["mae"] = metrics["synthetic_test"]["mae"]          # kept for older code paths
    if real_te is not None:
        Xr, yr = real_te[FEATURE_COLUMNS], real_te["cost_inr"]
        metrics["real_holdout"] = evaluate(point, Xr, yr)
        metrics["real_holdout"]["range_coverage_pct"] = float(
            ((yr >= low.predict(Xr)) & (yr <= high.predict(Xr))).mean() * 100)
        metrics["mae"] = metrics["real_holdout"]["mae"]
    log("\nBest model:", best)
    log(json.dumps({k: v for k, v in metrics.items() if k != "cv_mae"}, indent=2))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"point": point, "low": low, "high": high, "features": FEATURE_COLUMNS}, REGRESSOR_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
