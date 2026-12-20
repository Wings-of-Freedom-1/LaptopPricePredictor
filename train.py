"""Train the laptop price model.

End-to-end scikit-learn Pipeline:
    raw columns -> LaptopFeatures (cleaning + engineered hardware features)
               -> ColumnTransformer (impute/scale numerics, impute/one-hot categoricals)
               -> regressor, wrapped in TransformedTargetRegressor (log price)

The regressor *family* is itself a hyperparameter: one RandomizedSearchCV with
5-fold cross-validation compares Ridge, Random Forest, Extra Trees, Gradient
Boosting, HistGradientBoosting and a Ridge+GBR voting ensemble, each with its own search space. The winner is
scored once on a held-out 20% test set that the search never saw, and that
same fitted Pipeline is saved to model/laptop_pipeline.joblib (see predict.py).

Run:  python train.py
"""
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor,
                              HistGradientBoostingRegressor, RandomForestRegressor,
                              VotingRegressor)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             r2_score, root_mean_squared_error)
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from laptop_price.paths import writable_model_dir
from laptop_price.features import (ENGINEERED_CATEGORICAL, ENGINEERED_NUMERIC,
                                   RAW_FEATURES, LaptopFeatures)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "laptops.csv"
URL = "https://raw.githubusercontent.com/alexeygrigorev/datasets/master/laptops.csv"
TARGET = "Final Price"
SEED = 42
N_ITER = int(os.environ.get("N_ITER", 72))
CV_FOLDS = int(os.environ.get("CV_FOLDS", 5))
N_JOBS = int(os.environ.get("N_JOBS", -1))  # 1 on serverless hosts (no multiprocessing there)
PERM_REPEATS = int(os.environ.get("PERM_REPEATS", 10))

# ---------------------------------------------------------------- data
def stage(i, msg):
    # Lines starting with STAGE are read by the dashboard's Retrain panel.
    print(f"STAGE {i}/6 {msg}", flush=True)


stage(1, "Loading data")
if not DATA_PATH.exists():
    DATA_PATH.parent.mkdir(exist_ok=True)
    pd.read_csv(URL).to_csv(DATA_PATH, index=False)
df = pd.read_csv(DATA_PATH)
df = df.drop_duplicates(subset=RAW_FEATURES + [TARGET]).reset_index(drop=True)

X = df[RAW_FEATURES]
y = df[TARGET]

# Task: REGRESSION (target = price in euros), so there are no classes to balance.
# Split FIRST, before anything is learned from the data, so the test set stays unseen.
# Prices are skewed, so we stratify on price quintiles: train and test then get the
# same mix of cheap and expensive laptops (the regression version of stratify=y).
price_band = pd.qcut(y, q=5, labels=False)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=price_band)
print(f"Rows: {len(df)} -> train {len(X_train)} / test {len(X_test)} "
      f"(stratified on 5 price bands, random_state={SEED})")


def score(y_true, y_hat):
    return {
        "rmse": round(float(root_mean_squared_error(y_true, y_hat)), 2),
        "mae": round(float(mean_absolute_error(y_true, y_hat)), 2),
        "r2": round(float(r2_score(y_true, y_hat)), 4),
        "mape": round(float(mean_absolute_percentage_error(y_true, y_hat)), 4),
    }


# ---------------------------------------------------------------- pipeline
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]), ENGINEERED_NUMERIC),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=3,
                                 sparse_output=False)),
    ]), ENGINEERED_CATEGORICAL),
])


def make_pipeline(regressor):
    return Pipeline([
        ("features", LaptopFeatures()),
        ("preprocessor", preprocessor),
        # Prices are right-skewed: learn log(price), predict back in euros.
        ("model", TransformedTargetRegressor(regressor=regressor, func=np.log1p,
                                             inverse_func=np.expm1)),
    ])


R = "model__regressor"
search_space = [
    {R: [Ridge()], f"{R}__alpha": loguniform(1e-2, 1e2)},
    {R: [RandomForestRegressor(random_state=SEED, n_jobs=N_JOBS)],
     f"{R}__n_estimators": randint(150, 500), f"{R}__max_depth": [None, 12, 20, 30],
     f"{R}__min_samples_leaf": randint(1, 5), f"{R}__max_features": [0.3, 0.5, 0.8, 1.0]},
    {R: [ExtraTreesRegressor(random_state=SEED, n_jobs=N_JOBS)],
     f"{R}__n_estimators": randint(150, 500), f"{R}__max_depth": [None, 15, 25],
     f"{R}__min_samples_leaf": randint(1, 4), f"{R}__max_features": [0.3, 0.5, 0.8]},
    {R: [GradientBoostingRegressor(random_state=SEED)],
     f"{R}__n_estimators": randint(200, 700), f"{R}__learning_rate": loguniform(0.02, 0.2),
     f"{R}__max_depth": randint(2, 6), f"{R}__subsample": uniform(0.6, 0.4)},
    {R: [HistGradientBoostingRegressor(random_state=SEED)],
     f"{R}__max_iter": randint(200, 800), f"{R}__learning_rate": loguniform(0.02, 0.2),
     f"{R}__max_leaf_nodes": randint(15, 63), f"{R}__l2_regularization": loguniform(1e-3, 1.0)},
    # Blend of a linear model (smooth, extrapolates) and boosted trees (interactions).
    {R: [VotingRegressor([("ridge", Ridge()),
                          ("gbr", GradientBoostingRegressor(random_state=SEED))])],
     f"{R}__ridge__alpha": loguniform(1e-1, 1e1),
     f"{R}__gbr__n_estimators": randint(300, 700), f"{R}__gbr__learning_rate": loguniform(0.02, 0.1),
     f"{R}__gbr__max_depth": randint(3, 6), f"{R}__gbr__subsample": uniform(0.6, 0.4),
     f"{R}__weights": [None, [1, 2], [2, 1]]},
]

cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
search = RandomizedSearchCV(
    make_pipeline(Ridge()), search_space, n_iter=N_ITER, cv=cv,
    scoring={"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"},
    refit="rmse", n_jobs=N_JOBS, random_state=SEED, verbose=1,
)
stage(2, f"Searching {N_ITER} model settings x {CV_FOLDS}-fold CV = {N_ITER * CV_FOLDS} fits")
t0 = time.time()
search.fit(X_train, y_train)
search_seconds = time.time() - t0
best = search.best_estimator_

# ---------------------------------------------------------------- leaderboard (CV only)
res = pd.DataFrame(search.cv_results_)
res["family"] = res[f"param_{R}"].map(lambda m: type(m).__name__)
board = (res.sort_values("mean_test_rmse", ascending=False)
            .groupby("family", as_index=False).first()
            .sort_values("mean_test_rmse", ascending=False))
leaderboard = [{
    "model": r.family,
    "cv_rmse": round(-r.mean_test_rmse, 2),
    "cv_rmse_std": round(r.std_test_rmse, 2),
    "cv_mae": round(-r.mean_test_mae, 2),
    "cv_r2": round(r.mean_test_r2, 4),
    "candidates_tried": int((res.family == r.family).sum()),
} for r in board.itertuples()]

# ---------------------------------------------------------------- held-out test (touched once)
stage(3, "Scoring on the held-out test set")
y_pred = best.predict(X_test)
test = score(y_test, y_pred)

# Baselines, scored on the same test set only for comparison (they choose nothing):
# 1. "Dummy": always predicts the training-set median price. Any real model must beat it.
dummy_test = score(y_test, DummyRegressor(strategy="median").fit(X_train, y_train).predict(X_test))
# 2. The project's original setup (raw features, RF, no log target).
baseline = Pipeline([
    ("preprocessor", ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]),
         ["RAM", "Storage", "Screen"]),
        ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                          ("o", OneHotEncoder(handle_unknown="ignore"))]),
         ["Status", "Brand", "Model", "CPU", "Storage type", "GPU", "Touch"]),
    ])),
    ("model", RandomForestRegressor(n_estimators=100, min_samples_split=5, random_state=SEED)),
]).fit(X_train, y_train)
baseline_test = score(y_test, baseline.predict(X_test))

# Residuals (actual - predicted): where the model is off, by price band.
resid = y_test.values - y_pred
pct_err = np.abs(resid) / y_test.values
bands = pd.cut(y_test.values, [0, 600, 1200, 2500, np.inf], labels=["<600", "600-1200", "1200-2500", ">2500"])
residuals = {
    "mean": round(float(resid.mean()), 2),  # ~0 means no systematic over/under-pricing
    "median": round(float(np.median(resid)), 2),
    "within_10pct": round(float((pct_err <= 0.10).mean()), 4),
    "within_20pct": round(float((pct_err <= 0.20).mean()), 4),
    "mae_by_band": {str(b): round(float(np.abs(resid[bands == b]).mean()), 2)
                    for b in bands.categories if (bands == b).any()},
}
cv_test_gap = round(float(test["rmse"] - (-search.best_score_)), 2)

# ---------------------------------------------------------------- prediction interval
stage(4, "Calibrating the 90% price range")
# Out-of-fold predictions on the training split give honest residuals; their
# 5th/95th percentiles (in log space) become a 90% interval around any estimate.
oof = cross_val_predict(best, X_train, y_train, cv=cv, n_jobs=N_JOBS)
log_resid = np.log1p(y_train.values) - np.log1p(oof)
q_lo, q_hi = np.quantile(log_resid, [0.05, 0.95])
lo = np.expm1(np.log1p(y_pred) + q_lo)
hi = np.expm1(np.log1p(y_pred) + q_hi)
interval = {
    "level": 0.90,
    "log_q_low": float(q_lo),
    "log_q_high": float(q_hi),
    "test_coverage": round(float(np.mean((y_test.values >= lo) & (y_test.values <= hi))), 4),
}

# ---------------------------------------------------------------- importance
stage(5, "Measuring feature importance")
perm = permutation_importance(best, X_test, y_test, n_repeats=PERM_REPEATS, random_state=SEED,
                              scoring="neg_root_mean_squared_error", n_jobs=N_JOBS)
importance = sorted(
    [{"feature": f, "rmse_increase": round(float(m), 2)}
     for f, m in zip(RAW_FEATURES, perm.importances_mean)],
    key=lambda d: -d["rmse_increase"])

# ---------------------------------------------------------------- save
stage(6, "Saving the model")
# We save exactly the Pipeline that was scored above (refit by the search on the
# training split), so the saved model reproduces the reported test metrics.
final = best
out = writable_model_dir()

schema = {}
for col in RAW_FEATURES:
    if col in ("RAM", "Storage", "Screen"):
        s = X[col].dropna()
        schema[col] = {"type": "numeric", "min": float(s.min()), "max": float(s.max()),
                       "median": float(s.median()),
                       "options": sorted(float(v) for v in s.value_counts().index[:25])}
    else:
        s = X[col].fillna("Integrated" if col == "GPU" else "SSD").astype(str)
        schema[col] = {"type": "categorical", "options": sorted(s.unique().tolist()),
                       "most_common": s.mode()[0]}
# Which models each brand actually sells, so the UI can filter the dropdown.
schema["Model"]["by_brand"] = {b: sorted(g["Model"].unique().tolist())
                               for b, g in X.groupby("Brand")}

best_params = {}
for k, v in search.best_params_.items():
    if k == R:
        continue
    v = v.item() if hasattr(v, "item") else v
    best_params[k.replace(f"{R}__", "")] = round(v, 5) if isinstance(v, float) else v

counts, edges = np.histogram(y, bins=48, range=(0, float(np.quantile(y, 0.99))))
metrics = {
    "trained_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
    "trained_at_unix": int(time.time()),
    "dataset": {"rows": int(len(df)), "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
                "currency": "EUR", "source": URL},
    "best_model": type(best.named_steps["model"].regressor).__name__,
    "best_params": best_params,
    "cv": {"folds": CV_FOLDS, "candidates": N_ITER, "total_fits": N_ITER * CV_FOLDS, "seconds": round(search_seconds, 1),
           "rmse": round(-search.best_score_, 2)},
    "leaderboard": leaderboard,
    "test": test,
    "baseline_test": baseline_test,
    "dummy_test": dummy_test,
    "residuals": residuals,
    "cv_test_gap_rmse": cv_test_gap,
    "split": {"test_size": 0.2, "stratify": "5 price quintiles", "random_state": SEED},
    "interval": interval,
    "permutation_importance": importance,
    "test_points": [[round(float(a), 1), round(float(p), 1)] for a, p in zip(y_test, y_pred)],
    "price_histogram": {"counts": counts.tolist(), "edges": [round(float(e), 1) for e in edges]},
    "schema": schema,
}
# Write to temp files then swap, so a running dashboard never reads a half-written model.
joblib.dump(final, out / "laptop_pipeline.joblib.tmp", compress=3)
(out / "metrics.json.tmp").write_text(json.dumps(metrics, indent=2))
os.replace(out / "laptop_pipeline.joblib.tmp", out / "laptop_pipeline.joblib")
os.replace(out / "metrics.json.tmp", out / "metrics.json")

print(f"\nSearch: {N_ITER} candidates x {CV_FOLDS} folds = {N_ITER * CV_FOLDS} fits (+1 refit) in {search_seconds:.0f}s")
print(pd.DataFrame(leaderboard).to_string(index=False))
print(f"\nBest: {metrics['best_model']} {best_params}")
print(f"CV RMSE (train folds): {-search.best_score_:.2f}")
print(f"Held-out test : {test}")
print(f"  gap test - CV RMSE: {cv_test_gap:+.2f}")
print(f"Original-model baseline test: {baseline_test}")
print(f"Dummy (median) baseline test: {dummy_test}")
print(f"Residuals: {residuals}")
print(f"90% interval coverage on test: {interval['test_coverage']:.1%}")
