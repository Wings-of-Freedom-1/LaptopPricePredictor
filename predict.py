"""Reload the saved Pipeline with joblib and predict a new laptop.

    python predict.py                                  # example laptop
    python predict.py --brand Apple --model "MacBook Air" --cpu "Apple M2" --ram 8 --storage 256 --screen 13.6
    python predict.py --check                          # re-score the held-out test set
    python predict.py --ask                            # type the specs in, one by one

On Windows you can also double-click predict.bat (asks for the specs, then --check).

The saved file is the *whole* Pipeline (feature engineering + preprocessing +
model), so a raw row with the original 10 columns goes straight in: no manual
scaling or encoding needed.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))  # joblib needs laptop_price.features to unpickle the Pipeline
from laptop_price.paths import active_model_dir  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--status", default="New", choices=["New", "Refurbished"])
p.add_argument("--brand", default="Asus")
p.add_argument("--model", default="ROG")
p.add_argument("--cpu", default="AMD Ryzen 9")
p.add_argument("--ram", type=float, default=32)
p.add_argument("--storage", type=float, default=1000)
p.add_argument("--storage-type", default="SSD")
p.add_argument("--gpu", default="RTX 4070", help='use "Integrated" for no graphics card')
p.add_argument("--screen", type=float, default=16)
p.add_argument("--touch", default="No", choices=["Yes", "No"])
p.add_argument("--check", action="store_true", help="recompute the test metrics from the saved model")
p.add_argument("--ask", action="store_true", help="type the laptop's specs in one by one (Enter keeps the default)")
a = p.parse_args()

model_dir = active_model_dir()
pipeline = joblib.load(model_dir / "laptop_pipeline.joblib")
metrics = json.loads((model_dir / "metrics.json").read_text())
print(f"Loaded {model_dir / 'laptop_pipeline.joblib'}  ({metrics['best_model']}, trained {metrics['trained_at']})")

FIELDS = [  # (column, argparse attribute, is_number, hint)
    ("Status", "status", False, "New / Refurbished"), ("Brand", "brand", False, "e.g. Asus, HP, Apple, Lenovo"),
    ("Model", "model", False, "e.g. ROG, 15S, MacBook Air, ThinkPad"), ("CPU", "cpu", False, "e.g. Intel Core i5, AMD Ryzen 7, Apple M2"),
    ("RAM", "ram", True, "GB"), ("Storage", "storage", True, "GB, e.g. 512 or 1000"),
    ("Storage type", "storage_type", False, "SSD / eMMC"), ("GPU", "gpu", False, "e.g. RTX 4060, or Integrated"),
    ("Screen", "screen", True, "inches"), ("Touch", "touch", False, "Yes / No"),
]


def ask_specs(defaults: dict) -> dict:
    print("\nType the new laptop's specs (press Enter to keep the value in [brackets]):")
    out = {}
    for col, _, is_num, hint in FIELDS:
        while True:
            raw = input(f"  {col} ({hint}) [{defaults[col]}]: ").strip()
            if not raw:
                out[col] = defaults[col]
                break
            if is_num:
                try:
                    out[col] = float(raw)
                    break
                except ValueError:
                    print("    please type a number")
            else:
                out[col] = raw
                break
    return out


def predict_row(spec: dict) -> None:
    row = pd.DataFrame([spec])
    print("\nNew laptop:\n" + row.to_string(index=False))
    price = float(pipeline.predict(row)[0])
    lo = np.expm1(np.log1p(price) + metrics["interval"]["log_q_low"])
    hi = np.expm1(np.log1p(price) + metrics["interval"]["log_q_high"])
    print(f"\nPredicted price: €{price:,.0f}   (90% range €{lo:,.0f} – €{hi:,.0f})")


spec = {col: getattr(a, attr) for col, attr, _, _ in FIELDS}
if a.ask:
    while True:
        spec = ask_specs(spec)
        predict_row(spec)
        if input("\nPredict another laptop? (y/n) [n]: ").strip().lower() not in ("y", "yes"):
            break
else:
    predict_row(spec)

if a.check:
    # Rebuild the exact same split (same seed + stratification) and score the saved model.
    from sklearn.metrics import r2_score, root_mean_squared_error
    from sklearn.model_selection import train_test_split

    from laptop_price.features import RAW_FEATURES

    df = pd.read_csv(ROOT / "data" / "laptops.csv")
    df = df.drop_duplicates(subset=RAW_FEATURES + ["Final Price"]).reset_index(drop=True)
    X, y = df[RAW_FEATURES], df["Final Price"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=metrics["split"]["random_state"],
                                            stratify=pd.qcut(y, q=5, labels=False))
    pred = pipeline.predict(X_test)
    print(f"\nRe-scored held-out test ({len(y_test)} rows): RMSE €{root_mean_squared_error(y_test, pred):.2f}, "
          f"R² {r2_score(y_test, pred):.4f}")
    print(f"Saved in metrics.json:                 RMSE €{metrics['test']['rmse']:.2f}, R² {metrics['test']['r2']:.4f}")
