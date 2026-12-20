"""FastAPI backend for the Laptop Price Predictor valuation dashboard.

Every number the dashboard shows comes from here: the trained Pipeline,
its saved test metrics, and the dataset it was trained on.
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))  # so joblib can import laptop_price.features

from laptop_price import market  # noqa: E402
from laptop_price.features import RAW_FEATURES  # noqa: E402
from laptop_price.paths import ON_VERCEL, active_model_dir  # noqa: E402

DATA_PATH = BASE_DIR / "data" / "laptops.csv"
INDEX_HTML = BASE_DIR / "index.html"

NUMERIC = ("RAM", "Storage", "Screen")
# Each component's contribution is measured against this plain mainstream laptop
# (a new Lenovo IdeaPad, Core i5, 8 GB, 512 GB SSD, 15.6", integrated graphics).
REFERENCE = {"Brand": "Lenovo", "Model": "IdeaPad", "CPU": "Intel Core i5", "GPU": "Integrated",
             "RAM": 8.0, "Storage": 512.0, "Storage type": "SSD", "Screen": 15.6,
             "Touch": "No", "Status": "New"}
COMPONENTS = {  # dashboard component -> columns reset to the reference
    "CPU": ["CPU"], "GPU": ["GPU"], "Memory": ["RAM"], "Storage": ["Storage", "Storage type"],
    "Display": ["Screen", "Touch"], "Condition": ["Status"], "Brand": ["Brand", "Model"],
}
RAM_STEPS = [4, 8, 12, 16, 24, 32, 48, 64]

_state: dict[str, Any] = {}
_state_lock = threading.Lock()


def state() -> dict[str, Any]:
    """Model, metrics and data, loaded once and reloaded whenever a newer model is saved."""
    global _state
    model_dir = active_model_dir()
    model_path, metrics_path = model_dir / "laptop_pipeline.joblib", model_dir / "metrics.json"
    mtime = (str(model_dir), model_path.stat().st_mtime)
    if _state.get("mtime") == mtime:
        return _state
    with _state_lock:  # requests arrive in parallel: load once, then swap in whole
        if _state.get("mtime") != mtime:
            df = pd.read_csv(DATA_PATH)
            df["GPU"] = df["GPU"].fillna("Integrated")
            df["Storage type"] = df["Storage type"].fillna("SSD")
            _state = {"mtime": mtime, "model": joblib.load(model_path),
                      "metrics": json.loads(metrics_path.read_text()),
                      "data": df, "prices": np.sort(df["Final Price"].values)}
    return _state


def clean_row(payload: dict[str, Any]) -> dict[str, Any]:
    schema = state()["metrics"]["schema"]
    row = {}
    for col in RAW_FEATURES:
        meta = schema[col]
        val = payload.get(col)
        if val is None or val == "":
            val = meta["median"] if meta["type"] == "numeric" else meta["most_common"]
        row[col] = float(val) if col in NUMERIC else str(val)
    return row


app = FastAPI(title="Laptop Price Predictor")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/")
def home():
    return FileResponse(INDEX_HTML)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/metrics")
def metrics():
    return {k: v for k, v in state()["metrics"].items() if k != "schema"}


@app.get("/api/schema")
def schema():
    return state()["metrics"]["schema"]


# ---------------------------------------------------------------- training from the dashboard
# Training runs train.py in a child process and streams its progress back as
# JSON lines, so it works the same on a laptop and on Vercel (one request, no
# background jobs). Vercel functions get 1 vCPU and 300 s, so the cloud mode is
# a smaller search; the full 72-setting search is for running locally.
TRAIN_MODES = {
    "quick": {"label": "Quick · 20 settings · ~1 min", "N_ITER": 20},
    "full": {"label": "Full · 72 settings · ~3 min", "N_ITER": 72},
}
CLOUD_MODES = {
    "cloud": {"label": "Cloud · 12 settings · ~1.5 min", "N_ITER": 12, "PERM_REPEATS": 3, "N_JOBS": 1},
}
_train_lock = threading.Lock()


def _modes():
    return CLOUD_MODES if ON_VERCEL else TRAIN_MODES


@app.get("/api/train/modes")
def train_modes():
    return {"on_vercel": ON_VERCEL, "modes": [{"id": k, "label": v["label"]} for k, v in _modes().items()]}


@app.post("/api/train")
def train(payload: dict[str, Any] | None = None):
    modes = _modes()
    mode = (payload or {}).get("mode")
    cfg = modes.get(mode) or next(iter(modes.values()))

    def events():
        if not _train_lock.acquire(blocking=False):
            yield json.dumps({"type": "error", "message": "Training is already running."}) + "\n"
            return
        started = time.time()
        try:
            env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONWARNINGS": "ignore",
                   **{k: str(v) for k, v in cfg.items() if k != "label"}}
            proc = subprocess.Popen([sys.executable, str(BASE_DIR / "train.py")], cwd=BASE_DIR, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                line = line.rstrip()
                if not line:
                    continue
                m = re.match(r"STAGE (\d)/6 (.*)", line)
                ev = {"type": "stage", "stage": int(m.group(1)), "text": m.group(2)} if m else {"type": "log"}
                ev.update(line=line, elapsed=round(time.time() - started, 1))
                yield json.dumps(ev) + "\n"
            rc = proc.wait()
            if rc == 0:
                m = state()["metrics"]  # picks up the new model
                yield json.dumps({"type": "done", "elapsed": round(time.time() - started, 1),
                                  "best_model": m["best_model"], "test": m["test"],
                                  "temporary": ON_VERCEL}) + "\n"
            else:
                yield json.dumps({"type": "error", "message": f"train.py exited with code {rc}"}) + "\n"
        finally:
            _train_lock.release()

    return StreamingResponse(events(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


# ---------------------------------------------------------------- live eBay prices
@app.get("/api/market/config")
def market_config():
    return {**market.public_config(), "on_vercel": ON_VERCEL}


@app.post("/api/market/config")
def market_set_config(payload: dict[str, Any]):
    if ON_VERCEL:  # a public site must not let visitors change its keys
        return {"ok": False, "message": "On Vercel, add EBAY_CLIENT_ID and EBAY_CLIENT_SECRET as environment variables and redeploy."}
    cid, secret = str(payload.get("client_id", "")), str(payload.get("client_secret", ""))
    if not cid.strip() or not secret.strip():
        return {"ok": False, "message": "Both the App ID and the Cert ID are needed."}
    permanent = market.save_config(cid, secret, str(payload.get("marketplace", "EBAY_US")))
    return {"ok": True, "permanent": permanent, **market.public_config()}


@app.post("/api/market")
def market_prices(payload: dict[str, Any]):
    try:
        return market.live_prices(clean_row(payload))
    except market.MarketError as e:
        return {"configured": True, "error": str(e)}
    except Exception as e:  # never break the dashboard because of the live feed
        return {"configured": True, "error": f"Live lookup failed: {e}"}


@app.post("/api/predict")
def predict(payload: dict[str, Any]):
    s = state()
    m = s["metrics"]
    row = clean_row(payload)

    # One model call: the spec, one counterfactual per component, a RAM sweep,
    # and the same laptop in the other condition (New <-> Refurbished).
    batch, tags = [row], ["self"]
    for comp, cols in COMPONENTS.items():
        batch.append({**row, **{c: REFERENCE[c] for c in cols}})
        tags.append(comp)
    for r in RAM_STEPS:
        batch.append({**row, "RAM": float(r)})
        tags.append("ram")
    twin = "Refurbished" if row["Status"] == "New" else "New"
    batch.append({**row, "Status": twin})
    tags.append("twin")

    preds = s["model"].predict(pd.DataFrame(batch, columns=RAW_FEATURES))
    price = float(preds[0])
    lo = float(np.expm1(np.log1p(price) + m["interval"]["log_q_low"]))
    hi = float(np.expm1(np.log1p(price) + m["interval"]["log_q_high"]))

    drivers = [{"component": t, "delta": round(price - float(p), 2)}
               for t, p in zip(tags, preds) if t in COMPONENTS]
    ram_curve = [{"ram": r, "price": round(float(p), 2)}
                 for r, p in zip(RAM_STEPS, [p for t, p in zip(tags, preds) if t == "ram"])]
    percentile = float(np.searchsorted(s["prices"], price) / len(s["prices"]))

    # Closest real listings in the dataset: same CPU/GPU first, then nearest specs.
    df = s["data"]
    dist = (np.abs(np.log2(df["RAM"] / row["RAM"]))
            + np.abs(np.log2(df["Storage"].clip(lower=16) / max(row["Storage"], 16)))
            + 2 * (df["CPU"] != row["CPU"]) + 2 * (df["GPU"] != row["GPU"])
            + 0.7 * (df["Brand"] != row["Brand"]) + 0.5 * (df["Status"] != row["Status"])
            + np.abs(df["Screen"].fillna(15.6) - row["Screen"]) / 2)
    near = df.assign(_d=dist).nsmallest(4, "_d")
    comparables = [{"name": n, "price": round(float(p), 2), "status": st}
                   for n, p, st in zip(near["Laptop"], near["Final Price"], near["Status"])]

    return {
        "predicted_price": round(price, 2),
        "interval": {"low": round(lo, 2), "high": round(hi, 2), "level": m["interval"]["level"]},
        "drivers": drivers,
        "reference": REFERENCE,
        "ram_curve": ram_curve,
        "condition_twin": {"status": twin, "price": round(float(preds[-1]), 2)},
        "percentile": round(percentile, 4),
        "comparables": comparables,
        "input": row,
    }
