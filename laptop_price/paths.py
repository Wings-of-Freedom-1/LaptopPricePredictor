"""Where the model lives.

Locally the model is saved in model/. On read-only hosts such as Vercel, a model
retrained at runtime goes to a temporary folder instead, and the bundled model in
model/ is used until then.
"""
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUNDLED_MODEL_DIR = ROOT / "model"
RUNTIME_MODEL_DIR = Path(tempfile.gettempdir()) / "laptop-price-model"
ON_VERCEL = bool(os.environ.get("VERCEL"))


def _writable(d: Path) -> bool:
    try:
        d.mkdir(parents=True, exist_ok=True)
        probe = d / ".write-test"
        probe.write_text("ok")
        probe.unlink()
        return True
    except OSError:
        return False


def writable_model_dir() -> Path:
    if not ON_VERCEL and _writable(BUNDLED_MODEL_DIR):
        return BUNDLED_MODEL_DIR
    RUNTIME_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    return RUNTIME_MODEL_DIR


def active_model_dir() -> Path:
    """The newest complete model: a runtime-retrained one if present, else the bundled one."""
    rt = RUNTIME_MODEL_DIR
    if (rt / "laptop_pipeline.joblib").exists() and (rt / "metrics.json").exists():
        return rt
    return BUNDLED_MODEL_DIR
