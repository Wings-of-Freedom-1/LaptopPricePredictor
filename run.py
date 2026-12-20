"""One-click launcher for the Laptop Price Predictor.

Double-click run.bat (Windows) or run.sh (Mac/Linux), or run:  python run.py

It will, only when needed:
  1. create a private Python environment in .venv
  2. install / update the packages in requirements.txt
  3. train the model (first run, when data/laptops.csv changed, or when the
     saved model can't be loaded by the installed scikit-learn)
then start the dashboard and open it in your browser.

Options:
  --retrain     train a fresh model before starting
  --port 8000   use another port
  --no-browser  don't open the browser
"""
import argparse
import hashlib
import os
import subprocess
import sys
import threading
import time
import venv
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
VPY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
REQS = ROOT / "requirements.txt"
STAMP = VENV / ".requirements-hash"


def say(msg):
    print(f"\n==> {msg}", flush=True)


def bootstrap():
    """Make sure .venv exists with the right packages, then re-run inside it."""
    if sys.version_info < (3, 12):
        sys.exit("Python 3.12 or newer is needed. Get it from https://www.python.org/downloads/")
    if not VPY.exists():
        say("First run: creating a Python environment in .venv (one time only)")
        venv.EnvBuilder(with_pip=True).create(VENV)
    want = hashlib.sha256(REQS.read_bytes()).hexdigest()
    if not STAMP.exists() or STAMP.read_text().strip() != want:
        say("Installing packages (one time only, needs internet)")
        subprocess.check_call([str(VPY), "-m", "pip", "install", "--upgrade", "pip", "-q"])
        subprocess.check_call([str(VPY), "-m", "pip", "install", "-r", str(REQS)])
        STAMP.write_text(want)
    return subprocess.call([str(VPY), str(ROOT / "run.py"), "--inside", *sys.argv[1:]])


def model_ok():
    """True if the saved model is newer than the data and loads with the installed scikit-learn."""
    model, data = ROOT / "model" / "laptop_pipeline.joblib", ROOT / "data" / "laptops.csv"
    if model.exists() and data.exists() and data.stat().st_mtime > model.stat().st_mtime:
        say("The dataset changed since the last training")
        return False
    code = ("import sys, joblib; sys.path.insert(0, r'%s'); "
            "joblib.load(r'%s')" % (ROOT, ROOT / "model" / "laptop_pipeline.joblib"))
    return (ROOT / "model" / "metrics.json").exists() and subprocess.call(
        [sys.executable, "-c", code], stderr=subprocess.DEVNULL) == 0


def main(args):
    os.chdir(ROOT)
    if args.retrain or not model_ok():
        say("Training the model (about 2-5 minutes)")
        if subprocess.call([sys.executable, "train.py"]) != 0:
            sys.exit("Training failed, see the messages above.")

    url = f"http://localhost:{args.port}"
    say(f"Dashboard running at {url}   (close this window or press Ctrl+C to stop)")
    if not args.no_browser:
        threading.Thread(target=lambda: (time.sleep(2), webbrowser.open(url)), daemon=True).start()
    import uvicorn
    uvicorn.run("api.index:app", host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--retrain", action="store_true")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    in_venv = Path(sys.prefix).resolve() == VENV.resolve()
    sys.exit(main(a) if (a.inside or in_venv) else bootstrap())
