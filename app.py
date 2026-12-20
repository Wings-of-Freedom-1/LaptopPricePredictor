"""Vercel entrypoint: Vercel looks for `app` in app.py. The app itself lives in api/index.py."""
from api.index import app  # noqa: F401
