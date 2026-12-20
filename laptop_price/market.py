"""Live eBay asking prices for a laptop spec, via eBay's official Browse API.

Setup: create a free keyset at https://developer.ebay.com (Production "App ID" and
"Cert ID"), then either paste them into the dashboard's Live market panel or put
them in a file called .env in the project folder:

    EBAY_CLIENT_ID=your-app-id
    EBAY_CLIENT_SECRET=your-cert-id
    EBAY_MARKETPLACE=EBAY_US

Only the Python standard library is used. Results are cached for 10 minutes.
These are *asking* prices of active listings, not sold prices.
"""
import base64
import json
import os
import tempfile
import statistics
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"
# On read-only hosts (Vercel) keys typed into the dashboard go here and last until
# the server instance restarts. For a permanent setup use environment variables.
TMP_ENV_PATH = Path(tempfile.gettempdir()) / "laptop-price-ebay.env"
ENV_KEYS = ("EBAY_CLIENT_ID", "EBAY_CLIENT_SECRET", "EBAY_MARKETPLACE")
API = "https://api.ebay.com"
SCOPE = "https://api.ebay.com/oauth/api_scope"
LAPTOP_CATEGORY = "177"  # PC Laptops & Netbooks
MARKETPLACES = {  # marketplace id -> its listing currency
    "EBAY_US": "USD", "EBAY_GB": "GBP", "EBAY_DE": "EUR", "EBAY_FR": "EUR", "EBAY_IT": "EUR",
    "EBAY_ES": "EUR", "EBAY_AU": "AUD", "EBAY_CA": "CAD",
}
# eBay condition ids: 1000 New, 1500 New other, 2000-2500 refurbished grades.
CONDITIONS = {"New": "1000|1500", "Refurbished": "2000|2010|2020|2030|2500"}

_lock = threading.Lock()
_token = {"value": None, "expires": 0.0}
_cache: dict[str, tuple[float, dict]] = {}


# ---------------------------------------------------------------- config
def _read_env_file(path: Path) -> dict:
    cfg = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip().strip('"').strip("'")
    return cfg


def read_config() -> dict:
    """Environment variables (e.g. set in Vercel) < .env file < keys saved from the dashboard."""
    cfg = {k: os.environ[k] for k in ENV_KEYS if os.environ.get(k)}
    for path in (ENV_PATH, TMP_ENV_PATH):
        cfg.update({k: v for k, v in _read_env_file(path).items() if v})
    return cfg


def configured() -> bool:
    c = read_config()
    return bool(c.get("EBAY_CLIENT_ID") and c.get("EBAY_CLIENT_SECRET"))


def save_config(client_id: str, client_secret: str, marketplace: str) -> bool:
    """Returns True if saved permanently (.env), False if only for this server instance."""
    new = dict(EBAY_CLIENT_ID=client_id.strip(), EBAY_CLIENT_SECRET=client_secret.strip(),
               EBAY_MARKETPLACE=marketplace if marketplace in MARKETPLACES else "EBAY_US")
    permanent = True
    try:
        cfg = {**_read_env_file(ENV_PATH), **new}
        ENV_PATH.write_text("".join(f"{k}={v}\n" for k, v in cfg.items()), encoding="utf-8")
    except OSError:  # read-only file system, e.g. Vercel
        TMP_ENV_PATH.write_text("".join(f"{k}={v}\n" for k, v in new.items()), encoding="utf-8")
        permanent = False
    with _lock:
        _token.update(value=None, expires=0.0)
        _cache.clear()
    return permanent


def public_config() -> dict:
    c = read_config()
    cid = c.get("EBAY_CLIENT_ID", "")
    return {"configured": configured(), "marketplace": c.get("EBAY_MARKETPLACE", "EBAY_US"),
            "client_id_hint": (cid[:6] + "…") if cid else "", "marketplaces": list(MARKETPLACES)}


# ---------------------------------------------------------------- http
class MarketError(Exception):
    pass


def _http(req: urllib.request.Request) -> dict:
    try:
        with urllib.request.urlopen(req, timeout=12) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="ignore")[:300]
        if e.code in (400, 401) and "invalid_client" in body:
            raise MarketError("eBay rejected the keys. Check the App ID and Cert ID (Production keyset).")
        raise MarketError(f"eBay returned HTTP {e.code}: {body}")
    except urllib.error.URLError as e:
        raise MarketError(f"Could not reach eBay ({e.reason}). Check your internet connection.")


def _get_token(cfg: dict) -> str:
    with _lock:
        if _token["value"] and time.time() < _token["expires"] - 60:
            return _token["value"]
    auth = base64.b64encode(f"{cfg['EBAY_CLIENT_ID']}:{cfg['EBAY_CLIENT_SECRET']}".encode()).decode()
    data = urllib.parse.urlencode({"grant_type": "client_credentials", "scope": SCOPE}).encode()
    req = urllib.request.Request(f"{API}/identity/v1/oauth2/token", data=data, method="POST", headers={
        "Authorization": f"Basic {auth}", "Content-Type": "application/x-www-form-urlencoded"})
    res = _http(req)
    with _lock:
        _token.update(value=res["access_token"], expires=time.time() + int(res.get("expires_in", 7200)))
    return res["access_token"]


def _search(cfg: dict, q: str, status: str, currency: str) -> dict:
    flt = [f"price:[150..],priceCurrency:{currency}", "buyingOptions:{FIXED_PRICE}"]
    if status in CONDITIONS:
        flt.append("conditionIds:{%s}" % CONDITIONS[status])
    params = urllib.parse.urlencode({"q": q[:100], "category_ids": LAPTOP_CATEGORY,
                                     "filter": ",".join(flt), "limit": 100})
    req = urllib.request.Request(f"{API}/buy/browse/v1/item_summary/search?{params}", headers={
        "Authorization": f"Bearer {_get_token(cfg)}",
        "X-EBAY-C-MARKETPLACE-ID": cfg.get("EBAY_MARKETPLACE", "EBAY_US")})
    return _http(req)


# ---------------------------------------------------------------- query building
def _cpu_terms(cpu: str) -> str:
    for prefix in ("Intel Evo Core ", "Intel Core ", "AMD ", "Apple ", "Intel ", "Qualcomm "):
        if cpu.startswith(prefix):
            return cpu[len(prefix):]
    return cpu


def queries_for(spec: dict) -> list[str]:
    """From most to least specific; the first with enough listings is used."""
    brand, model = spec.get("Brand", ""), spec.get("Model", "")
    cpu = _cpu_terms(spec.get("CPU", ""))
    gpu = spec.get("GPU", "Integrated")
    gpu = "" if gpu == "Integrated" else gpu
    ram = f"{int(float(spec.get('RAM', 0)))}GB" if spec.get("RAM") else ""
    model = "" if model.lower() == brand.lower() else model
    parts = [
        [brand, model, cpu, gpu, ram],
        [brand, model, cpu, gpu],
        [brand, model, gpu or cpu],
        [brand, cpu, gpu],
    ]
    out = []
    for p in parts:
        q = " ".join(x for x in p if x).strip()
        if q and q not in out:
            out.append(q)
    return out


# ---------------------------------------------------------------- public
def live_prices(spec: dict, min_listings: int = 5) -> dict:
    cfg = read_config()
    if not (cfg.get("EBAY_CLIENT_ID") and cfg.get("EBAY_CLIENT_SECRET")):
        return {"configured": False}
    market = cfg.get("EBAY_MARKETPLACE", "EBAY_US")
    currency = MARKETPLACES.get(market, "USD")
    status = spec.get("Status", "New")
    key = json.dumps([market, status, queries_for(spec)])
    with _lock:
        hit = _cache.get(key)
        if hit and time.time() - hit[0] < 600:
            return hit[1]

    best = None
    for q in queries_for(spec):
        res = _search(cfg, q, status, currency)
        items = [i for i in res.get("itemSummaries", [])
                 if i.get("price", {}).get("currency") == currency]
        best = (q, res, items)
        if len(items) >= min_listings:
            break
    q, res, items = best
    prices = sorted(float(i["price"]["value"]) for i in items)
    out = {"configured": True, "marketplace": market, "currency": currency, "query": q,
           "condition": status, "total": int(res.get("total", len(items))), "sampled": len(prices),
           "fetched_at": int(time.time())}
    if prices:
        qs = statistics.quantiles(prices, n=4) if len(prices) >= 4 else [prices[0], statistics.median(prices), prices[-1]]
        out.update(median=round(statistics.median(prices), 2), p25=round(qs[0], 2), p75=round(qs[2], 2),
                   low=prices[0], high=prices[-1])
        mid = statistics.median(prices)
        closest = sorted(items, key=lambda i: abs(float(i["price"]["value"]) - mid))[:3]
        out["listings"] = [{"title": i.get("title", ""), "price": float(i["price"]["value"]),
                            "url": i.get("itemWebUrl", ""), "condition": i.get("condition", "")}
                           for i in closest]
    with _lock:
        _cache[key] = (time.time(), out)
    return out
