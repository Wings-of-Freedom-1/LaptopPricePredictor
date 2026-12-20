"""Domain feature engineering, used inside the scikit-learn Pipeline.

Everything here is a stateless transform that relies on hardware knowledge,
never on prices, so it cannot leak the target into the features.
"""
import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_FEATURES = [
    "Status", "Brand", "Model", "CPU", "RAM", "Storage",
    "Storage type", "GPU", "Screen", "Touch",
]

# Rough performance class of each CPU family (higher = faster), from public specs.
CPU_TIER = {
    "AMD 3015Ce": 1, "AMD 3015e": 1, "AMD 3020e": 1, "Intel Celeron": 1,
    "Mediatek MT8183": 1, "AMD Athlon": 1.5, "Intel Pentium": 1.5,
    "Intel Core M3": 2, "AMD Ryzen 3": 2.5, "Intel Core i3": 2.5,
    "AMD Radeon 5": 3, "Qualcomm Snapdragon 7": 3, "AMD Ryzen 5": 3.5,
    "Intel Core i5": 3.5, "Intel Evo Core i5": 3.8, "Microsoft SQ1": 3.5,
    "Qualcomm Snapdragon 8": 3.8, "AMD Ryzen 7": 4.5, "Intel Core i7": 4.5,
    "Intel Evo Core i7": 4.8, "Apple M1": 4.5, "Apple M2": 5,
    "AMD Radeon 9": 5.5, "AMD Ryzen 9": 5.5, "Intel Core i9": 5.5,
    "Intel Evo Core i9": 5.7, "Apple M1 Pro": 5.8, "Apple M2 Pro": 6,
}
PREMIUM_BRANDS = {"Apple", "Razer", "Microsoft", "Gigabyte", "MSI", "Dell", "LG", "Samsung"}


def gpu_score(gpu: str) -> float:
    """Approximate discrete-GPU class: 0 = integrated, up to ~10 = flagship."""
    if not isinstance(gpu, str) or gpu.strip() == "" or gpu == "Integrated":
        return 0.0
    g = gpu.upper().replace(" ", "")
    m = re.search(r"(RTX|GTX)(\d{2})(\d{2})", g)
    if m:  # e.g. RTX 4070 -> generation 40, class 70
        gen, cls = int(m.group(2)), int(m.group(3))
        base = {50: 3, 60: 4.5, 70: 6, 80: 7.5, 90: 9}.get(cls, 3)
        return base + (gen - 10) / 10 - (1.5 if m.group(1) == "GTX" else 0)
    if g.startswith("MX"):
        return 1.0
    if g.startswith("RTXA"):  # workstation RTX A1000..A5500
        n = int(re.sub(r"\D", "", g) or 1000)
        return 3 + n / 1000
    if g.startswith("T"):  # Quadro T-series
        return 2.0
    m = re.search(r"(\d{4})M|(\d{4})S", g)
    if m:  # Radeon RX 6600M / 7600S
        n = int(m.group(1) or m.group(2))
        return 2 + (n % 1000) / 200 + (n // 1000 - 5)
    return 1.5


class LaptopFeatures(BaseEstimator, TransformerMixin):
    """Cleans the raw columns and adds engineered hardware features."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        # A missing GPU in this dataset means integrated graphics, not "unknown".
        X["GPU"] = X["GPU"].fillna("Integrated").replace("", "Integrated")
        X["Storage type"] = X["Storage type"].fillna("SSD")
        X["dedicated_gpu"] = (X["GPU"] != "Integrated").astype(int)
        X["gpu_score"] = X["GPU"].map(gpu_score).astype(float)
        X["cpu_tier"] = X["CPU"].map(CPU_TIER).astype(float)
        X["log_ram"] = np.log2(pd.to_numeric(X["RAM"], errors="coerce").clip(lower=1))
        X["log_storage"] = np.log2(pd.to_numeric(X["Storage"], errors="coerce").clip(lower=16))
        X["premium_brand"] = X["Brand"].isin(PREMIUM_BRANDS).astype(int)
        X["perf_index"] = X["cpu_tier"].fillna(3) * 1.0 + X["gpu_score"] * 0.6 + X["log_ram"].fillna(3)
        return X


ENGINEERED_NUMERIC = ["RAM", "Storage", "Screen", "dedicated_gpu", "gpu_score",
                      "cpu_tier", "log_ram", "log_storage", "premium_brand", "perf_index"]
ENGINEERED_CATEGORICAL = ["Status", "Brand", "Model", "CPU", "Storage type", "GPU", "Touch"]
