"""Настройки и константы для Walmart Forecasting."""

from __future__ import annotations

# ── Пути к артефактам ──────────────────────────────────────────
MODEL_PATH: str = "catboost_model.pkl"
X_SORTED_PATH: str = "X_sorted.pkl"
RMSE_PATH: str = "rmse.pkl"
DT_FEATURES_PATH: str = "dt_features.csv"
MACRO_PATH: str = "macro.csv"
DATA_PATH: str = "data/Walmart.csv"

# ── ML-параметры ────────────────────────────────────────────────
LAGS: list[int] = [1, 2, 3, 4, 5, 6, 7, 8, 13, 26, 52]

WINDOW: int = 4  # окно для скользящих статистик
DEFAULT_SERVICE_LEVEL: float = 0.95
Z_MAP: dict[float, float] = {
    0.90: 1.28,
    0.95: 1.65,
    0.98: 2.05,
    0.99: 2.33,
}

# ── Колонки из макро-датасета ──────────────────────────────────
MACRO_COLS: list[str] = [
    "Holiday_Flag",
    "Temperature",
    "Fuel_Price",
    "CPI",
    "Unemployment",
]
