"""Streamlit-дашборд для прогноза недельных продаж Walmart (CatBoost)."""

from __future__ import annotations

import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from config import MODEL_PATH, X_SORTED_PATH, RMSE_PATH, DT_FEATURES_PATH, MACRO_PATH, LAGS
from ml_utils import tool_for_store


# ── Загрузка артефактов ─────────────────────────────────────────


@st.cache_resource
def _load_model() -> tuple:
    """Загрузить обученную модель и сопутствующие артефакты.

    Returns
    -------
    tuple
        (model, X_sorted_columns, rmse, dt_features, macro)

    Raises
    ------
    FileNotFoundError
        Если один из файлов не найден.
    """
    try:
        model = joblib.load(MODEL_PATH)
        X_sorted_columns: list[str] = joblib.load(X_SORTED_PATH)
        rmse: float = joblib.load(RMSE_PATH)
    except FileNotFoundError as e:
        st.error(f"Файл модели не найден: {e.filename}. "
                 f"Убедитесь, что модель обучена и файлы лежат в корне проекта.")
        raise

    try:
        dt = pd.read_csv(DT_FEATURES_PATH)
        dt["Date"] = pd.to_datetime(dt["Date"])
    except FileNotFoundError:
        st.error(f"Файл признаков {DT_FEATURES_PATH} не найден.")
        raise

    try:
        macro = pd.read_csv(MACRO_PATH)
        macro["Date"] = pd.to_datetime(macro["Date"])
    except FileNotFoundError:
        st.error(f"Файл макро-данных {MACRO_PATH} не найден.")
        raise

    return model, X_sorted_columns, rmse, dt, macro


# ── UI ───────────────────────────────────────────────────────────


def main() -> None:
    """Главная страница Streamlit-приложения."""
    st.title("Прогноз недельных продаж Walmart (CatBoost)")

    # Загрузка данных
    try:
        model, X_sorted_columns, rmse, dt, macro = _load_model()
    except FileNotFoundError:
        st.stop()

    stores = sorted(dt["Store"].unique())
    store_id = st.selectbox("Выберите магазин", stores)

    # Прогноз
    res = tool_for_store(
        dt,
        macro,
        model,
        rmse,
        store_id,
        lags=LAGS,
        X_sorted_columns=X_sorted_columns,
    )

    # Метрики
    st.subheader(f"Магазин {store_id}")
    col1, col2 = st.columns(2)
    col1.metric("Прогноз продаж на неделю", f"{res['forecast_sales']:.0f}")
    col2.metric("Рекомендуемый запас", f"{res['recommended_stock']:.0f}")

    # График
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(res["history_dates"], res["history_y"], label="Факт")
    ax.plot(res["history_dates"], res["history_pred"], label="Прогноз (история)")
    ax.scatter(
        res["forecast_date"],
        res["forecast_sales"],
        color="red",
        label="Прогноз вперёд",
    )
    ax.legend()
    st.pyplot(fig)


if __name__ == "__main__":
    main()
