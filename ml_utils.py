"""Утилиты для прогнозирования продаж Walmart."""

from __future__ import annotations

import pandas as pd
import numpy as np

from config import LAGS, WINDOW, MACRO_COLS, Z_MAP, DEFAULT_SERVICE_LEVEL

# ── Вспомогательные строительные блоки ──────────────────────────


def build_store_df(dt: pd.DataFrame, store_id: int) -> pd.DataFrame:
    """Отфильтровать данные по магазину и сгруппировать продажи по датам.

    Parameters
    ----------
    dt : pd.DataFrame
        Исходные данные с колонками Store, Date, y.
    store_id : int
        Номер магазина.

    Returns
    -------
    pd.DataFrame
        Датафрейм с колонками Date и y (суммарные продажи за неделю).
    """
    df_store = dt[dt["Store"] == store_id].copy()
    ts_store = df_store.groupby("Date")["y"].sum().sort_index()
    return ts_store.to_frame(name="y").reset_index()


def add_rolling_features(df: pd.DataFrame) -> None:
    """Добавить скользящее среднее и стандартное отклонение (in-place).

    Parameters
    ----------
    df : pd.DataFrame
        Датафрейм с колонкой y.
    """
    df["roll_mean_4"] = df["y"].rolling(window=WINDOW, min_periods=1).mean()
    df["roll_std_4"] = df["y"].rolling(window=WINDOW, min_periods=1).std().fillna(0)


def add_date_features(df: pd.DataFrame, store_id: int) -> None:
    """Добавить признаковые колонки на основе даты (in-place).

    Parameters
    ----------
    df : pd.DataFrame
        Датафрейм с колонкой Date типа datetime.
    store_id : int
        Номер магазина для колонки Store.
    """
    df["year"] = df["Date"].dt.year
    df["month"] = df["Date"].dt.month
    df["week"] = df["Date"].dt.isocalendar().week.astype(int)
    df["dow"] = df["Date"].dt.weekday
    df["Store"] = store_id


def add_lag_features(df: pd.DataFrame, lags: list[int] | None = None) -> None:
    """Добавить лаговые значения целевой переменной (in-place).

    Parameters
    ----------
    df : pd.DataFrame
        Датафрейм с колонкой y.
    lags : list[int] | None
        Список значений лагов. Если None — используются значения из config.
    """
    lags = lags or LAGS
    for lag in lags:
        df[f"lag_{lag}"] = df["y"].shift(lag)


def add_macro_features(df: pd.DataFrame, macro: pd.DataFrame) -> None:
    """Добавить макро-показатели из последней строки macro (in-place).

    Parameters
    ----------
    df : pd.DataFrame
        Датафрейм-приёмник (последняя строка будет модифицирована).
    macro : pd.DataFrame
        Макро-датасет с колонками Holiday_Flag, Temperature и т.д.
    """
    macro_last = macro.sort_values("Date").iloc[-1]
    for col in MACRO_COLS:
        df[col] = macro_last[col]


# ── Публичные функции ───────────────────────────────────────────


def make_features_for_store(
    dt: pd.DataFrame,
    macro: pd.DataFrame,
    store_id: int,
    lags: list[int] | None = None,
    X_sorted_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Сформировать одну строку признаков для прогноза заданного магазина.

    Parameters
    ----------
    dt : pd.DataFrame
        Исходные данные (Store, Date, y).
    macro : pd.DataFrame
        Макро-датасет с временными рядами показателей.
    store_id : int
        Номер магазина.
    lags : list[int] | None
        Лаги для целевой переменной.
    X_sorted_columns : list[str] | None
        Порядок колонок для финального датафрейма.

    Returns
    -------
    pd.DataFrame
        Одна строка с признаками, отсортированная по X_sorted_columns.
    """
    if X_sorted_columns is None:
        X_sorted_columns = []  # pragma: no cover

    # 1. Базовая таблица
    df = build_store_df(dt, store_id)

    # 2. Скользящие статистики
    add_rolling_features(df)

    # 3. Признаки даты
    add_date_features(df, store_id)

    # 4. Лаги
    add_lag_features(df, lags)

    # 5. Удаляем строки с NaN (первые лаги)
    df = df.dropna()

    # 6. Берём последнюю строку, обнуляем цель
    row = df.iloc[-1].copy()
    row["y"] = np.nan

    # 7. Макро-признаки (последняя доступная неделя)
    # Важно: создаём DataFrame ОДИН раз и передаём по ссылке,
    # иначе add_macro_features будет модифицировать копию
    X_future = row.to_frame().T
    add_macro_features(X_future, macro)

    # 8. Правильный порядок колонок
    X_future = X_future[X_sorted_columns]

    return X_future


def recommend_stock(
    forecast: float,
    rmse: float,
    service_level: float = DEFAULT_SERVICE_LEVEL,
) -> float:
    """Рассчитать рекомендуемый страховой запас на основе прогноза и RMSE.

    Использует нормальное распределение: Stock = forecast + z × RMSE,
    где z — квантиль стандартного нормального распределения для
    заданного уровня обслуживания.

    Parameters
    ----------
    forecast : float
        Прогноз продаж на следующую неделю.
    rmse : float
        Среднеквадратическая ошибка модели на исторических данных.
    service_level : float
        Целевой уровень обслуживания (0.90, 0.95, 0.98, 0.99).
        По умолчанию 0.95.

    Returns
    -------
    float
        Рекомендуемый запас (неотрицательный).

    Raises
    ------
    ValueError
        Если уровень обслуживания не поддерживается.
    """
    if not np.isfinite(forecast) or not np.isfinite(rmse):
        raise ValueError(
            f"forecast ({forecast}) и rmse ({rmse}) должны быть конечными числами."
        )

    z = Z_MAP.get(service_level)
    if z is None:
        supported = ", ".join(f"{k}" for k in Z_MAP)
        raise ValueError(
            f"Неподдерживаемый уровень обслуживания {service_level}. "
            f"Доступны: {supported}"
        )
    stock = forecast + z * rmse
    return max(stock, 0.0)


def tool_for_store(
    dt: pd.DataFrame,
    macro: pd.DataFrame,
    model: object,
    rmse: float,
    store_id: int,
    lags: list[int] | None = None,
    X_sorted_columns: list[str] | None = None,
) -> dict[str, object]:
    """Полный пайплайн прогноза для одного магазина.

    Parameters
    ----------
    dt : pd.DataFrame
        Датасет с историей продаж.
    macro : pd.DataFrame
        Макро-показатели.
    model : object
        Обученная модель с методом predict.
    rmse : float
        Метрика качества модели (RMSE).
    store_id : int
        Номер магазина.
    lags : list[int] | None
        Лаги для признаков.
    X_sorted_columns : list[str] | None
        Порядок колонок.

    Returns
    -------
    dict[str, object]
        Словарь с ключами:
        - store_id : int
        - forecast_sales : float
        - recommended_stock : float
        - history_dates : list
        - history_y : list
        - history_pred : list
        - forecast_date : Timestamp
    """
    # Данные магазина
    df_store = dt[dt["Store"] == store_id].copy().sort_values("Date")
    history_dates = df_store["Date"].tolist()
    history_y = df_store["y"].tolist()

    if lags is None:
        lags = LAGS
    if X_sorted_columns is None:
        X_sorted_columns = []

    # Предсказания на истории
    X_hist = df_store[X_sorted_columns]
    history_pred = model.predict(X_hist).tolist()

    # Прогноз вперёд
    X_future = make_features_for_store(dt, macro, store_id, lags, X_sorted_columns)
    forecast_sales = float(model.predict(X_future)[0])
    forecast_date = df_store["Date"].max() + pd.Timedelta(weeks=1)

    # Страховой запас
    recommended_stock = recommend_stock(
        forecast_sales, rmse, service_level=DEFAULT_SERVICE_LEVEL
    )

    return {
        "store_id": store_id,
        "forecast_sales": forecast_sales,
        "recommended_stock": recommended_stock,
        "history_dates": history_dates,
        "history_y": history_y,
        "history_pred": history_pred,
        "forecast_date": forecast_date,
    }
