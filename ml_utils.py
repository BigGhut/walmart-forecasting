import pandas as pd
import numpy as np

def make_features_for_store(dt, macro, store_id, lags, X_sorted_columns):
    df_store = dt[dt["Store"] == store_id].copy()
    ts_store = df_store.groupby("Date")["y"].sum().sort_index()
    df = ts_store.to_frame(name="y").reset_index()

    window = 4
    df["roll_mean_4"] = df["y"].rolling(window=window, min_periods=1).mean()
    df["roll_std_4"]  = df["y"].rolling(window=window, min_periods=1).std().fillna(0)

    df["year"] = df["Date"].dt.year
    df["month"] = df["Date"].dt.month
    df["week"] = df["Date"].dt.isocalendar().week.astype(int)
    df["dow"] = df["Date"].dt.weekday
    df["Store"] = store_id

    for lag in lags:
        df[f"lag_{lag}"] = df["y"].shift(lag)
    df = df.dropna()

    row = df.iloc[-1].copy()
    row["y"] = np.nan

    macro_last = macro.sort_values("Date").iloc[-1]
    for col in ["Holiday_Flag", "Temperature", "Fuel_Price", "CPI", "Unemployment"]:
        row[col] = macro_last[col]

    X_future = pd.DataFrame([row])
    X_future = X_future[X_sorted_columns]

    return X_future
def recommend_stock(forecast, rmse, service_level=0.95):
    z_map = {0.90: 1.28, 0.95: 1.65, 0.98: 2.05, 0.99: 2.33}
    z = z_map.get(service_level, 1.65)
    stock = forecast + z * rmse
    return max(stock, 0)

def tool_for_store(dt, macro, model, rmse, store_id, lags, X_sorted_columns):
    df_store = dt[dt["Store"] == store_id].copy().sort_values("Date")
    history_dates = df_store["Date"].tolist()
    history_y = df_store["y"].tolist()  # или другая колонка с фактом

    # предсказания по истории
    X_hist = df_store[X_sorted_columns]
    history_pred = model.predict(X_hist).tolist()

    # точка вперёд
    X_future = make_features_for_store(dt, macro, store_id, lags, X_sorted_columns)
    forecast_sales = float(model.predict(X_future)[0])
    forecast_date = df_store["Date"].max() + pd.Timedelta(weeks=1)

    recommended_stock = recommend_stock(forecast_sales, rmse, service_level=0.95)
    return {
        "store_id": store_id,
        "forecast_sales": forecast_sales,
        "recommended_stock": recommended_stock,
        "history_dates": history_dates,
        "history_y": history_y,
        "history_pred": history_pred,
        "forecast_date": forecast_date,
    }
