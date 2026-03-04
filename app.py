import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from ml_utils import tool_for_store, make_features_for_store
#загрузка необходимых данных
model = joblib.load("catboost_model.pkl")
X_sorted_columns = joblib.load("X_sorted.pkl")    # список колонок
rmse = joblib.load("rmse.pkl")
dt = pd.read_csv("dt_features.csv")
dt["Date"] = pd.to_datetime(dt["Date"])
macro = pd.read_csv("macro.csv")
macro["Date"] = pd.to_datetime(macro["Date"])   #подготовленные данные с фичами

lags = [1, 2, 3, 4, 5, 6, 7, 8, 13, 26, 52] 
stores = sorted(dt["Store"].unique())

st.title("Прогноз недельных продаж Walmart (CatBoost)")
store_id = st.selectbox("Выберите магазин", stores)


res = tool_for_store(
    dt,
    macro,
    model,
    rmse,
    store_id,
    lags=lags,
    X_sorted_columns=X_sorted_columns,
)


st.subheader(f"Магазин {store_id}")
st.metric("Прогноз продаж на неделю", f"{res['forecast_sales']:.0f}")
st.metric("Рекомендуемый запас", f"{res['recommended_stock']:.0f}")

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(res["history_dates"], res["history_y"], label="Факт")
ax.plot(res["history_dates"], res["history_pred"], label="Прогноз (история)")
ax.scatter(res["forecast_date"], res["forecast_sales"], color="red", label="Прогноз вперёд")
ax.legend()
st.pyplot(fig)
