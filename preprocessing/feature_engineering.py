from __future__ import annotations

import numpy as np
import pandas as pd


FORECAST_FEATURES = [
    "day_of_week",
    "day_of_month",
    "month",
    "day_of_year",
    "week_of_year",
    "is_weekend",
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
]


def daily_sales(data: pd.DataFrame) -> pd.DataFrame:
    if not {"InvoiceDate", "Revenue"}.issubset(data.columns):
        raise ValueError("Daily sales requires InvoiceDate and Revenue columns.")
    sales = data.assign(Date=pd.to_datetime(data["InvoiceDate"]).dt.normalize())
    grouped = (
        sales.groupby("Date", as_index=False)["Revenue"]
        .sum()
        .rename(columns={"Revenue": "Sales"})
        .sort_values("Date")
        .reset_index(drop=True)
    )
    dates = pd.date_range(grouped["Date"].min(), grouped["Date"].max(), freq="D")
    return grouped.set_index("Date").reindex(dates, fill_value=0).rename_axis("Date").reset_index()


def forecasting_features(sales: pd.DataFrame) -> pd.DataFrame:
    if not {"Date", "Sales"}.issubset(sales.columns):
        raise ValueError("Forecast features require Date and Sales columns.")
    frame = sales.copy()
    frame["Date"] = pd.to_datetime(frame["Date"])
    frame = frame.sort_values("Date").reset_index(drop=True)
    dates = frame["Date"]
    frame["day_of_week"] = dates.dt.day_of_week
    frame["day_of_month"] = dates.dt.day
    frame["month"] = dates.dt.month
    frame["day_of_year"] = dates.dt.day_of_year
    frame["week_of_year"] = dates.dt.isocalendar().week.astype(int)
    frame["is_weekend"] = dates.dt.day_of_week.isin([5, 6]).astype(int)
    for lag in (1, 7, 14):
        frame[f"lag_{lag}"] = frame["Sales"].shift(lag)
    frame["rolling_mean_7"] = frame["Sales"].shift(1).rolling(7).mean()
    return frame.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)


def customer_rfm(data: pd.DataFrame) -> pd.DataFrame:
    required = {"CustomerID", "InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice"}
    if not required.issubset(data.columns):
        raise ValueError(f"RFM data requires columns: {', '.join(sorted(required))}")
    purchases = data.loc[
        data["CustomerID"].notna()
        & data["Quantity"].gt(0)
        & data["UnitPrice"].gt(0)
        & ~data.get("IsCancellation", pd.Series(False, index=data.index)).astype(bool)
    ].copy()
    if purchases.empty:
        return pd.DataFrame(columns=["CustomerID", "Recency", "Frequency", "Monetary"])
    purchases["Revenue"] = purchases["Quantity"] * purchases["UnitPrice"]
    reference = purchases["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    rfm = purchases.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda values: (reference - values.max().normalize()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("Revenue", "sum"),
    )
    return rfm.reset_index()


def transaction_features(data: pd.DataFrame) -> pd.DataFrame:
    frame = data.copy()
    dates = pd.to_datetime(frame["InvoiceDate"])
    frame["Hour"] = dates.dt.hour
    frame["DayOfWeek"] = dates.dt.day_of_week
    frame["QuantityLog"] = np.sign(frame["Quantity"]) * np.log1p(frame["Quantity"].abs())
    frame["UnitPriceLog"] = np.sign(frame["UnitPrice"]) * np.log1p(frame["UnitPrice"].abs())
    frame["RevenueLog"] = np.sign(frame["Revenue"]) * np.log1p(frame["Revenue"].abs())
    frame["IsCancellation"] = frame.get(
        "IsCancellation", frame["InvoiceNo"].astype(str).str.upper().str.startswith("C")
    ).astype(int)
    return frame