from __future__ import annotations

import pandas as pd

from preprocessing.validation import require_valid_retail_data


def clean_retail_data(data: pd.DataFrame, *, remove_duplicates: bool = True) -> pd.DataFrame:
    """Normalize required fields while retaining returns and unusual transactions."""
    require_valid_retail_data(data)
    original_rows = len(data)
    duplicate_count = int(data.duplicated().sum())
    missing_customers = int(data["CustomerID"].isna().sum())
    cleaned = data.copy()
    cleaned["InvoiceNo"] = cleaned["InvoiceNo"].astype("string").str.strip()
    cleaned["StockCode"] = cleaned["StockCode"].astype("string").str.strip()
    cleaned["Description"] = cleaned["Description"].astype("string").str.strip()
    cleaned["Country"] = cleaned["Country"].astype("string").str.strip()
    cleaned["InvoiceDate"] = pd.to_datetime(cleaned["InvoiceDate"], errors="coerce")
    cleaned["Quantity"] = pd.to_numeric(cleaned["Quantity"], errors="coerce")
    cleaned["UnitPrice"] = pd.to_numeric(cleaned["UnitPrice"], errors="coerce")
    cleaned["CustomerID"] = pd.to_numeric(cleaned["CustomerID"], errors="coerce")
    cleaned.loc[cleaned["CustomerID"].mod(1).ne(0), "CustomerID"] = pd.NA

    cleaned = cleaned.dropna(subset=["InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "UnitPrice"])
    cleaned = cleaned.loc[cleaned["InvoiceNo"].ne("") & cleaned["StockCode"].ne("")]
    if remove_duplicates:
        cleaned = cleaned.drop_duplicates()

    cleaned["IsCancellation"] = cleaned["InvoiceNo"].str.upper().str.startswith("C")
    cleaned["IsReturn"] = cleaned["Quantity"].lt(0)
    cleaned["Revenue"] = cleaned["Quantity"] * cleaned["UnitPrice"]
    cleaned["InvoiceDate"] = pd.to_datetime(cleaned["InvoiceDate"])
    cleaned["CustomerID"] = cleaned["CustomerID"].astype("Int64")
    cleaned = cleaned.reset_index(drop=True)
    cleaned.attrs["source_row_count"] = original_rows
    cleaned.attrs["duplicate_rows_found"] = duplicate_count
    cleaned.attrs["duplicate_rows_removed"] = duplicate_count if remove_duplicates else 0
    cleaned.attrs["missing_customer_ids"] = missing_customers
    cleaned.attrs["rows_removed"] = original_rows - len(cleaned)
    return cleaned