from __future__ import annotations

from pathlib import Path
from typing import BinaryIO
from hashlib import sha1

import pandas as pd

from preprocessing.cleaning import clean_retail_data
from utils.configuration import DATA_RAW, DEFAULT_DATASET, EXTERNAL_DATASET

DATASET_LABELS = {
    "online-retail": "Online Retail",
    "olist": "Olist Brazilian E-Commerce",
    "rossmann": "Rossmann Store Sales",
}


def available_datasets() -> dict[str, Path]:
    datasets = {}
    online_candidates = (
        DEFAULT_DATASET,
        DEFAULT_DATASET.with_suffix(".xls"),
        DEFAULT_DATASET.with_suffix(".csv"),
        DATA_RAW / "online+retail" / "Online Retail.xlsx",
        DATA_RAW / "online+retail" / "Online Retail.xls",
        DATA_RAW / "online+retail" / "Online Retail.csv",
        EXTERNAL_DATASET,
    )
    online_source = next((path for path in online_candidates if path.is_file()), None)
    if online_source is not None:
        datasets["online-retail"] = online_source

    olist_source = DATA_RAW / "archive"
    if (olist_source / "olist_orders_dataset.csv").is_file():
        datasets["olist"] = olist_source

    rossmann_source = DATA_RAW / "rossmann-store-sales"
    if (rossmann_source / "train.csv").is_file():
        datasets["rossmann"] = rossmann_source

    return datasets


def find_dataset() -> Path | None:
    local_candidates = (
        DEFAULT_DATASET,
        DEFAULT_DATASET.with_suffix(".xls"),
        DEFAULT_DATASET.with_suffix(".csv"),
        EXTERNAL_DATASET,
    )
    for candidate in local_candidates:
        if candidate.is_file():
            return candidate
    for nested_file in sorted(DEFAULT_DATASET.parent.rglob("*.xlsx")):
        if nested_file.is_file():
            return nested_file
    for nested_file in sorted(DEFAULT_DATASET.parent.rglob("*.xls")):
        if nested_file.is_file():
            return nested_file
    if (DEFAULT_DATASET.parent / "archive").is_dir():
        return DEFAULT_DATASET.parent / "archive"
    if (DEFAULT_DATASET.parent / "rossmann-store-sales").is_dir():
        return DEFAULT_DATASET.parent / "rossmann-store-sales"
    return None


def _stable_customer_id(value: object) -> int:
    digest = sha1(str(value).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % 2_000_000_000


def load_olist_dataset(folder: Path) -> pd.DataFrame:
    required = {
        "orders": folder / "olist_orders_dataset.csv",
        "items": folder / "olist_order_items_dataset.csv",
        "customers": folder / "olist_customers_dataset.csv",
        "products": folder / "olist_products_dataset.csv",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Olist dataset is missing required files: {', '.join(missing)}")

    orders = pd.read_csv(required["orders"])
    items = pd.read_csv(required["items"])
    customers = pd.read_csv(required["customers"])
    products = pd.read_csv(required["products"])
    translation_path = folder / "product_category_name_translation.csv"
    frame = items.merge(orders, on="order_id", how="inner")
    frame = frame.merge(customers[["customer_id", "customer_unique_id", "customer_state"]], on="customer_id", how="left")
    frame = frame.merge(products[["product_id", "product_category_name"]], on="product_id", how="left")
    if translation_path.is_file():
        translation = pd.read_csv(translation_path)
        frame = frame.merge(translation, on="product_category_name", how="left")
        description = frame["product_category_name_english"].fillna(frame["product_category_name"])
    else:
        description = frame["product_category_name"]

    return pd.DataFrame(
        {
            "InvoiceNo": frame["order_id"].astype("string"),
            "StockCode": frame["product_id"].astype("string"),
            "Description": description.fillna("Unknown").astype("string"),
            "Quantity": 1,
            "InvoiceDate": frame["order_purchase_timestamp"],
            "UnitPrice": frame["price"],
            "CustomerID": frame["customer_unique_id"].map(_stable_customer_id),
            "Country": frame["customer_state"].fillna("Unknown").astype("string"),
        }
    )


def load_rossmann_dataset(folder: Path) -> pd.DataFrame:
    train_path = folder / "train.csv"
    store_path = folder / "store.csv"
    if not train_path.is_file():
        raise FileNotFoundError(f"Rossmann dataset is missing {train_path}")

    train = pd.read_csv(train_path, low_memory=False)
    if not {"Store", "Date", "Sales"}.issubset(train.columns):
        raise ValueError("Rossmann train.csv requires Store, Date, and Sales columns.")
    if store_path.is_file():
        stores = pd.read_csv(store_path)
        train = train.merge(stores[["Store", "StoreType", "Assortment"]], on="Store", how="left")
        description = train["StoreType"].fillna("Unknown").astype(str) + "-" + train["Assortment"].fillna("Unknown").astype(str)
    else:
        description = "Rossmann"

    frame = pd.DataFrame(
        {
            "InvoiceNo": train["Store"].astype(str) + "-" + train["Date"].astype(str),
            "StockCode": "STORE-" + train["Store"].astype(str),
            "Description": description,
            "Quantity": 1,
            "InvoiceDate": train["Date"],
            "UnitPrice": train["Sales"],
            "CustomerID": pd.to_numeric(train["Store"], errors="coerce"),
            "Country": "Rossmann",
        }
    )
    return frame


def load_raw_data(source: str | Path | BinaryIO | None = None) -> pd.DataFrame:
    if source is None:
        source = find_dataset()
        if source is None:
            raise FileNotFoundError(
                "Online Retail data was not found. Place Online Retail.xlsx in data/raw "
                "or upload an Excel/CSV dataset in Dataset Management."
            )
    if isinstance(source, str):
        source = Path(source)
    if isinstance(source, Path) and source.is_dir():
        name = str(source).lower()
        if "archive" in name:
            return load_olist_dataset(source)
        if "rossmann" in name:
            return load_rossmann_dataset(source)
        raise ValueError("Unsupported dataset folder.")
    name = str(getattr(source, "name", source)).lower()
    if hasattr(source, "seek"):
        source.seek(0)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(source)
    if name.endswith(".csv"):
        return pd.read_csv(source)
    raise ValueError("Supported dataset formats are .xlsx, .xls, and .csv.")


def load_retail_data(source: str | Path | BinaryIO | None = None) -> pd.DataFrame:
    return clean_retail_data(load_raw_data(source))