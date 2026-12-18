import pandas as pd
import pytest

from preprocessing.cleaning import clean_retail_data
from preprocessing.feature_engineering import daily_sales, customer_rfm
from preprocessing.validation import validate_retail_data


def sample_data():
    return pd.DataFrame(
        [
            ["100", "A", "item", 2, "2011-01-01 10:00", 3.0, 1, "UK"],
            ["C101", "A", "item", -1, "2011-01-02 10:00", 3.0, 1, "UK"],
            ["102", "B", "other", 1, "2011-01-04 10:00", 5.0, None, "UK"],
            ["102", "B", "other", 1, "2011-01-04 10:00", 5.0, None, "UK"],
        ],
        columns=["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"],
    )


def test_cleaning_marks_cancellations_returns_and_removes_duplicates():
    cleaned = clean_retail_data(sample_data())
    assert len(cleaned) == 3
    assert cleaned.loc[1, "IsCancellation"]
    assert cleaned.loc[1, "IsReturn"]
    assert cleaned.loc[1, "Revenue"] == -3


def test_daily_sales_fills_missing_calendar_days():
    cleaned = clean_retail_data(sample_data())
    sales = daily_sales(cleaned)
    assert len(sales) == 4
    assert sales.loc[2, "Sales"] == 0


def test_validation_reports_missing_fields():
    report = validate_retail_data(pd.DataFrame({"InvoiceNo": [1]}))
    assert not report.valid
    assert "Quantity" in report.missing_columns


def test_invalid_schema_fails_cleanly():
    with pytest.raises(ValueError, match="missing required columns"):
        clean_retail_data(pd.DataFrame({"InvoiceNo": [1]}))


def test_rfm_excludes_returns_but_retains_customer_purchase():
    cleaned = clean_retail_data(sample_data())
    rfm = customer_rfm(cleaned)
    assert rfm.loc[rfm["CustomerID"].eq(1), "Monetary"].iloc[0] == 6