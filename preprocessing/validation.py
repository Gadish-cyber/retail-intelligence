from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

REQUIRED_COLUMNS = {
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
}


@dataclass(frozen=True)
class ValidationReport:
    valid: bool
    missing_columns: tuple[str, ...]
    row_count: int
    duplicate_count: int
    missing_values: dict[str, int]
    invalid_dates: int


def validate_retail_data(data: pd.DataFrame) -> ValidationReport:
    missing = tuple(sorted(REQUIRED_COLUMNS.difference(data.columns)))
    if missing:
        return ValidationReport(False, missing, len(data), 0, {}, 0)

    date_values = pd.to_datetime(data["InvoiceDate"], errors="coerce")
    return ValidationReport(
        valid=not missing and not data.empty,
        missing_columns=(),
        row_count=len(data),
        duplicate_count=int(data.duplicated().sum()),
        missing_values={key: int(value) for key, value in data.isna().sum().items()},
        invalid_dates=int(date_values.isna().sum()),
    )


def require_valid_retail_data(data: pd.DataFrame) -> None:
    report = validate_retail_data(data)
    if report.missing_columns:
        raise ValueError(
            "Retail data is missing required columns: "
            + ", ".join(report.missing_columns)
        )
    if report.row_count == 0:
        raise ValueError("The uploaded retail dataset contains no rows.")