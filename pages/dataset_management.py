from pathlib import Path

import streamlit as st

from preprocessing.validation import validate_retail_data
from utils.app_helpers import get_retail_data, page_header, read_uploaded_data
from utils.configuration import DATA_RAW
from utils.data_loader import DATASET_LABELS, find_dataset

page_header("Dataset management", "Inspect the active source, upload supported data, and validate before use.")
active = st.session_state.get("active_dataset_path") or find_dataset()
if active:
    dataset_key = st.session_state.get("active_dataset_key")
    dataset_label = DATASET_LABELS.get(dataset_key, "Selected dataset")
    st.success(f"Active dataset: {dataset_label} ({active})")
    try:
        frame = get_retail_data()
        if frame is not None:
            st.write(f"{len(frame):,} cleaned line items")
            st.dataframe(frame.head(20), width="stretch")
    except Exception as exc:
        st.error(f"Could not load active dataset: {exc}")
else:
    st.warning("No supported local dataset found. Upload a file or place it in data/raw.")

upload = st.file_uploader("Upload Online Retail CSV or Excel", type=["csv", "xlsx", "xls"])
if upload is not None:
    try:
        raw = read_uploaded_data(upload)
        report = validate_retail_data(raw)
        st.write(
            {
                "rows": report.row_count,
                "duplicate rows": report.duplicate_count,
                "missing values": report.missing_values,
                "invalid dates": report.invalid_dates,
                "missing required columns": report.missing_columns,
            }
        )
        st.dataframe(raw.head(10), width="stretch")
        if report.valid and st.button("Save uploaded file as active project dataset"):
            DATA_RAW.mkdir(parents=True, exist_ok=True)
            extension = Path(upload.name).suffix.lower()
            target = DATA_RAW / f"Online Retail{extension}"
            target.write_bytes(upload.getvalue())
            st.cache_data.clear()
            st.success(f"Saved dataset to {target}. Reload the app to activate it.")
        elif not report.valid:
            if report.missing_columns:
                st.error("This file is missing required Online Retail columns and cannot be processed.")
            else:
                st.error("This file has no records and cannot be processed.")
    except Exception as exc:
        st.error(f"Unable to read upload: {exc}")