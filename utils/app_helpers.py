from __future__ import annotations

import streamlit as st

from utils.data_loader import load_retail_data, load_raw_data


def page_header(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)


def get_retail_data():
    return _load_retail_data(st.session_state.get("active_dataset_path"))


@st.cache_data(show_spinner=False)
def _load_retail_data(source: str | None):
    try:
        return load_retail_data(source)
    except FileNotFoundError as exc:
        st.warning(str(exc))
        st.info("Open Dataset Management to upload a dataset in the expected schema.")
        return None
    except (ValueError, OSError) as exc:
        st.error(f"Dataset could not be processed: {exc}")
        return None


def read_uploaded_data(upload):
    upload.seek(0)
    return load_raw_data(upload)
