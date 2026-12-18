from __future__ import annotations

import streamlit as st

from utils.configuration import configure_logging
from utils.data_loader import DATASET_LABELS, available_datasets

st.set_page_config(
    page_title="Smart Retail Intelligence",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)
configure_logging()

datasets = available_datasets()
if datasets:
    dataset_labels = {key: DATASET_LABELS[key] for key in datasets}
    if st.session_state.get("active_dataset") not in dataset_labels.values():
        default_key = "online-retail" if "online-retail" in datasets else next(iter(datasets))
        st.session_state["active_dataset"] = dataset_labels[default_key]
    selected_label = st.sidebar.selectbox(
        "Active dataset",
        options=list(dataset_labels.values()),
        key="active_dataset",
    )
    selected_key = next(key for key, label in dataset_labels.items() if label == selected_label)
    st.session_state["active_dataset_key"] = selected_key
    st.session_state["active_dataset_path"] = str(datasets[selected_key])
else:
    st.session_state.pop("active_dataset_key", None)
    st.session_state.pop("active_dataset_path", None)
    st.sidebar.info("No supported datasets found in data/raw.")

pages = [
    st.Page("pages/dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True),
    st.Page("pages/sales_forecasting.py", title="Sales Forecasting", icon=":material/show_chart:"),
    st.Page("pages/customer_segmentation.py", title="Customer Segmentation", icon=":material/groups:"),
    st.Page("pages/market_basket.py", title="Market Basket", icon=":material/shopping_basket:"),
    st.Page("pages/anomaly_detection.py", title="Anomaly Detection", icon=":material/warning:"),
    st.Page("pages/model_evaluation.py", title="Model Evaluation", icon=":material/assessment:"),
    st.Page("pages/dataset_management.py", title="Dataset Management", icon=":material/database:"),
]

st.navigation(pages).run()