import streamlit as st

from evaluation.model_comparison import save_experiment_results
from models.customer_segmentation.clustering import compare_segments
from utils.app_helpers import get_retail_data, page_header
from utils.charts import cluster_chart
from utils.configuration import RESULTS_DIR

page_header("Customer segmentation", "RFM profiles with K-Means and hierarchical clustering comparisons.")
data = get_retail_data()
if data is not None:
    if st.button("Run segmentation experiment", type="primary"):
        with st.spinner("Building customer RFM profiles and evaluating clusters..."):
            result = compare_segments(data)
            st.session_state["segment_result"] = result
            save_experiment_results(result["experiments"], RESULTS_DIR / "customer_segmentation.csv")
    result = st.session_state.get("segment_result")
    if result:
        st.dataframe(result["experiments"], hide_index=True, width="stretch")
        algo = st.selectbox("Cluster visualization", list(result["selected"]))
        label = f"{algo}Cluster"
        st.plotly_chart(cluster_chart(result["assignments"], label), width="stretch")
        st.subheader("Median customer profile by segment")
        st.dataframe(result["profiles"], hide_index=True, width="stretch")
        st.caption("RFM uses identified customers and positive-quantity purchases; returns/cancellations are excluded.")