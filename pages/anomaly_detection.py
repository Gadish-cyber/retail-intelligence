import streamlit as st

from evaluation.model_comparison import save_experiment_results
from models.anomaly_detection.detection import (
    compare_anomaly_detectors,
    experiment_contamination_settings,
)
from utils.app_helpers import get_retail_data, page_header
from utils.charts import anomaly_chart
from utils.configuration import RESULTS_DIR

page_header("Anomaly detection", "Compare Isolation Forest and LOF to screen unusual transactions, not to assert fraud.")
data = get_retail_data()
if data is not None:
    contamination = st.slider("Expected outlier fraction", 0.005, 0.15, 0.02, 0.005)
    sample_limit = st.select_slider("Maximum transactions to score", options=[10000, 25000, 50000, 100000], value=50000)
    if st.button("Compare contamination sensitivity"):
        with st.spinner("Repeating both detectors across contamination settings..."):
            sensitivity = experiment_contamination_settings(
                data, contamination_values=(0.01, 0.02, 0.05), max_samples=sample_limit
            )
            st.session_state["anomaly_sensitivity"] = sensitivity
            save_experiment_results(sensitivity, RESULTS_DIR / "anomaly_contamination_sensitivity.csv")
    if "anomaly_sensitivity" in st.session_state:
        st.subheader("Contamination sensitivity")
        st.dataframe(st.session_state["anomaly_sensitivity"], hide_index=True, width="stretch")
    if st.button("Run anomaly comparison", type="primary"):
        with st.spinner("Scoring transaction records..."):
            result = compare_anomaly_detectors(data, contamination=contamination, max_samples=sample_limit)
            st.session_state["anomaly_result"] = result
            save_experiment_results(result["metrics"], RESULTS_DIR / "anomaly_detection.csv")
    result = st.session_state.get("anomaly_result")
    if result:
        st.dataframe(result["metrics"], hide_index=True)
        st.metric("Flag overlap (Jaccard)", f"{result['overlap_jaccard']:.3f}")
        st.caption(f"Scored {result['sampled_rows']:,} of {result['source_rows']:,} records. Flags are screening signals only.")
        st.plotly_chart(anomaly_chart(result["records"].head(5000)), width="stretch")
        flagged = result["records"].loc[
            result["records"]["IsolationForestAnomaly"] | result["records"]["LocalOutlierFactorAnomaly"]
        ]
        st.dataframe(flagged.head(500), width="stretch")