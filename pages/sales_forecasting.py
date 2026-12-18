import streamlit as st

from evaluation.model_comparison import save_experiment_results
from models.sales_forecasting.regression import (
    compare_forecasters,
    experiment_polynomial_degrees,
    forecast_future,
)
from preprocessing.feature_engineering import daily_sales
from utils.app_helpers import get_retail_data, page_header
from utils.charts import forecast_chart, sales_chart
from utils.configuration import RESULTS_DIR, SAVED_MODELS_DIR

page_header("Sales forecasting", "Chronological evaluation of regressors, an ANN, and a previous-day baseline.")
data = get_retail_data()
if data is not None:
    sales = daily_sales(data)
    st.plotly_chart(sales_chart(sales), width="stretch")
    degree = st.slider("Polynomial degree", 2, 4, 2)
    horizon = st.slider("Forecast horizon (days)", 1, 60, 14)
    if st.button("Compare polynomial degrees 2–4"):
        with st.spinner("Evaluating polynomial hyperparameters on validation and test periods..."):
            degree_results = experiment_polynomial_degrees(sales)
            st.session_state["degree_results"] = degree_results
            save_experiment_results(degree_results, RESULTS_DIR / "sales_polynomial_degrees.csv")
    if "degree_results" in st.session_state:
        st.subheader("Polynomial degree experiment")
        st.dataframe(st.session_state["degree_results"], hide_index=True, width="stretch")
    if st.button("Run forecasting experiment", type="primary"):
        with st.spinner("Training models on chronological splits..."):
            result = compare_forecasters(sales, polynomial_degree=degree)
            st.session_state["forecast_result"] = result
            save_experiment_results(result["metrics"], RESULTS_DIR / "sales_forecasting.csv")
            save_experiment_results(result["validation_metrics"], RESULTS_DIR / "sales_forecasting_validation.csv")
            SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
            result["model"].save(SAVED_MODELS_DIR / "sales_ann.keras")
            import joblib
            joblib.dump(result["scaler"], SAVED_MODELS_DIR / "sales_scaler.joblib")
            joblib.dump(result["target_scaler"], SAVED_MODELS_DIR / "sales_target_scaler.joblib")
            if result["selected_algorithm"] != "Artificial Neural Network":
                joblib.dump(result["forecast_model"], SAVED_MODELS_DIR / "sales_selected_forecaster.joblib")
    result = st.session_state.get("forecast_result")
    if result:
        st.dataframe(result["metrics"], hide_index=True, width="stretch")
        st.caption(f"Future forecast model selected on validation: {result['selected_algorithm']}")
        st.caption(f"Rows in train / validation / test: {result['splits']}")
        model_name = st.selectbox("Test-set comparison", list(result["predictions"]))
        st.plotly_chart(forecast_chart(result["predictions"][model_name]), width="stretch")
        if st.button("Generate future forecast"):
            future = forecast_future(
                sales,
                result["forecast_model"],
                result["forecast_scaler"],
                result["forecast_target_scaler"],
                days=horizon,
            )
            st.session_state["future_forecast"] = future
        if "future_forecast" in st.session_state:
            st.dataframe(st.session_state["future_forecast"], hide_index=True)