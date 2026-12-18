import streamlit as st

from evaluation.model_comparison import save_experiment_results
from models.market_basket.apriori import experiment_support_thresholds, mine_associations
from utils.app_helpers import get_retail_data, page_header
from utils.configuration import RESULTS_DIR

page_header("Market basket analysis", "Apriori itemsets and association rules for positive-quantity invoice baskets.")
data = get_retail_data()
if data is not None:
    support = st.slider("Minimum support", 0.005, 0.10, 0.03, 0.005)
    confidence = st.slider("Minimum confidence", 0.10, 1.0, 0.30, 0.05)
    if st.button("Mine association rules", type="primary"):
        with st.spinner("Mining frequent itemsets across invoice baskets..."):
            result = mine_associations(data, min_support=support, min_confidence=confidence)
            st.session_state["basket_result"] = result
            save_experiment_results(result["rules"], RESULTS_DIR / "market_basket_rules.csv")
    result = st.session_state.get("basket_result")
    if result:
        st.metric("Invoice baskets", f"{result['transactions']:,}")
        st.caption(f"Frequent itemsets: {len(result['itemsets']):,}; runtime: {result['execution_seconds']:.2f}s")
        if result["rules"].empty:
            st.info("No rules met the selected thresholds. Lower support or confidence and rerun.")
        else:
            display = result["rules"].copy()
            display["antecedents"] = display["antecedents"].map(lambda items: ", ".join(sorted(items)))
            display["consequents"] = display["consequents"].map(lambda items: ", ".join(sorted(items)))
            st.caption("Recommendations are co-occurrence patterns, not causal effects; lift above 1 indicates above-independent co-occurrence.")
            st.subheader("Ranked cross-sell recommendations")
            st.dataframe(display[["antecedents", "consequents", "support", "confidence", "lift"]].head(100), hide_index=True)
    if st.button("Compare support thresholds"):
        with st.spinner("Running support-threshold experiments..."):
            experiments = experiment_support_thresholds(data)
            st.session_state["basket_experiments"] = experiments
            save_experiment_results(experiments, RESULTS_DIR / "market_basket_thresholds.csv")
    if "basket_experiments" in st.session_state:
        st.subheader("Threshold experiment")
        st.dataframe(st.session_state["basket_experiments"], hide_index=True)