import streamlit as st

from utils.app_helpers import get_retail_data, page_header
from preprocessing.feature_engineering import daily_sales
from utils.charts import sales_chart

page_header("Retail intelligence", "A unified view of sales, customers, baskets, and unusual transactions.")
data = get_retail_data()
if data is not None:
    sales = daily_sales(data)
    a, b, c, d = st.columns(4)
    a.metric("Transactions", f"{data['InvoiceNo'].nunique():,}")
    b.metric("Products", f"{data['StockCode'].nunique():,}")
    c.metric("Customers identified", f"{data['CustomerID'].nunique(dropna=True):,}")
    d.metric("Net recorded revenue", f"{data['Revenue'].sum():,.2f}")
    st.plotly_chart(sales_chart(sales), width="stretch")
    purchases = data.loc[
        data["Quantity"].gt(0) & data["UnitPrice"].gt(0) & ~data["IsCancellation"]
    ]
    if not purchases.empty:
        country_revenue = purchases.dropna(subset=["Country"]).groupby("Country")["Revenue"].sum()
        product_revenue = purchases.dropna(subset=["Description"]).groupby("Description")["Revenue"].sum()
        country = country_revenue.idxmax() if not country_revenue.empty else "Unavailable"
        top_product = product_revenue.idxmax() if not product_revenue.empty else "Unavailable"
        st.info(
            f"Among positive-quantity purchases, {country} has the highest recorded revenue; "
            f"the highest-revenue product description is {top_product}."
        )
    st.caption(
        f"Loaded {len(data):,} line items from {sales['Date'].min():%Y-%m-%d} "
        f"to {sales['Date'].max():%Y-%m-%d}. Revenue includes signed returns and cancellations."
    )
    with st.expander("Data quality snapshot"):
        st.dataframe(
            {
                "Check": ["Missing customer IDs in source", "Exact duplicate source rows", "Cancellation lines", "Return lines"],
                "Count": [
                    int(data.attrs.get("missing_customer_ids", data["CustomerID"].isna().sum())),
                    int(data.attrs.get("duplicate_rows_found", data.duplicated().sum())),
                    int(data["IsCancellation"].sum()),
                    int(data["IsReturn"].sum()),
                ],
            },
            hide_index=True,
        )