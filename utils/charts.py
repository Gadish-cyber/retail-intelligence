from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go


def sales_chart(frame, *, date="Date", actual="Sales", title="Daily net sales"):
    fig = px.line(frame, x=date, y=actual, title=title, template="plotly_white")
    fig.update_layout(xaxis_title="", yaxis_title="Revenue", hovermode="x unified")
    return fig


def forecast_chart(frame):
    fig = go.Figure()
    fig.add_scatter(x=frame["Date"], y=frame["Actual"], mode="lines", name="Actual")
    fig.add_scatter(x=frame["Date"], y=frame["Predicted"], mode="lines", name="Predicted")
    fig.update_layout(title="Actual vs predicted sales", template="plotly_white", hovermode="x unified")
    return fig


def cluster_chart(frame, label):
    fig = px.scatter(
        frame,
        x="Recency",
        y="Monetary",
        color=label,
        size="Frequency",
        hover_data=["CustomerID"],
        title=f"Customer segments: {label}",
        template="plotly_white",
    )
    return fig


def anomaly_chart(frame):
    frame = frame.copy()
    frame["AbsoluteRevenue"] = frame["Revenue"].abs()
    fig = px.scatter(
        frame,
        x="UnitPrice",
        y="Quantity",
        color="IsolationForestAnomaly",
        size="AbsoluteRevenue",
        hover_data=["InvoiceNo", "Description", "Country"],
        title="Transaction screening (Isolation Forest)",
        template="plotly_white",
    )
    return fig