import pandas as pd

from evaluation.model_comparison import save_experiment_results
from models.anomaly_detection.detection import (
    compare_anomaly_detectors,
    experiment_contamination_settings,
)
from models.customer_segmentation.clustering import compare_segments
from models.market_basket.apriori import mine_associations
from preprocessing.cleaning import clean_retail_data


def retail_fixture():
    rows = []
    for customer in range(1, 16):
        for order in range(1, 4):
            invoice = f"{customer:03}{order:02}"
            day = pd.Timestamp("2011-01-01") + pd.Timedelta(days=customer * 3 + order)
            for sku, qty, price in (("A", 2 + order, 2.0), ("B", 1, 4.0)):
                rows.append([invoice, sku, sku, qty, day, price, customer, "UK"])
    return clean_retail_data(
        pd.DataFrame(
            rows,
            columns=["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"],
        )
    )


def test_segmentation_compares_two_algorithms():
    result = compare_segments(retail_fixture(), cluster_range=range(2, 4))
    assert {"K-Means", "Agglomerative"} == set(result["experiments"]["Algorithm"])
    assert result["assignments"]["CustomerID"].nunique() == 15
    assert "Silhouette" in result["experiments"]
    assert result["experiments"]["StabilityARI"].notna().all()


def test_basket_mining_returns_rankable_rules():
    result = mine_associations(retail_fixture(), min_support=0.1, min_confidence=0.1)
    assert result["transactions"] == 45
    assert {"support", "confidence", "lift"}.issubset(result["rules"].columns)


def test_anomaly_models_return_both_scores_and_flags():
    result = compare_anomaly_detectors(retail_fixture(), contamination=0.05, max_samples=1000)
    assert len(result["metrics"]) == 2
    assert "IsolationForestAnomaly" in result["records"]
    assert "LocalOutlierFactorScore" in result["records"]


def test_anomaly_models_handle_duplicate_feature_vectors():
    data = pd.concat([retail_fixture().head(1)] * 20, ignore_index=True)

    result = compare_anomaly_detectors(data, contamination=0.05, max_samples=1000)

    assert not result["records"]["LocalOutlierFactorAnomaly"].any()
    assert result["records"]["LocalOutlierFactorScore"].eq(0.0).all()


def test_transaction_features_preserve_negative_price_signal():
    from preprocessing.feature_engineering import transaction_features

    data = retail_fixture().head(1).copy()
    data.loc[data.index[0], "UnitPrice"] = -2.0
    features = transaction_features(data)
    assert features["UnitPriceLog"].iloc[0] < 0


def test_experiment_json_uses_null_for_missing_metrics(tmp_path):
    import json

    path = save_experiment_results(pd.DataFrame({"Metric": [float("nan")]}), tmp_path / "metrics.csv")
    assert json.loads(path.with_suffix(".json").read_text())[0]["Metric"] is None


def test_contamination_experiment_records_flag_stability():
    result = experiment_contamination_settings(
        retail_fixture(), contamination_values=(0.02, 0.05), max_samples=1000
    )
    assert len(result) == 4
    assert result["FlaggedRate"].between(0, 0.5).all()
    assert result.loc[result["Contamination"].eq(0.02), "JaccardVsReference"].eq(1).all()


def test_folder_loaders_normalize_supported_retail_datasets(tmp_path):
    from utils.data_loader import load_olist_dataset, load_raw_data, load_rossmann_dataset

    olist_dir = tmp_path / "archive"
    olist_dir.mkdir()
    pd.DataFrame(
        {
            "order_id": ["o1"],
            "customer_id": ["c1"],
            "order_purchase_timestamp": ["2017-01-01 10:00:00"],
        }
    ).to_csv(olist_dir / "olist_orders_dataset.csv", index=False)
    pd.DataFrame(
        {"order_id": ["o1"], "order_item_id": [1], "product_id": ["p1"], "seller_id": ["s1"], "price": [10.0]}
    ).to_csv(olist_dir / "olist_order_items_dataset.csv", index=False)
    pd.DataFrame(
        {"customer_id": ["c1"], "customer_unique_id": ["u1"], "customer_state": ["SP"]}
    ).to_csv(olist_dir / "olist_customers_dataset.csv", index=False)
    pd.DataFrame(
        {"product_id": ["p1"], "product_category_name": ["toys"]}
    ).to_csv(olist_dir / "olist_products_dataset.csv", index=False)
    olist = load_olist_dataset(olist_dir)
    assert {"InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"} <= set(olist)
    assert olist["Quantity"].iloc[0] == 1
    assert len(load_raw_data(str(olist_dir))) == 1

    rossmann_dir = tmp_path / "rossmann-store-sales"
    rossmann_dir.mkdir()
    pd.DataFrame(
        {"Store": [1], "Date": ["2015-01-01"], "Sales": [1234], "Customers": [100], "Open": [1]}
    ).to_csv(rossmann_dir / "train.csv", index=False)
    rossmann = load_rossmann_dataset(rossmann_dir)
    assert rossmann["UnitPrice"].iloc[0] == 1234
    assert rossmann["InvoiceDate"].iloc[0] == "2015-01-01"


def test_available_datasets_finds_all_raw_sources(tmp_path, monkeypatch):
    import utils.data_loader as data_loader

    raw_dir = tmp_path / "raw"
    online_dir = raw_dir / "online+retail"
    olist_dir = raw_dir / "archive"
    rossmann_dir = raw_dir / "rossmann-store-sales"
    online_dir.mkdir(parents=True)
    olist_dir.mkdir()
    rossmann_dir.mkdir()
    (online_dir / "Online Retail.xlsx").touch()
    (olist_dir / "olist_orders_dataset.csv").touch()
    (rossmann_dir / "train.csv").touch()
    monkeypatch.setattr(data_loader, "DATA_RAW", raw_dir)
    monkeypatch.setattr(data_loader, "DEFAULT_DATASET", raw_dir / "Online Retail.xlsx")
    monkeypatch.setattr(data_loader, "EXTERNAL_DATASET", tmp_path / "external.xlsx")

    datasets = data_loader.available_datasets()

    assert set(datasets) == {"online-retail", "olist", "rossmann"}
    assert datasets["online-retail"] == online_dir / "Online Retail.xlsx"