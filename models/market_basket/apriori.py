from __future__ import annotations

import time

import pandas as pd
from mlxtend.frequent_patterns import association_rules, apriori
from mlxtend.preprocessing import TransactionEncoder


def make_transactions(data: pd.DataFrame) -> list[list[str]]:
    required = {"InvoiceNo", "StockCode", "Description", "Quantity", "UnitPrice"}
    if not required.issubset(data.columns):
        raise ValueError(f"Basket analysis requires columns: {', '.join(sorted(required))}")
    frame = data.loc[
        data["Quantity"].gt(0)
        & data["UnitPrice"].gt(0)
        & ~data.get("IsCancellation", pd.Series(False, index=data.index)).astype(bool)
    ].copy()
    frame["Item"] = frame["StockCode"].astype(str) + " - " + frame["Description"].fillna("Unknown").astype(str)
    return frame.groupby("InvoiceNo")["Item"].agg(lambda values: sorted(set(values))).tolist()


def mine_associations(
    data: pd.DataFrame,
    *,
    min_support: float = 0.03,
    min_confidence: float = 0.3,
    max_len: int = 3,
) -> dict:
    if not 0 < min_support <= 1 or not 0 < min_confidence <= 1 or max_len < 2:
        raise ValueError("Use support/confidence in (0, 1] and max_len >= 2.")
    transactions = make_transactions(data)
    if not transactions:
        raise ValueError("No positive-quantity sales are available for basket analysis.")
    encoder = TransactionEncoder()
    matrix = encoder.fit(transactions).transform(transactions, sparse=True)
    basket = pd.DataFrame.sparse.from_spmatrix(matrix, columns=encoder.columns_)
    started = time.perf_counter()
    itemsets = apriori(
        basket,
        min_support=min_support,
        use_colnames=True,
        max_len=max_len,
        low_memory=True,
    )
    if itemsets.empty:
        rules = pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])
    else:
        rules = association_rules(
            itemsets,
            num_itemsets=len(transactions),
            metric="confidence",
            min_threshold=min_confidence,
            return_metrics=["support", "confidence", "lift"],
        )
        if not rules.empty:
            rules = rules.sort_values(["lift", "confidence", "support"], ascending=False).reset_index(drop=True)
    return {
        "transactions": len(transactions),
        "itemsets": itemsets,
        "rules": rules,
        "execution_seconds": time.perf_counter() - started,
        "configuration": {"min_support": min_support, "min_confidence": min_confidence, "max_len": max_len},
    }


def experiment_support_thresholds(data: pd.DataFrame, thresholds=(0.02, 0.03, 0.05), *, min_confidence=0.3) -> pd.DataFrame:
    rows = []
    for threshold in thresholds:
        result = mine_associations(data, min_support=threshold, min_confidence=min_confidence)
        rows.append(
            {
                "MinSupport": threshold,
                "FrequentItemsets": len(result["itemsets"]),
                "Rules": len(result["rules"]),
                "MaxLift": float(result["rules"]["lift"].max()) if not result["rules"].empty else float("nan"),
                "ExecutionSeconds": result["execution_seconds"],
            }
        )
    return pd.DataFrame(rows)