"""Create compact, typed interim tables from the raw workbook."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from retail_churn.data.audit import load_workbook
from retail_churn.utils.paths import PROJECT_ROOT, project_path

LINE_KEYS = [
    "CustomerID", "Invoice", "StockCode", "Description", "Quantity", "InvoiceDate",
    "Price", "Country",
]


def remove_sheet_overlap(transactions: pd.DataFrame) -> pd.DataFrame:
    """Keep the maximum per-sheet multiplicity for each identical transaction line."""
    # Match duplicate occurrences across sheets while retaining within-sheet multiplicity.
    occurrences = transactions.groupby(
        [*LINE_KEYS, "SourceSheet"], dropna=False, observed=True, sort=False
    ).cumcount()
    combined = transactions.assign(_sheet_occurrence=occurrences)
    return combined.drop_duplicates([*LINE_KEYS, "_sheet_occurrence"]).drop(
        columns="_sheet_occurrence"
    )


def audit_transaction_quality(
    before: pd.DataFrame, after: pd.DataFrame, events: pd.DataFrame
) -> dict:
    """Record overlap, invoice inconsistencies, and indicators of extreme transactions."""
    removed = before.loc[~before.index.isin(after.index)]
    invoice_keys = ["CustomerID", "Invoice"]
    grouped = after.groupby(invoice_keys, observed=True)
    invoice_days = after.assign(_day=after["InvoiceDate"].dt.normalize()).groupby(
        invoice_keys, observed=True
    )["_day"].nunique()
    expected_returns = after["Revenue"].abs().where(
        after["IsCancellation"] | after["Quantity"].lt(0), 0.0
    )
    return_values = after["ReturnValue"]
    if not np.array_equal(return_values, expected_returns):
        raise AssertionError("Return value does not match the row-level rule.")
    if not np.isclose(return_values.sum(), events["ReturnValue"].sum(), rtol=1e-12):
        raise AssertionError("Return value changed during invoice aggregation.")
    purchases = after.loc[after["IsValidPurchase"]]
    returns = after.loc[after["ReturnValue"].gt(0)]
    match_keys = ["CustomerID", "StockCode", "Price", "quantity_abs"]
    first_sale = purchases.assign(quantity_abs=purchases["Quantity"]).groupby(
        match_keys, observed=True
    )["InvoiceDate"].min().rename("FirstMatchingSale")
    matched = returns.assign(quantity_abs=returns["Quantity"].abs()).join(
        first_sale, on=match_keys
    )

    top = purchases.nlargest(10, "PurchaseRevenue").copy()
    extreme_matches = top[["CustomerID", "StockCode", "Price", "Quantity", "InvoiceDate"]].join(
        returns.assign(Quantity=returns["Quantity"].abs()).set_index(
            ["CustomerID", "StockCode", "Price", "Quantity"]
        )["InvoiceDate"].rename("ReturnDate"),
        on=["CustomerID", "StockCode", "Price", "Quantity"],
    )
    same_day = extreme_matches["ReturnDate"].gt(extreme_matches["InvoiceDate"]) & (
        extreme_matches["ReturnDate"].dt.normalize()
        == extreme_matches["InvoiceDate"].dt.normalize()
    )
    top["HasSameDayExactReturnCandidate"] = top.index.isin(extreme_matches.index[same_day])
    top_columns = [
        "Invoice", "InvoiceDate", "StockCode", "Description", "Quantity", "Price",
        "PurchaseRevenue", "HasSameDayExactReturnCandidate",
    ]
    return {
        "scope": "timestamped line items with known customers",
        "rows_before_sheet_overlap_removal": len(before),
        "exact_extra_rows_ignoring_source_sheet": int(before.duplicated(LINE_KEYS).sum()),
        "cross_sheet_copies_removed": len(removed),
        "first_removed_date": removed["InvoiceDate"].min().date().isoformat()
        if not removed.empty else None,
        "last_removed_date": removed["InvoiceDate"].max().date().isoformat()
        if not removed.empty else None,
        "rows_after_sheet_overlap_removal": len(after),
        "exact_extra_rows_retained_within_sheets": int(after.duplicated(LINE_KEYS).sum()),
        "invoice_events_after": len(events),
        "positive_purchase_rows_after": len(purchases),
        "removed_purchase_revenue": round(float(removed["PurchaseRevenue"].sum()), 2),
        "removed_return_value": round(float(removed["ReturnValue"].sum()), 2),
        "invoices_with_multiple_timestamps": int(grouped["InvoiceDate"].nunique().gt(1).sum()),
        "invoices_with_multiple_dates": int(invoice_days.gt(1).sum()),
        "invoices_with_multiple_countries": int(grouped["Country"].nunique().gt(1).sum()),
        "return_value_agrees_with_invoice_aggregation": True,
        "positive_return_lines": len(returns),
        "return_lines_with_exact_earlier_purchase_candidate": int(
            matched["FirstMatchingSale"].lt(matched["InvoiceDate"]).sum()
        ),
        "return_match_rule": (
            "Earlier timestamp and same customer, item, absolute quantity and unit price. "
            "Candidate check only. Returns can be partial and there is no original invoice link."
        ),
        "largest_positive_lines": json.loads(
            top[top_columns].to_json(orient="records", date_format="iso")
        ),
    }


def prepare_transactions(frame: pd.DataFrame) -> pd.DataFrame:
    """Clean types and retain every timestamped row with a known customer."""
    transactions = frame.loc[
        frame["Customer ID"].notna() & frame["InvoiceDate"].notna()
    ].copy()
    transactions["CustomerID"] = transactions["Customer ID"].astype("int64")
    transactions["Invoice"] = transactions["Invoice"].astype("string")
    transactions["StockCode"] = transactions["StockCode"].astype("string")
    transactions["Description"] = transactions["Description"].astype("string")
    transactions["Country"] = transactions["Country"].astype("string")
    transactions["InvoiceDate"] = pd.to_datetime(transactions["InvoiceDate"])
    transactions["IsCancellation"] = transactions["Invoice"].str.upper().str.startswith("C")
    transactions["IsValidPurchase"] = (
        ~transactions["IsCancellation"]
        & transactions["Quantity"].gt(0)
        & transactions["Price"].gt(0)
    )
    transactions["Revenue"] = transactions["Quantity"] * transactions["Price"]
    transactions["PurchaseRevenue"] = np.where(
        transactions["IsValidPurchase"], transactions["Revenue"], 0.0
    )
    transactions["PurchaseQuantity"] = np.where(
        transactions["IsValidPurchase"], transactions["Quantity"], 0
    )
    transactions["ReturnValue"] = np.where(
        transactions["IsCancellation"] | transactions["Quantity"].lt(0),
        transactions["Revenue"].abs(),
        0.0,
    )
    return transactions[
        [
            "CustomerID",
            "Invoice",
            "StockCode",
            "Description",
            "Quantity",
            "InvoiceDate",
            "Price",
            "Country",
            "SourceSheet",
            "IsCancellation",
            "IsValidPurchase",
            "Revenue",
            "PurchaseRevenue",
            "PurchaseQuantity",
            "ReturnValue",
        ]
    ]


def aggregate_invoice_events(transactions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate line items into one irregularly timed event per invoice."""
    events = transactions.groupby(["CustomerID", "Invoice"], as_index=False, observed=True).agg(
        InvoiceDate=("InvoiceDate", "min"),
        Country=("Country", "first"),
        IsCancellation=("IsCancellation", "max"),
        IsValidPurchase=("IsValidPurchase", "max"),
        LineCount=("StockCode", "size"),
        UniqueProducts=("StockCode", "nunique"),
        NetQuantity=("Quantity", "sum"),
        NetAmount=("Revenue", "sum"),
        PurchaseQuantity=("PurchaseQuantity", "sum"),
        PurchaseRevenue=("PurchaseRevenue", "sum"),
        ReturnValue=("ReturnValue", "sum"),
    )
    events["PurchaseDate"] = events["InvoiceDate"].dt.normalize()
    return events.sort_values(["CustomerID", "InvoiceDate", "Invoice"], ignore_index=True)


def prepare_interim(config_path: Path | None = None) -> dict[str, str | int]:
    """Read the raw workbook once and write reusable Parquet tables."""
    config_path = config_path or PROJECT_ROOT / "configs" / "data.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    workbook = project_path(config["paths"]["workbook"])
    transactions_path = project_path(config["paths"]["transactions"])
    events_path = project_path(config["paths"]["invoice_events"])

    # 1. Read and normalize the timestamped lines with known customers.
    frame, _ = load_workbook(workbook)
    before = prepare_transactions(frame).reset_index(drop=True)
    # 2. Resolve cross-sheet overlap before aggregating invoice events.
    transactions = remove_sheet_overlap(before)
    events = aggregate_invoice_events(transactions)
    quality = audit_transaction_quality(before, transactions, events)

    # 3. Save the interim tables and the audit used to check the cleaning step.
    transactions_path.parent.mkdir(parents=True, exist_ok=True)
    events_path.parent.mkdir(parents=True, exist_ok=True)
    transactions.to_parquet(transactions_path, index=False, compression="zstd")
    events.to_parquet(events_path, index=False, compression="zstd")
    audit_path = project_path(config["paths"]["transaction_quality_json"])
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(quality, indent=2), encoding="utf-8")
    return {
        "transactions_path": str(transactions_path),
        "transaction_rows": len(transactions),
        "invoice_events_path": str(events_path),
        "invoice_event_rows": len(events),
        "transaction_quality_audit": str(audit_path),
    }

