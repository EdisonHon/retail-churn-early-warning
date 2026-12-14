"""First-pass audit for UCI Online Retail II."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from retail_churn.features.windowing import evaluate_snapshot
from retail_churn.utils.paths import PROJECT_ROOT, project_path

EXPECTED_COLUMNS = {
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "Price",
    "Customer ID",
    "Country",
}


def _json_value(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def _quantiles(series: pd.Series) -> dict[str, Any]:
    values = series.quantile([0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0])
    return {str(index): _json_value(value) for index, value in values.items()}


def load_workbook(workbook: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load every sheet and retain its source name."""
    sheets = pd.read_excel(workbook, sheet_name=None, engine="openpyxl")
    row_counts = {name: len(frame) for name, frame in sheets.items()}
    frames: list[pd.DataFrame] = []
    for name, frame in sheets.items():
        missing = EXPECTED_COLUMNS.difference(frame.columns)
        if missing:
            raise ValueError(f"Sheet {name!r} is missing columns: {sorted(missing)}")
        frame = frame.copy()
        frame["SourceSheet"] = name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), row_counts


def valid_purchases(frame: pd.DataFrame) -> pd.DataFrame:
    """Return completed, positive-value purchases with known customers."""
    invoice = frame["Invoice"].astype("string")
    mask = (
        frame["Customer ID"].notna()
        & ~invoice.str.upper().str.startswith("C", na=False)
        & frame["Quantity"].gt(0)
        & frame["Price"].gt(0)
        & frame["InvoiceDate"].notna()
    )
    purchases = frame.loc[mask].copy()
    purchases["CustomerID"] = purchases["Customer ID"].astype("Int64")
    purchases["PurchaseDate"] = pd.to_datetime(purchases["InvoiceDate"]).dt.normalize()
    purchases["Revenue"] = purchases["Quantity"] * purchases["Price"]
    return purchases


def audit_dataset(frame: pd.DataFrame, sheet_rows: dict[str, int]) -> dict[str, Any]:
    """Compute data quality, customer coverage, and provisional label statistics."""
    invoice = frame["Invoice"].astype("string")
    frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"], errors="coerce")
    purchases = valid_purchases(frame)

    customer_stats = purchases.groupby("CustomerID", observed=True).agg(
        valid_rows=("Invoice", "size"),
        invoices=("Invoice", "nunique"),
        purchase_days=("PurchaseDate", "nunique"),
        first_purchase=("PurchaseDate", "min"),
        last_purchase=("PurchaseDate", "max"),
        revenue=("Revenue", "sum"),
    )
    customer_stats["active_span_days"] = (
        customer_stats["last_purchase"] - customer_stats["first_purchase"]
    ).dt.days

    date_min = purchases["PurchaseDate"].min()
    date_max = purchases["PurchaseDate"].max()
    candidate_cutoffs = pd.date_range(
        start=date_min + pd.Timedelta(days=180),
        end=date_max - pd.Timedelta(days=120),
        freq="3MS",
    )
    snapshot_rows: list[dict[str, Any]] = []
    for target_start in candidate_cutoffs:
        for warning_gap in (0, 7, 14, 30):
            for horizon in (30, 60, 90):
                if target_start + pd.Timedelta(days=horizon - 1) > date_max:
                    continue
                snapshot_rows.append(
                    evaluate_snapshot(
                        purchases,
                        target_start=target_start,
                        observation_days=90,
                        warning_gap_days=warning_gap,
                        horizon_days=horizon,
                    ).__dict__
                )

    return {
        "sheet_rows": sheet_rows,
        "raw": {
            "rows": len(frame),
            "columns": list(frame.columns),
            "missing_customer_id_rows": int(frame["Customer ID"].isna().sum()),
            "missing_customer_id_rate": float(frame["Customer ID"].isna().mean()),
            "cancelled_invoice_rows": int(invoice.str.upper().str.startswith("C", na=False).sum()),
            "nonpositive_quantity_rows": int(frame["Quantity"].le(0).sum()),
            "nonpositive_price_rows": int(frame["Price"].le(0).sum()),
        },
        "valid_purchases": {
            "rows": len(purchases),
            "customers": int(purchases["CustomerID"].nunique()),
            "invoices": int(purchases["Invoice"].nunique()),
            "date_min": _json_value(date_min),
            "date_max": _json_value(date_max),
            "revenue": float(purchases["Revenue"].sum()),
        },
        "customer_distribution": {
            "invoice_count_quantiles": _quantiles(customer_stats["invoices"]),
            "purchase_day_quantiles": _quantiles(customer_stats["purchase_days"]),
            "active_span_day_quantiles": _quantiles(customer_stats["active_span_days"]),
            "revenue_quantiles": _quantiles(customer_stats["revenue"]),
            "one_invoice_customers": int(customer_stats["invoices"].eq(1).sum()),
            "one_invoice_customer_rate": float(customer_stats["invoices"].eq(1).mean()),
            "one_purchase_day_customers": int(customer_stats["purchase_days"].eq(1).sum()),
            "one_purchase_day_customer_rate": float(customer_stats["purchase_days"].eq(1).mean()),
        },
        "provisional_snapshot_labels": snapshot_rows,
    }


def run_audit(config_path: Path | None = None) -> Path:
    """Load the configured workbook, run the audit, and write JSON results."""
    config_path = config_path or PROJECT_ROOT / "configs" / "data.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    workbook = project_path(config["paths"]["workbook"])
    output = project_path(config["paths"]["audit_json"])
    if not workbook.exists():
        raise FileNotFoundError(f"Dataset workbook not found: {workbook}")

    frame, sheet_rows = load_workbook(workbook)
    report = audit_dataset(frame, sheet_rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, default=_json_value), encoding="utf-8")
    return output

