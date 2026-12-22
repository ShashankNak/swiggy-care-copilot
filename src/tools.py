"""Part E: Plain Python tool functions used by the Swiggy Care Copilot agent."""

import re
from pathlib import Path
import pandas as pd

from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

REPO_ROOT = Path(__file__).resolve().parent.parent
ORDERS_CLEAN_PATH = REPO_ROOT / "data" / "processed" / "orders_clean.csv"

ORDER_ID_RE = re.compile(r"^ORD\d{6}$")
_ORDERS_CACHE: pd.DataFrame | None = None


def _get_orders_df() -> pd.DataFrame:
    """Lazily load and cache orders_clean.csv."""
    global _ORDERS_CACHE
    if _ORDERS_CACHE is None:
        _ORDERS_CACHE = pd.read_csv(ORDERS_CLEAN_PATH)
    return _ORDERS_CACHE


def _lookup_order_row(order_id: str) -> tuple[dict | None, dict | None]:
    """Validate order ID format and return (row_dict, error_dict)."""
    oid = str(order_id).strip().upper()
    if not ORDER_ID_RE.match(oid):
        return None, {"error": f"Invalid order ID format '{order_id}'. Expected ORD followed by exactly 6 digits."}
    df = _get_orders_df()
    matches = df[df["order_id"] == oid]
    if matches.empty:
        return None, {"error": f"Order '{oid}' was not found."}
    return matches.iloc[0].to_dict(), None


def get_order_details(order_id: str) -> dict:
    """Look up an order in orders_clean.csv and return key operational details.

    Returns {"error": ...} if order_id is malformed or not found.
    """
    row, err = _lookup_order_row(order_id)
    if err is not None:
        return err
    delay_min = int(row["actual_delivery_min"]) - int(row["promised_eta_min"])
    return {
        "order_id": str(row["order_id"]),
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": int(row["promised_eta_min"]),
        "actual_delivery_min": int(row["actual_delivery_min"]),
        "delay_min": delay_min,
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id: str) -> dict:
    """Apply policy P01 late-delivery compensation rules to an order ID.

    Policy P01:
    - delay >= 60 minutes: INR 100 wallet credit
    - delay >= 30 minutes: INR 50 wallet credit
    - otherwise: INR 0
    """
    row, err = _lookup_order_row(order_id)
    if err is not None:
        return err
    delay_min = int(row["actual_delivery_min"]) - int(row["promised_eta_min"])
    if delay_min >= 60:
        amount = 100
    elif delay_min >= 30:
        amount = 50
    else:
        amount = 0
    return {
        "order_id": str(row["order_id"]),
        "delay_min": delay_min,
        "compensation_inr": amount,
        "policy_id": "P01",
    }


def predict_refund_risk(order_id: str) -> dict:
    """Build Part A features for an order and score refund risk using model_v2.pkl."""
    row, err = _lookup_order_row(order_id)
    if err is not None:
        return err
    order_dict = {k: v for k, v in row.items() if k != "refund_requested"}
    prob = predict_one(order_dict, version="v2")
    return {
        "order_id": str(row["order_id"]),
        "risk_probability": float(prob),
        "threshold": float(RISK_THRESHOLD),
        "is_high_risk": bool(prob >= RISK_THRESHOLD),
    }


def search_policy(query: str) -> dict:
    """Search the Part D policy store and return the top-3 matching policy chunks."""
    results = retrieve(query, k=3)
    return {
        "query": str(query),
        "results": results,
    }
