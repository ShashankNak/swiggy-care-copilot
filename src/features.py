"""Part A: Feature engineering for the cleaned orders table."""

from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

DISTANCE_EDGES = [0.0, 2.5, 5.0, 8.0, 15.0]
DISTANCE_LABELS = ["Very Short", "Short", "Medium", "Long"]

MEMBERSHIP_MAP = {"Basic": 0, "Silver": 1, "Gold": 2}

NOMINAL_CATEGORIES = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": [
        "Biryani",
        "Chinese",
        "Desserts",
        "Fast Food",
        "North Indian",
        "South Indian",
    ],
    "payment_mode": ["Card", "Cash on Delivery", "UPI", "Wallet"],
    "weather": ["Clear", "Rain"],
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create model-ready features from cleaned orders without scaling.

    Works on both the full 4,000-row table and single-row inference inputs
    (refund_requested is retained only when present in the input).
    """
    out = df.copy()
    order_dt = pd.to_datetime(out["order_date"])

    # Date-time features
    out["order_month"] = order_dt.dt.month
    out["order_dayofweek"] = order_dt.dt.day_of_week
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)

    # Derived operational features
    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]

    # Manual distance band covering 0.4–14.0 km cleanly
    out["distance_band"] = pd.cut(
        out["delivery_distance_km"],
        bins=DISTANCE_EDGES,
        labels=DISTANCE_LABELS,
        include_lowest=True,
    ).astype(str)

    # Ordinal loyalty encoding (Basic < Silver < Gold)
    out["membership_level_code"] = out["membership_level"].map(MEMBERSHIP_MAP).astype(int)

    # Fixed-category one-hot encoding so single-row inference matches training columns
    for col, cats in NOMINAL_CATEGORIES.items():
        out[col] = pd.Categorical(out[col], categories=cats)
    out = pd.get_dummies(
        out,
        columns=list(NOMINAL_CATEGORIES.keys()),
        prefix=list(NOMINAL_CATEGORIES.keys()),
        dtype=int,
    )

    if "is_high_value_order" in out.columns:
        out["is_high_value_order"] = out["is_high_value_order"].astype(int)

    # Drop raw non-feature columns we already encoded (keep order_id, customer_id, refund_requested)
    drop_cols = ["order_date", "city", "membership_level"]
    out = out.drop(columns=[c for c in drop_cols if c in out.columns])

    return out


def main() -> None:
    """Build features from orders_clean.csv and save orders_features.csv."""
    clean_path = PROCESSED_DIR / "orders_clean.csv"
    clean_df = pd.read_csv(clean_path)
    feat_df = build_features(clean_df)
    out_path = PROCESSED_DIR / "orders_features.csv"
    feat_df.to_csv(out_path, index=False)
    print(f"Saved {out_path.relative_to(REPO_ROOT)}: {feat_df.shape}, nulls: {int(feat_df.isna().sum().sum())}")
    print(f"distance_band value counts:\n{feat_df['distance_band'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
