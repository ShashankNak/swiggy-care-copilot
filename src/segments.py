"""Part B: Customer segmentation with K-Means on cleaned order data."""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "models"

CLUSTER_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]


def build_customer_table(orders_clean: pd.DataFrame) -> pd.DataFrame:
    """Aggregate cleaned orders to one row per customer_id (1,048 rows)."""
    cust = (
        orders_clean.groupby("customer_id", as_index=False)[CLUSTER_COLS]
        .first()
        .sort_values("customer_id")
        .reset_index(drop=True)
    )
    return cust


def evaluate_k_range(
    cust_df: pd.DataFrame, k_values: range = range(2, 7), random_state: int = 42
) -> tuple[pd.DataFrame, StandardScaler]:
    """Standardize clustering columns and compute inertia and silhouette for K=2..6."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(cust_df[CLUSTER_COLS])

    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        rows.append({
            "k": k,
            "inertia": float(km.inertia_),
            "silhouette": sil,
        })
    return pd.DataFrame(rows), scaler


def _assign_business_names(profile: pd.DataFrame) -> dict[int, str]:
    """Give each cluster a readable name based on its average profile."""
    names: dict[int, str] = {}
    remaining = set(profile["segment"].tolist())

    # Highest average order value -> Premium Occasional
    aov_top = int(profile.loc[profile["avg_order_value_inr"].idxmax(), "segment"])
    names[aov_top] = "Premium Occasional"
    remaining.discard(aov_top)

    # Highest order frequency among remaining -> Frequent Loyalists
    rem_df = profile[profile["segment"].isin(remaining)]
    if not rem_df.empty:
        freq_top = int(rem_df.loc[rem_df["orders_last_90d"].idxmax(), "segment"])
        names[freq_top] = "Frequent Loyalists"
        remaining.discard(freq_top)

    # Lowest tenure / remaining -> New / Low-Frequency
    for seg in sorted(remaining):
        names[int(seg)] = "New / Low-Frequency" if len(remaining) == 1 else f"Value Group {seg}"
    return names


def fit_and_save_segments(chosen_k: int = 3, random_state: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Fit K-Means segments, join onto orders_features.csv, and persist artifacts."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    orders_clean = pd.read_csv(PROCESSED_DIR / "orders_clean.csv")
    orders_features = pd.read_csv(PROCESSED_DIR / "orders_features.csv")

    cust_df = build_customer_table(orders_clean)
    k_table, scaler = evaluate_k_range(cust_df, k_values=range(2, 7), random_state=random_state)

    X_scaled = scaler.transform(cust_df[CLUSTER_COLS])
    kmeans = KMeans(n_clusters=chosen_k, random_state=random_state, n_init=10)
    cust_df["segment"] = kmeans.fit_predict(X_scaled).astype(int)

    # Join segment back onto feature table by customer_id
    seg_map = cust_df[["customer_id", "segment"]].copy()
    orders_model = orders_features.merge(seg_map, on="customer_id", how="left")

    # Compute order-level refund rate per segment
    refund_rates = (
        orders_model.groupby("segment", as_index=False)["refund_requested"]
        .agg(orders="count", refund_rate_pct=lambda x: 100.0 * x.mean())
    )
    profile = (
        cust_df.groupby("segment", as_index=False)[CLUSTER_COLS]
        .mean()
        .merge(
            cust_df.groupby("segment", as_index=False)["customer_id"]
            .count()
            .rename(columns={"customer_id": "customers"}),
            on="segment",
        )
        .merge(refund_rates, on="segment")
    )
    name_map = _assign_business_names(profile)
    profile["segment_name"] = profile["segment"].map(name_map)

    # Save artifacts
    seg_map.to_csv(PROCESSED_DIR / "customer_segments.csv", index=False)
    orders_model.to_csv(PROCESSED_DIR / "orders_model.csv", index=False)
    joblib.dump(
        {
            "scaler": scaler,
            "kmeans": kmeans,
            "cluster_cols": CLUSTER_COLS,
            "segment_names": name_map,
        },
        MODELS_DIR / "segmenter.pkl",
    )

    meta = {
        "k_table": k_table,
        "profile": profile,
        "chosen_k": chosen_k,
        "segment_names": name_map,
        "n_customers": len(cust_df),
    }
    return orders_model, seg_map, meta


def main() -> None:
    """Run customer segmentation and print summary tables."""
    _, _, meta = fit_and_save_segments(chosen_k=3, random_state=42)
    print(f"Customers segmented: {meta['n_customers']}")
    print("\nK=2..6 evaluation:")
    print(meta["k_table"].to_string(index=False))
    print(f"\nChosen K={meta['chosen_k']} profile:")
    print(meta["profile"].to_string(index=False))
    print("\nSaved data/processed/customer_segments.csv, data/processed/orders_model.csv, and models/segmenter.pkl")


if __name__ == "__main__":
    main()
