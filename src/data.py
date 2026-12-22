"""Part A: Data loading, auditing, EDA, and cleaning for orders and tickets."""

from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
DOCS_DIR = REPO_ROOT / "docs"


def read_orders(path: str | Path | None = None) -> pd.DataFrame:
    """Load orders CSV into a DataFrame."""
    file_path = Path(path) if path is not None else RAW_DIR / "orders.csv"
    return pd.read_csv(file_path)


def read_tickets(path: str | Path | None = None) -> pd.DataFrame:
    """Load support tickets CSV into a DataFrame."""
    file_path = Path(path) if path is not None else RAW_DIR / "tickets.csv"
    return pd.read_csv(file_path)


def audit_orders(df: pd.DataFrame) -> dict:
    """Return basic quality audit stats for an orders DataFrame."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def _iqr_bounds(series: pd.Series) -> tuple[float, float, float, float, float]:
    """Return Q1, median, Q3, lower fence, and upper fence using 1.5 * IQR."""
    q1 = float(series.quantile(0.25))
    median = float(series.quantile(0.50))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    return q1, median, q3, q1 - 1.5 * iqr, q3 + 1.5 * iqr


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw orders data without dropping high-value outliers.

    Steps:
    1. Drop exact duplicate rows, keeping the first occurrence.
    2. Parse order_date (DD-MM-YYYY) into a proper datetime column.
    3. Fill missing restaurant_rating and customer_age with their medians.
    4. Flag order_value_inr outliers via the 1.5 * IQR rule in is_high_value_order.
    """
    cleaned = df.drop_duplicates(keep="first").reset_index(drop=True).copy()
    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], format="%d-%m-%Y")

    # Median imputation keeps both columns grounded without pulling toward extremes
    for col in ("restaurant_rating", "customer_age"):
        if cleaned[col].isna().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    _, _, _, low, high = _iqr_bounds(cleaned["order_value_inr"])
    cleaned["is_high_value_order"] = (cleaned["order_value_inr"] < low) | (
        cleaned["order_value_inr"] > high
    )
    return cleaned


def _df_to_markdown(df: pd.DataFrame, float_fmt: str = ".2f") -> str:
    """Format a DataFrame as a clean Markdown table without extra dependencies."""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in df.iterrows():
        cells = []
        for val in row:
            if isinstance(val, (float, np.floating)):
                cells.append(format(float(val), float_fmt))
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_data_audit(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> None:
    """Write docs/data_audit.md from real raw and cleaned order tables."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    audit = audit_orders(raw_df)

    schema_rows = [
        {
            "column": col,
            "dtype": audit["dtypes"][col],
            "missing_raw": audit["missing_values"][col],
            "missing_clean": int(clean_df[col].isna().sum()) if col in clean_df.columns else 0,
        }
        for col in raw_df.columns
    ]
    schema_df = pd.DataFrame(schema_rows)

    desc_df = audit["describe"].reset_index().rename(columns={"index": "stat"})

    dedup_df = raw_df.drop_duplicates(keep="first")
    rating_median = float(dedup_df["restaurant_rating"].median())
    age_median = float(dedup_df["customer_age"].median())
    q1, _, q3, low, high = _iqr_bounds(clean_df["order_value_inr"])
    high_val_count = int(clean_df["is_high_value_order"].sum())
    refund_count = int(clean_df["refund_requested"].sum())
    refund_pct = 100.0 * refund_count / len(clean_df)

    # Distance band check
    dist_min = float(clean_df["delivery_distance_km"].min())
    dist_max = float(clean_df["delivery_distance_km"].max())

    content = f"""# Data Audit — Orders Dataset

Audit generated from `data/raw/orders.csv` using `src/data.py` (`audit_orders` and `clean_orders`).

## Raw Dataset Summary

- **Raw shape:** {audit["shape"][0]:,} rows x {audit["shape"][1]} columns
- **Exact duplicate rows:** {audit["duplicate_rows"]}
- **Post-deduplication shape:** {len(clean_df):,} rows ({clean_df["order_id"].nunique():,} unique `order_id`, {clean_df["customer_id"].nunique():,} distinct `customer_id`)
- **Target (`refund_requested = 1`):** {refund_count} of {len(clean_df):,} orders ({refund_pct:.3f}%)
- **Missing cells in raw file:** `restaurant_rating` = {audit["missing_values"]["restaurant_rating"]}, `customer_age` = {audit["missing_values"]["customer_age"]}
- **Missing cells after deduplication (before imputation):** `restaurant_rating` = {int(dedup_df["restaurant_rating"].isna().sum())}, `customer_age` = {int(dedup_df["customer_age"].isna().sum())}

## Column Types and Missing Counts

{_df_to_markdown(schema_df)}

## Numeric Summary (`df.describe()` on raw orders)

{_df_to_markdown(desc_df)}

## Cleaning Choices & Rationale

1. **Duplicate removal:** Removed the {audit["duplicate_rows"]} exact duplicate rows keeping the first occurrence (`keep="first"`), leaving {len(clean_df):,} unique orders so no order is double-counted during EDA, training, or evaluation.
2. **Date parsing:** Converted `order_date` from text (`DD-MM-YYYY`) to datetime using `format="%d-%m-%Y"` so month, weekday, and weekend features can be extracted reliably without day/month ambiguity.
3. **Missing-value imputation:**
   - `restaurant_rating`: filled with the post-dedup **median ({rating_median:.1f})**. Ratings sit on a bounded 2.5–5.0 scale; the median avoids pulling missing entries toward the lower tail and preserves a realistic rating value.
   - `customer_age`: filled with the post-dedup **median ({age_median:.1f})**. Age is roughly uniform between 18 and 65, so the median is a neutral central value that leaves the distribution intact.
4. **High-value outlier flagging (`is_high_value_order`):** Computed the 1.5 x IQR fences on `order_value_inr` (Q1 = INR {q1:.1f}, Q3 = INR {q3:.1f}, lower fence = INR {low:.1f}, upper fence = INR {high:.1f}). This flags **{high_val_count} orders** ({100.0 * high_val_count / len(clean_df):.2f}% of the table) as `True`. These rows are flagged instead of deleted because genuine large orders (and the 8 injected extreme values between INR 4,500 and INR 9,000) still occur in real delivery operations and carry refund-risk signal — deleting them would hide real risk cases from the model.

## Feature Engineering Notes (`src/features.py`)

- **Distance bands (`distance_band`):** Manual edges `[0.0, 2.5, 5.0, 8.0, 15.0]` km with labels `Very Short`, `Short`, `Medium`, `Long` (`include_lowest=True`). The observed `delivery_distance_km` spans {dist_min:.1f} to {dist_max:.1f} km, so every row falls cleanly into a band with zero missing values.
- **Ordinal encoding (`membership_level_code`):** Explicit map `{{"Basic": 0, "Silver": 1, "Gold": 2}}`. An alphabetical integer encoding would assign `Basic = 0`, `Gold = 1`, `Silver = 2`, falsely placing Silver above Gold. That would invert the loyalty hierarchy for any linear or distance-based model.
- **No scaling in `build_features`:** Numeric scaling is deferred to model training (`src/train.py`) where the scaler is fitted strictly on the 80% training split. Fitting a scaler in `build_features` would leak test-set means and standard deviations into training. As a known simplification, the cleaning imputation medians in Part A and customer-level segmentation in Part B are computed on all rows before splitting.
"""
    (DOCS_DIR / "data_audit.md").write_text(content, encoding="utf-8")


def write_eda_findings(clean_df: pd.DataFrame) -> None:
    """Write docs/eda_findings.md covering items (a) through (d)."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]

    summary_rows = []
    outlier_rows = []
    skews = {}
    for col in cols:
        s = clean_df[col]
        q1, med, q3, low, high = _iqr_bounds(s)
        skew = float(s.skew())
        skews[col] = skew
        n_low = int((s < low).sum())
        n_high = int((s > high).sum())
        summary_rows.append({
            "column": col,
            "min": float(s.min()),
            "Q1": q1,
            "median": med,
            "Q3": q3,
            "max": float(s.max()),
            "skewness": skew,
        })
        outlier_rows.append({
            "column": col,
            "lower_fence": low,
            "upper_fence": high,
            "below_lower": n_low,
            "above_upper": n_high,
            "total_outliers": n_low + n_high,
        })

    most_skewed = max(skews, key=lambda c: abs(skews[c]))

    numeric_cols = clean_df.select_dtypes(include=[np.number, bool]).columns.tolist()
    corrs = (
        clean_df[numeric_cols]
        .astype(float)
        .corr()["refund_requested"]
        .drop("refund_requested")
    )
    corr_df = (
        pd.DataFrame({
            "feature": corrs.index,
            "correlation": corrs.values,
            "abs_correlation": corrs.abs().values,
        })
        .sort_values("abs_correlation", ascending=False)
        .reset_index(drop=True)
    )

    group_tables = []
    for gcol in ("city_tier", "payment_mode", "weather"):
        grp = (
            clean_df.groupby(gcol, as_index=False)["refund_requested"]
            .agg(orders="count", refunds="sum", refund_rate_pct=lambda x: 100.0 * x.mean())
            .sort_values("refund_rate_pct", ascending=False)
        )
        group_tables.append(f"### By `{gcol}`\n\n{_df_to_markdown(grp)}")

    content = f"""# Exploratory Data Analysis Findings

All numbers below are computed directly on `data/processed/orders_clean.csv` ({len(clean_df):,} unique orders).

## (a) Five-Number Summary

{_df_to_markdown(pd.DataFrame(summary_rows))}

**Most skewed column:** `{most_skewed}` (skewness = {skews[most_skewed]:.2f}). Its upper tail stretches far past the median because of high-value customer orders combined with the eight injected extreme values between INR 4,500 and INR 9,000.

## (b) Outliers by the 1.5 x IQR Rule

{_df_to_markdown(pd.DataFrame(outlier_rows))}

## (c) Correlation with `refund_requested` (sorted by absolute value)

{_df_to_markdown(corr_df, float_fmt=".4f")}

## (d) Refund Rate by Group

{(chr(10) + chr(10)).join(group_tables)}
"""
    (DOCS_DIR / "eda_findings.md").write_text(content, encoding="utf-8")


def main() -> None:
    """Run raw data audit, cleaning, and EDA report generation."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw_orders = read_orders()
    clean_df = clean_orders(raw_orders)
    clean_path = PROCESSED_DIR / "orders_clean.csv"
    clean_df.to_csv(clean_path, index=False)

    write_data_audit(raw_orders, clean_df)
    write_eda_findings(clean_df)

    print(f"Raw orders: {raw_orders.shape}, duplicates: {int(raw_orders.duplicated().sum())}")
    print(f"Cleaned orders saved to {clean_path.relative_to(REPO_ROOT)}: {clean_df.shape}, nulls: {int(clean_df.isna().sum().sum())}")
    print("Wrote docs/data_audit.md and docs/eda_findings.md")


if __name__ == "__main__":
    main()
