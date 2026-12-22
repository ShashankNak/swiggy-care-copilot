# Data Audit — Orders Dataset

Audit generated from `data/raw/orders.csv` using `src/data.py` (`audit_orders` and `clean_orders`).

## Raw Dataset Summary

- **Raw shape:** 4,080 rows x 21 columns
- **Exact duplicate rows:** 80
- **Post-deduplication shape:** 4,000 rows (4,000 unique `order_id`, 1,048 distinct `customer_id`)
- **Target (`refund_requested = 1`):** 427 of 4,000 orders (10.675%)
- **Missing cells in raw file:** `restaurant_rating` = 169, `customer_age` = 195
- **Missing cells after deduplication (before imputation):** `restaurant_rating` = 165, `customer_age` = 189

## Column Types and Missing Counts

| column | dtype | missing_raw | missing_clean |
| --- | --- | --- | --- |
| order_id | str | 0 | 0 |
| customer_id | str | 0 | 0 |
| order_date | str | 0 | 0 |
| order_hour | int64 | 0 | 0 |
| city | str | 0 | 0 |
| city_tier | str | 0 | 0 |
| cuisine_category | str | 0 | 0 |
| membership_level | str | 0 | 0 |
| payment_mode | str | 0 | 0 |
| weather | str | 0 | 0 |
| items_count | int64 | 0 | 0 |
| order_value_inr | int64 | 0 | 0 |
| delivery_distance_km | float64 | 0 | 0 |
| promised_eta_min | int64 | 0 | 0 |
| actual_delivery_min | int64 | 0 | 0 |
| restaurant_rating | float64 | 169 | 0 |
| customer_age | float64 | 195 | 0 |
| customer_tenure_days | int64 | 0 | 0 |
| orders_last_90d | int64 | 0 | 0 |
| avg_order_value_inr | int64 | 0 | 0 |
| refund_requested | int64 | 0 | 0 |

## Numeric Summary (`df.describe()` on raw orders)

| stat | order_hour | items_count | order_value_inr | delivery_distance_km | promised_eta_min | actual_delivery_min | restaurant_rating | customer_age | customer_tenure_days | orders_last_90d | avg_order_value_inr | refund_requested |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | 4080.00 | 4080.00 | 4080.00 | 4080.00 | 4080.00 | 4080.00 | 3911.00 | 3885.00 | 4080.00 | 4080.00 | 4080.00 | 4080.00 |
| mean | 17.28 | 3.59 | 397.34 | 4.13 | 36.51 | 50.96 | 4.08 | 40.80 | 557.57 | 10.91 | 370.72 | 0.11 |
| std | 3.78 | 1.58 | 370.40 | 2.37 | 9.92 | 18.84 | 0.49 | 13.89 | 293.42 | 5.78 | 184.17 | 0.31 |
| min | 10.00 | 1.00 | 95.00 | 0.40 | 15.00 | 13.00 | 2.50 | 18.00 | 3.00 | 1.00 | 156.00 | 0.00 |
| 25% | 14.00 | 2.00 | 244.75 | 2.40 | 29.00 | 39.00 | 3.70 | 28.00 | 417.75 | 5.00 | 262.00 | 0.00 |
| 50% | 18.00 | 3.00 | 312.00 | 3.70 | 35.00 | 49.00 | 4.10 | 41.00 | 588.00 | 13.00 | 298.50 | 0.00 |
| 75% | 20.00 | 5.00 | 430.00 | 5.40 | 42.00 | 59.00 | 4.40 | 53.00 | 755.00 | 15.00 | 355.00 | 0.00 |
| max | 23.00 | 9.00 | 8874.00 | 14.00 | 80.00 | 290.00 | 5.00 | 65.00 | 1309.00 | 22.00 | 963.00 | 1.00 |

## Cleaning Choices & Rationale

1. **Duplicate removal:** Removed the 80 exact duplicate rows keeping the first occurrence (`keep="first"`), leaving 4,000 unique orders so no order is double-counted during EDA, training, or evaluation.
2. **Date parsing:** Converted `order_date` from text (`DD-MM-YYYY`) to datetime using `format="%d-%m-%Y"` so month, weekday, and weekend features can be extracted reliably without day/month ambiguity.
3. **Missing-value imputation:**
   - `restaurant_rating`: filled with the post-dedup **median (4.1)**. Ratings sit on a bounded 2.5–5.0 scale; the median avoids pulling missing entries toward the lower tail and preserves a realistic rating value.
   - `customer_age`: filled with the post-dedup **median (41.0)**. Age is roughly uniform between 18 and 65, so the median is a neutral central value that leaves the distribution intact.
4. **High-value outlier flagging (`is_high_value_order`):** Computed the 1.5 x IQR fences on `order_value_inr` (Q1 = INR 245.0, Q3 = INR 429.0, lower fence = INR -31.0, upper fence = INR 705.0). This flags **410 orders** (10.25% of the table) as `True`. These rows are flagged instead of deleted because genuine large orders (and the 8 injected extreme values between INR 4,500 and INR 9,000) still occur in real delivery operations and carry refund-risk signal — deleting them would hide real risk cases from the model.

## Feature Engineering Notes (`src/features.py`)

- **Distance bands (`distance_band`):** Manual edges `[0.0, 2.5, 5.0, 8.0, 15.0]` km with labels `Very Short`, `Short`, `Medium`, `Long` (`include_lowest=True`). The observed `delivery_distance_km` spans 0.4 to 14.0 km, so every row falls cleanly into a band with zero missing values.
- **Ordinal encoding (`membership_level_code`):** Explicit map `{"Basic": 0, "Silver": 1, "Gold": 2}`. An alphabetical integer encoding would assign `Basic = 0`, `Gold = 1`, `Silver = 2`, falsely placing Silver above Gold. That would invert the loyalty hierarchy for any linear or distance-based model.
- **No scaling in `build_features`:** Numeric scaling is deferred to model training (`src/train.py`) where the scaler is fitted strictly on the 80% training split. Fitting a scaler in `build_features` would leak test-set means and standard deviations into training. As a known simplification, the cleaning imputation medians in Part A and customer-level segmentation in Part B are computed on all rows before splitting.
