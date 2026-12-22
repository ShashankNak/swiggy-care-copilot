# Exploratory Data Analysis Findings

All numbers below are computed directly on `data/processed/orders_clean.csv` (4,000 unique orders).

## (a) Five-Number Summary

| column | min | Q1 | median | Q3 | max | skewness |
| --- | --- | --- | --- | --- | --- | --- |
| order_value_inr | 95.00 | 245.00 | 311.00 | 429.00 | 8874.00 | 12.59 |
| delivery_distance_km | 0.40 | 2.40 | 3.70 | 5.40 | 14.00 | 1.06 |
| actual_delivery_min | 13.00 | 39.00 | 49.00 | 59.00 | 290.00 | 2.60 |
| restaurant_rating | 2.50 | 3.80 | 4.10 | 4.40 | 5.00 | -0.14 |

**Most skewed column:** `order_value_inr` (skewness = 12.59). Its upper tail stretches far past the median because of high-value customer orders combined with the eight injected extreme values between INR 4,500 and INR 9,000.

## (b) Outliers by the 1.5 x IQR Rule

| column | lower_fence | upper_fence | below_lower | above_upper | total_outliers |
| --- | --- | --- | --- | --- | --- |
| order_value_inr | -31.00 | 705.00 | 0 | 410 | 410 |
| delivery_distance_km | -2.10 | 9.90 | 0 | 105 | 105 |
| actual_delivery_min | 9.00 | 89.00 | 0 | 105 | 105 |
| restaurant_rating | 2.90 | 5.30 | 23 | 0 | 23 |

## (c) Correlation with `refund_requested` (sorted by absolute value)

| feature | correlation | abs_correlation |
| --- | --- | --- |
| actual_delivery_min | 0.3323 | 0.3323 |
| restaurant_rating | -0.1200 | 0.1200 |
| order_hour | 0.0784 | 0.0784 |
| items_count | 0.0503 | 0.0503 |
| avg_order_value_inr | 0.0366 | 0.0366 |
| orders_last_90d | -0.0364 | 0.0364 |
| is_high_value_order | 0.0220 | 0.0220 |
| customer_tenure_days | -0.0175 | 0.0175 |
| delivery_distance_km | 0.0161 | 0.0161 |
| promised_eta_min | 0.0143 | 0.0143 |
| customer_age | -0.0072 | 0.0072 |
| order_value_inr | 0.0032 | 0.0032 |

## (d) Refund Rate by Group

### By `city_tier`

| city_tier | orders | refunds | refund_rate_pct |
| --- | --- | --- | --- |
| Tier-2 | 817 | 107 | 13.10 |
| Metro | 3183 | 320 | 10.05 |

### By `payment_mode`

| payment_mode | orders | refunds | refund_rate_pct |
| --- | --- | --- | --- |
| Cash on Delivery | 694 | 84 | 12.10 |
| Wallet | 406 | 46 | 11.33 |
| Card | 743 | 80 | 10.77 |
| UPI | 2157 | 217 | 10.06 |

### By `weather`

| weather | orders | refunds | refund_rate_pct |
| --- | --- | --- | --- |
| Rain | 770 | 113 | 14.68 |
| Clear | 3230 | 314 | 9.72 |
